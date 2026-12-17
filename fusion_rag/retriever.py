"""
retriever.py — Latent intent detection + hierarchical fusion retrieval.

Flow
────
1. Detect latent intent from the raw query (LLM).
2. Expand the query into N sub-queries (fusion approach).
3. Match intent against category summaries (semantic + keyword).
4. Retrieve top-k chunks from matched categories.
5. Re-rank all candidates with Reciprocal Rank Fusion (RRF).
6. Return ranked chunks + provenance metadata.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

import config
from build_rag_db import get_chroma_client, get_embedding_fn, load_catalogue, slugify
from llm_client import llm_call

log = logging.getLogger(__name__)


# ── Data classes ───────────────────────────────────────────────────────────

@dataclass
class IntentResult:
    raw_query:     str
    intent:        str          # concise intent label
    intent_detail: str          # full description of the latent intent
    sub_queries:   list[str]    # fusion sub-queries
    latency_ms:    float = 0.0


@dataclass
class RetrievedChunk:
    text:       str
    source:     str
    filename:   str
    category:   str
    chunk_index: int
    score:      float           # RRF score (higher = better)
    raw_distance: float = 1.0  # original vector distance


@dataclass
class RetrievalResult:
    intent:          IntentResult
    matched_cats:    list[str]
    chunks:          list[RetrievedChunk]
    answer:          str
    latency_ms:      float = 0.0
    provenance:      list[dict] = field(default_factory=list)


# ── Intent Detection ───────────────────────────────────────────────────────

INTENT_SYSTEM = """You are an expert at understanding the latent intent behind user questions.

Given a user question, respond with a JSON object (no markdown fences) with these fields:
{
  "intent_label": "<2-4 word label summarising the intent>",
  "intent_detail": "<1-2 sentence description of what the user truly wants to know>",
  "sub_queries": ["<alternative phrasing 1>", "<alternative phrasing 2>", "<alternative phrasing 3>"],
  "domain_hints": ["<domain keyword 1>", "<domain keyword 2>"]
}

sub_queries should be semantically distinct reformulations that capture different facets of the question.
domain_hints should be 2-4 key domain terms that would appear in relevant documents.
"""


def detect_intent(query: str) -> IntentResult:
    """Use LLM to extract latent intent and generate sub-queries."""
    t0 = time.perf_counter()
    raw = llm_call(INTENT_SYSTEM, query, max_tokens=512)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: treat query as-is
        log.warning("Intent JSON parse failed; using raw query as fallback.")
        data = {
            "intent_label":  "direct query",
            "intent_detail": query,
            "sub_queries":   [query],
            "domain_hints":  [],
        }

    # Ensure the original query is always among sub-queries
    sub_queries = data.get("sub_queries", [query])
    if query not in sub_queries:
        sub_queries.insert(0, query)

    return IntentResult(
        raw_query     = query,
        intent        = data.get("intent_label", "unknown"),
        intent_detail = data.get("intent_detail", query),
        sub_queries   = sub_queries[:5],   # cap at 5
        latency_ms    = (time.perf_counter() - t0) * 1000,
    )


# ── Category Routing ───────────────────────────────────────────────────────

def route_to_categories(
    intent: IntentResult,
    client: chromadb.ClientAPI,
    embed_fn: Any,
    top_k: int = 3,
) -> list[dict]:
    """
    Semantic search against category summaries.
    Returns list of category metadata dicts sorted by relevance.
    """
    col = client.get_or_create_collection(
        config.CATEGORY_COLLECTION, embedding_function=embed_fn
    )
    if col.count() == 0:
        log.warning("Category summaries collection is empty — run build_rag_db.py first.")
        return []

    # Use intent_detail + domain_hint enriched query for category matching
    routing_query = f"{intent.intent_detail} {' '.join(intent.sub_queries[:2])}"

    results = col.query(
        query_texts=[routing_query],
        n_results=min(top_k, col.count()),
        include=["metadatas", "distances", "documents"],
    )

    matched = []
    for i, meta in enumerate(results["metadatas"][0]):
        dist   = results["distances"][0][i]
        sim    = 1.0 - dist          # cosine similarity
        if sim >= config.SCORE_THRESHOLD - 0.1:   # slightly relaxed for routing
            matched.append({
                **meta,
                "similarity": round(sim, 4),
                "summary":    results["documents"][0][i],
            })

    log.info("Routing: matched %d categories for intent '%s'", len(matched), intent.intent)
    return matched


# ── Chunk Retrieval with Fusion ────────────────────────────────────────────

def _retrieve_from_collection(
    col: chromadb.Collection,
    sub_queries: list[str],
    top_k: int,
) -> list[list[tuple[str, dict, float]]]:
    """
    Run each sub-query against the collection.
    Returns: list-per-subquery of (doc_text, metadata, distance) triples.
    """
    per_query_results = []
    for sq in sub_queries:
        try:
            res = col.query(
                query_texts=[sq],
                n_results=min(top_k, col.count()),
                include=["documents", "metadatas", "distances"],
            )
            hits = list(zip(
                res["documents"][0],
                res["metadatas"][0],
                res["distances"][0],
            ))
            per_query_results.append(hits)
        except Exception as e:
            log.warning("Query error in collection %s: %s", col.name, e)
            per_query_results.append([])
    return per_query_results


def reciprocal_rank_fusion(
    per_query_hits: list[list[tuple[str, dict, float]]],
    k: int = config.FUSION_RRF_K,
) -> list[tuple[str, dict, float, float]]:
    """
    RRF across multiple ranked lists.
    Returns merged list of (text, meta, rrf_score, raw_distance) sorted desc by score.
    """
    scores: dict[str, float]      = {}
    text_map: dict[str, str]      = {}
    meta_map: dict[str, dict]     = {}
    dist_map: dict[str, float]    = {}

    for hits in per_query_hits:
        for rank, (text, meta, dist) in enumerate(hits, start=1):
            doc_id = meta.get("id", text[:80])        # use text prefix as fallback key
            scores[doc_id]   = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            text_map[doc_id] = text
            meta_map[doc_id] = meta
            dist_map[doc_id] = min(dist_map.get(doc_id, 1.0), dist)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(text_map[d], meta_map[d], s, dist_map[d]) for d, s in ranked]


def retrieve_chunks(
    intent: IntentResult,
    matched_categories: list[dict],
    client: chromadb.ClientAPI,
    embed_fn: Any,
) -> list[RetrievedChunk]:
    """
    Retrieve and fuse chunks from all matched categories.
    Falls back to global retrieval if no categories matched.
    """
    all_per_query: list[list[tuple]] = []

    if matched_categories:
        for cat_meta in matched_categories:
            col_name = cat_meta.get("collection", "")
            if not col_name:
                continue
            try:
                col = client.get_collection(col_name, embedding_function=embed_fn)
            except Exception:
                log.warning("Collection '%s' not found, skipping.", col_name)
                continue
            hits_per_sq = _retrieve_from_collection(
                col, intent.sub_queries, config.TOP_K_CATEGORY
            )
            all_per_query.extend(hits_per_sq)
    else:
        # Global fallback: search all chunk collections
        log.info("No categories matched — falling back to global retrieval.")
        catalogue = load_catalogue()
        for cat_info in catalogue.values():
            col_name = cat_info.get("collection", "")
            if not col_name:
                continue
            try:
                col = client.get_collection(col_name, embedding_function=embed_fn)
                hits_per_sq = _retrieve_from_collection(
                    col, intent.sub_queries[:2], config.TOP_K_GLOBAL
                )
                all_per_query.extend(hits_per_sq)
            except Exception:
                pass

    if not all_per_query:
        return []

    fused = reciprocal_rank_fusion(all_per_query)

    chunks = []
    for text, meta, rrf_score, raw_dist in fused:
        if 1.0 - raw_dist < config.SCORE_THRESHOLD:
            continue   # below similarity threshold
        chunks.append(RetrievedChunk(
            text         = text,
            source       = meta.get("source", ""),
            filename     = meta.get("filename", ""),
            category     = meta.get("category", ""),
            chunk_index  = meta.get("chunk_index", 0),
            score        = round(rrf_score, 6),
            raw_distance = round(raw_dist, 4),
        ))

    return chunks[:config.TOP_K_GLOBAL + 2]  # return top N after fusion


# ── Answer Generation ──────────────────────────────────────────────────────

ANSWER_SYSTEM = """You are a precise, helpful assistant that answers questions based strictly on the provided context.

Rules:
- Answer only from the context given.
- If the context does not contain enough information, say so clearly.
- Cite which document or section your answer comes from when possible.
- Be concise but complete.
"""


def generate_answer(query: str, chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "I could not find relevant information in the knowledge base to answer this question."

    context_parts = []
    for i, c in enumerate(chunks, 1):
        context_parts.append(
            f"[{i}] Source: {c.filename} (Category: {c.category})\n{c.text}"
        )
    context = "\n\n".join(context_parts)

    user = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    return llm_call(ANSWER_SYSTEM, user, max_tokens=1024)


# ── Public API ─────────────────────────────────────────────────────────────

class FusionRetriever:
    """
    Main entry point. Initialise once, call .retrieve(query) repeatedly.
    """

    def __init__(self):
        self.client   = get_chroma_client()
        self.embed_fn = get_embedding_fn()
        self._catalogue_cached: dict | None = None

    @property
    def catalogue(self) -> dict:
        if self._catalogue_cached is None:
            self._catalogue_cached = load_catalogue()
        return self._catalogue_cached

    def retrieve(self, query: str) -> RetrievalResult:
        """Full pipeline: intent → routing → retrieval → answer."""
        t0 = time.perf_counter()

        # 1. Intent detection
        intent = detect_intent(query)
        log.info("Intent: %s | sub-queries: %d", intent.intent, len(intent.sub_queries))

        # 2. Category routing
        matched_cats = route_to_categories(intent, self.client, self.embed_fn)

        # 3. Retrieve & fuse
        chunks = retrieve_chunks(intent, matched_cats, self.client, self.embed_fn)

        # 4. Answer generation
        answer = generate_answer(query, chunks)

        latency = (time.perf_counter() - t0) * 1000

        provenance = [
            {
                "rank":       i + 1,
                "filename":   c.filename,
                "category":   c.category,
                "score":      c.score,
                "similarity": round(1.0 - c.raw_distance, 4),
                "snippet":    c.text[:200],
            }
            for i, c in enumerate(chunks)
        ]

        return RetrievalResult(
            intent       = intent,
            matched_cats = [m["category"] for m in matched_cats],
            chunks       = chunks,
            answer       = answer,
            latency_ms   = latency,
            provenance   = provenance,
        )

    def reload_catalogue(self):
        self._catalogue_cached = None