"""
build_rag_db.py — Hierarchical RAG database builder.

Pipeline
────────
1. Load raw documents from DOCS_DIR (txt / md / pdf).
2. Group documents by category (sub-folder name OR LLM-assigned).
3. Chunk every document with overlap.
4. Embed chunks → per-category ChromaDB collection.
5. Summarise each category → store in a top-level "category_summaries" collection.

Run directly:
    python build_rag_db.py [--docs-dir path] [--reset]
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

import config
from llm_client import llm_call

logging.basicConfig(level=config.LOG_LEVEL, format="%(levelname)s | %(name)s | %(message)s")
log = logging.getLogger(__name__)
console = Console()


# ── Helpers ────────────────────────────────────────────────────────────────

def slugify(text: str) -> str:
    """Convert arbitrary text to a safe ChromaDB collection name."""
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", text.strip().lower())
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug[:50] or "default"


def load_documents(docs_dir: Path) -> dict[str, list[dict]]:
    """
    Walk docs_dir.
    - If sub-folders exist → each sub-folder name = category.
    - Flat files at top level → assign category via LLM.
    Returns: { category_name: [ {id, text, source, metadata} ] }
    """
    categories: dict[str, list[dict]] = {}

    def _read_file(path: Path) -> str:
        if path.suffix == ".pdf":
            try:
                import pdfplumber
                with pdfplumber.open(path) as pdf:
                    return "\n".join(p.extract_text() or "" for p in pdf.pages)
            except ImportError:
                log.warning("pdfplumber not installed; skipping %s", path)
                return ""
        return path.read_text(errors="replace")

    # Sub-folder approach
    sub_dirs = [d for d in docs_dir.iterdir() if d.is_dir()]
    if sub_dirs:
        for folder in sub_dirs:
            cat = folder.name
            docs = []
            for fp in folder.rglob("*"):
                if fp.is_file() and fp.suffix in {".txt", ".md", ".pdf"}:
                    text = _read_file(fp).strip()
                    if text:
                        docs.append({"id": str(uuid.uuid4()), "text": text,
                                     "source": str(fp), "filename": fp.name})
            if docs:
                categories[cat] = docs

    # Flat files → LLM categorisation
    flat_files = [f for f in docs_dir.iterdir()
                  if f.is_file() and f.suffix in {".txt", ".md", ".pdf"}]
    if flat_files:
        console.print("[yellow]Flat files detected — using LLM to assign categories…[/yellow]")
        for fp in flat_files:
            text = _read_file(fp).strip()
            if not text:
                continue
            cat = _llm_assign_category(text[:2000], list(categories.keys()))
            categories.setdefault(cat, []).append(
                {"id": str(uuid.uuid4()), "text": text,
                 "source": str(fp), "filename": fp.name})

    return categories


def _llm_assign_category(snippet: str, existing: list[str]) -> str:
    existing_hint = (
        f"Existing categories (reuse one if appropriate): {', '.join(existing)}.\n"
        if existing else ""
    )
    system = (
        "You are a document categorisation assistant. "
        "Return ONLY a short category label (2-4 words, no punctuation). "
        "No explanations, no markdown."
    )
    user = (
        f"{existing_hint}"
        f"Assign the best category for the following document excerpt:\n\n{snippet}"
    )
    return llm_call(system, user, max_tokens=20).strip().strip('"').strip("'")


def chunk_documents(docs: list[dict]) -> list[dict]:
    """Split raw documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = []
    for doc in docs:
        parts = splitter.split_text(doc["text"])
        for i, part in enumerate(parts):
            chunks.append({
                "id": f"{doc['id']}_chunk_{i}",
                "text": part,
                "source": doc["source"],
                "filename": doc["filename"],
                "chunk_index": i,
                "total_chunks": len(parts),
            })
    return chunks


def summarise_category(category: str, docs: list[dict]) -> str:
    """Ask the LLM to write a concise thematic summary of a document category."""
    combined = "\n\n---\n\n".join(
        f"[{d['filename']}]\n{d['text'][:800]}" for d in docs[:8]
    )
    system = (
        "You are an expert at summarising document collections. "
        "Write a concise 3-5 sentence thematic summary that captures the main topics, "
        "domain, and scope of these documents. This summary will be used for semantic "
        "routing of user queries, so be specific about domain vocabulary and themes."
    )
    user = (
        f"Category: {category}\n\nDocument excerpts:\n\n{combined}\n\n"
        "Write the thematic summary:"
    )
    return llm_call(system, user, max_tokens=256)


# ── ChromaDB helpers ───────────────────────────────────────────────────────

def get_chroma_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def get_embedding_fn() -> SentenceTransformerEmbeddingFunction:
    return SentenceTransformerEmbeddingFunction(
        model_name=config.EMBEDDING_MODEL, device="cpu"
    )


def upsert_chunks(
    client: chromadb.ClientAPI,
    embed_fn: Any,
    category: str,
    chunks: list[dict],
) -> None:
    """Upsert chunk embeddings into the per-category collection."""
    col_name = config.CHUNK_COLLECTION_TPL.format(category=slugify(category))
    col = client.get_or_create_collection(col_name, embedding_function=embed_fn)

    ids        = [c["id"] for c in chunks]
    documents  = [c["text"] for c in chunks]
    metadatas  = [
        {
            "source":       c["source"],
            "filename":     c["filename"],
            "chunk_index":  c["chunk_index"],
            "total_chunks": c["total_chunks"],
            "category":     category,
        }
        for c in chunks
    ]
    col.upsert(ids=ids, documents=documents, metadatas=metadatas)
    log.info("  Upserted %d chunks → collection '%s'", len(chunks), col_name)


def upsert_category_summary(
    client: chromadb.ClientAPI,
    embed_fn: Any,
    category: str,
    summary: str,
    doc_count: int,
    chunk_count: int,
) -> None:
    col = client.get_or_create_collection(
        config.CATEGORY_COLLECTION, embedding_function=embed_fn
    )
    col.upsert(
        ids=[slugify(category)],
        documents=[summary],
        metadatas=[{
            "category":    category,
            "doc_count":   doc_count,
            "chunk_count": chunk_count,
            "collection":  config.CHUNK_COLLECTION_TPL.format(category=slugify(category)),
        }],
    )
    log.info("  Category summary stored: '%s'", category)


# ── Catalogue file ─────────────────────────────────────────────────────────

def save_catalogue(catalogue: dict) -> None:
    path = config.CHROMA_DIR / "catalogue.json"
    path.write_text(json.dumps(catalogue, indent=2))
    log.info("Catalogue saved → %s", path)


def load_catalogue() -> dict:
    path = config.CHROMA_DIR / "catalogue.json"
    if path.exists():
        return json.loads(path.read_text())
    return {}


# ── Main build pipeline ────────────────────────────────────────────────────

def build(docs_dir: Path = config.DOCS_DIR, reset: bool = False) -> dict:
    """
    Full build pipeline. Returns the catalogue dict.
    """
    console.rule("[bold cyan]Fusion RAG — Database Builder[/bold cyan]")

    client   = get_chroma_client()
    embed_fn = get_embedding_fn()

    if reset:
        console.print("[red]⚠ Resetting ChromaDB…[/red]")
        for col in client.list_collections():
            client.delete_collection(col.name)

    console.print(f"[dim]Loading documents from:[/dim] {docs_dir}")
    category_docs = load_documents(docs_dir)

    if not category_docs:
        console.print("[red]No documents found. Add .txt/.md/.pdf files to the documents/ folder.[/red]")
        return {}

    catalogue: dict[str, dict] = {}

    with Progress(
        SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
        BarColumn(), TaskProgressColumn(), console=console
    ) as progress:
        task = progress.add_task("Building collections…", total=len(category_docs))

        for category, docs in category_docs.items():
            progress.update(task, description=f"[cyan]{category}[/cyan]")

            # 1. Chunk
            chunks = chunk_documents(docs)

            # 2. Embed & store chunks
            upsert_chunks(client, embed_fn, category, chunks)

            # 3. Summarise
            summary = summarise_category(category, docs)

            # 4. Store summary
            upsert_category_summary(
                client, embed_fn, category, summary,
                doc_count=len(docs), chunk_count=len(chunks)
            )

            catalogue[category] = {
                "summary":     summary,
                "doc_count":   len(docs),
                "chunk_count": len(chunks),
                "collection":  config.CHUNK_COLLECTION_TPL.format(category=slugify(category)),
            }
            progress.advance(task)

    save_catalogue(catalogue)
    console.print(f"\n[bold green]✓ Build complete.[/bold green] "
                  f"{len(catalogue)} categories, "
                  f"{sum(v['chunk_count'] for v in catalogue.values())} total chunks.")

    for cat, info in catalogue.items():
        console.print(f"  [bold]{cat}[/bold] — {info['doc_count']} docs, "
                      f"{info['chunk_count']} chunks")

    return catalogue


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the Fusion RAG database.")
    parser.add_argument("--docs-dir", type=Path, default=config.DOCS_DIR)
    parser.add_argument("--reset", action="store_true",
                        help="Delete existing ChromaDB before rebuilding.")
    args = parser.parse_args()
    result = build(docs_dir=args.docs_dir, reset=args.reset)
    if not result:
        sys.exit(1)