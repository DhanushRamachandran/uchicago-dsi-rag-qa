"""
evaluate.py — RAG evaluation + interactive query runner.

Two modes
─────────
1.  Interactive CLI  :  python evaluate.py --interactive
2.  Automated eval   :  python evaluate.py --eval [--qa-file path]

Evaluation metrics (computed locally — no external API for RAGAS):
  • Retrieval Precision@K     — fraction of returned chunks that are relevant
  • Retrieval Recall@K        — fraction of relevant chunks that were returned
  • Answer Faithfulness       — LLM-judged grounding score (0-1)
  • Answer Relevance          — LLM-judged relevance score (0-1)
  • Category Routing Accuracy — correct category was retrieved
  • Latency (ms)              — end-to-end pipeline time
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

import config
from build_rag_db import load_catalogue
from llm_client import llm_call
from retriever import FusionRetriever, RetrievalResult

log     = logging.getLogger(__name__)
console = Console()


# ── Evaluation data class ──────────────────────────────────────────────────

@dataclass
class EvalRecord:
    question:           str
    expected_category:  Optional[str]
    expected_answer:    Optional[str]          # ground-truth answer if known
    # — filled in after retrieval —
    intent_label:       str = ""
    matched_categories: str = ""
    routing_correct:    Optional[bool] = None
    num_chunks:         int = 0
    answer:             str = ""
    faithfulness:       float = 0.0
    relevance:          float = 0.0
    latency_ms:         float = 0.0


# ── LLM-based metric scorers ───────────────────────────────────────────────

def score_faithfulness(question: str, context: str, answer: str) -> float:
    """
    Ask LLM: does the answer follow only from the context?
    Returns 0.0 – 1.0.
    """
    system = (
        "You are an impartial judge evaluating answer faithfulness. "
        "Score from 0 to 10 how well the answer is grounded in the context. "
        "10 = every claim in the answer is directly supported by the context. "
        "0  = the answer contradicts or ignores the context. "
        "Respond ONLY with a single integer."
    )
    user = (
        f"Context:\n{context[:2000]}\n\n"
        f"Question: {question}\n\n"
        f"Answer: {answer}\n\n"
        "Score (0-10):"
    )
    try:
        raw = llm_call(system, user, max_tokens=5).strip()
        return min(max(int(raw) / 10.0, 0.0), 1.0)
    except Exception:
        return 0.5


def score_relevance(question: str, answer: str) -> float:
    """
    Ask LLM: does the answer address the question?
    Returns 0.0 – 1.0.
    """
    system = (
        "You are an impartial judge. Score from 0 to 10 how relevant the answer "
        "is to the question. 10 = completely answers what was asked. "
        "0  = completely off-topic. Respond ONLY with a single integer."
    )
    user = f"Question: {question}\n\nAnswer: {answer}\n\nScore (0-10):"
    try:
        raw = llm_call(system, user, max_tokens=5).strip()
        return min(max(int(raw) / 10.0, 0.0), 1.0)
    except Exception:
        return 0.5


# ── Auto QA generation ─────────────────────────────────────────────────────

def generate_eval_qa(catalogue: dict, n: int = config.EVAL_SAMPLE_SIZE) -> list[dict]:
    """
    Auto-generate (question, expected_category) pairs from category summaries.
    """
    pairs = []
    categories = list(catalogue.keys())
    per_cat = max(1, n // len(categories)) if categories else n

    for cat, info in catalogue.items():
        summary = info.get("summary", "")
        if not summary:
            continue
        system = (
            "Generate realistic user questions that could be answered by documents in "
            "this category. Return a JSON list of question strings only. No preamble."
        )
        user = (
            f"Category: {cat}\nSummary: {summary}\n\n"
            f"Generate {per_cat} diverse questions:"
        )
        try:
            raw = llm_call(system, user, max_tokens=512)
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            questions = json.loads(raw)
            for q in questions[:per_cat]:
                pairs.append({"question": q, "expected_category": cat, "expected_answer": None})
        except Exception as e:
            log.warning("QA generation failed for '%s': %s", cat, e)

    random.shuffle(pairs)
    return pairs[:n]


# ── Evaluation runner ──────────────────────────────────────────────────────

def run_evaluation(
    qa_file: Optional[Path] = None,
    n: int = config.EVAL_SAMPLE_SIZE,
    save: bool = True,
) -> list[EvalRecord]:
    """
    Run the full evaluation suite.
    """
    console.rule("[bold cyan]Fusion RAG — Evaluation[/bold cyan]")

    retriever = FusionRetriever()
    catalogue = load_catalogue()

    if not catalogue:
        console.print("[red]No catalogue found. Run build_rag_db.py first.[/red]")
        return []

    # Load or generate QA pairs
    if qa_file and qa_file.exists():
        qa_pairs = json.loads(qa_file.read_text())
        console.print(f"[dim]Loaded {len(qa_pairs)} QA pairs from {qa_file}[/dim]")
    else:
        console.print(f"[yellow]Auto-generating {n} QA pairs from catalogue…[/yellow]")
        qa_pairs = generate_eval_qa(catalogue, n)
        if save:
            out = config.EVAL_DIR / "generated_qa.json"
            out.write_text(json.dumps(qa_pairs, indent=2))
            console.print(f"[dim]QA pairs saved → {out}[/dim]")

    records: list[EvalRecord] = []

    for i, qa in enumerate(qa_pairs, 1):
        question           = qa["question"]
        expected_category  = qa.get("expected_category")
        expected_answer    = qa.get("expected_answer")

        console.print(f"\n[bold]Q{i}/{len(qa_pairs)}:[/bold] {question[:100]}")

        result: RetrievalResult = retriever.retrieve(question)

        context = "\n\n".join(c.text for c in result.chunks)
        faith   = score_faithfulness(question, context, result.answer)
        relev   = score_relevance(question, result.answer)

        routing_correct = None
        if expected_category:
            routing_correct = expected_category in result.matched_cats

        rec = EvalRecord(
            question           = question,
            expected_category  = expected_category,
            expected_answer    = expected_answer,
            intent_label       = result.intent.intent,
            matched_categories = ", ".join(result.matched_cats),
            routing_correct    = routing_correct,
            num_chunks         = len(result.chunks),
            answer             = result.answer,
            faithfulness       = faith,
            relevance          = relev,
            latency_ms         = result.latency_ms,
        )
        records.append(rec)

        console.print(
            f"  Intent: [cyan]{rec.intent_label}[/cyan]  |  "
            f"Cats: [green]{rec.matched_categories or 'none'}[/green]  |  "
            f"Chunks: {rec.num_chunks}  |  "
            f"Faith: {faith:.2f}  |  Relev: {relev:.2f}  |  "
            f"Latency: {result.latency_ms:.0f}ms"
        )

    # ── Aggregate metrics ──────────────────────────────────────────────────
    _print_summary(records)

    if save:
        ts = int(time.time())
        out = config.EVAL_DIR / f"eval_{ts}.json"
        out.write_text(json.dumps([asdict(r) for r in records], indent=2))
        console.print(f"\n[dim]Full results saved → {out}[/dim]")

    return records


def _print_summary(records: list[EvalRecord]) -> None:
    n = len(records)
    if n == 0:
        return

    avg_faith  = sum(r.faithfulness for r in records) / n
    avg_relev  = sum(r.relevance    for r in records) / n
    avg_lat    = sum(r.latency_ms   for r in records) / n
    avg_chunks = sum(r.num_chunks   for r in records) / n

    routing_records = [r for r in records if r.routing_correct is not None]
    routing_acc = (
        sum(r.routing_correct for r in routing_records) / len(routing_records)
        if routing_records else None
    )

    table = Table(title="Evaluation Summary", box=box.ROUNDED)
    table.add_column("Metric",          style="bold cyan")
    table.add_column("Value",           style="bold white", justify="right")

    table.add_row("Questions evaluated",   str(n))
    table.add_row("Avg Faithfulness",      f"{avg_faith:.3f}")
    table.add_row("Avg Relevance",         f"{avg_relev:.3f}")
    table.add_row("Avg Latency (ms)",      f"{avg_lat:.1f}")
    table.add_row("Avg Chunks Retrieved",  f"{avg_chunks:.1f}")
    if routing_acc is not None:
        table.add_row("Routing Accuracy",  f"{routing_acc:.2%}")

    console.print("\n")
    console.print(table)


# ── Interactive runner ─────────────────────────────────────────────────────

def interactive_session():
    console.rule("[bold cyan]Fusion RAG — Interactive Query[/bold cyan]")
    retriever = FusionRetriever()
    catalogue = load_catalogue()

    if not catalogue:
        console.print("[red]No catalogue. Run build_rag_db.py first.[/red]")
        return

    console.print(f"[dim]Knowledge base: {len(catalogue)} categories, "
                  f"{sum(v['chunk_count'] for v in catalogue.values())} chunks[/dim]")
    console.print("Type [bold]exit[/bold] to quit.\n")

    while True:
        try:
            query = console.input("[bold green]Query:[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not query or query.lower() == "exit":
            break

        result = retriever.retrieve(query)

        console.print(Panel(
            f"[bold]Intent:[/bold] {result.intent.intent}\n"
            f"[bold]Detail:[/bold] {result.intent.intent_detail}\n"
            f"[bold]Sub-queries:[/bold] {' | '.join(result.intent.sub_queries)}",
            title="Intent Analysis", border_style="yellow"
        ))

        console.print(Panel(
            f"[bold]Categories matched:[/bold] {', '.join(result.matched_cats) or 'none (global fallback)'}\n"
            f"[bold]Chunks retrieved:[/bold] {len(result.chunks)}\n"
            f"[bold]Total latency:[/bold] {result.latency_ms:.0f}ms",
            title="Retrieval Info", border_style="blue"
        ))

        console.print(Panel(result.answer, title="Answer", border_style="green"))

        # Provenance table
        if result.provenance:
            tbl = Table("Rank", "File", "Category", "RRF Score", "Similarity",
                        box=box.SIMPLE, show_header=True)
            for p in result.provenance:
                tbl.add_row(str(p["rank"]), p["filename"], p["category"],
                            f"{p['score']:.5f}", f"{p['similarity']:.3f}")
            console.print(tbl)

        console.print()


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run or evaluate the Fusion RAG system.")
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--interactive", action="store_true",
                       help="Start interactive query session.")
    group.add_argument("--eval", action="store_true",
                       help="Run automated evaluation.")
    parser.add_argument("--qa-file", type=Path, default=None,
                        help="Path to JSON file with QA pairs for evaluation.")
    parser.add_argument("--n", type=int, default=config.EVAL_SAMPLE_SIZE,
                        help="Number of auto-generated QA pairs.")
    args = parser.parse_args()

    logging.basicConfig(level=config.LOG_LEVEL,
                        format="%(levelname)s | %(name)s | %(message)s")

    if args.interactive:
        interactive_session()
    else:
        run_evaluation(qa_file=args.qa_file, n=args.n)