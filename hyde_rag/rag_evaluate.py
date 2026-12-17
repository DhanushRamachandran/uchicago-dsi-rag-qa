"""
rag_evaluate.py
===============
Comprehensive evaluation of a HyDE-RAG system using OpenAI as judge.

Metrics evaluated
─────────────────
1. Faithfulness         — Is the answer grounded in the retrieved context? (0-1)
2. Answer Relevance     — Does the answer address the question? (0-1)
3. Context Precision    — Are retrieved chunks actually relevant to the question? (0-1)
4. Context Recall       — Does the retrieved context cover what's needed? (0-1)
5. HyDE Alignment       — How well does the hypothetical answer match final retrieved content? (0-1)
6. Hallucination Score  — Fraction of claims NOT supported by context (lower = better) (0-1)

Usage:
    # Run built-in test suite
    python rag_evaluate.py --collection my_rag

    # Evaluate a specific question
    python rag_evaluate.py --question "What is X?" --collection my_rag

    # Evaluate from a JSON file of Q&A pairs
    python rag_evaluate.py --qa-file eval_set.json --collection my_rag

Requirements:
    pip install chromadb openai langchain langchain-openai langchain-community rich
"""

import os
from pathlib import Path
import json
import argparse
import statistics
from datetime import datetime
from typing import Optional

from openai import OpenAI

# Import our query pipeline
from rag_query import answer_question, get_client

try:
    from rich.console import Console
    from rich.table   import Table
    from rich         import print as rprint
    RICH = True
except ImportError:
    RICH = False

console = Console() if RICH else None


# ─────────────────────────────────────────────
# LLM-as-Judge prompts
# ─────────────────────────────────────────────

def _judge(client: OpenAI, system: str, user: str) -> float:
    """Call LLM judge and parse a float score 0.0–1.0."""
    resp = client.chat.completions.create(
        model="gpt-4o",
        temperature=0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
    )
    raw = resp.choices[0].message.content.strip()
    # Extract first float found
    import re
    matches = re.findall(r"\b([01](?:\.\d+)?|\d?\.\d+)\b", raw)
    if matches:
        return min(1.0, max(0.0, float(matches[0])))
    return 0.5  # fallback


# 1. Faithfulness
FAITHFULNESS_SYS = """You are an evaluator. Given a QUESTION, a set of CONTEXT PASSAGES, 
and an ANSWER, score the answer's faithfulness to the context on a scale from 0.0 to 1.0.
1.0 = every claim in the answer is directly supported by the context.
0.0 = the answer contradicts or ignores the context entirely.
Reply with ONLY a decimal number between 0 and 1."""

def eval_faithfulness(client, question, context_chunks, answer) -> float:
    ctx = "\n---\n".join(context_chunks[:5])
    return _judge(client, FAITHFULNESS_SYS,
        f"QUESTION: {question}\n\nCONTEXT:\n{ctx}\n\nANSWER:\n{answer}")


# 2. Answer Relevance
RELEVANCE_SYS = """You are an evaluator. Score how well the ANSWER addresses the QUESTION 
on a scale from 0.0 to 1.0.
1.0 = fully addresses everything asked.
0.0 = completely off-topic.
Reply with ONLY a decimal number between 0 and 1."""

def eval_answer_relevance(client, question, answer) -> float:
    return _judge(client, RELEVANCE_SYS,
        f"QUESTION: {question}\n\nANSWER: {answer}")


# 3. Context Precision
PRECISION_SYS = """You are an evaluator. Given a QUESTION and a set of retrieved CONTEXT CHUNKS,
score what fraction of the chunks are genuinely relevant to answering the question (0.0 to 1.0).
1.0 = all chunks are relevant.
0.0 = none are relevant.
Reply with ONLY a decimal number between 0 and 1."""

def eval_context_precision(client, question, context_chunks) -> float:
    ctx = "\n---\n".join(context_chunks[:8])
    return _judge(client, PRECISION_SYS,
        f"QUESTION: {question}\n\nCHUNKS:\n{ctx}")


# 4. Context Recall  (requires reference answer if available, else use question)
RECALL_SYS = """You are an evaluator. Given a QUESTION and retrieved CONTEXT CHUNKS,
score whether the context contains enough information to fully answer the question (0.0 to 1.0).
1.0 = context fully covers everything needed to answer.
0.0 = context is missing all key information.
Reply with ONLY a decimal number between 0 and 1."""

def eval_context_recall(client, question, context_chunks, reference_answer: Optional[str] = None) -> float:
    ctx = "\n---\n".join(context_chunks[:8])
    extra = f"\n\nREFERENCE ANSWER (ground truth): {reference_answer}" if reference_answer else ""
    return _judge(client, RECALL_SYS,
        f"QUESTION: {question}\n\nCHUNKS:\n{ctx}{extra}")


# 5. HyDE Alignment
HYDE_SYS = """You are an evaluator. Given a HYPOTHETICAL ANSWER generated before retrieval,
and the ACTUAL RETRIEVED CONTEXT, score how semantically aligned they are (0.0 to 1.0).
1.0 = hypothetical answer perfectly predicted what the context would contain.
0.0 = completely unrelated.
Reply with ONLY a decimal number between 0 and 1."""

def eval_hyde_alignment(client, hypothetical_answer, context_chunks) -> float:
    ctx = "\n---\n".join(context_chunks[:5])
    return _judge(client, HYDE_SYS,
        f"HYPOTHETICAL ANSWER:\n{hypothetical_answer}\n\nRETRIEVED CONTEXT:\n{ctx}")

# 6. Hallucination
HALLUCINATION_SYS = """You are an evaluator. Given CONTEXT PASSAGES and an ANSWER,
estimate the fraction of specific factual claims in the answer that are NOT supported by 
the context (0.0 to 1.0).
0.0 = no hallucination (all claims are grounded).
1.0 = completely hallucinated.
Reply with ONLY a decimal number between 0 and 1."""

def eval_hallucination(client, context_chunks, answer) -> float:
    ctx = "\n---\n".join(context_chunks[:5])
    return _judge(client, HALLUCINATION_SYS,
        f"CONTEXT:\n{ctx}\n\nANSWER:\n{answer}")

# ─────────────────────────────────────────────
# Full evaluation of one Q&A
# ─────────────────────────────────────────────
def evaluate_single(
    question: str,
    collection_name: str,
    reference_answer: Optional[str] = None,
    verbose: bool = True,
) -> dict:
    client = get_client()

    # Run the full RAG pipeline
    result = answer_question(question, collection_name, verbose=False)

    answer      = result["final_answer"]
    chunks      = result["retrieved_chunks"]
    hypothetical = result["hypothetical_answer"]

    if verbose:
        print(f"\n  Question : {question[:80]}")
        print(f"  Answer   : {answer[:120]}...")
        print(f"  Chunks   : {len(chunks)} retrieved")
        print("  Scoring  ...")

    scores = {
        "faithfulness":      eval_faithfulness(client, question, chunks, answer),
        "answer_relevance":  eval_answer_relevance(client, question, answer),
        "context_precision": eval_context_precision(client, question, chunks),
        "context_recall":    eval_context_recall(client, question, chunks, reference_answer),
        "hyde_alignment":    eval_hyde_alignment(client, hypothetical, chunks),
        "hallucination":     eval_hallucination(client, chunks, answer),
    }

    # Composite score (higher = better; invert hallucination)
    scores["composite"] = statistics.mean([
        scores["faithfulness"],
        scores["answer_relevance"],
        scores["context_precision"],
        scores["context_recall"],
        scores["hyde_alignment"],
        1.0 - scores["hallucination"],
    ])

    return {
        "question":          question,
        "answer":            answer,
        "hypothetical":      hypothetical,
        "chunks_retrieved":  len(chunks),
        "reference_answer":  reference_answer,
        "scores":            scores,
    }


# ─────────────────────────────────────────────
# Batch evaluation
# ─────────────────────────────────────────────
def evaluate_batch(
    qa_pairs: list[dict],
    collection_name: str,
    output_path: str = "eval_results.json",
) -> list[dict]:
    """
    Evaluate a list of {"question": ..., "reference_answer": ...} dicts.
    Saves results to JSON and prints a summary table.
    """
    results = []
    for i, pair in enumerate(qa_pairs):
        print(f"\n[{i+1}/{len(qa_pairs)}] Evaluating: {pair['question'][:60]}...")
        r = evaluate_single(
            question=pair["question"],
            collection_name=collection_name,
            reference_answer=pair.get("reference_answer"),
            verbose=True,
        )
        results.append(r)

    # Save
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Eval] Results saved → {output_path}")

    # Summary
    _print_summary(results)
    return results


def _print_summary(results: list[dict]):
    metric_keys = [
        "faithfulness", "answer_relevance", "context_precision",
        "context_recall", "hyde_alignment", "hallucination", "composite",
    ]

    agg = {}
    for k in metric_keys:
        vals = [r["scores"][k] for r in results if k in r.get("scores", {})]
        agg[k] = statistics.mean(vals) if vals else 0.0

    if RICH:
        table = Table(title="RAG Evaluation Summary", show_header=True, header_style="bold cyan")
        table.add_column("Metric",    style="bold")
        table.add_column("Score",     justify="right")
        table.add_column("Rating",    justify="center")

        LABELS = {
            "faithfulness":      "Faithfulness",
            "answer_relevance":  "Answer Relevance",
            "context_precision": "Context Precision",
            "context_recall":    "Context Recall",
            "hyde_alignment":    "HyDE Alignment",
            "hallucination":     "Hallucination ↓",
            "composite":         "★ Composite",
        }

        def rating(metric, score):
            if metric == "hallucination":
                return "🟢" if score < 0.2 else ("🟡" if score < 0.5 else "🔴")
            return "🟢" if score >= 0.75 else ("🟡" if score >= 0.5 else "🔴")

        for k in metric_keys:
            table.add_row(
                LABELS.get(k, k),
                f"{agg[k]:.3f}",
                rating(k, agg[k]),
            )
        console.print(table)
    else:
        print("\n" + "═"*50)
        print("RAG EVALUATION SUMMARY")
        print("═"*50)
        for k in metric_keys:
            arrow = "(lower=better)" if k == "hallucination" else ""
            print(f"  {k:<22} {agg[k]:.3f}  {arrow}")
        print("═"*50)


# ─────────────────────────────────────────────
# Default eval set (used when no --qa-file given)
# ─────────────────────────────────────────────
DEFAULT_QA = [
    {
        "question": "What are the main topics covered in the corpus?",
        "reference_answer": None,
    },
    {
        "question": "Can you summarise the key arguments or findings?",
        "reference_answer": None,
    },
    {
        "question": "What evidence or examples are provided?",
        "reference_answer": None,
    },
]

# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    
    # ── Configuration ──────────────────────────────
    collection_name  = "ads_docs"
    output_path      = str(Path(__file__).resolve().parent / "results" / "eval_results.json")
    
    # Option 1: single question
    question         = "What are the main topics covered in the corpus?"
    reference_answer = None   # or "your reference answer here"
    
    # Option 2: batch from list
    qa_pairs = [
        {"question": "What are the core courses in the MS in Applied Data Science program?",       
        "reference_answer": """The core courses in the MS in Applied Data Science program 
include Machine Learning, Data Engineering Platforms, Statistical 
Inference, and Applied Data Science."""},
        {"question":"What are the admission requirements for the MS in Applied Data Science program?",
        "reference_answer": """Applicants need a bachelor’s degree in a related field, with 
coursework in programming, statistics, and mathematics. The application 
also requires a personal statement, letters of recommendation, and a 
resume. """},
        {"question": "Can you provide information about the capstone project?",  
        "reference_answer": """The capstone project is a key component of the MS in Applied 
Data Science program, where students work on real-world problems, 
applying their learned skills to develop data-driven solutions. """},
    ]

    # Run single question evaluation
    #r = evaluate_single(
    #    question=question,
    #    collection_name=collection_name,
    #    reference_answer=reference_answer,
    #    verbose=True,
    #)
    # Uncomment below to run batch evaluation instead
    r = evaluate_batch(qa_pairs, collection_name, output_path)

    print("\nScores:")
    for k, v in r["scores"].items():
        print(f"  {k:<22} {v:.3f}")


