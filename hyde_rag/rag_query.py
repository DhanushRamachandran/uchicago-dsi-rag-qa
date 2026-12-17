"""
rag_query.py
============
Answer questions using RAG with HyDE (Hypothetical Document Embeddings).

Strategy
────────
1. Identify the user's LATENT INTENT (what they really want to know).
2. Generate a HYPOTHETICAL (possibly hallucinated but relevant) answer — HyDE technique.
3. Embed BOTH the original question AND the hypothetical answer, then retrieve
   from ChromaDB using both vectors → broader, more relevant coverage.
4. Synthesise a final grounded answer using the retrieved context.

Usage:
    python rag_query.py --question "What is the capital of France?" --collection my_rag
    python rag_query.py  # interactive mode

Requirements:
    pip install chromadb openai langchain langchain-openai langchain-community
"""

import os
from pathlib import Path
import argparse
from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()  # reads OPENAI_API_KEY from a local .env file

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
CHROMA_PERSIST_DIR = str(Path(__file__).resolve().parent / "chroma_db")
EMBEDDING_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL          = "gpt-4-turbo"
TOP_K              = 15     # chunks retrieved per query vector
MAX_CONTEXT_CHARS  = 6000       # guard against huge prompts


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def get_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY environment variable not set.")
    return OpenAI(api_key=api_key)


def load_vectorstore(collection_name: str) -> Chroma:
    #embeddings = OpenAIEmbeddings(
    #    model=EMBEDDING_MODEL,
    #    openai_api_key=os.environ.get("OPENAI_API_KEY"),
    #)

    from langchain_community.embeddings import HuggingFaceEmbeddings
    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},   # change to "cuda" if you have a GPU
    )
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
    )


def llm_call(client: OpenAI, system: str, user: str, temperature: float = 0) -> str:
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
    )
    return response.choices[0].message.content.strip()


# ─────────────────────────────────────────────
# Step 1 — Latent Intent Detection
# ─────────────────────────────────────────────
INTENT_SYSTEM = """You are an expert at understanding the DEEP INTENT behind a user question.
Given a surface-level question, identify:
1. The explicit information need (what they literally asked)
2. The implicit goal (what problem are they trying to solve)
3. The assumed context (what background knowledge would the ideal answer assume)

Respond in this exact format:
EXPLICIT: <one sentence>
IMPLICIT: <one sentence>
CONTEXT: <one sentence>
EXPANDED_QUERY: <a rich 2-3 sentence reformulation that captures all three dimensions>"""

def detect_latent_intent(client: OpenAI, question: str) -> dict:
    raw = llm_call(client, INTENT_SYSTEM, question, temperature=0.3)
    result = {"raw": raw, "expanded_query": question}
    for line in raw.splitlines():
        if line.startswith("EXPANDED_QUERY:"):
            result["expanded_query"] = line.replace("EXPANDED_QUERY:", "").strip()
        elif line.startswith("EXPLICIT:"):
            result["explicit"] = line.replace("EXPLICIT:", "").strip()
        elif line.startswith("IMPLICIT:"):
            result["implicit"] = line.replace("IMPLICIT:", "").strip()
        elif line.startswith("CONTEXT:"):
            result["context"] = line.replace("CONTEXT:", "").strip()
    return result


# ─────────────────────────────────────────────
# Step 2 — HyDE: Hypothetical Document Generation
# ─────────────────────────────────────────────
HYDE_SYSTEM = """You are a knowledgeable assistant. Your task is to write a HYPOTHETICAL, 
detailed answer to the question below — as if you had perfect knowledge of the topic.
This answer may contain some hallucinated specifics, but must be topically relevant, 
coherent, and written in the style of an authoritative document passage.
The goal is NOT to give the final answer to the user — it is to generate a rich 
embedding target for semantic retrieval.
Write 3-5 sentences. Be specific and information-dense."""

def generate_hypothetical_answer(client: OpenAI, question: str, expanded_query: str) -> str:
    prompt = f"Original question: {question}\n\nExpanded intent: {expanded_query}"
    return llm_call(client, HYDE_SYSTEM, prompt, temperature=0.85)


# ─────────────────────────────────────────────
# Step 3 — Multi-Vector Retrieval
# ─────────────────────────────────────────────
def retrieve_with_hyde(
    vectorstore: Chroma,
    question: str,
    hypothetical_answer: str,
    expanded_query: str,
) -> list[str]:
    """
    Retrieve using THREE query vectors for maximum coverage:
      v1 = original question
      v2 = hypothetical answer (HyDE)
      v3 = expanded / intent-enriched query
    Deduplicate by content.
    """
    seen   = set()
    chunks = []

    queries = [
        ("original",    question),
        ("hypothetical", hypothetical_answer),
        ("expanded",    expanded_query),
    ]

    for label, query_text in queries:
        results = vectorstore.similarity_search(query_text, k=TOP_K)
        print(results)
        for doc in results:
            fingerprint = doc.page_content[:120]
            if fingerprint not in seen:
                seen.add(fingerprint)
                chunks.append(doc.page_content)

    return chunks


# ─────────────────────────────────────────────
# Step 4 — Grounded Answer Synthesis
# ─────────────────────────────────────────────
ANSWER_SYSTEM = """You are a precise, trustworthy assistant that answers questions 
ONLY based on the provided context passages.

Rules:
- Ground every claim in the context. If the context doesn't support a claim, say so.
- Be detailed and elaborate. Use bullet points only if the answer has multiple distinct parts.
- If the context is insufficient, clearly state what is missing.
- Do NOT invent facts beyond what the context contains."""

def synthesise_answer(client: OpenAI, question: str, chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(chunks)
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS] + "\n...[context truncated]"

    prompt = f"""QUESTION: {question}

CONTEXT PASSAGES:
{context}

Answer the question based strictly on the context above."""

    return llm_call(client, ANSWER_SYSTEM, prompt, temperature=0.2)

# ─────────────────────────────────────────────
# Main Pipeline
# ─────────────────────────────────────────────
def answer_question(
    question: str,
    collection_name: str = "ads_docs",
    verbose: bool = True,
) -> dict:
    """
    Full HyDE-RAG pipeline.
    Returns dict with all intermediate outputs + final answer.
    """
    client      = get_client()
    vectorstore = load_vectorstore(collection_name)

    # 1. Latent intent
    if verbose:
        print("\n[1/4] Detecting latent intent...")
    intent = detect_latent_intent(client, question)
    if verbose:
        print(f"      Explicit : {intent.get('explicit','')}")
        print(f"      Implicit : {intent.get('implicit','')}")
        print(f"      Context  : {intent.get('context','')}")

    # 2. Hypothetical answer (HyDE)
    if verbose:
        print("\n[2/4] Generating hypothetical answer (HyDE)...")
    hypothetical = generate_hypothetical_answer(client, question, intent["expanded_query"])
    if verbose:
        print(f"      {hypothetical[:300]}{'...' if len(hypothetical)>300 else ''}")

    # 3. Multi-vector retrieval
    if verbose:
        print("\n[3/4] Retrieving from ChromaDB (3 query vectors)...")
    chunks = retrieve_with_hyde(vectorstore, question, hypothetical, intent["expanded_query"])
    if verbose:
        print(f"      Retrieved {len(chunks)} unique chunks")

    # 4. Synthesise final answer
    if verbose:
        print("\n[4/4] Synthesising grounded answer...")
    final_answer = synthesise_answer(client, question, chunks)

    result = {
        "question":           question,
        "latent_intent":      intent,
        "hypothetical_answer": hypothetical,
        "retrieved_chunks":   chunks,
        "final_answer":       final_answer,
    }

    if verbose:
        print("\n" + "═"*60)
        print("FINAL ANSWER")
        print("═"*60)
        print(final_answer)
        print("═"*60)

    return result

# ─────────────────────────────────────────────
# CLI / Interactive mode
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query ChromaDB with HyDE-RAG")
    parser.add_argument("--question",   default="",                 help="Question to answer")
    parser.add_argument("--collection", default="ads_docs",   help="ChromaDB collection name")
    parser.add_argument("--quiet",      action="store_true",        help="Suppress verbose output")
    args = parser.parse_args()

    if args.question:
        answer_question(args.question, args.collection, verbose=not args.quiet)
    else:
        print("Interactive RAG mode (type 'quit' to exit)\n")
        while True:
            q = input("Question > ").strip()
            if q.lower() in {"quit", "exit", "q"}:
                break
            if q:
                answer_question(q, args.collection, verbose=True)
                print()
