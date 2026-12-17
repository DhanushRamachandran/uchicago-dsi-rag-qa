"""
rag_ingest.py
=============
Embed a text corpus into a local ChromaDB vector store.

Usage:
    python rag_ingest.py --input corpus.txt --collection my_rag

Requirements:
    pip install chromadb openai tiktoken langchain langchain-openai langchain-community
"""

import os
import argparse
from dotenv import load_dotenv
import hashlib
from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()  # reads OPENAI_API_KEY from a local .env file

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
CHROMA_PERSIST_DIR = str(Path(__file__).resolve().parent / "chroma_db")          # Local directory where DB is saved
CHUNK_SIZE         = 512                    # Tokens per chunk (approx)
CHUNK_OVERLAP      = 64                     # Overlap between chunks
EMBEDDING_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"

def load_corpus(path: str) -> str:
    """Load raw text from a file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}")
    return p.read_text(encoding="utf-8")

def chunk_text(text: str) -> list[dict]:
    """
    Split text into overlapping chunks and attach metadata.
    Returns list of dicts with 'text', 'chunk_id', 'source'.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)

    docs = []
    for i, chunk in enumerate(chunks):
        chunk_id = hashlib.md5(chunk.encode()).hexdigest()[:12]
        docs.append({
            "text": chunk,
            "metadata": {
                "chunk_index": i,
                "chunk_id": chunk_id,
                "total_chunks": len(chunks),
            },
        })
    return docs

def embed_and_store(docs: list[dict], collection_name: str) -> Chroma:
    """
    Embed documents using OpenAI and persist to ChromaDB.
    Returns the Chroma vector store instance.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY environment variable not set.")

    #embeddings = OpenAIEmbeddings(
    #    model=EMBEDDING_MODEL,
    #    openai_api_key=api_key,
    #)

    from langchain_community.embeddings import HuggingFaceEmbeddings
    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},   # change to "cuda" if you have a GPU
    )

    print("DOCUMENTS: ",docs[:15])

    de_dup_docs = []
    chunk_ids = []
    for i in range(len(docs)):
        chunk_id = docs[i]["metadata"]["chunk_id"]
        if chunk_id not in chunk_ids:
            chunk_ids.append(chunk_id)
            de_dup_docs.append(docs[i])
    docs = de_dup_docs
    del de_dup_docs

    texts     = [d["text"]     for d in docs]
    metadatas = [d["metadata"] for d in docs]
    ids       = [d["metadata"]["chunk_id"] for d in docs]

    # de-duplication
    
    print(f"[Ingest] Embedding {len(texts)} chunks → ChromaDB collection '{collection_name}'")
    print(f"[Ingest] Persist directory: {CHROMA_PERSIST_DIR}")

    vectorstore = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
        ids=ids,
        collection_name=collection_name,
        persist_directory=CHROMA_PERSIST_DIR,
    )

    vectorstore.persist()
    print(f"[Ingest] ✓ Done. {len(texts)} chunks saved to '{CHROMA_PERSIST_DIR}'.")
    return vectorstore


def ingest(corpus_path: str, collection_name: str = "rag_collection") -> Chroma:
    """Full ingestion pipeline: load → chunk → embed → persist."""
    text = load_corpus(corpus_path)
    print(f"[Ingest] Loaded corpus: {len(text):,} characters")

    docs = chunk_text(text)
    print(f"[Ingest] Created {len(docs)} chunks  (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    return embed_and_store(docs, collection_name)


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    corpus_path     = str(Path(__file__).resolve().parent.parent / "data" / "corpus" / "corpus_1.txt")
    collection_name = "ads_docs"

    ingest(corpus_path, collection_name)
