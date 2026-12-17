# HyDE-RAG (Latent Intent + Hypothetical Document Embeddings)

The second retrieval strategy in this project. Instead of embedding only the user's question,
the pipeline asks an LLM to write a *hypothetical* answer and uses it, together with the original
question and an intent-expanded query, as extra retrieval vectors against ChromaDB.

## Files

| File | Purpose |
|---|---|
| `rag_ingest.py` | Load a `.txt` corpus, chunk it, embed with `all-MiniLM-L6-v2`, persist to `./chroma_db` |
| `rag_query.py` | Latent-intent detection, HyDE generation, multi-vector retrieval, grounded answer synthesis |
| `rag_evaluate.py` | LLM-as-judge evaluation (6 metrics + composite) |
| `results/eval_results.json` | Saved output of the batch evaluation on 3 MS-ADS questions |

## Pipeline

```
User question
  -> [1] Latent intent detection   (explicit need, implicit goal, expanded query)
  -> [2] HyDE                      (LLM writes a plausible hypothetical answer)
  -> [3] Multi-vector retrieval    (question + hypothetical + expanded query, TOP_K=15 each, de-duplicated)
  -> [4] Grounded synthesis        (answer strictly from retrieved context)
```

## Configuration (top of each script)

| Variable | Value | Notes |
|---|---|---|
| `CHROMA_PERSIST_DIR` | `hyde_rag/chroma_db` | created on first ingest (git-ignored) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 512 / 64 | `RecursiveCharacterTextSplitter` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | local, CPU (OpenAI embeddings left commented out) |
| `LLM_MODEL` | `gpt-4-turbo` | intent, HyDE and answer generation |
| Judge model | `gpt-4o` | used by `rag_evaluate.py` |
| `TOP_K` | 15 | chunks per query vector |

## Usage (run from this folder)

```bash
# OPENAI_API_KEY must be set (in ../.env or the environment)

# 1. Ingest ../data/corpus/corpus_1.txt into the "ads_docs" collection
python rag_ingest.py

# 2. Ask a question, or start an interactive prompt
python rag_query.py --question "What are the core courses in the MS-ADS program?" --collection ads_docs
python rag_query.py --collection ads_docs

# 3. Run the batch evaluation (3 reference Q/A pairs) -> results/eval_results.json
python rag_evaluate.py
```

The corpus path, collection name and evaluation questions are set in each script's
`if __name__ == "__main__":` block.
