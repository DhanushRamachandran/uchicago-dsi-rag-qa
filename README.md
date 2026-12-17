# UChicago DSI RAG Q&A

**Ask natural-language questions about the University of Chicago MS in Applied Data Science program and get answers grounded in the program's own web pages, using two retrieval strategies: Fusion RAG and HyDE RAG.**

![Python](https://img.shields.io/badge/Python-3.11-blue) ![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-orange) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![LLMs](https://img.shields.io/badge/LLM-Claude%20%7C%20GPT--4-purple)

---

## Table of Contents
1. [Overview](#overview)
2. [Key Features](#key-features)
3. [Architecture](#architecture)
4. [Repository Structure](#repository-structure)
5. [Data](#data)
6. [Setup](#setup)
7. [Usage](#usage)
8. [Evaluation](#evaluation)
9. [Tech Stack](#tech-stack)
10. [Limitations & Future Work](#limitations--future-work)
11. [Acknowledgements](#acknowledgements)

---

## Overview

Prospective and current students often have specific questions about the MS in Applied Data Science
(MS-ADS) program: core courses, admissions requirements, the capstone, tuition, online vs. in-person
options. The answers are spread across many pages of the UChicago Data Science Institute (DSI) website.

This project builds a question-answering system over that content:

1. **Scrape** the public DSI / MS-ADS pages into structured JSON and plain-text corpora.
2. **Chunk and embed** the text into a local ChromaDB vector store.
3. **Retrieve** relevant passages with one of two advanced strategies:
   - **Fusion RAG**: latent intent detection, query expansion into sub-queries, hierarchical category routing and Reciprocal Rank Fusion (RRF), served through a Streamlit app.
   - **HyDE RAG**: latent intent detection plus a *hypothetical answer* that is embedded alongside the question for multi-vector retrieval.
4. **Generate** a grounded answer with an LLM and **evaluate** the pipeline with LLM-as-judge metrics.

## Key Features

- **Custom web scraper** (`requests` + `BeautifulSoup`) for the MS-ADS program pages and DSI people profiles.
- **Hierarchical index**: each document category gets an LLM-written summary in a `category_summaries` collection, used to route a query to the right per-category chunk collection.
- **Latent intent detection**: an LLM rewrites the question into an intent label, an intent description and three distinct sub-queries.
- **Reciprocal Rank Fusion** (`k = 60`) to merge the ranked lists from every sub-query and category.
- **HyDE retrieval**: question, hypothetical answer and expanded query are each used as search vectors (top-15 each, de-duplicated).
- **Provider-agnostic LLM client** for Anthropic Claude or OpenAI GPT, with automatic retries (`tenacity`).
- **Streamlit UI** with four pages: Query, Knowledge Base, Evaluation Dashboard and Build DB.
- **Built-in evaluation**: retrieval precision/recall@K, faithfulness, answer relevance, category routing accuracy and latency (Fusion); faithfulness, relevance, context precision/recall, HyDE alignment and hallucination (HyDE).

## Architecture

```mermaid
flowchart TB
    subgraph Ingestion
        W[DSI / MS-ADS web pages] -->|scraper.ipynb| J[Structured JSON + text corpus]
        J --> C[Chunking<br/>512 chars, 64 overlap]
        C --> E[Embeddings<br/>all-MiniLM-L6-v2]
    end

    subgraph FusionRAG["Fusion RAG (fusion_rag/)"]
        E --> FC[(Per-category chunk collections)]
        E --> FS[(Category summary collection)]
        Q1[User question] --> I1[Latent intent detection<br/>+ 3 sub-queries]
        I1 --> R1[Route to categories<br/>via summary similarity]
        FS --> R1
        R1 --> M1[Retrieve per sub-query<br/>from matched categories]
        FC --> M1
        M1 --> F1[Reciprocal Rank Fusion]
        F1 --> G1[LLM answer<br/>Claude or GPT]
        G1 --> UI[Streamlit app]
    end

    subgraph HyDERAG["HyDE RAG (hyde_rag/)"]
        E --> HC[(ads_docs collection)]
        Q2[User question] --> I2[Latent intent detection<br/>+ expanded query]
        I2 --> H2[HyDE: hypothetical answer]
        H2 --> M2[Multi-vector search<br/>question + hypothetical + expanded]
        HC --> M2
        M2 --> G2[Grounded answer<br/>GPT-4 Turbo]
        G2 --> EV[LLM-as-judge evaluation<br/>GPT-4o]
    end
```

| | Fusion RAG | HyDE RAG |
|---|---|---|
| Query transformation | Intent + 3 sub-queries | Intent + expanded query + hypothetical answer |
| Index layout | Hierarchical (category summaries + per-category chunks) | Single collection |
| Ranking | Reciprocal Rank Fusion | Union of 3 searches, de-duplicated |
| Generator | Claude Sonnet 4 or GPT-4o-mini (configurable) | GPT-4 Turbo |
| Interface | Streamlit app + CLI | CLI |

## Repository Structure

```
uchicago-dsi-rag-qa/
├── scraping/
│   └── scraper.ipynb              # Scrapes DSI / MS-ADS pages to JSON
├── data/
│   ├── raw/                       # Scraper outputs (JSON)
│   │   ├── uchicago_dsi_data.json
│   │   ├── uchicago_dsi_structured.json
│   │   └── uchicago_dsi_faculty_profiles.json
│   └── corpus/                    # Plain-text corpora used for indexing
│       ├── corpus_1.txt
│       ├── corpus_2.txt
│       └── msads_full_text.txt
├── fusion_rag/                    # Fusion RAG + Streamlit app
│   ├── config.py                  # All tunable settings
│   ├── llm_client.py              # Anthropic / OpenAI wrapper with retries
│   ├── build_rag_db.py            # Hierarchical ChromaDB builder
│   ├── retriever.py               # Intent detection, routing, RRF, answer generation
│   ├── evaluate.py                # Evaluation suite + interactive CLI
│   └── app.py                     # Streamlit UI
├── hyde_rag/                      # HyDE RAG pipeline
│   ├── rag_ingest.py
│   ├── rag_query.py
│   ├── rag_evaluate.py
│   ├── results/eval_results.json  # Saved evaluation run
│   └── README.md
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Data

| File | Source | Size | Format |
|---|---|---|---|
| `data/raw/uchicago_dsi_data.json` | MS-ADS program landing page | ~87 KB | Headings, paragraphs, links, images, lists, sections |
| `data/raw/uchicago_dsi_structured.json` | MS-ADS program landing page | ~6 KB | Program overview, curriculum, faculty, admissions, careers, tuition |
| `data/raw/uchicago_dsi_faculty_profiles.json` | DSI *About Us* page and linked profiles | ~7 KB | People cards enriched with profile pages |
| `data/corpus/msads_full_text.txt` | 20 DSI / MS-ADS pages (overview, curriculum and course progressions, capstone projects and archive, how to apply, tuition and aid, FAQs, career outcomes, online and in-person programs, instructors and staff) | ~583 KB | Plain text, one `SECTION / URL / TITLE` block per page |
| `data/corpus/corpus_1.txt` | 13 of the pages above | ~383 KB | Same format (default HyDE ingest input) |
| `data/corpus/corpus_2.txt` | 13 of the pages above | ~193 KB | Same format |

All content comes from the public website `https://datascience.uchicago.edu`.

**Not included in the repository:** the persisted ChromaDB vector stores (`chroma_db/`), which are
build artefacts. They are regenerated locally in a few minutes with the steps below.

## Setup

```bash
git clone https://github.com/DhanushRamachandran/uchicago-dsi-rag-qa.git
cd uchicago-dsi-rag-qa

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # then add your API keys
```

| Variable | Used by | Purpose |
|---|---|---|
| `LLM_PROVIDER` | Fusion RAG | `anthropic` (default) or `openai` |
| `ANTHROPIC_API_KEY` | Fusion RAG | Claude generation |
| `OPENAI_API_KEY` | Fusion RAG (optional), HyDE RAG | GPT generation and judging |
| `RAG_DOCS_DIR` | Fusion RAG | Folder of documents to index (default `fusion_rag/documents`) |

## Usage

### 1. (Optional) Re-scrape the data
Open `scraping/scraper.ipynb` and run the cells. The JSON outputs are already provided in `data/raw/`.

### 2. Fusion RAG

```bash
cd fusion_rag

# Build the hierarchical index from ../data/corpus (sub-folders = categories;
# flat files are auto-categorised by the LLM)
RAG_DOCS_DIR=../data/corpus python build_rag_db.py --reset

# Launch the app
streamlit run app.py

# Or use the CLI
python evaluate.py --interactive     # ask questions in the terminal
python evaluate.py --eval --n 10     # run the evaluation suite
```

The Streamlit sidebar exposes four pages:
- **Query**: ask a question and see the detected intent, sub-queries, matched categories, ranked chunks with RRF scores and the final answer.
- **Knowledge Base**: browse categories, their LLM summaries and chunk counts.
- **Evaluation Dashboard**: run and visualise evaluations.
- **Build DB**: (re)build the index from the documents folder.

### 3. HyDE RAG

```bash
cd hyde_rag
python rag_ingest.py                                   # index ../data/corpus/corpus_1.txt
python rag_query.py --question "What are the admission requirements?" --collection ads_docs
python rag_query.py --collection ads_docs              # interactive mode
python rag_evaluate.py                                 # batch evaluation -> results/eval_results.json
```

See [`hyde_rag/README.md`](hyde_rag/README.md) for configuration details.

## Evaluation

### HyDE RAG: saved results
`hyde_rag/results/eval_results.json` contains a batch evaluation on three MS-ADS questions with
hand-written reference answers, scored by GPT-4o as judge (0 to 1).

| Question | Faithfulness | Answer relevance | Context precision | Context recall | HyDE alignment | Hallucination (lower is better) | Composite |
|---|---|---|---|---|---|---|---|
| Core courses in the MS-ADS program | 1.00 | 0.50 | 0.50 | 0.00 | 0.50 | 0.00 | 0.58 |
| Admission requirements | 0.70 | 1.00 | 0.50 | 0.50 | 0.60 | 0.50 | 0.63 |
| Capstone project | 0.50 | 1.00 | 0.80 | 0.80 | 0.70 | 0.40 | 0.73 |
| **Mean** | **0.73** | **0.83** | **0.60** | **0.43** | **0.60** | **0.30** | **0.65** |

*Composite = mean of the five positive metrics and (1 − hallucination).*

Takeaway: the system answers relevantly and stays mostly grounded, but context recall is weak for
list-style questions (e.g., naming every core course), where the needed facts are spread across pages.

### Fusion RAG
`fusion_rag/evaluate.py` auto-generates Q/A pairs from the indexed categories (or reads a `--qa-file`)
and reports retrieval Precision@K, Recall@K, faithfulness, answer relevance, category routing accuracy
and latency. Results are written to `fusion_rag/eval_results/` and shown in the app's Evaluation
Dashboard. No saved Fusion RAG run is included in this repository.

## Tech Stack

| Layer | Tools |
|---|---|
| Scraping | `requests`, `BeautifulSoup4` |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | ChromaDB (persistent, local) |
| LLMs | Anthropic Claude Sonnet 4, OpenAI GPT-4o-mini / GPT-4 Turbo / GPT-4o |
| Orchestration | LangChain Community, `tenacity` retries |
| UI | Streamlit, Plotly |
| CLI / logging | `rich` |

## Limitations & Future Work

- **Small evaluation set**: the HyDE results cover only three questions; a larger labelled set is needed for firm conclusions.
- **Static snapshot**: the corpus reflects the website at scraping time; scheduled re-scraping would keep answers current.
- **Faculty scraping**: the profile scraper found only one people card on the About Us page, so faculty coverage comes mainly from the text corpus.
- **Separate pipelines**: Fusion and HyDE are built and evaluated independently; a shared benchmark would enable a direct head-to-head comparison.
- **Possible extensions**: cross-encoder re-ranking, hybrid BM25 + dense retrieval, citations in the UI, and adding HyDE as a mode inside the Streamlit app.

## Acknowledgements

Built as the midterm project for the **Generative AI** course in the **MS in Applied Data Science** program at the **University of Chicago**. All program content belongs to the UChicago Data Science Institute and is used here for educational purposes.

**Author:** Dhanush Ramachandran ([@DhanushRamachandran](https://github.com/DhanushRamachandran))
