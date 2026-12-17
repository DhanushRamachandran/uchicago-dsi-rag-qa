"""
app.py — Streamlit frontend for the Fusion RAG system.

Run:
    streamlit run app.py
"""

from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ── Page config (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="Fusion RAG",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ─── Global ─────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

.stApp {
    background: #0a0a0f;
    color: #e8e8f0;
}

/* ─── Sidebar ─────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #0f0f1a !important;
    border-right: 1px solid #1e1e30;
}

/* ─── Header ──────────────────────────────────────────── */
.rag-header {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a0a2e 50%, #0a1a2e 100%);
    border: 1px solid #2a1a4e;
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.rag-header::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(120, 40, 255, 0.15) 0%, transparent 70%);
    pointer-events: none;
}
.rag-title {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.rag-subtitle {
    color: #6b7280;
    font-size: 0.95rem;
    margin-top: 4px;
}

/* ─── Cards ───────────────────────────────────────────── */
.card {
    background: #111120;
    border: 1px solid #1e1e30;
    border-radius: 12px;
    padding: 20px 24px;
    margin: 12px 0;
}
.card-accent {
    border-left: 3px solid #7c3aed;
}

/* ─── Intent pill ─────────────────────────────────────── */
.intent-pill {
    display: inline-block;
    background: rgba(124,58,237,0.15);
    border: 1px solid rgba(124,58,237,0.4);
    color: #a78bfa;
    border-radius: 999px;
    padding: 4px 14px;
    font-size: 0.82rem;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
    margin-right: 6px;
}
.cat-pill {
    display: inline-block;
    background: rgba(16,185,129,0.12);
    border: 1px solid rgba(16,185,129,0.3);
    color: #34d399;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.8rem;
    font-weight: 500;
    margin: 2px;
}
.subq-pill {
    display: inline-block;
    background: rgba(96,165,250,0.10);
    border: 1px solid rgba(96,165,250,0.25);
    color: #93c5fd;
    border-radius: 8px;
    padding: 3px 10px;
    font-size: 0.78rem;
    margin: 3px;
    font-family: 'JetBrains Mono', monospace;
}

/* ─── Answer block ────────────────────────────────────── */
.answer-block {
    background: #0d1a14;
    border: 1px solid #166534;
    border-left: 3px solid #22c55e;
    border-radius: 10px;
    padding: 20px 24px;
    line-height: 1.75;
    font-size: 0.97rem;
    white-space: pre-wrap;
}

/* ─── Metrics strip ───────────────────────────────────── */
.metric-strip {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    margin: 8px 0 16px;
}
.metric-badge {
    background: #16161f;
    border: 1px solid #252535;
    border-radius: 8px;
    padding: 8px 16px;
    text-align: center;
    min-width: 100px;
}
.metric-val  { font-size: 1.3rem; font-weight: 700; color: #a78bfa; }
.metric-lbl  { font-size: 0.72rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; }

/* ─── Provenance table ────────────────────────────────── */
.prov-row {
    display: grid;
    grid-template-columns: 32px 1fr 120px 80px 80px;
    gap: 8px;
    align-items: start;
    padding: 10px 0;
    border-bottom: 1px solid #1a1a28;
    font-size: 0.82rem;
}
.prov-rank   { color: #6b7280; font-family: 'JetBrains Mono', monospace; padding-top: 2px; }
.prov-file   { color: #e8e8f0; font-weight: 500; }
.prov-cat    { color: #34d399; }
.prov-score  { color: #a78bfa; font-family: 'JetBrains Mono', monospace; }
.prov-sim    { color: #60a5fa; font-family: 'JetBrains Mono', monospace; }

/* ─── Build status ────────────────────────────────────── */
.build-status {
    background: rgba(245,158,11,0.08);
    border: 1px solid rgba(245,158,11,0.3);
    border-radius: 10px;
    padding: 16px 20px;
    color: #fbbf24;
    font-size: 0.9rem;
}

/* ─── Input ───────────────────────────────────────────── */
[data-testid="stTextArea"] textarea {
    background: #111120 !important;
    border: 1px solid #2a2a42 !important;
    border-radius: 10px !important;
    color: #e8e8f0 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.95rem !important;
}
[data-testid="stTextArea"] textarea:focus {
    border-color: #7c3aed !important;
    box-shadow: 0 0 0 2px rgba(124,58,237,0.2) !important;
}

/* ─── Buttons ─────────────────────────────────────────── */
.stButton button {
    background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: 0.02em;
    transition: opacity 0.2s;
}
.stButton button:hover { opacity: 0.88; }

/* ─── Scrollbar ───────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0a0a0f; }
::-webkit-scrollbar-thumb { background: #2a2a42; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── Lazy import RAG modules ────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_retriever():
    from retriever import FusionRetriever
    return FusionRetriever()


@st.cache_data(show_spinner=False, ttl=60)
def load_catalogue_cached():
    from build_rag_db import load_catalogue
    return load_catalogue()


def load_eval_results() -> list[dict]:
    import config
    results = []
    for f in sorted(config.EVAL_DIR.glob("eval_*.json"), reverse=True)[:5]:
        try:
            data = json.loads(f.read_text())
            results.extend(data)
        except Exception:
            pass
    return results


# ── Sidebar ────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("### ⚡ Fusion RAG")
        st.markdown("<hr style='border-color:#1e1e30;margin:8px 0 16px'>",
                    unsafe_allow_html=True)

        page = st.radio(
            "Navigation",
            ["Query", "Knowledge Base", "Evaluation Dashboard", "Build DB"],
            label_visibility="collapsed",
        )

        st.markdown("<hr style='border-color:#1e1e30;margin:16px 0'>",
                    unsafe_allow_html=True)

        catalogue = load_catalogue_cached()
        if catalogue:
            st.markdown(f"**{len(catalogue)} categories** indexed")
            total_chunks = sum(v.get("chunk_count", 0) for v in catalogue.values())
            st.markdown(f"**{total_chunks:,} chunks** stored")
        else:
            st.markdown(
                '<div class="build-status">⚠ No DB found.<br>Go to <b>Build DB</b>.</div>',
                unsafe_allow_html=True
            )

        st.markdown("<br>", unsafe_allow_html=True)
        import config
        st.markdown(f"<div style='color:#4b5563;font-size:0.78rem'>"
                    f"Provider: <b>{config.LLM_PROVIDER}</b><br>"
                    f"Model: <b>{config.EMBEDDING_MODEL}</b></div>",
                    unsafe_allow_html=True)

    return page


# ── Query page ─────────────────────────────────────────────────────────────

def page_query():
    st.markdown("""
    <div class="rag-header">
        <p class="rag-title">⚡ Fusion RAG</p>
        <p class="rag-subtitle">Hierarchical retrieval with latent intent detection &amp; reciprocal rank fusion</p>
    </div>
    """, unsafe_allow_html=True)

    query = st.text_area(
        "Ask anything about your documents",
        placeholder="e.g. What are the safety protocols for chemical handling?",
        height=100,
        key="query_input",
        label_visibility="collapsed",
    )

    col_btn, col_clear = st.columns([1, 5])
    with col_btn:
        submitted = st.button("⚡ Search", use_container_width=True)
    with col_clear:
        if st.button("Clear", use_container_width=False):
            st.session_state.pop("last_result", None)
            st.rerun()

    if submitted and query.strip():
        with st.spinner("Detecting intent & retrieving…"):
            retriever = load_retriever()
            result    = retriever.retrieve(query.strip())
            st.session_state["last_result"] = result

    result = st.session_state.get("last_result")
    if result is None:
        st.markdown(
            '<div style="color:#4b5563;text-align:center;padding:60px 0;font-size:0.9rem">'
            'Enter a question above to begin.</div>',
            unsafe_allow_html=True
        )
        return

    # ── Intent block ──
    sq_pills = "".join(f'<span class="subq-pill">{sq}</span>'
                       for sq in result.intent.sub_queries)
    cat_pills = "".join(f'<span class="cat-pill">{c}</span>'
                        for c in result.matched_cats) or '<span style="color:#6b7280">none (global fallback)</span>'

    st.markdown(f"""
    <div class="card card-accent">
        <div style="margin-bottom:10px">
            <span class="intent-pill">🧠 {result.intent.intent}</span>
        </div>
        <div style="color:#9ca3af;font-size:0.88rem;margin-bottom:12px">{result.intent.intent_detail}</div>
        <div style="margin-bottom:8px">
            <span style="color:#6b7280;font-size:0.8rem;text-transform:uppercase;letter-spacing:.05em">Sub-queries&nbsp;</span>
            {sq_pills}
        </div>
        <div>
            <span style="color:#6b7280;font-size:0.8rem;text-transform:uppercase;letter-spacing:.05em">Categories&nbsp;</span>
            {cat_pills}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Metrics strip ──
    st.markdown(f"""
    <div class="metric-strip">
        <div class="metric-badge">
            <div class="metric-val">{result.latency_ms:.0f}ms</div>
            <div class="metric-lbl">Latency</div>
        </div>
        <div class="metric-badge">
            <div class="metric-val">{len(result.chunks)}</div>
            <div class="metric-lbl">Chunks</div>
        </div>
        <div class="metric-badge">
            <div class="metric-val">{len(result.matched_cats)}</div>
            <div class="metric-lbl">Categories</div>
        </div>
        <div class="metric-badge">
            <div class="metric-val">{len(result.intent.sub_queries)}</div>
            <div class="metric-lbl">Sub-queries</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Answer ──
    st.markdown("#### Answer")
    st.markdown(f'<div class="answer-block">{result.answer}</div>',
                unsafe_allow_html=True)

    # ── Provenance ──
    if result.provenance:
        st.markdown("#### Sources")
        header = """
        <div class="prov-row" style="color:#6b7280;font-size:0.75rem;text-transform:uppercase;border-bottom:1px solid #2a2a42;padding-bottom:6px">
            <div>#</div><div>Document</div><div>Category</div><div>RRF Score</div><div>Similarity</div>
        </div>"""
        st.markdown(header, unsafe_allow_html=True)
        for p in result.provenance:
            snippet = p["snippet"].replace("\n", " ")[:80] + "…"
            row = f"""
            <div class="prov-row">
                <div class="prov-rank">{p['rank']}</div>
                <div>
                    <div class="prov-file">{p['filename']}</div>
                    <div style="color:#4b5563;font-size:0.75rem;margin-top:2px">{snippet}</div>
                </div>
                <div class="prov-cat">{p['category']}</div>
                <div class="prov-score">{p['score']:.5f}</div>
                <div class="prov-sim">{p['similarity']:.3f}</div>
            </div>"""
            st.markdown(row, unsafe_allow_html=True)


# ── Knowledge Base page ────────────────────────────────────────────────────

def page_knowledge_base():
    st.markdown("## 📚 Knowledge Base")
    catalogue = load_catalogue_cached()
    if not catalogue:
        st.warning("No catalogue found. Build the database first.")
        return

    for cat, info in catalogue.items():
        with st.expander(f"**{cat}** — {info['doc_count']} docs, {info['chunk_count']} chunks"):
            st.markdown(f"**Summary:**\n{info.get('summary', 'N/A')}")
            st.markdown(f"`Collection:` `{info.get('collection','')}`")

    # Category distribution chart
    cats   = list(catalogue.keys())
    chunks = [catalogue[c]["chunk_count"] for c in cats]

    fig = go.Figure(go.Bar(
        x=cats, y=chunks,
        marker_color=px.colors.qualitative.Vivid[:len(cats)],
        text=chunks, textposition="outside",
    ))
    fig.update_layout(
        title="Chunks per Category",
        paper_bgcolor="#0a0a0f",
        plot_bgcolor="#111120",
        font=dict(color="#e8e8f0", family="Space Grotesk"),
        xaxis=dict(tickfont=dict(size=11)),
        yaxis_title="Chunk Count",
        margin=dict(t=50, b=10, l=10, r=10),
        height=360,
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Evaluation Dashboard page ──────────────────────────────────────────────

def page_evaluation():
    st.markdown("## 📊 Evaluation Dashboard")

    col1, col2 = st.columns([2, 1])
    with col2:
        if st.button("▶ Run Evaluation Now", use_container_width=True):
            with st.spinner("Running evaluation (this may take a few minutes)…"):
                from evaluate import run_evaluation
                records = run_evaluation(n=10, save=True)
                st.success(f"Completed {len(records)} evaluations.")
                st.cache_data.clear()

    records = load_eval_results()
    if not records:
        st.info("No evaluation results yet. Click 'Run Evaluation Now' to start.")
        return

    # Aggregate metrics
    n          = len(records)
    avg_faith  = sum(r.get("faithfulness", 0) for r in records) / n
    avg_relev  = sum(r.get("relevance",    0) for r in records) / n
    avg_lat    = sum(r.get("latency_ms",   0) for r in records) / n

    routing = [r for r in records if r.get("routing_correct") is not None]
    route_acc = sum(r["routing_correct"] for r in routing) / len(routing) if routing else None

    # Metric cards
    cols = st.columns(4)
    metrics = [
        ("Faithfulness", f"{avg_faith:.2f}"),
        ("Relevance",    f"{avg_relev:.2f}"),
        ("Avg Latency",  f"{avg_lat:.0f}ms"),
        ("Routing Acc.", f"{route_acc:.0%}" if route_acc is not None else "N/A"),
    ]
    for col, (label, val) in zip(cols, metrics):
        col.markdown(f"""
        <div class="metric-badge" style="width:100%">
            <div class="metric-val">{val}</div>
            <div class="metric-lbl">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Scatter: faithfulness vs relevance
    fig_scatter = go.Figure(go.Scatter(
        x=[r.get("faithfulness", 0) for r in records],
        y=[r.get("relevance",    0) for r in records],
        mode="markers",
        marker=dict(
            size=10,
            color=[r.get("latency_ms", 0) for r in records],
            colorscale="Viridis",
            colorbar=dict(title="Latency ms"),
            opacity=0.8,
        ),
        text=[r.get("question", "")[:60] for r in records],
        hovertemplate="<b>%{text}</b><br>Faith: %{x:.2f} | Relev: %{y:.2f}<extra></extra>",
    ))
    fig_scatter.update_layout(
        title="Faithfulness vs Relevance",
        xaxis_title="Faithfulness", yaxis_title="Relevance",
        paper_bgcolor="#0a0a0f", plot_bgcolor="#111120",
        font=dict(color="#e8e8f0", family="Space Grotesk"),
        height=380,
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Latency histogram
    fig_lat = go.Figure(go.Histogram(
        x=[r.get("latency_ms", 0) for r in records],
        nbinsx=20,
        marker_color="#7c3aed",
        opacity=0.8,
    ))
    fig_lat.update_layout(
        title="Latency Distribution (ms)",
        paper_bgcolor="#0a0a0f", plot_bgcolor="#111120",
        font=dict(color="#e8e8f0", family="Space Grotesk"),
        height=280,
    )
    st.plotly_chart(fig_lat, use_container_width=True)

    # Recent questions table
    st.markdown("#### Recent Evaluations")
    for r in records[-10:]:
        status = "✅" if r.get("routing_correct") else "⚠️" if r.get("routing_correct") is False else "—"
        st.markdown(
            f"<div class='card' style='padding:12px 16px'>"
            f"<div style='font-size:0.85rem;color:#9ca3af'>{status} "
            f"<span style='color:#a78bfa'>{r.get('intent_label','')}</span> · "
            f"Faith <b>{r.get('faithfulness',0):.2f}</b> · "
            f"Relev <b>{r.get('relevance',0):.2f}</b> · "
            f"{r.get('latency_ms',0):.0f}ms</div>"
            f"<div style='font-size:0.9rem;margin-top:4px'>{r.get('question','')[:120]}</div>"
            f"</div>",
            unsafe_allow_html=True
        )


# ── Build DB page ──────────────────────────────────────────────────────────

def page_build():
    st.markdown("## 🔨 Build Knowledge Base")

    import config

    st.markdown(f"""
    <div class="card">
        <b>Documents directory:</b> <code>{config.DOCS_DIR}</code><br>
        <b>ChromaDB path:</b> <code>{config.CHROMA_DIR}</code><br>
        <br>
        Place your <code>.txt</code>, <code>.md</code>, or <code>.pdf</code> files inside
        <code>{config.DOCS_DIR}</code>.<br>
        Organise them into <b>sub-folders</b> to assign categories explicitly,
        or drop them flat to let the LLM auto-categorise.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    reset = col1.checkbox("Reset existing database before building", value=False)

    if col2.button("⚡ Build Database", use_container_width=True):
        with st.spinner("Building… this may take a few minutes."):
            from build_rag_db import build
            catalogue = build(reset=reset)
            if catalogue:
                st.success(f"✓ Built {len(catalogue)} categories successfully.")
                st.cache_data.clear()
            else:
                st.error("Build failed. Check that documents exist in the documents/ folder.")

    # File browser
    docs_dir = config.DOCS_DIR
    all_files = list(docs_dir.rglob("*"))
    doc_files = [f for f in all_files if f.is_file() and f.suffix in {".txt",".md",".pdf"}]
    if doc_files:
        st.markdown(f"**{len(doc_files)} files found in documents/:**")
        for fp in doc_files[:30]:
            rel = fp.relative_to(docs_dir)
            st.markdown(f"<code>{rel}</code>", unsafe_allow_html=True)
    else:
        st.markdown(
            f'<div class="build-status">No documents found in <code>{docs_dir}</code>.</div>',
            unsafe_allow_html=True
        )


# ── Router ─────────────────────────────────────────────────────────────────

def main():
    page = render_sidebar()

    if page == "Query":
        page_query()
    elif page == "Knowledge Base":
        page_knowledge_base()
    elif page == "Evaluation Dashboard":
        page_evaluation()
    elif page == "Build DB":
        page_build()


if __name__ == "__main__":
    main()