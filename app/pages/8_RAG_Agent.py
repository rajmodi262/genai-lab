import sys, html, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import env, ui, llm, rag  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

ui.setup("Lab 8 · RAG Agent", "📚")
ui.hero(8, "Retrieval-Augmented Generation (RAG) Agent",
        "Your documents (the lab manual PDF, notes and saved articles) are split into chunks, embedded and stored in "
        "a <b>ChromaDB</b> vector database. For each question the agent <b>retrieves</b> the most similar chunks, then "
        "the LLM <b>generates</b> an answer grounded in them, with citations.",
        ["Embeddings: all-MiniLM-L6-v2 (384-d)", "Vector store: ChromaDB (cosine)", "LLM: Qwen2.5-3B via Ollama",
         "Citations + grounding check"])
ACC = "#22c55e"

ui.section("RAG pipeline", "indexing (once) · querying (every question)", ACC)
ui.flow([("Documents", "PDF · MD · HTML", "#64748b"), ("Chunk", "size + overlap", "#f59e0b"),
         ("Embed", "MiniLM → 384-d", "#a855f7"), ("Vector DB", "ChromaDB", "#06b6d4")], ACC)
ui.flow([("Question", "user", "#64748b"), ("Embed query", "MiniLM", "#a855f7"), ("Retrieve top-k", "cosine similarity", "#06b6d4"),
         ("Augment prompt", "context + question", "#f59e0b"), ("Generate", "LLM", ACC), ("Answer", "with [citations]", "#22c55e")], ACC)

col = rag.collection()
tab_idx, tab_chat, tab_vis = st.tabs(["① Build knowledge base", "② Ask questions", "③ Explore the vector space"])

with tab_idx:
    builtin = sorted(rag.KNOWLEDGE.glob("*")) + sorted((env.DATA / "articles").glob("*.html"))
    c1, c2 = st.columns([3, 2])
    chosen = c1.multiselect("Knowledge sources", builtin, default=[p for p in builtin if p.parent == rag.KNOWLEDGE]
                            + [p for p in builtin if p.stem in ("retrieval_augmented_generation", "variational_autoencoder")],
                            format_func=lambda p: p.name)
    ups = c1.file_uploader("…or upload your own (PDF, TXT, MD)", type=["pdf", "txt", "md"], accept_multiple_files=True)
    size = c2.slider("Chunk size (characters)", 200, 1500, 700, 50)
    overlap = c2.slider("Chunk overlap", 0, 300, 120, 10)
    if st.button("🧱 Build / rebuild index", type="primary"):
        files = list(chosen)
        for u in ups or []:
            p = rag.KNOWLEDGE / u.name
            p.write_bytes(u.getvalue())
            files.append(p)
        bar = st.progress(0.0, "Chunking and embedding…")
        t0 = time.perf_counter()
        info = rag.build_index(files, size, overlap, progress=lambda f: bar.progress(f, "Embedding chunks…"))
        bar.empty()
        st.success(f"Indexed {info['chunks']} chunks from {info['files']} files in {time.perf_counter() - t0:.1f}s")
        st.session_state.pop("vis", None)
        col = rag.collection()
    n = col.count()
    if n:
        got = col.get(include=["metadatas", "documents"])
        df = pd.DataFrame(got["metadatas"])
        ui.metric_row([("Chunks in vector DB", n), ("Source files", df.source.nunique()), ("Embedding dim", 384),
                       ("Avg chunk length", f"{int(np.mean([len(d) for d in got['documents']]))} chars")])
        st.dataframe(df.groupby("source").size().rename("chunks").reset_index(), hide_index=True, width="stretch")
    else:
        st.info("The knowledge base is empty. Pick sources and click **Build index**.")

with tab_chat:
    c1, c2, c3 = st.columns([1, 1, 1])
    k = c1.slider("Top-k chunks to retrieve", 1, 8, 4)
    compare = c2.toggle("Also answer WITHOUT retrieval (to compare)", False)
    show_prompt = c3.toggle("Show the augmented prompt", False)
    examples = ["How many marks is LCA2 and which assignments does it cover?",
                "What are the objectives of Lab 6?",
                "Which embedding model and vector database are used in Lab 8?",
                "Explain the reparameterization trick.",
                "Who won the cricket world cup in 2011?"]
    cols = st.columns(len(examples))
    clicked = next((e for c, e in zip(cols, examples) if c.button(e[:30] + "…", help=e, width="stretch")), None)
    q = st.chat_input("Ask a question about your documents…") or clicked
    if q:
        if col.count() == 0:
            st.warning("Build the knowledge base first (tab ①).")
        elif ui.need_ollama(env.DEFAULT_LLM):
            with st.chat_message("user", avatar="🧑‍🎓"):
                st.markdown(q)
            t0 = time.perf_counter()
            hits = rag.retrieve(q, k)
            t_ret = time.perf_counter() - t0
            with st.chat_message("assistant", avatar="📚"):
                left, right = st.columns([3, 2]) if not compare else (st.container(), None)
                with right or st.container():
                    st.markdown(f"**🔎 Retrieved {len(hits)} chunks** · {t_ret * 1000:.0f} ms")
                    for i, h in enumerate(hits, 1):
                        color = "#22c55e" if h["score"] > .5 else "#f59e0b" if h["score"] > .3 else "#ef4444"
                        st.markdown(f'<div class="trace" style="--accent:{color}"><b>[{i}] {html.escape(h["source"])} '
                                    f'{h["loc"]}</b> <span class="pill" style="color:{color}">sim {h["score"]:.2f}</span>'
                                    f'<br><span style="font-size:.82rem;color:#cbd5e1">{html.escape(h["text"][:420])}…</span></div>',
                                    unsafe_allow_html=True)
                prompt = rag.build_prompt(q, hits)
                with left:
                    st.markdown("**🧠 Grounded answer (RAG)**")
                    stats = {}
                    st.write_stream(llm.chat_stream([{"role": "user", "content": prompt}],
                                                    options={"temperature": 0.1, "num_predict": 500}, stats=stats))
                    if stats:
                        st.caption(f"{stats['prompt_tokens']} prompt tokens (question + {len(hits)} chunks) · "
                                   f"{stats['output_tokens']} output tokens · {stats['seconds']}s")
                if compare:
                    st.markdown("**🤷 Same LLM without retrieval**")
                    st.write_stream(llm.chat_stream([{"role": "user", "content": q}], options={"temperature": 0.1, "num_predict": 300}))
                    st.caption("Without retrieval the model can only use what it memorised in training, so it may guess or hallucinate.")
                if show_prompt:
                    with st.expander("Augmented prompt sent to the LLM"):
                        st.code(prompt, language="text")

with tab_vis:
    if col.count() == 0:
        st.info("Build the knowledge base first.")
    else:
        vq = st.text_input("Plot a query in the same space", "What is KL divergence?")
        got = col.get(include=["embeddings", "metadatas", "documents"])
        E = np.array(got["embeddings"])
        qv = np.array(rag.embed([vq])[0])
        allv = np.vstack([E, qv])
        mu = allv.mean(0)
        _, _, vt = np.linalg.svd(allv - mu, full_matrices=False)
        P = (allv - mu) @ vt[:2].T
        df = pd.DataFrame({"x": P[:-1, 0], "y": P[:-1, 1], "source": [m["source"] for m in got["metadatas"]],
                           "preview": [d[:90] for d in got["documents"]]})
        top = set(h["text"] for h in rag.retrieve(vq, 4))
        df["retrieved"] = [d in top for d in got["documents"]]
        fig = px.scatter(df, x="x", y="y", color="source", hover_data={"preview": True, "x": False, "y": False},
                         symbol="retrieved", symbol_map={True: "star", False: "circle"}, template="plotly_dark", height=560,
                         color_discrete_sequence=px.colors.qualitative.Bold)
        fig.update_traces(marker_size=8)
        fig.add_scatter(x=[P[-1, 0]], y=[P[-1, 1]], mode="markers+text", text=["  QUERY"], name="query",
                        marker=dict(size=20, color="white", symbol="x", line=dict(width=2, color="#22c55e")))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Every dot is a chunk, its 384-d embedding projected to 2-D with PCA. ★ marks the chunks retrieved "
                   "for your query. Semantically similar chunks sit close together.")

ui.theory("""
**RAG (retrieval-augmented generation):** at question time, fetch the most relevant passages from an external knowledge base and put them in the LLM's prompt, so the answer is **grounded in your documents**. The LLM doesn't need retraining.

**Why use retrieval with an LLM?** It adds private or recent knowledge the model never saw, reduces hallucinations, enables citations, and lets you update knowledge by re-indexing instead of fine-tuning.

**Basic components of a RAG agent:** document loader · text splitter (chunk size/overlap) · **embedding model** · **vector store** · retriever (top-k similarity search) · prompt template · LLM · (optional) memory and agent tools.

**Role of embeddings:** they map text to dense vectors where *semantic similarity = geometric closeness* (cosine). This allows meaning-based search instead of exact keyword search.

**Retrieval vs generation:** *Retrieval* is a search step that finds and ranks existing text; it creates nothing new. *Generation* is the LLM writing new text conditioned on the question and the retrieved context.

**Langflow version:** `langflow_flows/lab8_rag_agent.json` (File → Split Text → Ollama Embeddings → Chroma DB ⇄ Chat Input → Parser → Prompt → Ollama → Chat Output). Start it with `START_LANGFLOW.bat`.
""")
