import sys, html, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import env, ui, llm, rag, docsearch as ds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

ui.setup("Lab 9 · Document Search", "🔎")
ACC = "#3b82f6"
ui.hero(9, "Document Search System using Vector Databases",
        "A semantic search engine over your documents (lab manual PDF, notes and 8 articles). Text is split into "
        "chunks, turned into <b>embeddings</b> and stored in a <b>vector database</b> (ChromaDB, HNSW index). "
        "Queries are matched by <b>meaning</b>, not just keywords. Results can be fused with BM25, re-ranked and "
        "turned into a <b>RAG answer</b> with citations.",
        ["Embeddings: MiniLM-L6 (384-d)", "Vector DB: ChromaDB · HNSW · cosine", "BM25 + hybrid RRF",
         "Cross-encoder re-ranking", "RAG with Qwen2.5-3B"], accent=ACC)


def dark(fig, h=420):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=10, r=10, t=40, b=10))
    return fig


ui.section("System architecture", "indexing happens once · searching happens on every query", ACC)
ui.flow([("Documents", "PDF · MD · HTML", "#64748b"), ("Load & clean", "pypdf · BeautifulSoup", "#64748b"),
         ("Chunk", "size + overlap", "#f59e0b"), ("Embed", "MiniLM → 384-d", "#a855f7"),
         ("Vector DB", "ChromaDB (HNSW)", ACC), ("+ BM25 index", "keyword inverted index", "#06b6d4")], ACC)
ui.flow([("Query", "user", "#64748b"), ("Embed query", "same model", "#a855f7"), ("ANN search", "top-k cosine", ACC),
         ("Hybrid fusion", "RRF with BM25", "#06b6d4"), ("Re-rank", "cross-encoder", "#ef4444"),
         ("Results", "ranked chunks", "#22c55e"), ("RAG answer", "LLM + [citations]", "#f59e0b")], ACC)

tabs = st.tabs(["① Concepts (visual)", "② Build the index", "③ Search", "④ Ask (RAG)", "⑤ Vector space",
                "⑥ How the index works", "⑦ Evaluation"])

# =========================================================================================== ① concepts
with tabs[0]:
    st.markdown("### 1 · Embeddings: turning meaning into numbers")
    st.markdown("An **embedding model** maps any text to a fixed-length vector (here 384 numbers). Texts with "
                "similar **meaning** get vectors that point in similar directions, even with no words in common.")
    sents = st.text_area("Try your own sentences (one per line)", height=150, value="\n".join([
        "The cat is sleeping on the sofa.", "A kitten naps on the couch.", "Stock markets fell sharply today.",
        "Share prices dropped in the trading session.", "Neural networks learn from data.",
        "Deep learning models are trained on examples."])).strip().splitlines()
    sents = [s for s in sents if s.strip()][:12]
    if len(sents) >= 2:
        V = np.array(rag.embed(sents))
        c1, c2 = st.columns([1, 1])
        with c1:
            fig = go.Figure(go.Heatmap(z=V[:, :48], y=[s[:28] + "…" for s in sents], colorscale="RdBu", zmid=0, showscale=False))
            fig.update_layout(title="First 48 of 384 dimensions (each row = one sentence)", xaxis_title="dimension")
            st.plotly_chart(dark(fig, 360), use_container_width=True)
            st.caption("Each sentence becomes a row of numbers. Similar sentences show similar colour patterns.")
        with c2:
            S = V @ V.T
            fig = go.Figure(go.Heatmap(z=S, x=[f"S{i+1}" for i in range(len(sents))], y=[f"S{i+1}" for i in range(len(sents))],
                                       colorscale="Viridis", zmin=0, zmax=1, text=np.round(S, 2), texttemplate="%{text}"))
            fig.update_layout(title="Cosine similarity between every pair")
            st.plotly_chart(dark(fig, 360), use_container_width=True)
            st.caption("S1–S2 (cat / kitten) score high although they share almost no words. That is **semantic** similarity.")
        P = (V - V.mean(0)) @ np.linalg.svd(V - V.mean(0), full_matrices=False)[2][:2].T
        fig = px.scatter(x=P[:, 0], y=P[:, 1], text=[f"S{i+1}: {s[:35]}" for i, s in enumerate(sents)])
        fig.update_traces(marker=dict(size=14, color=ACC), textposition="top center")
        fig.update_layout(title="384-d embeddings projected to 2-D (PCA): similar meanings cluster together")
        st.plotly_chart(dark(fig, 420), use_container_width=True)

    st.markdown("### 2 · Similarity metrics: how a vector database compares vectors")
    c1, c2 = st.columns([1, 2])
    with c1:
        ang = st.slider("Angle between query and document (degrees)", 0, 180, 35)
        ln = st.slider("Length of the document vector", 0.3, 2.0, 1.0, 0.1)
        q = np.array([1.0, 0.0])
        d = ln * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        cos = float(q @ d / (np.linalg.norm(q) * np.linalg.norm(d)))
        ui.metric_row([("Cosine", f"{cos:.3f}"), ("Dot product", f"{q @ d:.3f}"), ("Euclidean", f"{np.linalg.norm(q - d):.3f}")])
        st.caption("**Cosine** depends only on the angle (direction = meaning). **Dot** also grows with length. "
                   "**Euclidean** is straight-line distance (smaller = closer). With normalised vectors all three give the same ranking.")
    with c2:
        fig = go.Figure()
        for v, name, col in [(q, "query", "#22c55e"), (d, "document", ACC)]:
            fig.add_trace(go.Scatter(x=[0, v[0]], y=[0, v[1]], mode="lines+markers+text", name=name, text=["", name],
                                     textposition="top center", line=dict(width=4, color=col), marker=dict(size=[1, 12])))
        t = np.linspace(0, np.radians(ang), 30)
        fig.add_trace(go.Scatter(x=.35 * np.cos(t), y=.35 * np.sin(t), mode="lines", line=dict(color="#f59e0b", dash="dot"), name=f"θ = {ang}°"))
        fig.update_layout(xaxis=dict(range=[-2.1, 2.1], zeroline=True), yaxis=dict(range=[-.3, 2.1], scaleanchor="x"), showlegend=True)
        st.plotly_chart(dark(fig, 340), use_container_width=True)

    st.markdown("### 3 · Chunking: why documents are split before embedding")
    st.markdown("A whole PDF is too long for one vector, and its meaning would get averaged out. Documents are split into **chunks**. "
                "**Overlap** repeats the end of one chunk at the start of the next, so sentences on a boundary are not lost.")
    sample = ("Retrieval-augmented generation (RAG) combines a retriever with a generator. The retriever searches a vector database "
              "for passages relevant to the query. The generator, usually a large language model, writes an answer conditioned on "
              "those passages. Because the answer is grounded in retrieved text, RAG reduces hallucination. It also allows the "
              "knowledge base to be updated without retraining the model. Chunk size and overlap strongly affect retrieval quality. "
              "Small chunks are precise but may lose context. Large chunks keep context but dilute the embedding.")
    c1, c2 = st.columns(2)
    size = c1.slider("Chunk size (characters)", 120, 400, 200, 10)
    ov = c2.slider("Overlap (characters)", 0, 120, 40, 10)
    chunks = rag.split(sample, size, ov)
    colors = ["#3b82f6", "#22c55e", "#f59e0b", "#ec4899", "#a855f7", "#06b6d4", "#ef4444"]
    st.markdown("".join(f'<div class="trace" style="--accent:{colors[i % 7]}"><b>Chunk {i + 1}</b> · {len(c)} chars<br>'
                        f'{html.escape(c)}</div>' for i, c in enumerate(chunks)), unsafe_allow_html=True)
    st.caption(f"{len(chunks)} chunks. Text at the start of a chunk that repeats the previous chunk's end is the overlap.")

# =========================================================================================== ② index
with tabs[1]:
    files = ds.corpus_files()
    c1, c2 = st.columns([3, 2])
    chosen = c1.multiselect("Documents to index", files, default=files, format_func=lambda p: p.name)
    ups = c1.file_uploader("Add your own (PDF, TXT, MD)", type=["pdf", "txt", "md"], accept_multiple_files=True, key="ds_up")
    size = c2.slider("Chunk size", 200, 1500, 600, 50, key="ds_size")
    ov = c2.slider("Chunk overlap", 0, 300, 100, 10, key="ds_ov")
    if st.button("🧱 Build the vector index", type="primary"):
        allf = list(chosen)
        for u in ups or []:
            p = rag.KNOWLEDGE / u.name
            p.write_bytes(u.getvalue())
            allf.append(p)
        bar = st.progress(0.0, "Embedding chunks…")
        info = ds.build(allf, size, ov, progress=lambda f: bar.progress(f, "Embedding chunks and writing to ChromaDB…"))
        bar.empty()
        st.success(f"Indexed {info['chunks']} chunks from {info['files']} documents in {info['seconds']:.1f}s")
    n = ds.collection().count()
    if not n:
        st.info("The index is empty. Click **Build the vector index**.")
    else:
        ix = ds.index()
        df = pd.DataFrame(ix["metas"])
        ui.metric_row([("Chunks (vectors)", n), ("Documents", df.source.nunique()), ("Dimensions", ix["emb"].shape[1]),
                       ("Vocabulary (BM25)", f"{len(ix['bm25'].idf):,}"), ("Index size", f"{ix['emb'].nbytes / 1e6:.1f} MB")])
        c1, c2 = st.columns(2)
        f1 = px.bar(df.groupby("source").size().sort_values().reset_index(name="chunks"), x="chunks", y="source",
                    orientation="h", title="Chunks per document", color_discrete_sequence=[ACC])
        f2 = px.histogram(df, x="chars", nbins=30, title="Chunk length distribution (characters)", color_discrete_sequence=["#a855f7"])
        c1.plotly_chart(dark(f1, 380), use_container_width=True)
        c2.plotly_chart(dark(f2, 380), use_container_width=True)
        with st.expander("Peek inside the vector database (first 8 records)"):
            st.dataframe(pd.DataFrame([{"id": i[:10] + "…", "source": m["source"], "loc": m["loc"], "text": d[:120] + "…",
                                        "vector (first 5 of 384)": np.round(e[:5], 3).tolist()}
                                       for i, m, d, e in zip(ix["ids"][:8], ix["metas"][:8], ix["docs"][:8], ix["emb"][:8])]),
                         hide_index=True, use_container_width=True)

# =========================================================================================== ③ search
MODES = ["Semantic (vector)", "Keyword (BM25)", "Hybrid (RRF)", "Hybrid + re-rank"]


def run_search(q, mode, k, srcs, alpha):
    if mode == "Semantic (vector)":
        return ds.semantic(q, k, srcs)
    if mode == "Keyword (BM25)":
        return ds.keyword(q, k, srcs)
    if mode == "Hybrid (RRF)":
        return ds.hybrid(q, k, srcs, alpha)
    hits, t1 = ds.hybrid(q, 20, srcs, alpha)
    out, t2 = ds.rerank(q, hits, k)
    return out, t1 + t2


def result_card(i, h, q, maxs):
    best = ds.best_sentence(q, h["text"])
    body = html.escape(h["text"][:600]).replace(html.escape(best), f"<mark style='background:#3b82f655;color:#fff'>{html.escape(best)}</mark>", 1)
    pct = max(4, min(100, 100 * h["score"] / maxs)) if maxs > 0 else 50
    st.markdown(f'<div class="card" style="margin-bottom:10px;border-left:4px solid {ACC}">'
                f'<div style="display:flex;justify-content:space-between;align-items:center">'
                f'<b style="color:#fff">#{i} · 📄 {html.escape(h["source"])} <span style="color:#94a3b8">{h["loc"]}</span></b>'
                f'<span class="pill info">score {h["score"]:.3f}</span></div>'
                f'<div style="height:5px;background:#1e293b;border-radius:4px;margin:8px 0"><div style="width:{pct}%;height:5px;'
                f'background:linear-gradient(90deg,{ACC},#22d3ee);border-radius:4px"></div></div>'
                f'<div style="font-size:.88rem;color:#cbd5e1;line-height:1.55">{body}…</div></div>', unsafe_allow_html=True)


with tabs[2]:
    if not ds.collection().count():
        st.warning("Build the index first (tab ②).")
    else:
        sources = sorted({m["source"] for m in ds.index()["metas"]})
        q = st.text_input("🔎 Search your documents", "how can a model generate new images from random noise")
        c1, c2, c3, c4 = st.columns([2, 1, 1, 2])
        mode = c1.selectbox("Search method", MODES, index=3)
        k = c2.slider("Top-k", 1, 10, 5)
        alpha = c3.slider("Hybrid α (vector weight)", 0.0, 1.0, 0.5, 0.1, disabled="Hybrid" not in mode)
        srcs = c4.multiselect("Filter by document (metadata filter)", sources)
        compare = st.toggle("Compare keyword vs semantic vs hybrid side by side", False)
        if q:
            if compare:
                cols = st.columns(3)
                for col, m in zip(cols, MODES[:3]):
                    hits, t = run_search(q, m, k, srcs, alpha)
                    with col:
                        st.markdown(f'<span class="pill info">{m}</span> <span style="color:#64748b;font-size:.8rem">{t * 1000:.0f} ms</span>',
                                    unsafe_allow_html=True)
                        for i, h in enumerate(hits, 1):
                            st.markdown(f'<div class="trace" style="--accent:{ACC}"><b>#{i} {html.escape(h["source"])}</b> '
                                        f'<span style="color:#94a3b8">{h["score"]:.3f}</span><br>'
                                        f'<span style="font-size:.8rem">{html.escape(h["text"][:160])}…</span></div>', unsafe_allow_html=True)
                st.caption("Keyword search needs the exact words. Semantic search finds paraphrases. Hybrid combines both rankings.")
            else:
                hits, t = run_search(q, mode, k, srcs, alpha)
                ui.metric_row([("Results", len(hits)), ("Search time", f"{t * 1000:.0f} ms"), ("Chunks searched", ds.collection().count()),
                               ("Method", mode.split(" (")[0])])
                st.write("")
                maxs = max((h["score"] for h in hits), default=1)
                for i, h in enumerate(hits, 1):
                    result_card(i, h, q, maxs)
                if not hits:
                    st.info("No results. Keyword search needs at least one matching word; try Semantic.")
                st.caption("The highlighted sentence is the part of each chunk closest in meaning to your query.")

# =========================================================================================== ④ RAG
with tabs[3]:
    st.markdown("**Retrieval-Augmented Generation:** the search engine above **retrieves** the best chunks, then the "
                "LLM **generates** an answer using only those chunks and cites them. This turns search results into a direct answer.")
    if not ds.collection().count():
        st.warning("Build the index first (tab ②).")
    else:
        ex = ["How many marks is LCA2 and which assignments does it cover?", "What is the reparameterization trick?",
              "How does RAG reduce hallucinations?", "What are the objectives of Lab 6?", "Who won the 2011 cricket world cup?"]
        cols = st.columns(len(ex))
        clicked = next((e for c, e in zip(cols, ex) if c.button(e[:28] + "…", help=e, use_container_width=True)), None)
        c1, c2, c3 = st.columns([1, 1, 1])
        rmode = c1.selectbox("Retriever", MODES, index=3, key="rag_mode")
        rk = c2.slider("Chunks given to the LLM", 2, 8, 4, key="rag_k")
        nor = c3.toggle("Also answer WITHOUT retrieval", False)
        q = st.chat_input("Ask a question about your documents…") or clicked
        if q and ui.need_ollama(env.DEFAULT_LLM):
            with st.chat_message("user", avatar="🧑‍🎓"):
                st.markdown(q)
            hits, t = run_search(q, rmode, rk, None, 0.5)
            with st.chat_message("assistant", avatar="🔎"):
                a, b = st.columns([3, 2])
                with b:
                    st.markdown(f"**Retrieved {len(hits)} chunks** · {t * 1000:.0f} ms · {rmode}")
                    for i, h in enumerate(hits, 1):
                        st.markdown(f'<div class="trace" style="--accent:{ACC}"><b>[{i}] {html.escape(h["source"])} {h["loc"]}</b> '
                                    f'<span style="color:#94a3b8">score {h["score"]:.3f}</span><br>'
                                    f'<span style="font-size:.8rem">{html.escape(h["text"][:300])}…</span></div>', unsafe_allow_html=True)
                with a:
                    st.markdown("**🧠 Grounded answer**")
                    stats = {}
                    ans = st.write_stream(llm.chat_stream([{"role": "user", "content": rag.build_prompt(q, hits)}],
                                                          options={"temperature": 0.1, "num_predict": 450}, stats=stats))
                    if stats:
                        st.caption(f"{stats['prompt_tokens']} prompt tokens · {stats['output_tokens']} output tokens · {stats['seconds']}s")
                    if nor:
                        st.markdown("**🤷 Same LLM without retrieval**")
                        st.write_stream(llm.chat_stream([{"role": "user", "content": q}], options={"temperature": 0.1, "num_predict": 250}))

# =========================================================================================== ⑤ vector space
with tabs[4]:
    if not ds.collection().count():
        st.info("Build the index first.")
    else:
        ix = ds.index()
        vq = st.text_input("Place a query in the vector space", "attention mechanism in transformers")
        qv = np.array(rag.embed([vq])[0])
        A = np.vstack([ix["emb"], qv])
        mu = A.mean(0)
        vt = np.linalg.svd(A - mu, full_matrices=False)[2]
        dim3 = st.toggle("3-D view", True)
        P = (A - mu) @ vt[:3].T
        hits, _ = ds.semantic(vq, 5)
        top = {h["id"] for h in hits}
        df = pd.DataFrame({"x": P[:-1, 0], "y": P[:-1, 1], "z": P[:-1, 2], "source": [m["source"] for m in ix["metas"]],
                           "text": [d[:80] for d in ix["docs"]], "size": [12 if i in top else 5 for i in ix["ids"]]})
        if dim3:
            fig = px.scatter_3d(df, x="x", y="y", z="z", color="source", hover_data={"text": True, "x": False, "y": False, "z": False, "size": False},
                                size="size", size_max=14, opacity=.75, color_discrete_sequence=px.colors.qualitative.Bold)
            fig.add_trace(go.Scatter3d(x=[P[-1, 0]], y=[P[-1, 1]], z=[P[-1, 2]], mode="markers+text", text=["QUERY"],
                                       marker=dict(size=10, color="white", symbol="diamond"), name="query"))
        else:
            fig = px.scatter(df, x="x", y="y", color="source", size="size", hover_data={"text": True}, opacity=.75,
                             color_discrete_sequence=px.colors.qualitative.Bold)
            fig.add_scatter(x=[P[-1, 0]], y=[P[-1, 1]], mode="markers+text", text=["  QUERY"], name="query",
                            marker=dict(size=18, color="white", symbol="x"))
        st.plotly_chart(dark(fig, 620), use_container_width=True)
        st.caption("Every point is a chunk. Its 384-d vector is projected to 3-D with PCA and coloured by document. "
                   "The 5 large points are the nearest neighbours returned for your query.")

# =========================================================================================== ⑥ index internals
with tabs[5]:
    st.markdown("### Exact (flat) search vs approximate nearest neighbour (HNSW)")
    st.markdown("A **flat index** compares the query with **every** vector: exact, but O(N). Vector databases use **ANN indexes** "
                "such as **HNSW** (Hierarchical Navigable Small World), a multi-layer proximity graph. The search starts at the "
                "sparse top layer, greedily hops toward the query, then drops down a layer. Cost is about O(log N) comparisons.")
    seed = st.slider("Random dataset seed", 0, 20, 4)
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 10, (60, 2))
    query = np.array([8.6, 1.4])
    layers = [np.arange(60), rng.choice(60, 18, replace=False), None]
    layers[2] = rng.choice(layers[1], 5, replace=False)

    def knn_edges(ids, k):
        e = []
        for i in ids:
            d = np.linalg.norm(pts[ids] - pts[i], axis=1)
            for j in ids[np.argsort(d)[1:k + 1]]:
                e.append((i, j))
        return e

    fig = go.Figure()
    path, cur = [], layers[2][0]
    for L, ids in zip([2, 1, 0], [layers[2], layers[1], layers[0]]):
        edges = knn_edges(np.array(ids), 2 if L == 2 else 3)
        for a, b in edges:
            fig.add_trace(go.Scatter3d(x=[pts[a, 0], pts[b, 0]], y=[pts[a, 1], pts[b, 1]], z=[L, L], mode="lines",
                                       line=dict(color="rgba(148,163,184,.35)", width=2), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter3d(x=pts[ids, 0], y=pts[ids, 1], z=[L] * len(ids), mode="markers", name=f"layer {L} ({len(ids)} nodes)",
                                   marker=dict(size=4 if L == 0 else 6, color=["#64748b", "#06b6d4", "#a855f7"][L])))
        nbr = {}
        for a, b in edges:
            nbr.setdefault(a, set()).add(b)
            nbr.setdefault(b, set()).add(a)
        if cur not in nbr:
            cur = ids[np.argmin(np.linalg.norm(pts[ids] - pts[cur], axis=1))]
        while True:  # greedy walk on this layer
            path.append((cur, L))
            best = min(nbr.get(cur, []), key=lambda j: np.linalg.norm(pts[j] - query), default=cur)
            if np.linalg.norm(pts[best] - query) >= np.linalg.norm(pts[cur] - query):
                break
            cur = best
    fig.add_trace(go.Scatter3d(x=[pts[i, 0] for i, _ in path], y=[pts[i, 1] for i, _ in path], z=[L for _, L in path],
                               mode="lines+markers", name="greedy search path", line=dict(color="#f59e0b", width=7),
                               marker=dict(size=6, color="#f59e0b")))
    fig.add_trace(go.Scatter3d(x=[query[0]] * 3, y=[query[1]] * 3, z=[0, 1, 2], mode="markers+lines", name="query",
                               marker=dict(size=7, color="#22c55e", symbol="diamond"), line=dict(color="#22c55e", dash="dot")))
    fig.update_layout(scene=dict(zaxis=dict(title="HNSW layer", tickvals=[0, 1, 2]), xaxis_title="", yaxis_title="",
                                 camera=dict(eye=dict(x=1.5, y=-1.5, z=1.0))))
    st.plotly_chart(dark(fig, 600), use_container_width=True)
    exact = int(np.argmin(np.linalg.norm(pts - query, axis=1)))
    ui.metric_row([("Comparisons by HNSW (path)", len(path)), ("Comparisons by flat search", 60),
                   ("HNSW found", f"node {path[-1][0]}"), ("True nearest", f"node {exact}")])
    st.caption("The orange path starts at the top layer and walks greedily toward the green query, dropping one layer each time. "
               "HNSW usually finds the true nearest neighbour while checking far fewer nodes.")

    if ds.collection().count():
        st.markdown("### Benchmark on your index")
        if st.button("⏱ Run 30 queries: flat NumPy scan vs ChromaDB HNSW"):
            ix = ds.index()
            qs = [ds.EVAL[i % len(ds.EVAL)][0] for i in range(30)]
            QV = np.array(rag.embed(qs), dtype="float32")
            t0 = time.perf_counter()
            for v in QV:
                np.argsort(-(ix["emb"] @ v))[:5]
            flat = (time.perf_counter() - t0) / 30
            t0 = time.perf_counter()
            for v in QV:
                ds.collection().query(query_embeddings=[v.tolist()], n_results=5)
            hn = (time.perf_counter() - t0) / 30
            ui.metric_row([("Flat scan / query", f"{flat * 1000:.2f} ms"), ("ChromaDB HNSW / query", f"{hn * 1000:.2f} ms"),
                           ("Vectors", len(ix["emb"]))])
            st.caption("With only a few hundred vectors a flat scan is already fast (and Chroma adds API overhead). HNSW wins at "
                       "millions of vectors, where a flat scan becomes too slow.")

    st.markdown("### Popular vector databases")
    st.dataframe(pd.DataFrame([
        ["ChromaDB (used here)", "Open source, embedded / server", "HNSW", "Local prototypes, RAG apps"],
        ["FAISS (Meta)", "Library", "Flat, IVF, PQ, HNSW", "Billion-scale research, GPU search"],
        ["Pinecone", "Managed cloud", "Proprietary ANN", "Production SaaS without ops"],
        ["Weaviate", "Open source / cloud", "HNSW + BM25 hybrid", "Hybrid search, GraphQL"],
        ["Milvus", "Open source, distributed", "IVF, HNSW, DiskANN", "Very large scale"],
        ["Qdrant", "Open source (Rust)", "HNSW + payload filters", "Fast filtered search"],
        ["pgvector", "PostgreSQL extension", "IVFFlat, HNSW", "Vectors next to relational data"],
    ], columns=["Database", "Type", "Index", "Best for"]), hide_index=True, use_container_width=True)

# =========================================================================================== ⑦ evaluation
with tabs[6]:
    st.markdown("Each test query has one document that **should** be found. **Recall@5** is the fraction of queries whose "
                "correct document appears in the top 5. **MRR** (mean reciprocal rank) rewards finding it at rank 1.")
    st.dataframe(pd.DataFrame(ds.EVAL, columns=["test query", "expected document"]), hide_index=True, use_container_width=True)
    if not ds.collection().count():
        st.info("Build the index first.")
    elif st.button("📊 Run evaluation", type="primary"):
        with st.spinner("Running all test queries with each method…"):
            res = pd.DataFrame(ds.evaluate(5))
        long = res.melt(id_vars="method", var_name="metric", value_name="value")
        fig = px.bar(long, x="metric", y="value", color="method", barmode="group", text_auto=".2f", range_y=[0, 1.05],
                     color_discrete_sequence=["#06b6d4", ACC, "#22c55e"])
        st.plotly_chart(dark(fig, 400), use_container_width=True)
        st.dataframe(res.style.format({"Recall@5": "{:.0%}", "MRR": "{:.3f}"}), hide_index=True, use_container_width=True)
        st.caption("Semantic search handles paraphrased queries. BM25 handles exact terms and names. Hybrid is usually the most robust.")

ui.theory("""
**Document search system:** given a natural-language query, return the most relevant passages from a collection of documents.

| Concept | Meaning |
|---|---|
| **Embedding** | A dense vector (here 384 numbers) that encodes the meaning of text, produced by a neural encoder (Sentence-BERT MiniLM) |
| **Vector database** | Stores vectors with their text and metadata, and answers *nearest-neighbour* queries quickly (ChromaDB, FAISS, Pinecone…) |
| **Chunking** | Splitting documents into passages (size + overlap) so each vector represents one focused idea |
| **Similarity metric** | Cosine (angle), dot product, Euclidean (L2) |
| **ANN / HNSW** | Approximate nearest-neighbour graph index: about log N comparisons instead of N |
| **Metadata filtering** | Restrict the search by fields such as source or page (`where={"source": …}`) |
| **BM25** | Classic keyword ranking (TF-IDF with document-length normalisation) |
| **Hybrid search** | Combine the vector and keyword rankings. Here: Reciprocal Rank Fusion `Σ 1/(60 + rank)` |
| **Re-ranking** | A cross-encoder reads (query, passage) pairs together for a more accurate final order |
| **RAG** | Feed the top chunks to an LLM to generate a cited answer |
| **Recall@k / MRR** | Retrieval evaluation metrics |

**Why vector search beats keyword search:** it matches *meaning*, so "car" finds "automobile". It works across paraphrases and even languages, and handles typos better.
**Limitations:** it can miss exact codes or names (hence hybrid), depends on embedding quality and chunking, and ANN is approximate.
""")
