"""Figures for the Lab 9 report: flow diagrams (matplotlib) + charts computed from the real index."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "fig"
OUT.mkdir(exist_ok=True)
INK, GREY = "#111827", "#4b5563"
C = dict(grey="#64748b", violet="#8b5cf6", blue="#3b82f6", cyan="#06b6d4", amber="#f59e0b", green="#22c55e",
         red="#ef4444", pink="#ec4899", indigo="#6366f1")


def canvas(w=13, h=5, title=None):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100 * h / w); ax.axis("off")
    if title:
        ax.text(50, 100 * h / w - 3, title, ha="center", va="center", fontsize=13, fontweight="bold", color="#1e1b4b")
    return fig, ax


def box(ax, x, y, w, h, title, sub="", color=C["blue"], fs=9.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc=color + "1f", ec=color, lw=1.8))
    ax.text(x, y + (1.3 if sub else 0), title, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK)
    if sub:
        ax.text(x, y - 1.9, sub, ha="center", va="center", fontsize=7, color=GREY)


def arrow(ax, p, q, label="", rad=0.0, color="#475569"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.5,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 1.5, label, ha="center", fontsize=7, color="#6d28d9", style="italic")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("fig", name)


# ------------------------------------------------------------------ 1. system architecture
fig, ax = canvas(13, 7.2, "Figure 1 · System architecture")
ax.add_patch(FancyBboxPatch((2, 30), 96, 19, boxstyle="round,pad=0.4", fc="#f8fafc", ec="#cbd5e1", lw=1, ls="--"))
ax.text(4, 47, "INDEXING PIPELINE (offline, once per document)", fontsize=8, color=GREY, fontweight="bold")
ax.add_patch(FancyBboxPatch((2, 2), 96, 24, boxstyle="round,pad=0.4", fc="#f8fafc", ec="#cbd5e1", lw=1, ls="--"))
ax.text(4, 24, "QUERY PIPELINE (every search)", fontsize=8, color=GREY, fontweight="bold")
xs = [10, 26, 42, 58, 74, 90]
for x, (t, s, c) in zip(xs, [("Documents", "PDF · TXT · MD · HTML", C["grey"]), ("Loader", "pypdf · BeautifulSoup", C["grey"]),
                             ("Chunker", "600 chars, 100 overlap", C["amber"]), ("Embedder", "MiniLM-L6 → 384-d", C["violet"]),
                             ("Vector DB", "ChromaDB · HNSW", C["blue"]), ("BM25 index", "keyword statistics", C["cyan"])]):
    box(ax, x, 40, 13, 9, t, s, c)
for a, b in zip(xs, xs[1:]):
    arrow(ax, (a + 6.7, 40), (b - 6.7, 40))
qx = [8, 22, 36, 50, 64, 78, 92]
for x, (t, s, c) in zip(qx, [("Query", "user text", C["grey"]), ("Embed query", "same model", C["violet"]),
                             ("Vector search", "top-k cosine", C["blue"]), ("Hybrid fusion", "RRF + BM25", C["cyan"]),
                             ("Re-rank", "cross-encoder", C["red"]), ("Top results", "ranked chunks", C["green"]),
                             ("RAG answer", "LLM + citations", C["amber"])]):
    box(ax, x, 12, 12, 9, t, s, c, 8.6)
for a, b in zip(qx, qx[1:]):
    arrow(ax, (a + 6.2, 12), (b - 6.2, 12))
arrow(ax, (74, 35.3), (37, 16.7), "nearest-neighbour lookup", rad=0.15, color=C["blue"])
arrow(ax, (90, 35.3), (51, 16.7), "keyword scores", rad=0.1, color=C["cyan"])
save(fig, "f1_architecture")

# ------------------------------------------------------------------ 2. indexing detail
fig, ax = canvas(13, 4.4, "Figure 2 · Indexing: from a document to vectors in the database")
items = [("GenAI_Lab_Manual.pdf", "13 pages", C["grey"]), ("Extract text", "page by page", C["grey"]),
         ("Split into chunks", "sentence-aware packing", C["amber"]), ("chunk → vector", "[0.12, -0.03, … 384]", C["violet"]),
         ("Store record", "id · vector · text · metadata", C["blue"])]
xs = [10, 29, 48, 67, 87]
for x, (t, s, c) in zip(xs, items):
    box(ax, x, 18, 15, 11, t, s, c)
for a, b in zip(xs, xs[1:]):
    arrow(ax, (a + 7.7, 18), (b - 7.7, 18))
ax.text(87, 7, '{"source": "GenAI_Lab_Manual.pdf", "loc": "p.13"}', ha="center", fontsize=7, family="monospace", color=GREY)
save(fig, "f2_indexing")

# ------------------------------------------------------------------ 3. chunking illustration
fig, ax = canvas(13, 3.4, "Figure 3 · Chunking with overlap")
cols = [C["blue"], C["green"], C["amber"], C["pink"]]
for i in range(4):
    x0 = 6 + i * 21
    ax.add_patch(FancyBboxPatch((x0, 9), 25, 7, boxstyle="round,pad=0.2", fc=cols[i] + "33", ec=cols[i], lw=1.6))
    ax.text(x0 + 12.5, 12.5, f"chunk {i + 1}  (≈600 chars)", ha="center", fontsize=8, color=INK, fontweight="bold")
    if i:
        ax.add_patch(FancyBboxPatch((x0, 17.5), 4, 2, boxstyle="round,pad=0.1", fc="#fde68a", ec="#d97706"))
ax.text(50, 4, "The yellow marks show the overlap: the last ~100 characters of one chunk repeat at the start of the next, "
        "so a sentence on a boundary is never lost.", ha="center", fontsize=8, color=GREY)
save(fig, "f3_chunking")

# ------------------------------------------------------------------ 4. hybrid search + RRF
fig, ax = canvas(13, 5.2, "Figure 4 · Hybrid search with Reciprocal Rank Fusion and re-ranking")
box(ax, 9, 20, 13, 9, "Query", "user text", C["grey"])
box(ax, 33, 31, 17, 9, "Vector search", "ranks by meaning", C["blue"])
box(ax, 33, 9, 17, 9, "BM25 search", "ranks by keywords", C["cyan"])
box(ax, 58, 20, 18, 11, "RRF fusion", "Σ 1 / (60 + rank)", C["violet"])
box(ax, 79, 20, 13, 9, "Cross-encoder", "re-scores top 20", C["red"])
box(ax, 94, 20, 9, 9, "Top-k", "", C["green"])
arrow(ax, (15.5, 22), (24.5, 30)); arrow(ax, (15.5, 18), (24.5, 10))
arrow(ax, (41.5, 30), (49, 22.5), "ranking A"); arrow(ax, (41.5, 10), (49, 17.5), "ranking B")
arrow(ax, (67, 20), (72.5, 20)); arrow(ax, (85.5, 20), (89.5, 20))
save(fig, "f4_hybrid")

# ------------------------------------------------------------------ 5. RAG sequence
fig, ax = canvas(13, 6.2, "Figure 5 · Retrieval-Augmented Generation (RAG) sequence")
actors = [("User", 8), ("App / Langflow", 30), ("Vector DB", 52), ("Embedding model", 72), ("LLM (Qwen2.5-3B)", 92)]
for name, x in actors:
    box(ax, x, 38.5, 15, 5, name, "", C["indigo"], 8.5)
    ax.plot([x, x], [35.5, 3], color="#cbd5e1", lw=1, ls="--")
steps = [(8, 30, 33, "1. question"), (30, 72, 29.5, "2. embed question"), (72, 30, 26, "3. query vector"),
         (30, 52, 22.5, "4. top-k similar chunks?"), (52, 30, 19, "5. chunks + sources"),
         (30, 92, 15, "6. prompt = instructions + chunks + question"), (92, 30, 10, "7. grounded answer"),
         (30, 8, 6, "8. answer with [1] [2] citations")]
for a, b, y, t in steps:
    arrow(ax, (a, y), (b, y), color=C["amber"] if a < b else C["green"])
    ax.text((a + b) / 2, y + 1.1, t, ha="center", fontsize=7.4, color=INK)
save(fig, "f5_rag_sequence")

# ------------------------------------------------------------------ 6. Langflow flows
fig, ax = canvas(13, 5.6, "Figure 6 · Langflow flow: Lab 9b · Upload a File and Ask (RAG)")
box(ax, 9, 33, 14, 7, "Read File", "uploaded TXT/PDF/DOCX", C["grey"])
box(ax, 9, 22, 14, 8, "Chat Input", "question", C["grey"])
box(ax, 9, 8, 14, 8, "Ollama Embeddings", "nomic-embed-text", C["violet"])
box(ax, 34, 22, 17, 11, "Document Search", "chunk · index · hybrid top-6", C["blue"])
box(ax, 60, 32, 15, 7, "Chat Output 1", "sources (short)", C["green"])
box(ax, 60, 17, 15, 9, "Prompt Template", "{results} + {question}", C["indigo"])
box(ax, 78, 17, 11, 8, "Ollama", "qwen2.5:3b", C["amber"])
box(ax, 94, 17, 10, 8, "Chat Output 2", "answer", C["green"])
arrow(ax, (16, 32), (25.5, 25.5), "uploaded"); arrow(ax, (16, 22), (25.5, 22), "query")
arrow(ax, (16, 9), (25.5, 18.5), "embedding")
arrow(ax, (42.5, 25), (52.5, 31), "sources"); arrow(ax, (42.5, 21), (52.5, 18), "results")
arrow(ax, (16, 23.5), (52.5, 14), "", rad=-0.25, color="#94a3b8")
arrow(ax, (67.5, 17), (72.5, 17)); arrow(ax, (83.5, 17), (89, 17))
save(fig, "f6_langflow")

# ------------------------------------------------------------------ 7. HNSW layers
rng = np.random.default_rng(4)
pts = rng.uniform(0, 10, (60, 2))
fig = plt.figure(figsize=(9, 5.6), dpi=200)
ax3 = fig.add_subplot(projection="3d")
layers = {0: np.arange(60), 1: rng.choice(60, 18, replace=False)}
layers[2] = rng.choice(layers[1], 5, replace=False)
colors = {0: "#94a3b8", 1: C["cyan"], 2: C["violet"]}
for L, ids in layers.items():
    for i in ids:
        d = np.linalg.norm(pts[ids] - pts[i], axis=1)
        for j in ids[np.argsort(d)[1:3]]:
            ax3.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]], [L, L], color="#cbd5e1", lw=0.6)
    ax3.scatter(pts[ids, 0], pts[ids, 1], L, s=22 if L == 0 else 40, color=colors[L], depthshade=False, label=f"layer {L}: {len(ids)} nodes")
q = np.array([8.6, 1.4])
path = []
cur = layers[2][np.argmin(np.linalg.norm(pts[layers[2]] - q, axis=1))]
for L in (2, 1, 0):
    ids = layers[L]
    cand = ids[np.argsort(np.linalg.norm(pts[ids] - q, axis=1))[:2]]
    path += [(cur, L), (cand[0], L)]
    cur = cand[0]
ax3.plot([pts[i, 0] for i, _ in path], [pts[i, 1] for i, _ in path], [L for _, L in path], color=C["amber"], lw=2.6, label="greedy search path")
ax3.scatter([q[0]], [q[1]], [0], s=90, marker="D", color=C["green"], label="query")
ax3.set_zticks([0, 1, 2]); ax3.set_zlabel("HNSW layer"); ax3.set_xticks([]); ax3.set_yticks([])
ax3.view_init(22, -60); ax3.legend(loc="upper left", fontsize=7)
ax3.set_title("Figure 7 · HNSW: start at the sparse top layer, descend while moving closer to the query", fontsize=10)
save(fig, "f7_hnsw")

# ------------------------------------------------------------------ 8/9. charts from the real index
sys.path.insert(0, str(ROOT / "app"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from common import docsearch as ds, rag  # noqa: E402

ix = ds.index()
E, metas = ix["emb"], ix["metas"]
qtxt = "attention mechanism in transformers"
qv = np.array(rag.embed([qtxt])[0])
A = np.vstack([E, qv]); A = A - A.mean(0)
P = A @ np.linalg.svd(A, full_matrices=False)[2][:2].T
fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
srcs = sorted({m["source"] for m in metas})
cmap = plt.get_cmap("tab10")
for i, s in enumerate(srcs):
    idx = [k for k, m in enumerate(metas) if m["source"] == s]
    ax.scatter(P[idx, 0], P[idx, 1], s=12, alpha=.7, color=cmap(i % 10), label=s)
hits, _ = ds.semantic(qtxt, 5)
hid = {h["id"] for h in hits}
hk = [k for k, i in enumerate(ix["ids"]) if i in hid]
ax.scatter(P[hk, 0], P[hk, 1], s=160, facecolors="none", edgecolors="black", lw=1.6, label="top-5 results")
ax.scatter(*P[-1], marker="X", s=220, color="black", label=f'query: "{qtxt}"')
ax.legend(fontsize=7, loc="best", ncol=2); ax.set_xticks([]); ax.set_yticks([])
ax.set_title(f"Figure 8 · All {len(E)} chunk embeddings (384-d → 2-D with PCA), coloured by document", fontsize=10)
save(fig, "f8_vector_space")

rows = ds.evaluate(5)
(OUT / "eval.txt").write_text("\n".join(f"{r['method']}\t{r['Recall@5']:.3f}\t{r['MRR']:.3f}" for r in rows))
fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
x = np.arange(2); w = 0.26
for i, (r, c) in enumerate(zip(rows, [C["cyan"], C["blue"], C["green"]])):
    vals = [r["Recall@5"], r["MRR"]]
    b = ax.bar(x + (i - 1) * w, vals, w, color=c, label=r["method"])
    ax.bar_label(b, fmt="%.2f", fontsize=8)
ax.set_xticks(x, ["Recall@5", "MRR"]); ax.set_ylim(0, 1.12); ax.legend(fontsize=8, loc="lower right")
ax.set_title("Figure 9 · Retrieval quality on 12 test queries (measured on this system)", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
save(fig, "f9_evaluation")

lat = {}
import time
for name, fn in [("Keyword (BM25)", ds.keyword), ("Semantic (vector)", ds.semantic), ("Hybrid (RRF)", ds.hybrid)]:
    t0 = time.perf_counter()
    for qq, _ in ds.EVAL:
        fn(qq, 5)
    lat[name] = (time.perf_counter() - t0) / len(ds.EVAL) * 1000
h, _ = ds.hybrid(ds.EVAL[0][0], 20); ds.rerank(ds.EVAL[0][0], h, 5)
t0 = time.perf_counter()
for qq, _ in ds.EVAL[:6]:
    h, _ = ds.hybrid(qq, 20); ds.rerank(qq, h, 5)
lat["Hybrid + re-rank"] = (time.perf_counter() - t0) / 6 * 1000
(OUT / "latency.txt").write_text("\n".join(f"{k}\t{v:.0f}" for k, v in lat.items()) + f"\nchunks\t{len(E)}\nsources\t{len(srcs)}")
print(rows, lat)
