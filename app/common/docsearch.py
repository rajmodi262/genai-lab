"""Lab 9 core: a document search engine on a vector database.

load -> chunk -> embed (MiniLM) -> ChromaDB (HNSW, cosine)  +  BM25 keyword index
search = semantic | keyword | hybrid (Reciprocal Rank Fusion) | + cross-encoder rerank
"""
import hashlib
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import streamlit as st

from .env import DATA
from . import rag

COLLECTION = "doc_search"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("the a an of and or to in on for is are was were be by with as at from that this it its into which can using use".split())


def corpus_files():
    return sorted(rag.KNOWLEDGE.glob("*")) + sorted((DATA / "articles").glob("*.html"))


def tokens(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


# ---------------------------------------------------------------- BM25 (implemented from scratch)
class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.toks = [tokens(d) for d in docs]
        self.len = np.array([len(t) for t in self.toks], dtype=float)
        self.avg = self.len.mean() if len(self.len) else 0
        self.tf = [Counter(t) for t in self.toks]
        df = Counter(w for t in self.toks for w in set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query):
        q = tokens(query)
        s = np.zeros(len(self.toks))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            s[i] = sum(self.idf.get(w, 0) * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in q if w in tf)
        return s


# ---------------------------------------------------------------- index
def build(files, size=600, overlap=100, progress=None):
    client = rag.client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.get_or_create_collection(COLLECTION, embedding_function=None, metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for f in files:
        kind = f.suffix.lower().lstrip(".")
        for loc, text in rag.read_file(Path(f)):
            for j, c in enumerate(rag.split(text, size, overlap)):
                ids.append(hashlib.md5(f"{f.name}|{loc}|{j}".encode()).hexdigest())
                docs.append(c)
                metas.append({"source": Path(f).name, "loc": loc, "type": kind, "chunk": j, "chars": len(c)})
    t0 = time.perf_counter()
    for i in range(0, len(docs), 64):
        col.add(ids=ids[i:i + 64], documents=docs[i:i + 64], metadatas=metas[i:i + 64],
                embeddings=rag.embed(docs[i:i + 64]))
        if progress:
            progress(min(1.0, (i + 64) / max(1, len(docs))))
    load_all.clear()
    return {"chunks": len(docs), "files": len(files), "seconds": time.perf_counter() - t0}


def collection():
    return rag.client().get_or_create_collection(COLLECTION, embedding_function=None, metadata={"hnsw:space": "cosine"})


@st.cache_resource(show_spinner="Loading the index into memory…")
def load_all(_n):
    """Everything in the collection + a BM25 index over it. `_n` (count) busts the cache after a rebuild."""
    got = collection().get(include=["documents", "metadatas", "embeddings"])
    return {"ids": got["ids"], "docs": got["documents"], "metas": got["metadatas"],
            "emb": np.array(got["embeddings"], dtype="float32"), "bm25": BM25(got["documents"])}


def index():
    return load_all(collection().count())


# ---------------------------------------------------------------- search modes
def _where(sources):
    return {"source": {"$in": list(sources)}} if sources else None


def semantic(query, k=5, sources=None):
    t0 = time.perf_counter()
    qv = rag.embed([query])
    r = collection().query(query_embeddings=qv, n_results=k, where=_where(sources),
                           include=["documents", "metadatas", "distances"])
    hits = [{"id": i, "text": d, **m, "score": 1 - dist} for i, d, m, dist in
            zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]
    return hits, time.perf_counter() - t0


def keyword(query, k=5, sources=None):
    t0 = time.perf_counter()
    ix = index()
    s = ix["bm25"].scores(query)
    if sources:
        s = np.where([m["source"] in sources for m in ix["metas"]], s, -1)
    order = np.argsort(-s)[:k]
    hits = [{"id": ix["ids"][i], "text": ix["docs"][i], **ix["metas"][i], "score": float(s[i])} for i in order if s[i] > 0]
    return hits, time.perf_counter() - t0


def hybrid(query, k=5, sources=None, alpha=0.5, pool=30, rrf_k=60):
    """Reciprocal Rank Fusion: score = alpha/(rrf_k + rank_sem) + (1-alpha)/(rrf_k + rank_kw)."""
    t0 = time.perf_counter()
    sem, _ = semantic(query, pool, sources)
    kw, _ = keyword(query, pool, sources)
    fused, info = {}, {}
    for rank, h in enumerate(sem, 1):
        fused[h["id"]] = fused.get(h["id"], 0) + alpha / (rrf_k + rank)
        info[h["id"]] = {**h, "sem_rank": rank}
    for rank, h in enumerate(kw, 1):
        fused[h["id"]] = fused.get(h["id"], 0) + (1 - alpha) / (rrf_k + rank)
        info.setdefault(h["id"], {**h})["kw_rank"] = rank
    top = sorted(fused, key=fused.get, reverse=True)[:k]
    return [{**info[i], "score": fused[i]} for i in top], time.perf_counter() - t0


@st.cache_resource(show_spinner="Loading the cross-encoder re-ranker…")
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER, device="cpu")


def rerank(query, hits, k=5):
    if not hits:
        return hits, 0.0
    t0 = time.perf_counter()
    scores = reranker().predict([(query, h["text"]) for h in hits])
    out = sorted(({**h, "first_stage": h["score"], "score": float(s)} for h, s in zip(hits, scores)),
                 key=lambda h: -h["score"])[:k]
    return out, time.perf_counter() - t0


def best_sentence(query, text):
    """Highlight: the sentence of a chunk most similar to the query."""
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text) if len(s) > 20] or [text]
    v = np.array(rag.embed([query] + sents))
    return sents[int(np.argmax(v[1:] @ v[0]))]


# ---------------------------------------------------------------- evaluation set (query -> source that should be found)
EVAL = [
    ("How many marks is LCA2 worth?", "college_faq.md"),
    ("objectives of the tool calling agent lab", "GenAI_Lab_Manual.pdf"),
    ("reparameterization trick sampling latent variable", "variational_autoencoder.html"),
    ("what is self-attention in neural networks", "transformer_model.html"),
    ("retrieval augmented generation reduces hallucination", "retrieval_augmented_generation.html"),
    ("few-shot and chain-of-thought prompting", "prompt_engineering.html"),
    ("denoising and sparse autoencoders", "autoencoder.html"),
    ("an agent that perceives its environment and takes actions", "ai_agent.html"),
    ("deepfakes and misuse of generated images", "generative_ai.html"),
    ("scaling laws and emergent abilities of language models", "large_language_model.html"),
    ("software used for the lab exam viva tips", "college_faq.md"),
    ("max-pooling and up-sampling layers", "GenAI_Lab_Manual.pdf"),
]


def evaluate(k=5):
    rows = []
    for mode, fn in [("Keyword (BM25)", keyword), ("Semantic (vector)", semantic), ("Hybrid (RRF)", hybrid)]:
        hits_at, rr = 0, 0.0
        for q, src in EVAL:
            res, _ = fn(q, k)
            ranks = [i for i, h in enumerate(res, 1) if h["source"] == src]
            hits_at += bool(ranks)
            rr += 1 / ranks[0] if ranks else 0
        rows.append({"method": mode, f"Recall@{k}": hits_at / len(EVAL), "MRR": rr / len(EVAL)})
    return rows
