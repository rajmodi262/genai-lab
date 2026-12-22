"""Lab 8 core: load documents -> chunk -> embed (MiniLM) -> ChromaDB -> retrieve -> grounded generation."""
import hashlib
import re
from pathlib import Path

import streamlit as st

from .env import DATA, OUTPUTS
from . import scraper

KNOWLEDGE = DATA / "knowledge"
DB_DIR = OUTPUTS / "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@st.cache_resource(show_spinner="Loading the embedding model (MiniLM-L6, 384-d)…")
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


def embed(texts):
    return embedder().encode(texts, normalize_embeddings=True, batch_size=32).tolist()


@st.cache_resource
def client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=str(DB_DIR), settings=Settings(anonymized_telemetry=False))


def collection(name="genai_lab"):
    return client().get_or_create_collection(name, embedding_function=None, metadata={"hnsw:space": "cosine"})


def read_file(path: Path) -> list[tuple[str, str]]:
    """Return [(location, text)] pages/sections for a PDF, TXT, MD or HTML file."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return [(f"p.{i + 1}", p.extract_text() or "") for i, p in enumerate(PdfReader(str(path)).pages)]
    if path.suffix.lower() in (".html", ".htm"):
        return [("article", scraper.parse(path.read_text(encoding="utf-8"))["text"])]
    return [("text", path.read_text(encoding="utf-8", errors="ignore"))]


def split(text: str, size: int, overlap: int) -> list[str]:
    """Recursive-ish splitter: pack paragraphs/sentences into ~size-character chunks with overlap."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    pieces = [s for s in re.split(r"(?<=[.!?])\s+|\n{2,}", text) if s.strip()]
    chunks, cur = [], ""
    for p in pieces:
        if len(cur) + len(p) > size and cur:
            chunks.append(cur.strip())
            cur = cur[-overlap:] if overlap else ""
        cur += " " + p
    if cur.strip():
        chunks.append(cur.strip())
    return [c for c in chunks if len(c) > 40]


def build_index(files: list[Path], size=700, overlap=120, progress=None) -> dict:
    col = collection()
    client().delete_collection(col.name)
    col = collection()
    ids, docs, metas = [], [], []
    for f in files:
        for loc, text in read_file(f):
            for j, c in enumerate(split(text, size, overlap)):
                ids.append(hashlib.md5(f"{f.name}{loc}{j}{c[:40]}".encode()).hexdigest())
                docs.append(c)
                metas.append({"source": f.name, "loc": loc, "chunk": j})
    for i in range(0, len(docs), 64):
        col.add(ids=ids[i:i + 64], documents=docs[i:i + 64], metadatas=metas[i:i + 64], embeddings=embed(docs[i:i + 64]))
        if progress:
            progress(min(1.0, (i + 64) / max(1, len(docs))))
    return {"files": len(files), "chunks": len(docs)}


def retrieve(query: str, k=4):
    col = collection()
    if col.count() == 0:
        return []
    r = col.query(query_embeddings=embed([query]), n_results=min(k, col.count()),
                  include=["documents", "metadatas", "distances"])
    return [{"text": d, **m, "score": 1 - dist} for d, m, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]


def build_prompt(question, hits):
    ctx = "\n\n".join(f"[{i}] (source: {h['source']} {h['loc']})\n{h['text']}" for i, h in enumerate(hits, 1))
    return ("You are a RAG assistant. Answer the question using ONLY the context below. Cite the sources you used "
            "as [1], [2], etc. If the context does not contain the answer, reply exactly: "
            "\"I could not find this in the knowledge base.\"\n\n"
            f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:")
