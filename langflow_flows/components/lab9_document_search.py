import hashlib
import math
import re
from collections import Counter
from pathlib import Path

from lfx.custom.custom_component.component import Component
from lfx.io import BoolInput, DropdownInput, HandleInput, IntInput, MessageTextInput, Output, StrInput
from lfx.schema.message import Message

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("the a an of and or to in on for is are was were be by with as at from that this it its into which can using use".split())


def _tokens(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


class DocumentSearch(Component):
    display_name = "Document Search (Vector DB)"
    description = ("Indexes PDF/MD/TXT/HTML documents into ChromaDB and searches them with semantic (vector), "
                   "keyword (BM25) or hybrid (Reciprocal Rank Fusion) retrieval.")
    icon = "search"
    name = "DocumentSearch"

    inputs = [
        MessageTextInput(name="query", display_name="Search query"),
        HandleInput(name="embedding", display_name="Embedding model", input_types=["Embeddings"]),
        HandleInput(name="uploaded", display_name="Uploaded file (optional)", input_types=["Message", "Data", "DataFrame"],
                    required=False, info="Connect a File component: then ONLY the uploaded file is searched."),
        DropdownInput(name="mode", display_name="Search method", options=["hybrid", "semantic", "keyword"], value="hybrid"),
        IntInput(name="top_k", display_name="Top K", value=5),
        StrInput(name="docs_dirs", display_name="Document folders (; separated)",
                 value=r"D:\GEN AI FINAL TERM LAB PRACTICAL\data\knowledge;D:\GEN AI FINAL TERM LAB PRACTICAL\data\articles"),
        StrInput(name="persist_dir", display_name="Vector DB folder",
                 value=r"D:\GEN AI FINAL TERM LAB PRACTICAL\outputs\langflow_docsearch", advanced=True),
        IntInput(name="chunk_size", display_name="Chunk size", value=600, advanced=True),
        IntInput(name="chunk_overlap", display_name="Chunk overlap", value=100, advanced=True),
        BoolInput(name="rebuild", display_name="Rebuild index", value=False),
    ]
    outputs = [Output(display_name="Search results (full, for the LLM)", name="results", method="search"),
               Output(display_name="Sources (short, for display)", name="sources", method="sources_short")]

    # ------------------------------------------------------------ loading + chunking
    def _read(self, f):
        s = f.suffix.lower()
        if s == ".pdf":
            from pypdf import PdfReader
            return [(f"p.{i + 1}", p.extract_text() or "") for i, p in enumerate(PdfReader(str(f)).pages)]
        if s in (".html", ".htm"):
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(f.read_text(encoding="utf-8"), "html.parser")
            body = soup.select_one("#mw-content-text, article, main") or soup
            return [("article", "\n\n".join(re.sub(r"\[\d+\]", "", p.get_text(" ", strip=True))
                                             for p in body.find_all("p") if len(p.get_text()) > 60))]
        if s in (".md", ".txt"):
            return [("text", f.read_text(encoding="utf-8", errors="ignore"))]
        return []

    def _split(self, text):
        parts = [p for p in re.split(r"(?<=[.!?])\s+|\n{2,}", re.sub(r"[ \t]+", " ", text)) if p.strip()]
        chunks, cur = [], ""
        for p in parts:
            if len(cur) + len(p) > self.chunk_size and cur:
                chunks.append(cur.strip())
                cur = cur[-self.chunk_overlap:]
            cur += " " + p
        return [c for c in chunks + [cur.strip()] if len(c) > 40]

    def _uploaded_text(self):
        u = getattr(self, "uploaded", None)
        if u is None:
            return ""
        if isinstance(u, list):
            return "\n\n".join(filter(None, (getattr(x, "text", None) or getattr(x, "get_text", lambda: str(x))() for x in u)))
        if hasattr(u, "to_string"):
            return u.to_string()
        return getattr(u, "text", None) or (u.get_text() if hasattr(u, "get_text") else str(u))

    def _collection(self):
        import chromadb
        from chromadb.config import Settings
        client = chromadb.PersistentClient(path=self.persist_dir, settings=Settings(anonymized_telemetry=False))
        up = self._uploaded_text().strip()
        if up:  # index the uploaded file into its own collection (one per file content)
            name = "upload_" + hashlib.md5(up.encode()).hexdigest()[:12]
            col = client.get_or_create_collection(name, embedding_function=None, metadata={"hnsw:space": "cosine"})
            if col.count() == 0:
                docs = self._split(up)
                for i in range(0, len(docs), 32):
                    col.add(ids=[f"{name}-{j}" for j in range(i, i + len(docs[i:i + 32]))], documents=docs[i:i + 32],
                            metadatas=[{"source": "uploaded file", "loc": f"chunk {j + 1}"} for j in range(i, i + len(docs[i:i + 32]))],
                            embeddings=self.embedding.embed_documents(docs[i:i + 32]))
            return col
        if self.rebuild:
            try:
                client.delete_collection("doc_search")
            except Exception:
                pass
        col = client.get_or_create_collection("doc_search", embedding_function=None, metadata={"hnsw:space": "cosine"})
        if col.count() == 0:
            ids, docs, metas = [], [], []
            for d in self.docs_dirs.split(";"):
                for f in sorted(Path(d.strip()).glob("*")):
                    for loc, text in self._read(f):
                        for j, c in enumerate(self._split(text)):
                            ids.append(hashlib.md5(f"{f.name}|{loc}|{j}".encode()).hexdigest())
                            docs.append(c)
                            metas.append({"source": f.name, "loc": loc})
            for i in range(0, len(docs), 32):
                col.add(ids=ids[i:i + 32], documents=docs[i:i + 32], metadatas=metas[i:i + 32],
                        embeddings=self.embedding.embed_documents(docs[i:i + 32]))
        return col

    # ------------------------------------------------------------ retrieval
    def _bm25(self, col, query, k):
        got = col.get(include=["documents", "metadatas"])
        toks = [_tokens(d) for d in got["documents"]]
        n, avg = len(toks), sum(map(len, toks)) / max(1, len(toks))
        df = Counter(w for t in toks for w in set(t))
        q = _tokens(query)
        scores = []
        for i, t in enumerate(toks):
            tf, norm = Counter(t), 1.5 * (0.25 + 0.75 * len(t) / avg)
            s = sum(math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) * tf[w] * 2.5 / (tf[w] + norm) for w in q if w in tf)
            scores.append((s, i))
        scores.sort(reverse=True)
        return [(got["ids"][i], got["documents"][i], got["metadatas"][i], s) for s, i in scores[:k] if s > 0]

    def _vector(self, col, query, k):
        r = col.query(query_embeddings=[self.embedding.embed_query(query)], n_results=min(k, col.count()),
                      include=["documents", "metadatas", "distances"])
        return [(i, d, m, 1 - dist) for i, d, m, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]


    def sources_short(self) -> Message:
        hits = getattr(self, "_hits", None) or self._run()
        lines = ["Retrieved from the vector database:"] + [
            f"[{n}] {m['source']} ({m['loc']}) · score {s:.3f} · \"{' '.join(d.split()[:14])}…\""
            for n, (_, d, m, s) in enumerate(hits, 1)]
        return Message(text="\n".join(lines))

    def search(self) -> Message:
        hits = getattr(self, "_hits", None) or self._run()
        blocks = [f"[{n}] {m['source']} ({m['loc']}) · score {s:.3f}\n{d}" for n, (_, d, m, s) in enumerate(hits, 1)]
        return Message(text="\n\n".join(blocks) if blocks else "No results.")

    def _run(self):
        col = self._collection()
        q, k = self.query, self.top_k
        if self.mode == "semantic":
            hits = self._vector(col, q, k)
        elif self.mode == "keyword":
            hits = self._bm25(col, q, k)
        else:  # hybrid: Reciprocal Rank Fusion of both rankings
            fused, info = {}, {}
            for ranking in (self._vector(col, q, 30), self._bm25(col, q, 30)):
                for rank, (i, d, m, _) in enumerate(ranking, 1):
                    fused[i] = fused.get(i, 0) + 1 / (60 + rank)
                    info[i] = (i, d, m)
            hits = [(*info[i], fused[i]) for i in sorted(fused, key=fused.get, reverse=True)[:k]]
        self.status = f"{col.count()} chunks indexed · {self.mode} · {len(hits)} results"
        self._hits = hits
        return hits
