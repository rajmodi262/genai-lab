import hashlib
import re
from pathlib import Path

from lfx.custom.custom_component.component import Component
from lfx.io import BoolInput, HandleInput, IntInput, MessageTextInput, Output, StrInput
from lfx.schema.message import Message


class LocalChromaRetriever(Component):
    display_name = "Local Chroma Retriever"
    description = "Loads PDF/MD/TXT files, splits them, embeds with the connected model, stores in ChromaDB and retrieves top-k chunks."
    icon = "database"
    name = "LocalChromaRetriever"

    inputs = [
        MessageTextInput(name="search_query", display_name="Question"),
        HandleInput(name="embedding", display_name="Embedding model", input_types=["Embeddings"]),
        StrInput(name="knowledge_dir", display_name="Knowledge folder",
                 value=r"D:\GEN AI FINAL TERM LAB PRACTICAL\data\knowledge"),
        StrInput(name="persist_dir", display_name="Chroma folder",
                 value=r"D:\GEN AI FINAL TERM LAB PRACTICAL\outputs\langflow_chroma", advanced=True),
        IntInput(name="chunk_size", display_name="Chunk size (chars)", value=700),
        IntInput(name="chunk_overlap", display_name="Chunk overlap", value=120),
        IntInput(name="top_k", display_name="Top K", value=4),
        BoolInput(name="rebuild", display_name="Rebuild index", value=False),
    ]
    outputs = [Output(display_name="Retrieved context", name="context", method="retrieve")]

    def _docs(self):
        for f in sorted(Path(self.knowledge_dir).glob("*")):
            if f.suffix.lower() == ".pdf":
                from pypdf import PdfReader
                for i, p in enumerate(PdfReader(str(f)).pages):
                    yield f.name, f"p.{i + 1}", p.extract_text() or ""
            elif f.suffix.lower() in (".md", ".txt"):
                yield f.name, "text", f.read_text(encoding="utf-8", errors="ignore")

    def _split(self, text):
        parts = [s for s in re.split(r"(?<=[.!?])\s+|\n{2,}", re.sub(r"[ \t]+", " ", text)) if s.strip()]
        chunks, cur = [], ""
        for p in parts:
            if len(cur) + len(p) > self.chunk_size and cur:
                chunks.append(cur.strip())
                cur = cur[-self.chunk_overlap:]
            cur += " " + p
        if cur.strip():
            chunks.append(cur.strip())
        return [c for c in chunks if len(c) > 40]

    def retrieve(self) -> Message:
        import chromadb
        from chromadb.config import Settings

        client = chromadb.PersistentClient(path=self.persist_dir, settings=Settings(anonymized_telemetry=False))
        if self.rebuild:
            try:
                client.delete_collection("lab8")
            except Exception:
                pass
        col = client.get_or_create_collection("lab8", embedding_function=None, metadata={"hnsw:space": "cosine"})
        if col.count() == 0:
            ids, docs, metas = [], [], []
            for name, loc, text in self._docs():
                for j, c in enumerate(self._split(text)):
                    ids.append(hashlib.md5(f"{name}{loc}{j}".encode()).hexdigest())
                    docs.append(c)
                    metas.append({"source": name, "loc": loc})
            for i in range(0, len(docs), 32):
                col.add(ids=ids[i:i + 32], documents=docs[i:i + 32], metadatas=metas[i:i + 32],
                        embeddings=self.embedding.embed_documents(docs[i:i + 32]))
        q = self.embedding.embed_query(self.search_query)
        r = col.query(query_embeddings=[q], n_results=min(self.top_k, col.count()),
                      include=["documents", "metadatas", "distances"])
        blocks = [f"[{i}] ({m['source']} {m['loc']}, similarity {1 - d:.2f})\n{doc}"
                  for i, (doc, m, d) in enumerate(zip(r["documents"][0], r["metadatas"][0], r["distances"][0]), 1)]
        self.status = f"{col.count()} chunks indexed; retrieved {len(blocks)}"
        return Message(text="\n\n".join(blocks))
