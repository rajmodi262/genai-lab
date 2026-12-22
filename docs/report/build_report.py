"""Builds the Lab 9 project report PDF (ReportLab)."""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

HERE = Path(__file__).parent
FIG = HERE / "fig"
OUT = HERE.parent / "Lab9_Document_Search_System_Report.pdf"

F = "C:/Windows/Fonts/"
pdfmetrics.registerFont(TTFont("UI", F + "segoeui.ttf"))
pdfmetrics.registerFont(TTFont("UI-B", F + "segoeuib.ttf"))
pdfmetrics.registerFont(TTFont("UI-I", F + "segoeuii.ttf"))
pdfmetrics.registerFont(TTFont("Mono", F + "consola.ttf"))
pdfmetrics.registerFontFamily("UI", normal="UI", bold="UI-B", italic="UI-I", boldItalic="UI-B")

VIOLET, INK, GREY, LIGHT = colors.HexColor("#5b21b6"), colors.HexColor("#111827"), colors.HexColor("#4b5563"), colors.HexColor("#f5f3ff")
S = {
    "body": ParagraphStyle("body", fontName="UI", fontSize=10, leading=14.5, textColor=INK, spaceAfter=6),
    "h1": ParagraphStyle("h1", fontName="UI-B", fontSize=17, leading=22, textColor=VIOLET, spaceBefore=14, spaceAfter=10, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="UI-B", fontSize=12.5, leading=17, textColor=colors.HexColor("#312e81"), spaceBefore=10, spaceAfter=5, keepWithNext=1),
    "bul": ParagraphStyle("bul", fontName="UI", bulletFontName="UI", fontSize=10, leading=14, leftIndent=14, bulletIndent=3, spaceAfter=3, textColor=INK),
    "cap": ParagraphStyle("cap", fontName="UI-I", fontSize=8.5, leading=11, textColor=GREY, alignment=TA_CENTER, spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName="UI", fontSize=8.8, leading=11.5, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="UI-B", fontSize=8.8, leading=11.5, textColor=INK),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=8, leading=10.2, textColor=colors.HexColor("#1f2937")),
    "q": ParagraphStyle("q", fontName="UI-B", fontSize=9.8, leading=13.5, textColor=colors.HexColor("#312e81"), spaceBefore=5, keepWithNext=1),
    "a": ParagraphStyle("a", fontName="UI", fontSize=9.6, leading=13.5, textColor=INK, leftIndent=10, spaceAfter=4),
}

story = []
P = lambda t, s="body": story.append(Paragraph(t, S[s]))
H1 = lambda t: story.append(Paragraph(t, S["h1"]))
H2 = lambda t: story.append(Paragraph(t, S["h2"]))
def bullets(items):
    for t in items:
        story.append(Paragraph(t, S["bul"], bulletText="•"))
def fig(name, caption, width=17):
    from PIL import Image as PI
    w, h = PI.open(FIG / f"{name}.png").size
    story.append(KeepTogether([Image(str(FIG / f"{name}.png"), width=width * cm, height=width * cm * h / w),
                               Paragraph(caption, S["cap"])]))
def table(head, rows, widths, zebra=True):
    data = [[Paragraph(h, S["cellb"]) for h in head]] + [[Paragraph(str(c), S["cell"]) for c in r] for r in rows]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#ede9fe")), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d1d5db")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if zebra:
        st += [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fafafa")) for i in range(2, len(data), 2)]
    t.setStyle(TableStyle(st))
    story.append(t); story.append(Spacer(1, 8))
def code(text):
    t = Table([[Preformatted(text.strip("\n"), S["code"])]], colWidths=[17 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f3f4f6")), ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(t); story.append(Spacer(1, 8))
def note(text, color="#16a34a", fill="#f0fdf4"):
    t = Table([[Paragraph(text, S["body"])]], colWidths=[17 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(fill)), ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(color)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(t); story.append(Spacer(1, 8))

ev = [l.split("\t") for l in (FIG / "eval.txt").read_text().splitlines()]
lat = dict(l.split("\t") for l in (FIG / "latency.txt").read_text().splitlines())

# ====================================================================== cover
story += [Spacer(1, 3.2 * cm),
          Paragraph("GENERATIVE AI LABORATORY · ASSIGNMENT 9", ParagraphStyle("k", fontName="UI-B", fontSize=10, textColor=GREY, alignment=TA_CENTER)),
          Spacer(1, 10),
          Paragraph("Document Search System<br/>using Vector Databases", ParagraphStyle("t", fontName="UI-B", fontSize=30, leading=38, textColor=VIOLET, alignment=TA_CENTER)),
          Spacer(1, 12),
          Paragraph("Semantic, keyword and hybrid retrieval with re-ranking and Retrieval-Augmented Generation (RAG), running fully offline",
                    ParagraphStyle("s", fontName="UI-I", fontSize=12.5, leading=17, textColor=GREY, alignment=TA_CENTER)),
          Spacer(1, 1.2 * cm)]
fig("f1_architecture", "System overview", 16)
story += [Spacer(1, 1 * cm),
          Paragraph("Course: Generative Artificial Intelligence (AID4PE54A) · B.Tech CSE (AI &amp; DS)<br/>"
                    "Department of Computer Engineering and Technology (DCET), MIT World Peace University, Pune<br/>Batch 2023–2027",
                    ParagraphStyle("c", fontName="UI", fontSize=10, leading=15, textColor=INK, alignment=TA_CENTER)),
          PageBreak()]

# ====================================================================== contents
H1("Contents")
toc = ["1. Abstract", "2. Problem statement and objectives", "3. Core concepts", "4. System architecture and design",
       "5. Technology stack", "6. Implementation details", "7. Langflow implementation", "8. How to run and use the system",
       "9. Results and evaluation", "10. Demonstration script for the faculty", "11. Viva questions and answers (FAQ)",
       "12. Scope, applications and future work", "13. Limitations and responsible AI", "14. Conclusion", "15. References"]
bullets(toc)
story.append(PageBreak())

# ====================================================================== 1 abstract
H1("1. Abstract")
P("Organisations hold knowledge in PDFs, notes, manuals and web pages, but traditional keyword search only finds documents "
  "that contain the exact words typed by the user. This project implements a <b>document search system built on a vector "
  "database</b> that retrieves information by <b>meaning</b>. Documents are split into overlapping chunks, each chunk is "
  "converted into a 384-dimensional embedding by a Sentence-Transformer model, and the vectors are stored in <b>ChromaDB</b>, "
  "which indexes them with the HNSW approximate-nearest-neighbour algorithm.")
P("Four retrieval strategies are implemented and compared: semantic (vector) search, keyword search with a from-scratch "
  "<b>BM25</b> implementation, <b>hybrid</b> search using Reciprocal Rank Fusion, and hybrid search followed by a "
  "<b>cross-encoder re-ranker</b>. On top of retrieval, a <b>Retrieval-Augmented Generation (RAG)</b> stage passes the best "
  "chunks to a local large language model (Qwen2.5-3B through Ollama), which writes an answer grounded in the documents with "
  "numbered citations, and refuses when the answer is not in the documents.")
P(f"The system indexes {lat['chunks']} chunks from {lat['sources']} documents. On a 12-query test set, hybrid search achieved "
  f"<b>Recall@5 = {float(ev[2][1]):.2f}</b> and <b>MRR = {float(ev[2][2]):.3f}</b>, the best of the three first-stage methods. "
  "It is delivered in two forms: an interactive Streamlit application that explains every concept visually, and visual "
  "Langflow pipelines, including one where any file can be uploaded and queried. Everything runs <b>offline</b> on a laptop.")

# ====================================================================== 2 problem
H1("2. Problem statement and objectives")
P("<b>Problem statement:</b> Create a document search system using vector databases that, given a natural-language query, "
  "returns the most relevant passages from a collection of documents, and generates a grounded answer from them.")
H2("Objectives")
bullets(["To understand embeddings and how they represent the meaning of text as vectors.",
         "To study vector databases, similarity metrics and approximate-nearest-neighbour indexing (HNSW).",
         "To implement document loading, chunking, embedding and indexing into ChromaDB.",
         "To implement and compare semantic, keyword (BM25) and hybrid search, and improve ranking with a cross-encoder.",
         "To build a RAG pipeline that answers questions from the retrieved documents with citations.",
         "To evaluate retrieval quality quantitatively (Recall@k, MRR) and visualise the vector space.",
         "To build the same pipeline visually in Langflow, including live upload of new documents."])
H2("Expected outcome")
P("A working, offline search engine over the lab documents that finds relevant passages for paraphrased questions, "
  "explains its ranking, and produces cited answers. It should also be demonstrable both as an application and as a Langflow flow.")

# ====================================================================== 3 concepts

H1("3. Core concepts")
H2("3.1 Embeddings")
P("An <b>embedding</b> is a dense vector of real numbers that encodes the meaning of a piece of text. A neural encoder "
  "(here <i>all-MiniLM-L6-v2</i>, a distilled Sentence-BERT model) maps any sentence or paragraph to a fixed-length "
  "384-dimensional vector. The model is trained with contrastive learning so that texts with similar meanings produce "
  "vectors that point in similar directions. For example, “A kitten naps on the couch” and “The cat is sleeping on the sofa” "
  "get a high similarity even though they share almost no words.")
H2("3.2 Similarity metrics")
table(["Metric", "Formula", "Meaning"], [
    ["Cosine similarity", "cos(q, d) = (q · d) / (‖q‖ ‖d‖)", "Angle between vectors; 1 = same direction (used in this project)"],
    ["Dot product", "q · d = Σ q<sub>i</sub> d<sub>i</sub>", "Also grows with vector length"],
    ["Euclidean (L2)", "‖q − d‖", "Straight-line distance; smaller = closer"],
], [3.4, 5.6, 8])
P("Because the embeddings are normalised to unit length, cosine similarity, dot product and Euclidean distance all produce the same ranking.")
H2("3.3 Chunking")
P("Whole documents are too long to embed meaningfully: a single vector would average many topics together. Documents are "
  "therefore split into <b>chunks</b> of about 600 characters, packed sentence by sentence so sentences are not cut. "
  "Consecutive chunks <b>overlap</b> by about 100 characters, so information on a boundary appears in both chunks. Small "
  "chunks give precise matches but lose context. Large chunks keep context but dilute the embedding.")
fig("f3_chunking", "Figure 3 · Chunking with overlap")
H2("3.4 Vector databases")
P("A <b>vector database</b> stores, for each chunk, a unique id, its embedding, the original text and <b>metadata</b> "
  "(source file, page). It answers queries of the form “return the k vectors most similar to this query vector”, "
  "optionally with metadata filters. This project uses <b>ChromaDB</b> in persistent embedded mode, storing data on disk "
  "with no server and no internet.")
H2("3.5 Approximate nearest neighbour search: HNSW")
P("A <b>flat index</b> compares the query with every stored vector. It is exact but costs O(N), which is too slow for "
  "millions of vectors. <b>HNSW (Hierarchical Navigable Small World)</b> builds a multi-layer proximity graph. Upper layers "
  "contain few nodes with long-range links, and the bottom layer contains all nodes. A search starts at the top layer, "
  "greedily moves to the neighbour closest to the query, and descends a layer when no closer neighbour exists. This takes "
  "roughly O(log N) comparisons, with recall close to 100%.")
fig("f7_hnsw", "Figure 7 · HNSW layered graph and the greedy search path", 14)
H2("3.6 Keyword search: BM25")
P("BM25 is the classic ranking function of search engines. For a query term t in document d it rewards term frequency "
  "with saturation, rare terms (inverse document frequency) and shorter documents:")
code("score(d, q) = Σ_t  IDF(t) · f(t,d) · (k1 + 1) / ( f(t,d) + k1 · (1 − b + b · |d| / avgdl) )\n"
     "IDF(t)      = ln( 1 + (N − n_t + 0.5) / (n_t + 0.5) )          with k1 = 1.5, b = 0.75")
P("BM25 is excellent for exact names, codes and rare technical terms. It fails on paraphrases, for example “car” vs “automobile”.")
H2("3.7 Hybrid search with Reciprocal Rank Fusion (RRF)")
P("Semantic and keyword search fail in different situations, so their rankings are combined. RRF ignores raw scores, which "
  "are not comparable between the two methods, and fuses <b>ranks</b>:")
code("RRF(d) = α / (60 + rank_vector(d))  +  (1 − α) / (60 + rank_BM25(d))        α = 0.5 by default")
P("A document ranked highly by both methods rises to the top. The constant 60 reduces the dominance of the very first rank.")
H2("3.8 Re-ranking with a cross-encoder")
P("Embedding models are <b>bi-encoders</b>: the query and the document are encoded separately, which is fast but approximate. "
  "A <b>cross-encoder</b> (ms-marco-MiniLM-L6-v2) reads the query and a passage <i>together</i> and outputs a relevance score. "
  "It is more accurate but slower, so it re-scores only the top 20 candidates from hybrid search.")
H2("3.9 Retrieval-Augmented Generation (RAG)")
P("RAG (Lewis et al., 2020) combines retrieval with generation. The top-k chunks are inserted into the LLM prompt as context, "
  "together with the instruction to answer <b>only</b> from that context and to cite sources. The answer is therefore "
  "grounded in the documents, can be verified through its citations, and the knowledge can be updated by re-indexing instead "
  "of retraining. When nothing relevant is retrieved, the model is instructed to say so instead of guessing.")

# ====================================================================== 4 architecture

H1("4. System architecture and design")
fig("f1_architecture", "Figure 1 · System architecture: indexing pipeline (top) and query pipeline (bottom)")
H2("4.1 Indexing pipeline")
fig("f2_indexing", "Figure 2 · Indexing: from a document to records in the vector database")
table(["Step", "What happens", "Implementation"], [
    ["1. Load", "Read PDF pages, Markdown/TXT text, or the article body of saved HTML pages", "pypdf, BeautifulSoup"],
    ["2. Chunk", "Pack sentences into ~600-character chunks with ~100-character overlap", "rag.split()"],
    ["3. Embed", "Convert each chunk into a normalised 384-d vector, in batches of 64", "SentenceTransformer"],
    ["4. Store", "Write id, vector, text and metadata (source, page, type, length)", "ChromaDB collection (cosine, HNSW)"],
    ["5. Keyword index", "Tokenise, remove stop-words, compute document frequencies and lengths", "BM25 class (from scratch)"],
], [2.6, 9.4, 5])
H2("4.2 Query pipeline")
fig("f4_hybrid", "Figure 4 · Hybrid retrieval with RRF and cross-encoder re-ranking")
H2("4.3 RAG sequence")
fig("f5_rag_sequence", "Figure 5 · Message sequence of one RAG question")

# ====================================================================== 5 stack
H1("5. Technology stack")
table(["Layer", "Technology", "Why it was chosen"], [
    ["Language", "Python 3.10", "Standard for AI and data science"],
    ["Embedding model", "sentence-transformers/all-MiniLM-L6-v2 (384-d, 22M parameters)", "Fast on CPU, good quality, works offline"],
    ["Vector database", "ChromaDB 1.x (persistent, HNSW, cosine)", "Embedded with no server, metadata filters, open source"],
    ["Keyword search", "BM25 implemented from scratch with NumPy", "Shows the algorithm, no extra dependency"],
    ["Re-ranker", "cross-encoder/ms-marco-MiniLM-L6-v2", "Accurate final ordering of candidates"],
    ["LLM (generation)", "Qwen2.5-3B-Instruct via Ollama", "Runs locally on a 4 GB GPU; good instruction following"],
    ["Langflow embeddings", "nomic-embed-text via Ollama", "Native Langflow Ollama component"],
    ["Document parsing", "pypdf, BeautifulSoup4", "PDF and HTML text extraction"],
    ["User interface", "Streamlit + Plotly", "Interactive visual explanations and charts"],
    ["Visual pipelines", "Langflow 1.13 with custom Python components", "Drag-and-drop flow, playground, file upload"],
], [3.4, 6.6, 7])

# ====================================================================== 6 implementation

H1("6. Implementation details")
H2("6.1 Project structure")
code("""GEN AI FINAL TERM LAB PRACTICAL/
├── START_OFFLINE.bat              ← opens the lab hub (Streamlit) at localhost:8501
├── START_LANGFLOW.bat             ← opens Langflow at localhost:7860
├── app/
│   ├── pages/9_Document_Search.py ← visual page: concepts, index, search, RAG, evaluation
│   └── common/
│       ├── docsearch.py           ← search engine: build, BM25, semantic, hybrid, rerank, evaluate
│       └── rag.py                 ← loaders, chunker, embeddings, ChromaDB client, RAG prompt
├── langflow_flows/
│   ├── lab9_document_search_and_rag.json
│   ├── lab9b_upload_a_file_and_ask_(rag).json
│   └── components/lab9_document_search.py   ← custom Langflow component
├── data/knowledge/  data/articles/  data/samples/   ← documents to search
└── outputs/chroma_db/             ← the persisted vector database""")
H2("6.2 Building the index")
code("""col = client.get_or_create_collection("doc_search", embedding_function=None,
                                     metadata={"hnsw:space": "cosine"})
for f in files:
    for loc, text in read_file(f):                 # PDF page / article / text
        for j, chunk in enumerate(split(text, size=600, overlap=100)):
            ids.append(md5(f"{f.name}|{loc}|{j}")); docs.append(chunk)
            metas.append({"source": f.name, "loc": loc, "chunk": j})
col.add(ids=ids, documents=docs, metadatas=metas, embeddings=embed(docs))""")
H2("6.3 Semantic search with a metadata filter")
code("""r = col.query(query_embeddings=embed([query]), n_results=k,
              where={"source": {"$in": selected_sources}},      # optional filter
              include=["documents", "metadatas", "distances"])
score = 1 - distance                                             # cosine similarity""")
H2("6.4 Hybrid fusion (RRF)")
code("""sem = semantic(query, 30); kw = keyword(query, 30)
for rank, h in enumerate(sem, 1): fused[h.id] += alpha       / (60 + rank)
for rank, h in enumerate(kw, 1):  fused[h.id] += (1 - alpha) / (60 + rank)
top = sorted(fused, key=fused.get, reverse=True)[:k]""")
H2("6.5 RAG prompt")
code("""You are a RAG assistant. Answer the question using ONLY the context below.
Cite the sources you used as [1], [2], etc. If the context does not contain the
answer, reply exactly: "I could not find this in the knowledge base."

Context:
[1] (source: GenAI_Lab_Manual.pdf p.13) ...chunk text...
[2] (source: college_faq.md text) ...chunk text...

Question: How many marks is LCA2?
Answer:""")
H2("6.6 Key parameters")
table(["Parameter", "Value", "Effect"], [
    ["Chunk size / overlap", "600 / 100 characters", "Precision vs context; overlap protects boundary sentences"],
    ["Embedding dimension", "384", "Size of each vector"],
    ["Distance", "cosine (HNSW space)", "Ranking by meaning"],
    ["Top-k", "5 (search), 4–6 (RAG)", "How many chunks are returned or given to the LLM"],
    ["Hybrid α", "0.5", "Weight of vector vs keyword ranking"],
    ["RRF constant", "60", "Smooths rank contributions"],
    ["Re-rank pool", "top 20 hybrid results", "Candidates scored by the cross-encoder"],
    ["LLM temperature", "0.1", "Near-deterministic, factual answers"],
], [4, 4.4, 8.6])

# ====================================================================== 7 langflow

H1("7. Langflow implementation")
P("The same pipeline is built visually in Langflow so that every stage can be seen as a component on a canvas. A custom "
  "Python component, <b>Document Search (Vector DB)</b>, implements loading, chunking, ChromaDB indexing, BM25 and hybrid "
  "RRF. It has two outputs: a short sources list for display and the full chunks for the LLM.")
fig("f6_langflow", "Figure 6 · Langflow flow 'Lab 9b: Upload a File and Ask (RAG)'")
table(["Flow", "Purpose", "Input in Playground"], [
    ["Lab 9: Document Search and RAG", "Search the fixed document collection (lab manual, notes, 8 articles)", "Any search query or question"],
    ["Lab 9b: Upload a File and Ask (RAG)", "Upload any TXT / PDF / DOCX / MD file and ask questions about only that file", "Question about the uploaded file"],
], [5, 7.5, 4.5])
table(["Component", "Role"], [
    ["Read File", "Uploads the user's document and outputs its text"],
    ["Chat Input", "The user's question from the Playground"],
    ["Ollama Embeddings (nomic-embed-text)", "Turns chunks and the query into vectors"],
    ["Document Search (custom)", "Chunks and indexes into ChromaDB (one collection per file), then runs semantic, keyword or hybrid search"],
    ["Chat Output 1", "Shows the retrieved sources (retrieval step)"],
    ["Prompt Template", "Combines {results} and {question} with the grounding instructions"],
    ["Ollama (qwen2.5:3b)", "Generates the grounded answer"],
    ["Chat Output 2", "Shows the answer with citations (generation step)"],
], [5.5, 11.5])

# ====================================================================== 8 how to run
H1("8. How to run and use the system")
H2("8.1 Lab hub (visual application)")
bullets(["Double-click <b>START_OFFLINE.bat</b>. Ollama starts and the browser opens <b>http://localhost:8501</b>.",
         "Open <b>Document Search</b> from the sidebar or the Lab 9 card.",
         "<b>Tab 1 – Concepts:</b> type sentences to see embeddings, a similarity heatmap and a PCA map; move sliders for cosine, dot and Euclidean; adjust chunk size and overlap.",
         "<b>Tab 2 – Build the index:</b> select documents (or upload PDF/TXT/MD) and click <b>Build the vector index</b>.",
         "<b>Tab 3 – Search:</b> type a query, choose the method (semantic / keyword / hybrid / hybrid + re-rank), top-k, α and document filter. Toggle the side-by-side comparison.",
         "<b>Tab 4 – Ask (RAG):</b> ask a question; retrieved chunks appear on the right and the cited answer on the left.",
         "<b>Tab 5 – Vector space</b> (3-D plot), <b>Tab 6 – How the index works</b> (HNSW animation, benchmark, database comparison), <b>Tab 7 – Evaluation</b> (Recall@5, MRR)."])
H2("8.2 Langflow")
bullets(["Double-click <b>START_LANGFLOW.bat</b> and keep the black window open. Open <b>http://localhost:7860</b>, then <b>Starter Project</b>.",
         "Open <b>Lab 9b</b>. In the <b>Read File</b> box, remove the old file (✕) and upload the new document.",
         "Click <b>Playground</b> and ask. Reply 1 = sources, Reply 2 = cited answer.",
         "Ask something that is not in the document to show grounding: the system says it cannot find it."])
note("<b>Tip:</b> the first question after uploading a file takes longer, because the file is being chunked, embedded and "
     "indexed. Later questions take about 5 seconds. Scanned (image-only) PDFs contain no text and cannot be searched without OCR.",
     "#d97706", "#fffbeb")

# ====================================================================== 9 results

H1("9. Results and evaluation")
H2("9.1 Index statistics")
table(["Metric", "Value"], [["Documents indexed", lat["sources"]], ["Chunks / vectors", lat["chunks"]],
                            ["Embedding dimension", "384"], ["Index build time (CPU)", "≈ 25 seconds"]], [8, 9])
H2("9.2 Retrieval quality")
P("A test set of 12 queries was created. Each query has one document that should be retrieved, and many are deliberately "
  "paraphrased. <b>Recall@5</b> is the fraction of queries whose correct document appears in the top 5. <b>MRR</b> (mean "
  "reciprocal rank) averages 1/rank of the first correct result, so finding it at rank 1 scores 1.0.")
fig("f9_evaluation", "Figure 9 · Recall@5 and MRR per method (measured)", 13)
table(["Method", "Recall@5", "MRR"], [[m, f"{float(r):.2f}", f"{float(mr):.3f}"] for m, r, mr in ev], [8, 4.5, 4.5])
P("All methods found the correct document within the top 5 for every query. <b>Hybrid search ranked it highest</b> "
  "(MRR 0.958): keyword matching helps queries with exact technical terms, and vector matching helps paraphrased ones.")
H2("9.3 Latency (average per query, CPU)")
table(["Method", "Time (ms)"], [[k, f"{float(v):.0f}"] for k, v in lat.items() if k not in ("chunks", "sources")], [8, 9])
H2("9.4 Vector space")
fig("f8_vector_space", "Figure 8 · Every chunk in the database, projected from 384-d to 2-D. Chunks from the same document cluster together, "
    "and the circled points are the top-5 results for the query.", 15)
H2("9.5 Sample RAG outputs (from the running system)")
table(["Question", "System answer", "Observation"], [
    ["How many marks is LCA2 and which assignments does it cover?", "LCA2 covers assignments 4, 5 and 6, and it is worth 5 marks.", "Correct, from the lab manual and notes"],
    ["What are the objectives of Lab 8? (uploaded PDF)", "To understand the Langflow framework, study its tools and components, and implement a RAG Agent.", "Correct, cited the PDF"],
    ["Who introduced the VAE and in which year? (uploaded TXT)", "Diederik Kingma and Max Welling, in 2013.", "Correct"],
    ["What is the monthly mess fee? (uploaded hostel rules)", "The monthly mess fee is Rs. 4,200.", "Correct"],
    ["What is the capital of Australia? (not in documents)", "The uploaded file does not contain this.", "Refuses instead of hallucinating"],
], [5.3, 7.2, 4.5])

# ====================================================================== 10 demo
H1("10. Demonstration script for the faculty")
table(["#", "Show", "Say"], [
    ["1", "Lab hub → Document Search → architecture diagrams", "Indexing happens once; searching happens on every query."],
    ["2", "Tab 1 – Concepts: cat/kitten sentences and the similarity heatmap", "Embeddings capture meaning, not words."],
    ["3", "Tab 1 – Concepts: cosine slider", "The vector database compares the angle between vectors."],
    ["4", "Tab 2 – Build the index: charts and the 'peek inside' table", "Each record is an id, a 384-d vector, the text and metadata."],
    ["5", "Tab 3 – Search with comparison ON: 'how can a model create new pictures from random noise'", "Keyword search misses paraphrases; semantic and hybrid find them."],
    ["6", "Tab 3 – Hybrid + re-rank, and the document filter", "Fusion plus a cross-encoder gives the best ordering; metadata filters narrow the search."],
    ["7", "Tab 4 – Ask (RAG): LCA2 marks, then an out-of-scope question", "Answers are grounded and cited; it refuses when the answer is not there."],
    ["8", "Tab 5 – Vector space (3-D)", "Documents form clusters; the query lands near its answers."],
    ["9", "Tab 6 – HNSW animation and benchmark", "Approximate search scales to millions of vectors."],
    ["10", "Tab 7 – Evaluation", "Hybrid has the best MRR."],
    ["11", "Langflow → Lab 9b: upload a new file and ask", "Any document can be searched live: upload, index, retrieve, answer."],
], [0.8, 8.4, 7.8])

# ====================================================================== 11 FAQ

H1("11. Viva questions and answers (FAQ)")
FAQ = [
    ("Basics", [
        ("What is a document search system?", "A system that, given a query, returns the most relevant documents or passages from a collection, ranked by relevance."),
        ("What is semantic search?", "Search by meaning: the query and the documents are converted to embeddings and compared by vector similarity, so paraphrases and synonyms match."),
        ("What is an embedding?", "A dense numeric vector (here 384 numbers) produced by a neural encoder that represents the meaning of a text; similar meanings give nearby vectors."),
        ("Which embedding model did you use and why?", "all-MiniLM-L6-v2: 384-d, about 22M parameters, fast on CPU, strong on semantic similarity benchmarks, and it runs offline. Langflow uses nomic-embed-text through Ollama."),
        ("What is a vector database?", "A database that stores vectors with their text and metadata and answers nearest-neighbour queries efficiently using ANN indexes. Examples: ChromaDB, FAISS, Pinecone, Weaviate, Milvus, Qdrant, pgvector."),
        ("Why ChromaDB?", "Open source, embedded (no server), persists to disk, supports metadata filtering and HNSW cosine search, and integrates easily with Python and LangChain/Langflow."),
    ]),
    ("Similarity and indexing", [
        ("Cosine similarity vs Euclidean distance?", "Cosine measures the angle (direction) and ignores length; Euclidean measures straight-line distance. With normalised vectors they give the same ranking."),
        ("What is ANN and why is it needed?", "Approximate Nearest Neighbour search trades a tiny amount of accuracy for a huge speed-up: about log N comparisons instead of N. This is essential for millions of vectors."),
        ("Explain HNSW.", "A multi-layer proximity graph. The search starts at a sparse top layer, greedily moves toward the query, and drops to denser layers until it reaches the nearest neighbours at layer 0."),
        ("Other index types?", "Flat (exact), IVF (cluster then search nearby clusters), PQ (compress vectors), IVF-PQ, DiskANN."),
        ("What is metadata filtering?", "Restricting the search by stored fields, for example source or page, using a where clause. It is applied together with vector similarity."),
    ]),
    ("Chunking and retrieval", [
        ("Why split documents into chunks?", "Embedding models have input limits, and one vector for a whole document mixes many topics. Chunks give focused vectors and precise retrieval."),
        ("Why use chunk overlap?", "So sentences near a boundary appear complete in at least one chunk and context is not lost."),
        ("How do you choose the chunk size?", "Trade-off: small chunks are precise but lack context; large chunks keep context but dilute meaning. 300–1000 characters is typical; it is tuned with evaluation."),
        ("What is BM25?", "A probabilistic keyword ranking function using term frequency with saturation (k1), inverse document frequency, and document-length normalisation (b)."),
        ("Why hybrid search?", "Semantic search misses exact codes and names; keyword search misses paraphrases. Fusing both is more robust, and here it gave the best MRR."),
        ("What is Reciprocal Rank Fusion?", "A fusion method that adds 1/(60 + rank) from each ranking. It uses ranks, so the different score scales of BM25 and cosine don't matter."),
        ("Bi-encoder vs cross-encoder?", "A bi-encoder embeds the query and the document separately (fast, used for retrieval). A cross-encoder reads them together (accurate, slow, used for re-ranking the top candidates)."),
    ]),
    ("RAG and LLM", [
        ("What is RAG?", "Retrieval-Augmented Generation: retrieve relevant chunks, put them in the prompt, and let the LLM generate an answer grounded in them."),
        ("Why use retrieval with an LLM?", "To give access to private or recent data, reduce hallucinations, enable citations, and update knowledge without retraining."),
        ("How does your system avoid hallucination?", "A low temperature (0.1), a strict instruction to use only the context, a required refusal phrase when the answer is missing, and visible sources that can be checked."),
        ("RAG vs fine-tuning?", "RAG adds knowledge at query time and is cheap to update. Fine-tuning changes the model's weights and is better for style or task behaviour. They can be combined."),
        ("Which LLM is used and why?", "Qwen2.5-3B-Instruct through Ollama. It is small enough to run locally on a 4 GB GPU, follows instructions well, and is free and offline."),
        ("What is the difference between retrieval and generation?", "Retrieval finds existing text by similarity. Generation writes new text conditioned on that text and the question."),
    ]),
    ("Evaluation and engineering", [
        ("How did you evaluate the system?", f"With 12 labelled test queries: Recall@5 and MRR for each method. Hybrid scored Recall@5 {float(ev[2][1]):.2f} and MRR {float(ev[2][2]):.3f}."),
        ("What is MRR?", "Mean Reciprocal Rank: the average of 1/rank of the first correct result. It rewards putting the right answer first."),
        ("How would you evaluate RAG answers?", "Faithfulness (is the answer supported by the context?), answer relevance, context precision and recall, for example with RAGAS or an LLM-as-judge plus human review."),
        ("How does it scale to millions of documents?", "Batch embedding on a GPU, a server-mode or distributed vector DB (Milvus, Qdrant, Pinecone), sharding, quantisation (PQ), caching, and incremental indexing."),
        ("How is a new document added?", "Upload it: it is chunked, embedded and added to the collection. There is no retraining; in Langflow Lab 9b each uploaded file gets its own collection automatically."),
        ("Does it work offline?", "Yes. All models (MiniLM, the cross-encoder, Qwen2.5 and nomic-embed through Ollama) and ChromaDB run locally once downloaded."),
    ]),
]
for group, qa in FAQ:
    H2(group)
    for q, a in qa:
        story.append(KeepTogether([Paragraph("Q. " + q, S["q"]), Paragraph(a, S["a"])]))

# ====================================================================== 12 scope

H1("12. Scope, applications and future work")
H2("12.1 Scope of the project")
bullets(["Semantic, keyword, hybrid and re-ranked retrieval over PDF, TXT, MD, HTML and (in Langflow) DOCX files.",
         "Grounded question answering with citations (RAG) using a local LLM.",
         "Live upload and querying of new documents with no retraining.",
         "Visual teaching of every concept and quantitative evaluation.",
         "Fully offline operation on a standard laptop, which keeps data private."])
H2("12.2 Real-world applications")
table(["Domain", "Application"], [
    ["Education", "Search lecture notes, manuals and question papers; course chatbots"],
    ["Enterprise", "Internal knowledge-base search over HR policies, SOPs and wikis"],
    ["Customer support", "Answer tickets from product manuals and FAQs with citations"],
    ["Legal", "Find relevant clauses and precedents across contracts and judgements"],
    ["Healthcare", "Search clinical guidelines and research papers (with expert verification)"],
    ["Research", "Literature search across thousands of papers by concept, not keyword"],
    ["E-commerce", "Semantic product search: 'shoes for running in rain'"],
    ["Software", "Code and documentation search for developers"],
], [4, 13])
H2("12.3 Future enhancements")
bullets(["OCR (Tesseract) for scanned PDFs and images; table and figure extraction.",
         "Multilingual embeddings so Hindi or Marathi questions can search English documents.",
         "Semantic chunking by headings and topics instead of a fixed size.",
         "Query rewriting and multi-query expansion; HyDE (hypothetical document embeddings).",
         "Conversation memory for follow-up questions; agentic RAG that decides when to search.",
         "Automatic RAG evaluation (RAGAS), user feedback loops and learning to rank.",
         "Scaling to a server-mode vector database with authentication and role-based document access.",
         "Multimodal search with CLIP embeddings for images and slides."])

# ====================================================================== 13 limitations
H1("13. Limitations and responsible AI")
bullets(["<b>Embedding quality:</b> small models can miss subtle or domain-specific meaning; better models cost more compute.",
         "<b>Exact matches:</b> pure vector search can miss IDs, codes and rare names; hybrid search mitigates this.",
         "<b>Chunking errors:</b> an answer split across chunks may be retrieved only partially.",
         "<b>Small LLM:</b> the 3B model may occasionally misspell names or phrase answers imperfectly; the cited sources remain correct and verifiable.",
         "<b>Approximate search:</b> HNSW can very occasionally miss the true nearest neighbour.",
         "<b>Scanned PDFs</b> are unsupported without OCR."])
note("<b>Responsible use:</b> answers should be verified against the cited sources, especially in medical, legal or financial "
     "settings. Documents may contain personal data, so the system runs locally and sends nothing to the internet. Access to "
     "sensitive documents should be controlled, and users should know that answers are AI-generated.")

# ====================================================================== 14/15
H1("14. Conclusion")
P("A complete document search system was built on a vector database. Documents are chunked, embedded and indexed in ChromaDB "
  "with HNSW, then searched semantically, by BM25 keywords, by a hybrid of both with Reciprocal Rank Fusion, and re-ranked "
  "with a cross-encoder. Hybrid retrieval gave the best ranking quality (MRR 0.958). A RAG layer turned retrieval into "
  "trustworthy, cited answers that refuse out-of-scope questions. The system runs entirely offline, explains each concept "
  "visually, and is also available as Langflow pipelines in which any new document can be uploaded and queried live. "
  "This demonstrates how vector databases make generative AI factual, current and verifiable.")
H1("15. References")
bullets(["Vaswani et al., “Attention Is All You Need”, NeurIPS 2017.",
         "Reimers &amp; Gurevych, “Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks”, EMNLP 2019.",
         "Malkov &amp; Yashunin, “Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs”, IEEE TPAMI 2018.",
         "Robertson &amp; Zaragoza, “The Probabilistic Relevance Framework: BM25 and Beyond”, 2009.",
         "Cormack, Clarke &amp; Büttcher, “Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods”, SIGIR 2009.",
         "Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks”, NeurIPS 2020.",
         "Nogueira &amp; Cho, “Passage Re-ranking with BERT”, 2019.",
         "Documentation: ChromaDB (docs.trychroma.com), Sentence-Transformers (sbert.net), Langflow (docs.langflow.org), Ollama (ollama.com)."])


def on_page(c, doc):
    if doc.page == 1:
        return
    c.saveState()
    c.setFont("UI", 8); c.setFillColor(GREY)
    c.drawString(2 * cm, 1.2 * cm, "Generative AI Lab · Assignment 9 · Document Search System using Vector Databases")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    c.setStrokeColor(colors.HexColor("#ddd6fe")); c.setLineWidth(1.2)
    c.line(2 * cm, A4[1] - 1.3 * cm, A4[0] - 2 * cm, A4[1] - 1.3 * cm)
    c.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.9 * cm,
                        title="Document Search System using Vector Databases", author="Generative AI Lab")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print("wrote", OUT)
