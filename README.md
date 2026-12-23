<h1 align="center">Generative AI Laboratory</h1>
<p align="center"><b>Nine GenAI labs in one Streamlit app, made to run without the internet.</b></p>
<p align="center">
<img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white">
<img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white">
<img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E">
<img alt="Ollama" src="https://img.shields.io/badge/Ollama-local%20LLM-000000">
</p>

![Home page](docs/images/01-home.jpg)


MIT-WPU · DCET · Generative Artificial Intelligence (AID4PE54A) · Batch 2023–2027

After the downloads below, everything runs with **no internet**: the datasets, trained models, Hugging Face Transformers, the local LLM (Ollama), the vector database (ChromaDB) and Langflow.

## ▶ How to start (for the demo)

| What | Double-click | Opens |
|---|---|---|
| All 9 labs (offline) | `START_OFFLINE.bat` | http://localhost:8501 |
| Labs 4 & 5 with real Hugging Face Spaces / IBM watsonx (online) | `START_ONLINE.bat` | http://localhost:8501 |
| Langflow flows for Labs 6, 7, 8 | `START_LANGFLOW.bat` | http://localhost:7860 |

The sidebar of every page shows **Offline mode**, whether the internet is reachable, and whether Ollama is running.

## Labs

| # | Lab | Implementation | Interactive page |
|---|---|---|---|
| 1 | Autoencoder on MNIST | `labs/lab1_autoencoder/lab1_autoencoder.ipynb` (Keras, executed with outputs) | Reconstruct · Generate · Interpolate · Latent space |
| 2 | VAE on MNIST + Fashion-MNIST | `labs/lab2_vae/lab2_vae.ipynb` (custom `train_step`, KL + BCE) | Latent explorer · Manifold · Sample N(0, I) |
| 3 | Hugging Face NLP subtasks | `app/pages/3_HuggingFace_NLP.py`, `app/common/hf.py` | Sentiment, NER, zero-shot, summarization, QA, translation, fill-mask, generation |
| 4 | GenAI apps (HF Spaces) | `app/pages/4_GenAI_Applications.py` | Synthetic data, code generation, depth estimation, summarization, video processing |
| 5 | Prompt engineering (IBM watsonx) | `app/pages/5_Prompt_Engineering.py`, `app/common/watsonx.py` | Prompt Lab: Freeform/Structured, 11 exercises, parameter comparison, tokens, log; watsonx tab (online) |
| 6 | LLM interface + tool-calling agent | `app/common/tools.py`, `langflow_flows/lab6_*.json` | Agent with 7 tools + trace; plain LLM chat for comparison |
| 7 | Scrape & summarize agent | `labs/lab7_scraper_agent/scrape_summarize_agent.py`, `app/common/scraper.py` | Pipeline + agent mode + topic check of every summary sentence |
| 8 | RAG agent | `app/common/rag.py`, `langflow_flows/lab8_*.json` | Build index · Ask with citations · Vector-space plot |
| 9 | Document search with vector DBs (+ RAG) | `app/common/docsearch.py`, `langflow_flows/lab9_document_search_and_rag.json` | Visual concepts (embeddings, similarity, chunking, HNSW) · semantic / BM25 / hybrid / re-rank search · RAG answers · 3-D vector space · Recall@5 & MRR evaluation |

## Models used (downloaded once, then local)

* **LLM:** `qwen2.5:3b` (Ollama). **Code LLM:** `qwen2.5-coder:1.5b`. **Langflow embeddings:** `nomic-embed-text`.
* **Hugging Face:** DistilBERT-SST2, BERT-NER, DeBERTa-v3 zero-shot, DistilBART-CNN, DistilBERT-SQuAD, MarianMT en→hi/fr/de, DistilGPT-2, Depth-Anything-V2-Small, YOLOS-tiny, VideoMAE-Kinetics, all-MiniLM-L6-v2.

## Re-creating on another machine (needs internet once)

```
python setup/download_data.py        # MNIST, Fashion-MNIST, articles, sample media
python setup/download_models.py      # Hugging Face models
python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')"   # re-ranker for Lab 9
ollama pull qwen2.5:3b && ollama pull qwen2.5-coder:1.5b && ollama pull nomic-embed-text
python setup/build_notebooks.py      # then run the two notebooks to train Labs 1-2
```

Install the Python libraries first with `pip install -r requirements.txt`.

## A closer look

| Document search (Lab 9) | Digits made by the VAE (Lab 2) |
|---|---|
| ![Document search](docs/images/03-document-search.jpg) | ![VAE digits](outputs/lab2_mnist_manifold.png) |

```mermaid
flowchart LR
  U["You"] --> S["Streamlit app"]
  S --> K["Labs 1-2<br/>Keras models"]
  S --> H["Labs 3-4<br/>Hugging Face"]
  S --> O["Labs 5-7<br/>Ollama"]
  S --> R["Labs 8-9<br/>document search"]
  R --> C[("ChromaDB")]
  R --> O
```

## Data used by the search labs

```mermaid
erDiagram
  DOCUMENT ||--|{ CHUNK : "split into"
  CHUNK ||--|| EMBEDDING : "turned into"
  QUESTION }o--o{ CHUNK : "finds the closest"
  QUESTION ||--|| ANSWER : "answered with citations"
  EMBEDDING { float vector "384 values" }
```

## Good to know

- The college lab manual is not in this repository. Put your own PDFs in `data/knowledge`.
- Labs 5 to 8 need Ollama running.
- `employees.csv` holds sample data.
- Lab 9 opens with the method "Hybrid + re-rank". Without the re-ranker model it shows an error; choose "Hybrid" or download the model as shown above.
- The check in Lab 7 compares topics. It finds sentences that do not belong to the article, but not a sentence that says the opposite.

## How good is the search?

| Method | 12 questions with the words of the documents: MRR | 12 reworded questions: MRR | Reworded: right file first |
|---|---|---|---|
| Keyword (BM25, written from scratch) | 0.944 | 0.417 | 25% |
| Meaning (MiniLM) | 0.875 | **0.799** | **75%** |
| Hybrid | **0.958** | 0.565 | 42% |

Both sets are small. They show that the winner depends on how people ask.
