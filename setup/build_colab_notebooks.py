"""Builds Google-Colab-ready notebooks for all 8 labs into colab_notebooks/.

Every notebook runs on Colab (installs its own packages, Ollama + LLM, downloads data)
and also locally. Labs 1-2 reuse the already-executed notebooks (outputs kept).
"""
import copy
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "colab_notebooks"
OUT.mkdir(exist_ok=True)
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

HEADER = """# Lab {n}: {title}
**MIT-WPU · DCET · Generative Artificial Intelligence (AID4PE54A)** · Mapped COs: {cos}

**Problem statement:** {problem}

> **Run on Google Colab:** *Runtime → Change runtime type → **T4 GPU***, then *Runtime → Run all*.
> The first cell installs everything it needs. The notebook also runs locally in Jupyter."""

OLLAMA_SETUP = r'''# ---- Local LLM via Ollama (installs on Colab automatically; uses the running server locally) ----
import sys, os, time, json, subprocess, shutil, requests
IN_COLAB = "google.colab" in sys.modules
OLLAMA = "http://127.0.0.1:11434"
LLM = "qwen2.5:3b"

def ollama_up():
    try:
        return requests.get(f"{OLLAMA}/api/tags", timeout=2).ok
    except Exception:
        return False

if IN_COLAB and not shutil.which("ollama"):
    !sudo apt-get -qq install -y zstd pciutils > /dev/null
    !curl -fsSL https://ollama.com/install.sh | sh > /dev/null
if not ollama_up():
    subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(30):
        if ollama_up(): break
        time.sleep(1)
for m in MODELS_TO_PULL:
    if m not in [x["name"] for x in requests.get(f"{OLLAMA}/api/tags").json()["models"]]:
        print("pulling", m, "..."); subprocess.run(["ollama", "pull", m], check=True, capture_output=True)
print("Ollama ready:", [x["name"] for x in requests.get(f"{OLLAMA}/api/tags").json()["models"]])

def chat(messages, model=LLM, tools=None, fmt=None, **options):
    body = {"model": model, "messages": messages, "stream": False, "options": options}
    if tools: body["tools"] = tools
    if fmt: body["format"] = fmt
    return requests.post(f"{OLLAMA}/api/chat", json=body, timeout=600).json()

def ask(prompt, model=LLM, system=None, **options):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    return chat(msgs, model=model, **options)["message"]["content"]'''


def nb(n, title, cos, problem, cells, fname):
    book = nbf.v4.new_notebook()
    book.cells = [md(HEADER.format(n=n, title=title, cos=cos, problem=problem))] + cells
    book.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                     "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}
    nbf.write(book, OUT / fname)
    print("wrote", fname)


# ============================================================ Labs 1 & 2: reuse executed notebooks
DATA_PATCH = '''DATA, MODELS, OUT = ROOT / "data", ROOT / "models", ROOT / "outputs"
for _p in (DATA, MODELS, OUT): _p.mkdir(exist_ok=True)
for _n, _loader in [("mnist", keras.datasets.mnist), ("fashion_mnist", keras.datasets.fashion_mnist)]:
    if not (DATA / f"{_n}.npz").exists():  # first run on Colab: download the dataset once
        (_a, _b), (_c, _d) = _loader.load_data()
        np.savez_compressed(DATA / f"{_n}.npz", x_train=_a, y_train=_b, x_test=_c, y_test=_d)'''
for src, fname, n in [("labs/lab1_autoencoder/lab1_autoencoder.ipynb", "Lab1_Autoencoder_MNIST.ipynb", 1),
                      ("labs/lab2_vae/lab2_vae.ipynb", "Lab2_VAE_MNIST_FashionMNIST.ipynb", 2)]:
    book = nbf.read(ROOT / src, 4)
    for c in book.cells:
        if c.cell_type == "code" and "COMMON" not in c.source and 'DATA, MODELS, OUT = ROOT / "data"' in c.source:
            c.source = c.source.replace('DATA, MODELS, OUT = ROOT / "data", ROOT / "models", ROOT / "outputs"\n'
                                        'MODELS.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)', DATA_PATCH)
    book.cells.insert(1, md("> **Run on Google Colab:** *Runtime → Change runtime type → **T4 GPU***, then *Run all*. "
                            "MNIST / Fashion-MNIST download automatically on the first run. Outputs below are from a completed run."))
    book.metadata.update({"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
    nbf.write(book, OUT / fname)
    print("wrote", fname)

# ============================================================ Lab 3: Hugging Face NLP
nb(3, "NLP Subtasks with Hugging Face Transformer Models", "CO2, CO4",
   "Implement an application to demonstrate NLP subtasks using Hugging Face Transformer models.", [
    md("## Theory\n* **Hugging Face Hub:** hosts models, datasets and **Spaces** (demo apps).\n"
       "* **Transformer:** self-attention architecture. Encoder (BERT), decoder (GPT) or encoder-decoder (BART, T5, Marian).\n"
       "* **pipeline(task, model):** tokenizer → model → post-processing in one call.\n\n"
       "| Task | Pipeline / API | Model |\n|---|---|---|\n"
       "| Sentiment | text-classification | distilbert-sst-2 |\n| NER | token-classification | dslim/bert-base-NER |\n"
       "| Zero-shot | zero-shot-classification | DeBERTa-v3 NLI |\n| Summarization | seq2seq generate | distilbart-cnn-12-6 |\n"
       "| Question answering | start/end logits | distilbert-squad |\n| Translation | MarianMT | opus-mt-en-hi/fr/de |\n"
       "| Fill-mask | fill-mask | distilbert-base-uncased |\n| Text generation | text-generation | distilgpt2 |"),
    code('''import sys
if "google.colab" in sys.modules:
    !pip -q install -U transformers sentencepiece sacremoses gradio
import torch, pandas as pd, matplotlib.pyplot as plt
from transformers import (pipeline, AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForQuestionAnswering)
DEV = 0 if torch.cuda.is_available() else -1
print("device:", "GPU" if DEV == 0 else "CPU")'''),
    md("## 1 · Sentiment analysis (text-classification pipeline)"),
    code('''clf = pipeline("text-classification", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english", device=DEV)
texts = ["The Generative AI lab was absolutely fantastic!", "The projector kept failing and the room was too hot.",
         "The VAE images are a bit blurry but still impressive."]
df = pd.DataFrame([{"text": t, **r} for t, r in zip(texts, clf(texts))]); df'''),
    md("## 2 · Named entity recognition (token-classification)"),
    code('''ner = pipeline("token-classification", model="dslim/bert-base-NER", aggregation_strategy="first", device=DEV)
text = "Sundar Pichai met students of MIT World Peace University in Pune to discuss how Google and Hugging Face shape AI research in India."
ents = ner(text)
from IPython.display import HTML
col = {"PER": "#f472b6", "ORG": "#60a5fa", "LOC": "#34d399", "MISC": "#fbbf24"}
html, last = "", 0
for e in ents:
    html += text[last:e["start"]] + f'<mark style="background:{col[e["entity_group"]]};padding:2px 4px;border-radius:4px">{text[e["start"]:e["end"]]} <b>{e["entity_group"]}</b></mark>'
    last = e["end"]
display(HTML("<p style='font-size:16px;line-height:2'>" + html + text[last:] + "</p>"))
pd.DataFrame(ents)[["word", "entity_group", "score"]]'''),
    md("## 3 · Zero-shot classification"),
    code('''zs = pipeline("zero-shot-classification", model="MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33", device=DEV)
r = zs("The new phone has an amazing camera but the battery drains within four hours.",
       candidate_labels=["technology", "sports", "politics", "product review", "complaint", "food"], multi_label=True)
plt.figure(figsize=(7, 3)); plt.barh(r["labels"][::-1], r["scores"][::-1], color="#06b6d4"); plt.xlim(0, 1)
plt.title("Zero-shot label scores"); plt.tight_layout(); plt.show()'''),
    md("## 4 · Abstractive summarization (encoder-decoder + beam search)"),
    code('''def seq2seq(name):
    tok = AutoTokenizer.from_pretrained(name); m = AutoModelForSeq2SeqLM.from_pretrained(name).eval()
    return tok, m.to("cuda" if DEV == 0 else "cpu")
article = ("Generative artificial intelligence is a subfield of artificial intelligence that uses generative models to produce "
           "text, images, videos, or other forms of data. These models learn the underlying patterns and structures of their "
           "training data and use them to produce new data based on the input, which often comes in the form of natural language "
           "prompts. Improvements in transformer-based deep neural networks, particularly large language models, enabled an AI "
           "boom of generative AI systems in the early 2020s. Generative AI has uses across software development, healthcare, "
           "finance, entertainment, customer service, marketing, art and product design. However, concerns have been raised about "
           "misuse such as cybercrime, deepfakes used to deceive people, and the mass replacement of human jobs.")
tok, m = seq2seq("sshleifer/distilbart-cnn-12-6")
ids = tok(article, return_tensors="pt", truncation=True, max_length=1024).to(m.device)
summary = tok.decode(m.generate(**ids, max_length=110, min_length=30, num_beams=4, no_repeat_ngram_size=3)[0], skip_special_tokens=True)
print("SUMMARY:", summary); print(f"compression: {len(summary.split())}/{len(article.split())} words")'''),
    md("## 5 · Extractive question answering"),
    code('''import torch
qtok = AutoTokenizer.from_pretrained("distilbert/distilbert-base-cased-distilled-squad")
qm = AutoModelForQuestionAnswering.from_pretrained("distilbert/distilbert-base-cased-distilled-squad").eval()
def answer(q, ctx):
    enc = qtok(q, ctx, return_tensors="pt", truncation="only_second", max_length=384, return_offsets_mapping=True)
    off = enc.pop("offset_mapping")[0]; sid = enc.sequence_ids(0)
    with torch.no_grad(): o = qm(**enc)
    mask = torch.tensor([i != 1 for i in sid])
    s, e = o.start_logits[0].masked_fill(mask, -1e9), o.end_logits[0].masked_fill(mask, -1e9)
    si = int(s.argmax()); ei = int(e[si:si + 30].argmax()) + si
    return ctx[int(off[si][0]):int(off[ei][1])]
ctx = ("MIT World Peace University is located in Pune, Maharashtra. The Generative AI course AID4PE54A is a 4-credit "
       "program elective. The prerequisite for the course is Deep Learning.")
for q in ["Where is MIT World Peace University?", "What is the prerequisite?", "How many credits is the course?"]:
    print(f"Q: {q}\\nA: {answer(q, ctx)}\\n")'''),
    md("## 6 · Translation (MarianMT)"),
    code('''src = "Generative AI can create new images, text and music."
for lang, name in [("Hindi", "Helsinki-NLP/opus-mt-en-hi"), ("French", "Helsinki-NLP/opus-mt-en-fr"), ("German", "Helsinki-NLP/opus-mt-en-de")]:
    t, mm = seq2seq(name)
    out = t.decode(mm.generate(**t(src, return_tensors="pt").to(mm.device), num_beams=4)[0], skip_special_tokens=True)
    print(f"{lang:7s}: {out}")'''),
    md("## 7 · Fill-mask (masked language modelling)"),
    code('''fm = pipeline("fill-mask", model="distilbert/distilbert-base-uncased", device=DEV)
r = fm("Generative models can [MASK] realistic images from noise.", top_k=6)
plt.figure(figsize=(6, 2.8)); plt.barh([x["token_str"] for x in r][::-1], [x["score"] for x in r][::-1], color="#a855f7")
plt.title("Top predictions for [MASK]"); plt.tight_layout(); plt.show()'''),
    md("## 8 · Text generation (decoder-only GPT-2)"),
    code('''gen = pipeline("text-generation", model="distilbert/distilgpt2", device=DEV)
for r in gen("In the future, artificial intelligence will", max_new_tokens=40, do_sample=True, temperature=0.8,
             top_p=0.95, num_return_sequences=2, repetition_penalty=1.3, pad_token_id=gen.tokenizer.eos_token_id):
    print("•", r["generated_text"], "\\n")'''),
    md("## 9 · Interactive UI (Gradio): user input → chosen NLP task\nOn Colab this cell prints a public link. Open it to use the app."),
    code('''try:
    import gradio as gr
except ImportError:
    gr = None
TASKS = {"Sentiment": lambda t: clf(t)[0], "Named entities": lambda t: [(e["word"], e["entity_group"]) for e in ner(t)],
         "Summarize": lambda t: tok.decode(m.generate(**tok(t, return_tensors="pt", truncation=True).to(m.device), max_length=100, num_beams=4)[0], skip_special_tokens=True),
         "Fill-mask ([MASK])": lambda t: [x["token_str"] for x in fm(t)]}
demo = gr and gr.Interface(fn=lambda task, text: str(TASKS[task](text)), inputs=[gr.Dropdown(list(TASKS), value="Sentiment"), gr.Textbox(lines=4)],
                    outputs="text", title="Lab 3 · Hugging Face NLP")
if demo and "google.colab" in sys.modules: demo.launch(share=True, debug=False)
else: print("Gradio UI is defined above. On Colab this cell opens a public link to the app.")'''),
    md("## Result and conclusion\nEight NLP subtasks were demonstrated with pretrained Hugging Face Transformers, through `pipeline()` and through the "
       "lower-level model classes, and a Gradio interface was built for interactive use.\n\n"
       "**FAQs.** *What is Hugging Face?* A platform (Hub, Spaces) and libraries (transformers, datasets). · *What is a Transformer?* An attention-based "
       "sequence model. · *What is a pipeline?* tokenize → model → post-process in one call. · *What is the Hub?* A versioned repository of models and datasets. "
       "· *What are Spaces for?* Hosting interactive ML demos."),
], "Lab3_HuggingFace_NLP.ipynb")

# ============================================================ Lab 4: GenAI applications
nb(4, "Study of GenAI Applications from Hugging Face Spaces", "CO1, CO2, CO4",
   "Study various Generative AI applications from Hugging Face Spaces.", [
    md("| Category | Reference Space | Model used here | Architecture |\n|---|---|---|---|\n"
       "| Synthetic data | mostlyai/synthetic-sdk-demo | Qwen2.5-3B (JSON-constrained) | decoder-only Transformer |\n"
       "| Code generation | Qwen/Qwen2.5-Coder-demo | Qwen2.5-Coder-1.5B | decoder-only Transformer (code) |\n"
       "| Depth estimation | depth-anything/Depth-Anything-V2 | Depth-Anything-V2-Small | DINOv2 ViT + DPT head |\n"
       "| Text summarization | sshleifer/distilbart-cnn-12-6 | DistilBART-CNN | encoder-decoder Transformer |\n"
       "| Video processing | MCG-NJU/VideoMAE | VideoMAE-Kinetics + YOLOS-tiny | spatio-temporal ViT + ViT detector |"),
    code('''import sys
MODELS_TO_PULL = ["qwen2.5:3b", "qwen2.5-coder:1.5b"]
if "google.colab" in sys.modules:
    !pip -q install -U transformers opencv-python-headless av gradio_client
'''),
    code(OLLAMA_SETUP),
    code('''import torch, numpy as np, pandas as pd, matplotlib.pyplot as plt, urllib.request
from PIL import Image
from transformers import pipeline
DEV = 0 if torch.cuda.is_available() else -1
def fetch(url, name):
    if not os.path.exists(name):
        urllib.request.urlretrieve(url, name)
    return name
img_path = fetch("http://images.cocodataset.org/val2017/000000000139.jpg", "room.jpg")
vid_path = fetch("https://huggingface.co/datasets/nateraw/kinetics-mini/resolve/main/val/archery/-Qz25rXdMjE_000014_000024.mp4", "video.mp4")'''),
    md("## 1 · Synthetic data generation\n**Input:** schema + domain · **Output:** realistic fictional table · **Uses:** privacy-safe training data, testing, class balancing"),
    code('''schema = {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {
    "patient_id": {"type": "string"}, "age": {"type": "integer"}, "gender": {"type": "string"}, "diagnosis": {"type": "string"},
    "days_admitted": {"type": "integer"}, "bill_inr": {"type": "number"}}, "required": ["patient_id", "age", "gender", "diagnosis", "days_admitted", "bill_inr"]}}}, "required": ["rows"]}
r = chat([{"role": "user", "content": "Generate 10 diverse, realistic but FICTIONAL hospital admission records in Pune. Return JSON {\\"rows\\": [...]}"}],
         fmt=schema, temperature=0.9)
synth = pd.DataFrame(json.loads(r["message"]["content"])["rows"]); display(synth); synth.describe().round(1)'''),
    md("## 2 · Code generation\n**Input:** task in English · **Output:** runnable code · **Uses:** copilots, boilerplate, tests"),
    code('''print(ask("Write a Python function that checks whether a string is a palindrome ignoring spaces and case, with 3 test cases.",
          model="qwen2.5-coder:1.5b", temperature=0.2))'''),
    md("## 3 · Depth estimation\n**Input:** one RGB photo · **Output:** per-pixel relative depth · **Uses:** robotics, AR, portrait blur, 3-D reconstruction"),
    code('''depth = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=DEV)
img = Image.open(img_path).convert("RGB"); out = depth(img)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].imshow(img); ax[0].set_title("Input image"); ax[0].axis("off")
ax[1].imshow(np.array(out["depth"]), cmap="inferno"); ax[1].set_title("Predicted depth (bright = near)"); ax[1].axis("off")
plt.tight_layout(); plt.show()'''),
    md("## 4 · Text summarization\n**Input:** long article · **Output:** short summary · **Uses:** news digests, meeting minutes, reports"),
    code('''from bs4 import BeautifulSoup
html = requests.get("https://en.wikipedia.org/wiki/Generative_artificial_intelligence", headers={"User-Agent": "Mozilla/5.0 GenAI-Lab"}).text
paras = [p.get_text(" ", strip=True) for p in BeautifulSoup(html, "html.parser").select("#mw-content-text p") if len(p.get_text()) > 100]
text = " ".join(paras)[:3500]
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
st_ = AutoTokenizer.from_pretrained("sshleifer/distilbart-cnn-12-6"); sm = AutoModelForSeq2SeqLM.from_pretrained("sshleifer/distilbart-cnn-12-6")
s = st_.decode(sm.generate(**st_(text, return_tensors="pt", truncation=True, max_length=1024), max_length=140, min_length=40, num_beams=4)[0], skip_special_tokens=True)
print("DistilBART:", s, "\\n"); print("Qwen2.5 LLM:", ask("Summarize in 4 sentences:\\n\\n" + text, temperature=0.3))'''),
    md("## 5 · Video processing\n**Input:** short MP4 · **Output:** recognised action + per-frame object detection · **Uses:** CCTV, sports, moderation"),
    code('''import cv2
from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification
cap = cv2.VideoCapture(vid_path); frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
proc = VideoMAEImageProcessor.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics")
vm = VideoMAEForVideoClassification.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics").eval()
idx = np.linspace(0, len(frames) - 1, 16).astype(int)
with torch.no_grad(): p = vm(**proc([frames[i] for i in idx], return_tensors="pt")).logits.softmax(-1)[0]
top = p.topk(5); print("Top-5 actions:")
for s_, i in zip(top.values, top.indices): print(f"  {vm.config.id2label[int(i)]:30s} {float(s_):.1%}")
det = pipeline("object-detection", model="hustvl/yolos-tiny", device=DEV)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, i in zip(ax, np.linspace(0, len(frames) - 1, 3).astype(int)):
    a.imshow(frames[i]); a.axis("off"); a.set_title(f"frame {i}")
    for o in det(Image.fromarray(frames[i]), threshold=0.6):
        b = o["box"]; a.add_patch(plt.Rectangle((b["xmin"], b["ymin"]), b["xmax"] - b["xmin"], b["ymax"] - b["ymin"], fill=False, color="cyan", lw=2))
        a.text(b["xmin"], b["ymin"] - 4, f'{o["label"]} {o["score"]:.0%}', color="cyan", fontsize=9)
plt.tight_layout(); plt.show()'''),
    md("## 6 · Calling a live Hugging Face Space from Python (online)"),
    code('''try:
    from gradio_client import Client
    c = Client("depth-anything/Depth-Anything-V2")
    print("Connected to the live Space. Its API:"); c.view_api(print_info=True)
except Exception as e:
    print("Live Space not reachable right now:", type(e).__name__, str(e)[:200])'''),
    md("## Result and conclusion\nFive GenAI application categories were run, and their input, output, architecture and real-time uses were recorded. "
       "Different tasks need different architectures: decoder-only LLMs for generation, encoder-decoders for summarization, "
       "ViT + dense heads for depth, and spatio-temporal Transformers for video.\n\n**FAQs.** *What is a Space?* A hosted Gradio or Streamlit demo on the Hub. "
       "· *What is synthetic data?* Artificial data with the statistics of real data but no real individuals. · *How does summarization differ from generation?* "
       "It is conditioned on a source and must be faithful and shorter. · *How do you choose an application?* Task fit, size and latency, licence, accuracy, privacy and cost."),
], "Lab4_GenAI_Applications.ipynb")

# ============================================================ Lab 5: prompt engineering
EX = [
    ("Text generation (zero-shot)", "Write a short, friendly email to students announcing that the Generative AI lab exam is on Friday at 10 AM in Lab 302. Ask them to bring the lab manual.", {}),
    ("One-shot prompting", "Convert the product name into a catchy tagline.\n\nProduct: Solar power bank\nTagline: Charge your world with sunshine, anywhere you go.\n\nProduct: Noise-cancelling headphones\nTagline:", {"stop": ["\n"]}),
    ("Few-shot classification", "Classify each message as Billing, Technical, Delivery or Other.\n\nMessage: I was charged twice.\nClass: Billing\n\nMessage: The app crashes on settings.\nClass: Technical\n\nMessage: Parcel stuck in Mumbai for 5 days.\nClass: Delivery\n\nMessage: The screen flickers after the update.\nClass:", {"greedy": True, "num_predict": 5}),
    ("Summarization", "Summarize this meeting in 3 bullet points with action items.\nAsha: Dataset cleaning is 80% done, two more days.\nRohan: VAE images look blurry; I'll try a larger latent size.\nMeera: Client demo next Wednesday, UI must be ready by Monday.\nAsha: I'll help Meera with the UI after cleaning.\n\nSummary:", {}),
    ("Information extraction", "Extract name, company, order_id, product, issue, phone as JSON.\n\nEmail: Hello, this is Priya Sharma from Infosys. Our order #ORD-55821 for 20 Dell Latitude laptops arrived with 3 damaged units. Please call me at 98765 43210.\n\nJSON:", {"greedy": True}),
    ("RAG-style grounded QA", "Answer ONLY from the document; else say \"Not in the document.\"\n\nDocument: The library is open 8 AM-10 PM on weekdays and 9 AM-5 PM on Saturdays, closed Sundays. Students may borrow 4 books for 14 days. Late fee: Rs. 5 per book per day.\n\nQuestion: How much do I pay if I return 2 books 3 days late?\nAnswer:", {"greedy": True}),
    ("Compare two texts", "Compare in a markdown table (price, battery, weight, best for) and recommend one for a student who travels.\nLaptop A: Rs. 62,000, 8-hour battery, 1.9 kg, RTX 3050.\nLaptop B: Rs. 58,000, 15-hour battery, 1.2 kg, integrated graphics.", {}),
    ("Search", "Which passage best answers the query? Reply with its number and a one-line reason.\nQuery: how to reduce overfitting\n[1] Learning rate controls step size.\n[2] Dropout randomly disables neurons, acting as regularisation.\n[3] GPUs accelerate matrix multiplication.\n[4] Tokenizers split text into subwords.", {"greedy": True}),
    ("Sentiment classification", "Classify the sentiment as Positive, Negative or Mixed with a one-line reason.\nReview: The food was delicious and the staff kind, but we waited 45 minutes for a table.\nSentiment:", {"greedy": True}),
    ("Chain-of-thought reasoning", "A lab has 4 rows of 9 computers. 7 are under repair and 3 new ones were added. How many students can work at once? Let's think step by step.", {"greedy": True}),
    ("Parameter tuning (creativity)", "Write a four-line poem about a robot learning to paint.", {"temperature": 1.2}),
]
nb(5, "Prompt Engineering with IBM watsonx.ai", "CO2, CO4, CO5",
   "Use IBM Watson AI for prompt engineering: text generation, RAG, summarization, extraction, comparison, search and classification.", [
    md("## Theory\n* **Token:** a sub-word unit. Models are limited and billed by tokens.\n* **Zero / one / few-shot:** 0, 1 or k worked examples in the prompt.\n"
       "* **Parameters:** decoding (greedy/sampling), temperature, top-k, top-p, random seed, repetition penalty, max/min new tokens, stop sequences.\n"
       "* **RAG:** retrieve relevant text and put it in the prompt so answers are grounded.\n\n"
       "This notebook runs the **same 11 exercises** on **IBM watsonx.ai** (if you enter an API key and project ID), "
       "otherwise on a local open model through Ollama."),
    code('MODELS_TO_PULL = ["qwen2.5:3b"]'),
    code(OLLAMA_SETUP),
    md("### Optional: connect to IBM watsonx.ai\nGet an API key at cloud.ibm.com → *Manage → Access (IAM) → API keys*, and the **project ID** from your watsonx sandbox project → *Manage → General*. Leave both blank to use the local model."),
    code('''from getpass import getpass
WX_KEY = os.environ.get("WATSONX_APIKEY") or (getpass("IBM Cloud API key (Enter to skip): ") if IN_COLAB else "")
WX_PROJECT = os.environ.get("WATSONX_PROJECT_ID") or (input("watsonx project ID (Enter to skip): ") if IN_COLAB and WX_KEY else "")
WX_URL, WX_MODEL = "https://us-south.ml.cloud.ibm.com", "ibm/granite-3-3-8b-instruct"
USE_WX = bool(WX_KEY and WX_PROJECT)
if USE_WX:
    WX_TOKEN = requests.post("https://iam.cloud.ibm.com/identity/token", data={"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": WX_KEY}).json()["access_token"]
print("Backend:", f"IBM watsonx.ai ({WX_MODEL})" if USE_WX else f"local Ollama ({LLM})")

def generate(prompt, greedy=False, temperature=0.7, top_p=0.9, top_k=50, num_predict=300, stop=None, seed=42, rep=1.1):
    t0 = time.time()
    if USE_WX:
        params = {"decoding_method": "greedy" if greedy else "sample", "max_new_tokens": num_predict, "min_new_tokens": 1,
                  "repetition_penalty": rep, **({} if greedy else {"temperature": temperature, "top_p": top_p, "top_k": top_k, "random_seed": seed}),
                  **({"stop_sequences": stop} if stop else {})}
        r = requests.post(f"{WX_URL}/ml/v1/text/generation?version=2024-05-01", headers={"Authorization": f"Bearer {WX_TOKEN}"},
                          json={"model_id": WX_MODEL, "input": prompt, "parameters": params, "project_id": WX_PROJECT}).json()["results"][0]
        return r["generated_text"].strip(), r["input_token_count"], r["generated_token_count"], time.time() - t0
    o = {"seed": seed, "repeat_penalty": rep, "num_predict": num_predict, **({"temperature": 0, "top_k": 1} if greedy else {"temperature": temperature, "top_p": top_p, "top_k": top_k}),
         **({"stop": stop} if stop else {})}
    r = chat([{"role": "user", "content": prompt}], **o)
    return r["message"]["content"].strip(), r.get("prompt_eval_count"), r.get("eval_count"), time.time() - t0'''),
    md("## The 11 exercises"),
    code(f'''EXERCISES = {EX!r}
log = []
for i, (name, prompt, p) in enumerate(EXERCISES, 1):
    out, tin, tout, sec = generate(prompt, **p)
    log.append({{"#": i, "exercise": name, "params": p or "default sampling", "input_tokens": tin, "output_tokens": tout, "seconds": round(sec, 1)}})
    print(f"\\n{{'=' * 90}}\\nExercise {{i}}: {{name}}   params={{p or 'default'}}\\n{{'-' * 90}}\\nPROMPT:\\n{{prompt}}\\n\\nOUTPUT:\\n{{out}}")'''),
    code('''import pandas as pd; pd.DataFrame(log)'''),
    md("## Parameter study: same prompt, different settings"),
    code('''P = "Write a one-sentence slogan for an AI-powered college library."
rows = []
for label, kw in [("greedy", {"greedy": True}), ("T=0.3", {"temperature": 0.3}), ("T=0.7", {"temperature": 0.7}), ("T=1.5", {"temperature": 1.5}),
                  ("top_k=1", {"temperature": 1, "top_k": 1}), ("top_k=100", {"temperature": 1, "top_k": 100}), ("max 12 tokens", {"num_predict": 12})]:
    rows.append({"setting": label, "output": generate(P, **kw)[0]})
pd.set_option("display.max_colwidth", 200); pd.DataFrame(rows)'''),
    md("## Tokens: how text is split"),
    code('''from transformers import AutoTokenizer
tk = AutoTokenizer.from_pretrained("distilbert/distilgpt2")
s = "Tokenization splits unbelievably long words like antidisestablishmentarianism into pieces."
print(tk.tokenize(s)); print(len(tk.tokenize(s)), "tokens for", len(s.split()), "words")'''),
    md("## Result and conclusion\nPrompt design (instructions, examples, format cues) and decoding parameters strongly control output quality. "
       "Greedy decoding suits extraction and classification. Higher temperature and top-k give more creative but less consistent text. "
       "Few-shot examples teach format in context. Grounding the prompt in a document (RAG) reduces hallucination.\n\n"
       "**FAQs.** Token · one-shot · prompt engineering · parameters that affect output · RAG · *Why evaluate outputs?* LLMs can hallucinate, show bias or break the required format."),
], "Lab5_Prompt_Engineering_watsonx.ipynb")

# ============================================================ Lab 6: tool-calling agent
nb(6, "Simple LLM Interface and a Basic Tool-Calling Agent", "CO2, CO4",
   "Experiment with a simple LLM interface and create a basic tool-calling agent.", [
    md("## Block diagram\n```\nUser ─► LLM (brain) ─► tool call {name, args} ─► Python tool ─► observation ─► LLM ─► … ─► final answer\n```\n"
       "**Components:** LLM · tools (functions + JSON schemas) · system instructions · memory (message history) · orchestration loop."),
    code('MODELS_TO_PULL = ["qwen2.5:3b"]'),
    code(OLLAMA_SETUP),
    md("## Part A · Plain LLM interface (no tools)"),
    code('''for q in ["What is 17.5% of 48,250 plus the square root of 1764?", "What is today's date?"]:
    print("Q:", q); print("A:", ask(q, temperature=0), "\\n")'''),
    md("## Part B · Define tools"),
    code('''import ast, math, operator, datetime as dt
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}
FN = {"sqrt": math.sqrt, "log": math.log, "sin": math.sin, "cos": math.cos, "pi": math.pi}
def _ev(n):
    if isinstance(n, ast.Constant): return n.value
    if isinstance(n, ast.BinOp): return OPS[type(n.op)](_ev(n.left), _ev(n.right))
    if isinstance(n, ast.UnaryOp): return OPS[type(n.op)](_ev(n.operand))
    if isinstance(n, ast.Name): return FN[n.id]
    if isinstance(n, ast.Call): return FN[n.func.id](*[_ev(a) for a in n.args])
    raise ValueError("unsupported")
def calculator(expression): return {"result": _ev(ast.parse(expression.replace("^", "**"), mode="eval").body)}
def get_datetime(): n = dt.datetime.now(dt.timezone(dt.timedelta(hours=5.5))); return {"date": n.strftime("%A, %d %B %Y"), "time": n.strftime("%I:%M %p IST")}
U = {"km": 1000, "kilometer": 1000, "m": 1, "meter": 1, "cm": .01, "mile": 1609.344, "ft": .3048, "foot": .3048, "feet": .3048,
     "kg": 1, "kilogram": 1, "g": .001, "gram": .001, "lb": .4536, "pound": .4536}
def unit_converter(value, from_unit, to_unit):
    f, t = from_unit.lower().strip().rstrip("s"), to_unit.lower().strip().rstrip("s")
    f, t = ("celsiu" if f.startswith("c") else f), ("celsiu" if t.startswith("c") else t)
    if f[0] in "cf" and t[0] in "cf" and len(f) <= 10:
        return {"result": round(value * 9 / 5 + 32 if f[0] == "c" else (value - 32) * 5 / 9, 3)}
    return {"result": round(value * U[f] / U[t], 4)}
NOTES = []
def save_note(title, content): NOTES.append({"title": title, "content": content}); return {"saved": True, "total": len(NOTES)}
TOOLS = {"calculator": calculator, "get_datetime": get_datetime, "unit_converter": unit_converter, "save_note": save_note}
def F(name, desc, props, req): return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}}
SCHEMAS = [F("calculator", "Evaluate a math expression. For percentages write x*p/100.", {"expression": {"type": "string"}}, ["expression"]),
           F("get_datetime", "Current date and time in India.", {}, []),
           F("unit_converter", "Convert units: km, m, cm, mile, ft, kg, g, lb, celsius, fahrenheit.", {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}}, ["value", "from_unit", "to_unit"]),
           F("save_note", "Save a note.", {"title": {"type": "string"}, "content": {"type": "string"}}, ["title", "content"])]
print("Tools:", list(TOOLS))'''),
    md("## Part C · The agent loop"),
    code('''SYSTEM = "You are a lab assistant agent. ALWAYS use tools for arithmetic, dates, conversions and notes. Then answer briefly."
def agent(question, max_steps=5):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    print(f"🧑 {question}")
    for step in range(1, max_steps + 1):
        m = chat(msgs, tools=SCHEMAS, temperature=0)["message"]
        if not m.get("tool_calls"):
            print(f"🤖 {m['content']}\\n"); return m["content"]
        msgs.append(m)
        for c in m["tool_calls"]:
            name, args = c["function"]["name"], c["function"]["arguments"]
            try:
                res = TOOLS[name](**args)
            except Exception as e:
                res = {"error": str(e)}
            print(f"   step {step} 🔧 {name}({args}) → {res}")
            msgs.append({"role": "tool", "content": json.dumps(res), "tool_name": name})
for q in ["What is 17.5% of 48,250 plus the square root of 1764?", "What is today's date?",
          "Convert 98.6 fahrenheit to celsius and 5 miles to km.", "Save a note titled Viva saying 'Revise KL divergence and RAG'."]:
    agent(q)'''),
    md("## Langflow version\nThe same agent is built visually in Langflow: **Chat Input → Tool Calling Agent (Ollama model + Lab tools) → Chat Output**. "
       "Import `langflow_flows/lab6_tool_calling_agent.json` into Langflow.\n\n## Result and conclusion\nWithout tools the LLM guesses dates and arithmetic. "
       "With tool calling it returns structured calls, the program executes them, and the answers become exact.\n\n"
       "**FAQs.** *Agentic AI:* goal-directed systems that plan, act with tools and observe results. · *Tool calling:* the LLM emits JSON function calls. "
       "· *Langflow:* a visual builder for wiring LLMs, tools and memory."),
], "Lab6_Tool_Calling_Agent.ipynb")

# ============================================================ Lab 7: scrape & summarize
nb(7, "Python Agent to Scrape and Summarize Articles", "CO2, CO4",
   "Create a Python agent to scrape and summarize articles.", [
    md("## Pipeline\n```\nURL ─► requests (fetch) ─► BeautifulSoup (clean) ─► chunk ─► LLM map (chunk summaries) ─► LLM reduce (final) ─► verify vs source\n```"),
    code('''import sys
MODELS_TO_PULL = ["qwen2.5:3b"]
if "google.colab" in sys.modules:
    !pip -q install beautifulsoup4 sentence-transformers'''),
    code(OLLAMA_SETUP),
    md("## Step 1-2 · Fetch and parse"),
    code('''import re
from bs4 import BeautifulSoup
URL = "https://en.wikipedia.org/wiki/Variational_autoencoder"
def scrape(url):
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (GenAI-Lab; educational)"}, timeout=30).text
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "nav", "footer", "table", "sup"]): t.decompose()
    body = soup.select_one("#mw-content-text, article, main") or soup.body
    paras = [re.sub(r"\\s+", " ", p.get_text(" ", strip=True)) for p in body.find_all("p") if len(p.get_text()) > 60]
    return {"title": soup.find("h1").get_text(strip=True), "text": "\\n".join(paras), "headings": [h.get_text(strip=True) for h in body.find_all("h2")]}
art = scrape(URL)
print("Title:", art["title"]); print("Words:", len(art["text"].split())); print("Sections:", art["headings"][:10]); print("\\n", art["text"][:600], "...")'''),
    md("## Step 3-4 · Map-reduce summarization"),
    code('''words = art["text"].split()[:3000]
chunks = [" ".join(words[i:i + 700]) for i in range(0, len(words), 700)]
partials = []
for i, c in enumerate(chunks, 1):
    partials.append(ask("Summarize the key facts of this text in 3-4 sentences:\\n\\n" + c, temperature=0.2)); print(f"chunk {i}/{len(chunks)} done")
final = ask("Write a one-line overview and then 6 bullet points with the key ideas, based ONLY on these notes:\\n\\n" + "\\n\\n".join(partials), temperature=0.3)
print("\\n" + "=" * 80 + "\\n" + art["title"] + "\\n" + "=" * 80 + "\\n" + final)'''),
    md("## Step 5 · Verify the summary against the source (faithfulness check)"),
    code('''from sentence_transformers import SentenceTransformer
import numpy as np, matplotlib.pyplot as plt
emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
sum_s = [s.strip(" -*•") for s in re.split(r"(?<=[.!?])\\s+|\\n+", final) if len(s.strip(" -*•")) > 25]
src_s = [s for s in re.split(r"(?<=[.!?])\\s+", art["text"]) if len(s) > 30]
sim = emb.encode(sum_s, normalize_embeddings=True) @ emb.encode(src_s, normalize_embeddings=True).T
scores = sim.max(1)
plt.figure(figsize=(8, 0.45 * len(sum_s) + 1))
plt.barh(range(len(sum_s)), scores, color=["#22c55e" if s > .6 else "#f59e0b" if s > .45 else "#ef4444" for s in scores])
plt.yticks(range(len(sum_s)), [s[:70] + "…" for s in sum_s], fontsize=8); plt.gca().invert_yaxis(); plt.xlim(0, 1)
plt.title("Support for each summary sentence in the source (cosine similarity)"); plt.tight_layout(); plt.show()'''),
    md("## Step 6 · Agent mode: the LLM chooses the tools"),
    code('''AGENT_TOOLS = [{"type": "function", "function": {"name": "scrape_article", "description": "Scrape a web article by URL.", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
               {"type": "function", "function": {"name": "summarize", "description": "Summarize the last scraped article.", "parameters": {"type": "object", "properties": {"style": {"type": "string"}}, "required": ["style"]}}}]
state = {}
msgs = [{"role": "system", "content": "You are a research agent. Use tools to scrape and then summarize."},
        {"role": "user", "content": "Give me a 2-sentence TL;DR of https://en.wikipedia.org/wiki/Retrieval-augmented_generation"}]
for step in range(5):
    m = chat(msgs, tools=AGENT_TOOLS, temperature=0)["message"]
    if not m.get("tool_calls"): print("FINAL:", m["content"]); break
    msgs.append(m)
    for c in m["tool_calls"]:
        n, a = c["function"]["name"], c["function"]["arguments"]
        if n == "scrape_article": state["art"] = scrape(a["url"]); out = {"title": state["art"]["title"], "words": len(state["art"]["text"].split())}
        else: out = {"summary": ask(f"{a.get('style', 'TL;DR')}:\\n\\n" + " ".join(state["art"]["text"].split()[:1500]))}
        print(f"🔧 {n}({a}) → {str(out)[:200]}"); msgs.append({"role": "tool", "content": json.dumps(out), "tool_name": n})'''),
    md("## Result and conclusion\nThe Python agent fetched and cleaned a web article, map-reduce summarized it with an LLM, and checked each summary sentence "
       "against the source. In agent mode the LLM chose which tools to call.\n\n**FAQs.** *Web scraping:* fetching HTML and extracting content. "
       "· *Role of the agent:* automates fetch → clean → summarize → verify. · *Why verify?* LLMs can hallucinate. · *Limitations:* context limits, lost nuance, "
       "paywalls and JavaScript pages, copyright."),
], "Lab7_Scrape_and_Summarize_Agent.ipynb")

# ============================================================ Lab 8: RAG
nb(8, "RAG Agent (Retrieval-Augmented Generation)", "CO2, CO4, CO5",
   "Create a RAG agent (implemented in Python here; the Langflow flow is in langflow_flows/lab8_rag_agent.json).", [
    md("## Architecture\n```\nINDEXING:  documents ─► chunk (size, overlap) ─► embed (MiniLM, 384-d) ─► ChromaDB\nQUERYING:  question ─► embed ─► top-k cosine search ─► prompt(context + question) ─► LLM ─► answer with [citations]\n```"),
    code('''import sys
MODELS_TO_PULL = ["qwen2.5:3b"]
if "google.colab" in sys.modules:
    !pip -q install chromadb sentence-transformers pypdf beautifulsoup4'''),
    code(OLLAMA_SETUP),
    md("## Step 1 · Knowledge sources\nOn Colab you can upload your own PDFs (for example the lab manual). Two Wikipedia articles and a notes file are always included."),
    code('''import re, glob
from bs4 import BeautifulSoup
os.makedirs("knowledge", exist_ok=True)
open("knowledge/exam_notes.md", "w").write("""# Generative AI Lab exam notes
- Lab practical: 15 marks. LCA1 (Assignments 1,2,3) = 5, LCA2 (Assignments 4,5,6) = 5, LCA3 (7, 8 and exam) = 5.
- Lab 8 uses all-MiniLM-L6-v2 embeddings (384-d) with ChromaDB and the Qwen2.5-3B LLM.
- VAE differs from an autoencoder by learning a distribution and adding a KL-divergence term.""")
for slug in ["Retrieval-augmented_generation", "Variational_autoencoder"]:
    h = requests.get(f"https://en.wikipedia.org/wiki/{slug}", headers={"User-Agent": "Mozilla/5.0 GenAI-Lab"}).text
    open(f"knowledge/{slug}.txt", "w", encoding="utf-8").write("\\n\\n".join(p.get_text(" ", strip=True) for p in BeautifulSoup(h, "html.parser").select("#mw-content-text p") if len(p.get_text()) > 80))
if IN_COLAB:
    from google.colab import files
    print("Optionally upload PDFs/TXT (Cancel to skip):")
    try:
        for name, data in files.upload().items(): open(f"knowledge/{name}", "wb").write(data)
    except Exception: pass
print(os.listdir("knowledge"))'''),
    md("## Step 2 · Load, chunk, embed, store in ChromaDB"),
    code('''from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb, hashlib
def load(path):
    if path.endswith(".pdf"): return [(f"p.{i + 1}", p.extract_text() or "") for i, p in enumerate(PdfReader(path).pages)]
    return [("text", open(path, encoding="utf-8", errors="ignore").read())]
def split(text, size=700, overlap=120):
    parts, chunks, cur = [s for s in re.split(r"(?<=[.!?])\\s+|\\n{2,}", text) if s.strip()], [], ""
    for p in parts:
        if len(cur) + len(p) > size and cur: chunks.append(cur.strip()); cur = cur[-overlap:]
        cur += " " + p
    return [c for c in chunks + [cur.strip()] if len(c) > 40]
docs, metas = [], []
for f in glob.glob("knowledge/*"):
    for loc, t in load(f):
        for c in split(t): docs.append(c); metas.append({"source": os.path.basename(f), "loc": loc})
emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
E = emb.encode(docs, normalize_embeddings=True, show_progress_bar=False)
db = chromadb.Client(); col = db.get_or_create_collection("lab8", embedding_function=None, metadata={"hnsw:space": "cosine"})
col.add(ids=[hashlib.md5(d.encode()).hexdigest() + str(i) for i, d in enumerate(docs)], documents=docs, metadatas=metas, embeddings=E.tolist())
print(f"{col.count()} chunks · embedding dim {E.shape[1]}")'''),
    md("## Step 3 · Retrieve, then generate (with citations)"),
    code('''def rag(q, k=4, show=True):
    r = col.query(query_embeddings=emb.encode([q], normalize_embeddings=True).tolist(), n_results=k, include=["documents", "metadatas", "distances"])
    hits = list(zip(r["documents"][0], r["metadatas"][0], r["distances"][0]))
    ctx = "\\n\\n".join(f"[{i}] ({m['source']} {m['loc']})\\n{d}" for i, (d, m, _) in enumerate(hits, 1))
    ans = ask("Answer using ONLY the context and cite sources like [1]. If it isn't there, say \\"I could not find this in the knowledge base.\\"\\n\\n"
              f"Context:\\n{ctx}\\n\\nQuestion: {q}\\nAnswer:", temperature=0.1)
    if show:
        print(f"❓ {q}\\n")
        for i, (d, m, dist) in enumerate(hits, 1): print(f"   [{i}] {m['source']} {m['loc']}  sim={1 - dist:.2f}  {d[:110]}…")
        print(f"\\n💡 {ans}\\n" + "-" * 90)
    return ans
for q in ["How many marks is LCA2 and which assignments does it cover?", "What is the reparameterization trick?",
          "What are the two stages of RAG?", "Who won the 2011 cricket world cup?"]:
    rag(q)'''),
    md("## Step 4 · RAG vs no retrieval"),
    code('''q = "Which embedding model and vector database does Lab 8 use?"
print("WITHOUT retrieval:", ask(q, temperature=0.1)[:400]); print(); print("WITH retrieval:", rag(q, show=False))'''),
    md("## Step 5 · Visualise the vector space"),
    code('''import numpy as np, matplotlib.pyplot as plt
q = "What is KL divergence?"; qv = emb.encode([q], normalize_embeddings=True)
A = np.vstack([E, qv]); A = A - A.mean(0); P = A @ np.linalg.svd(A, full_matrices=False)[2][:2].T
srcs = sorted(set(m["source"] for m in metas)); plt.figure(figsize=(8, 6))
for s in srcs:
    ix = [i for i, m in enumerate(metas) if m["source"] == s]; plt.scatter(P[ix, 0], P[ix, 1], s=18, label=s, alpha=.7)
plt.scatter(*P[-1], marker="X", s=250, c="black", label="query: " + q); plt.legend(fontsize=8); plt.title("Chunk embeddings (PCA 2-D)"); plt.show()'''),
    md("## Result and conclusion\nA RAG agent was built: documents were chunked, embedded with MiniLM and stored in ChromaDB. For each question the top-k chunks "
       "were retrieved and the LLM answered from them with citations. It refused when the answer was not in the knowledge base, while the plain LLM guessed.\n\n"
       "**FAQs.** *RAG:* retrieve, then generate. · *Why retrieval?* Fresh or private knowledge, fewer hallucinations, citations. · *Components:* loader, splitter, embeddings, "
       "vector store, retriever, prompt, LLM. · *Embeddings:* meaning becomes geometric closeness. · *Retrieval vs generation:* finding existing text vs writing new text."),
], "Lab8_RAG_Agent.ipynb")
