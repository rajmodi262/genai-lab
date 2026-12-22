"""Run ONCE while online. Saves datasets, sample media and articles into ./data."""
import os, shutil, urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
(DATA / "articles").mkdir(parents=True, exist_ok=True)
(DATA / "media").mkdir(parents=True, exist_ok=True)

import keras
for name, loader in [("mnist", keras.datasets.mnist), ("fashion_mnist", keras.datasets.fashion_mnist)]:
    out = DATA / f"{name}.npz"
    if not out.exists():
        (xtr, ytr), (xte, yte) = loader.load_data()
        np.savez_compressed(out, x_train=xtr, y_train=ytr, x_test=xte, y_test=yte)
    print("OK  ", out.name)

UA = {"User-Agent": "Mozilla/5.0 (GenAI-Lab offline cache)"}
def fetch(url, dest):
    if dest.exists():
        print("have", dest.name); return
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)
        print("OK  ", dest.name)
    except Exception as e:
        print("FAIL", dest.name, e)

ARTICLES = {
    "generative_ai": "https://en.wikipedia.org/wiki/Generative_artificial_intelligence",
    "autoencoder": "https://en.wikipedia.org/wiki/Autoencoder",
    "variational_autoencoder": "https://en.wikipedia.org/wiki/Variational_autoencoder",
    "transformer_model": "https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)",
    "large_language_model": "https://en.wikipedia.org/wiki/Large_language_model",
    "retrieval_augmented_generation": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
    "prompt_engineering": "https://en.wikipedia.org/wiki/Prompt_engineering",
    "ai_agent": "https://en.wikipedia.org/wiki/Intelligent_agent",
}
for slug, url in ARTICLES.items():
    fetch(url, DATA / "articles" / f"{slug}.html")
with open(DATA / "articles" / "sources.txt", "w") as f:
    for slug, url in ARTICLES.items():
        f.write(f"{slug}.html\t{url}\n")

MEDIA = {
    "street.jpg": "http://images.cocodataset.org/val2017/000000039769.jpg",
    "room.jpg": "http://images.cocodataset.org/val2017/000000000139.jpg",
    "traffic.jpg": "http://images.cocodataset.org/val2017/000000000632.jpg",
    "sample_video.mp4": "https://huggingface.co/datasets/nateraw/kinetics-mini/resolve/main/val/archery/-Qz25rXdMjE_000014_000024.mp4",
}
for name, url in MEDIA.items():
    fetch(url, DATA / "media" / name)
