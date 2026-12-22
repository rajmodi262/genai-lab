"""Paths and offline switches shared by every lab page.

Import this module FIRST on every page so the Hugging Face libraries never
try to reach the internet.
"""
import os
import socket
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
for _p in (MODELS, OUTPUTS):
    _p.mkdir(exist_ok=True)

# Online features (Lab 4 Spaces, Lab 5 watsonx, live URL scraping) flip this off.
OFFLINE = os.environ.get("GENAI_LAB_ONLINE", "0") != "1"

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # chromadb
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
if OFFLINE:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL
DEFAULT_LLM = os.environ.get("GENAI_LAB_LLM", "qwen2.5:3b")
CODE_LLM = os.environ.get("GENAI_LAB_CODE_LLM", "qwen2.5-coder:1.5b")


def internet_available(timeout: float = 1.5) -> bool:
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=timeout).close()
        return True
    except OSError:
        return False
