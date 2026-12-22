"""Tiny client for the local Ollama server (no extra packages needed)."""
import json
from typing import Iterator

import requests

from .env import OLLAMA_URL, DEFAULT_LLM


def status() -> dict:
    """Return {'up': bool, 'models': [...]}."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        r.raise_for_status()
        return {"up": True, "models": [m["name"] for m in r.json().get("models", [])]}
    except Exception:
        return {"up": False, "models": []}


def chat(messages, model=DEFAULT_LLM, options=None, tools=None, fmt=None, timeout=300) -> dict:
    """Single non-streaming chat call. Returns the full Ollama response dict."""
    body = {"model": model, "messages": messages, "stream": False, "options": options or {}}
    if tools:
        body["tools"] = tools
    if fmt:
        body["format"] = fmt
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()


def chat_stream(messages, model=DEFAULT_LLM, options=None, stats=None) -> Iterator[str]:
    """Yield text chunks. If `stats` dict is given, it is filled with token counts/timing."""
    body = {"model": model, "messages": messages, "stream": True, "options": options or {}}
    with requests.post(f"{OLLAMA_URL}/api/chat", json=body, stream=True, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            if data.get("message", {}).get("content"):
                yield data["message"]["content"]
            if data.get("done") and stats is not None:
                stats.update(
                    prompt_tokens=data.get("prompt_eval_count", 0),
                    output_tokens=data.get("eval_count", 0),
                    seconds=round(data.get("total_duration", 0) / 1e9, 2),
                )


def generate(prompt, model=DEFAULT_LLM, system=None, options=None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    return chat(msgs, model=model, options=options)["message"]["content"]


def embed(texts, model=DEFAULT_LLM):
    r = requests.post(f"{OLLAMA_URL}/api/embed", json={"model": model, "input": texts}, timeout=300)
    r.raise_for_status()
    return r.json()["embeddings"]


def tokenize_count(text, model=DEFAULT_LLM) -> int:
    """Count prompt tokens using the model's own tokenizer (1-token generation)."""
    r = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": model, "prompt": text, "raw": True, "stream": False, "options": {"num_predict": 1}},
        timeout=120,
    )
    r.raise_for_status()
    return r.json().get("prompt_eval_count", 0)
