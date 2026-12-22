"""Lab 7 core: scrape an article (live URL or saved HTML) and summarize it with the local LLM."""
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from .env import DATA
from . import llm

ARTICLES = DATA / "articles"
UA = {"User-Agent": "Mozilla/5.0 (GenAI-Lab scraper; educational use)"}


def saved_articles():
    """slug -> original URL, for the pages cached offline."""
    src = ARTICLES / "sources.txt"
    out = {}
    if src.exists():
        for line in src.read_text().splitlines():
            if "\t" in line:
                f, url = line.split("\t", 1)
                out[Path(f).stem] = url
    return out


def fetch_html(source: str) -> tuple[str, str]:
    """Return (html, where_from). `source` = a saved slug, a local path or an http(s) URL."""
    saved = saved_articles()
    if source in saved:
        return (ARTICLES / f"{source}.html").read_text(encoding="utf-8"), f"offline cache of {saved[source]}"
    for slug, url in saved.items():  # a URL we already cached works offline too
        if source.rstrip("/") == url.rstrip("/"):
            return (ARTICLES / f"{slug}.html").read_text(encoding="utf-8"), f"offline cache of {url}"
    if source.startswith("http"):
        r = requests.get(source, headers=UA, timeout=20)
        r.raise_for_status()
        return r.text, f"live download of {source}"
    return Path(source).read_text(encoding="utf-8"), f"local file {source}"


def parse(html_text: str) -> dict:
    """Extract the readable article: title, headings, clean paragraphs, link count."""
    soup = BeautifulSoup(html_text, "html.parser")
    for t in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript", "table", "sup"]):
        t.decompose()
    title = (soup.find("h1") or soup.title or soup.new_tag("x")).get_text(" ", strip=True)
    body = soup.select_one("#mw-content-text, article, main, [role=main]") or soup.body or soup
    paras = []
    for p in body.find_all("p"):
        t = re.sub(r"\s+", " ", re.sub(r"\[\d+\]|\[citation needed\]", "", p.get_text(" ", strip=True))).strip()
        if len(t) > 60:
            paras.append(t)
    heads = [h.get_text(" ", strip=True).replace("[edit]", "") for h in body.find_all(["h2", "h3"])][:25]
    text = "\n\n".join(paras)
    return {"title": title, "headings": heads, "paragraphs": paras, "text": text,
            "words": len(text.split()), "links": len(body.find_all("a"))}


def chunk(text: str, words: int = 700) -> list[str]:
    w = text.split()
    return [" ".join(w[i:i + words]) for i in range(0, len(w), words)]


STYLES = {
    "Bullet points": "Write 5-7 concise bullet points covering the key ideas.",
    "TL;DR (2 sentences)": "Write a 2-sentence TL;DR.",
    "Executive summary": "Write a structured executive summary with a one-line overview, key points and a conclusion.",
    "Explain like I'm 12": "Explain the article simply, as if to a 12-year-old, in one short paragraph.",
}


def summarize(text: str, style: str = "Bullet points", max_words: int = 3500, on_step=None) -> dict:
    """Map-reduce summarization: summarize each chunk, then summarize the summaries."""
    text = " ".join(text.split()[:max_words])
    parts = chunk(text)
    partials = []
    for i, c in enumerate(parts, 1):
        if on_step:
            on_step(f"Summarizing chunk {i}/{len(parts)} ({len(c.split())} words)")
        partials.append(llm.generate(f"Summarize the key facts of this text in 3-4 sentences:\n\n{c}",
                                     options={"temperature": 0.2, "num_predict": 220}))
    if on_step:
        on_step("Combining partial summaries into the final summary")
    final = llm.generate(f"{STYLES[style]}\n\nBase it ONLY on these notes:\n\n" + "\n\n".join(partials),
                         options={"temperature": 0.3, "num_predict": 450})
    kw = llm.generate("List 8 key terms from the text as a comma-separated list, nothing else:\n\n" + "\n".join(partials),
                      options={"temperature": 0, "num_predict": 60})
    return {"chunks": len(parts), "partials": partials, "summary": final.strip(),
            "keywords": [k.strip(" .") for k in kw.split(",") if k.strip()][:8]}
