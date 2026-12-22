"""Lab 7: Python agent that scrapes and summarizes an article (command-line version).

Usage
    python scrape_summarize_agent.py                      # list the articles cached offline
    python scrape_summarize_agent.py autoencoder          # summarize a cached article (offline)
    python scrape_summarize_agent.py https://example.com  # scrape a live URL (online)
    python scrape_summarize_agent.py autoencoder --style "TL;DR (2 sentences)"

Steps: fetch (requests / cache) -> parse (BeautifulSoup) -> chunk -> map-reduce summarize (local LLM via Ollama)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
from common import scraper, llm  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Scrape and summarize an article with a local LLM.")
    ap.add_argument("source", nargs="?", help="saved article id, local .html path or http(s) URL")
    ap.add_argument("--style", default="Bullet points", choices=list(scraper.STYLES))
    ap.add_argument("--max-words", type=int, default=3000)
    a = ap.parse_args()

    if not a.source:
        print("Articles available offline:")
        for slug, url in scraper.saved_articles().items():
            print(f"  {slug:32s} {url}")
        return
    if not llm.status()["up"]:
        sys.exit("Ollama is not running. Start it first (ollama serve).")

    t0 = time.time()
    print(f"[1/4] Fetching {a.source} ...")
    html, where = scraper.fetch_html(a.source)
    print(f"      {len(html):,} bytes from {where}")

    print("[2/4] Parsing HTML with BeautifulSoup ...")
    art = scraper.parse(html)
    print(f"      title: {art['title']} | {len(art['paragraphs'])} paragraphs | {art['words']:,} words")

    print("[3/4] Map-reduce summarizing with the local LLM ...")
    res = scraper.summarize(art["text"], a.style, a.max_words, on_step=lambda m: print("      -", m))

    print(f"[4/4] Done in {time.time() - t0:.0f}s\n")
    print("=" * 72)
    print(art["title"].upper())
    print("=" * 72)
    print(res["summary"])
    print("\nKeywords:", ", ".join(res["keywords"]))


if __name__ == "__main__":
    main()
