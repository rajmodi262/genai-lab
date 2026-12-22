import sys, json, html, re, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import env, ui, llm, scraper  # noqa: E402

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

ui.setup("Lab 7 · Scrape & Summarize", "📰")
ui.hero(7, "Python Agent to Scrape and Summarize Articles",
        "The agent fetches a web article, strips the clutter with BeautifulSoup, splits the text into chunks and "
        "<b>map-reduce summarizes</b> it with the local LLM. It then <b>checks every summary sentence against the "
        "source</b>. Offline it reads cached copies of the pages. Online it can scrape any URL.",
        ["requests + BeautifulSoup", "Map-reduce summarization", "Faithfulness check (embeddings)", "Agent mode with tools"])
ACC = "#ec4899"

ui.section("Agent pipeline", "", ACC)
ui.flow([("Source", "URL / cached page", "#64748b"), ("Fetch", "requests / local file", ACC),
         ("Parse & clean", "BeautifulSoup", "#f59e0b"), ("Chunk", "~700 words", "#a855f7"),
         ("Map", "LLM summary per chunk", "#06b6d4"), ("Reduce", "final summary", "#06b6d4"),
         ("Verify", "sentence ↔ source similarity", "#22c55e")], ACC)

saved = scraper.saved_articles()
tab_pipe, tab_agent, tab_code = st.tabs(["⚙ Step-by-step pipeline", "🤖 Agent mode (natural language)", "🐍 Python script"])


@st.cache_resource(show_spinner="Loading sentence-embedding model…")
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


def verify(summary, source_text):
    sents = [s.strip(" -•*") for s in re.split(r"(?<=[.!?])\s+|\n+", summary) if len(s.strip(" -•*")) > 25]
    src = [s for s in re.split(r"(?<=[.!?])\s+", source_text) if len(s) > 30][:800]
    if not sents or not src:
        return []
    m = embedder()
    a, b = m.encode(sents, normalize_embeddings=True), m.encode(src, normalize_embeddings=True)
    sim = a @ b.T
    return [(s, float(sim[i].max()), src[int(sim[i].argmax())]) for i, s in enumerate(sents)]


with tab_pipe:
    c1, c2 = st.columns([3, 2])
    mode = c1.radio("Source", ["Saved article (offline)", "Any URL (online)"], horizontal=True)
    if mode.startswith("Saved"):
        source = c1.selectbox("Article", list(saved), format_func=lambda s: f"{s.replace('_', ' ').title()}  ·  {saved[s]}")
    else:
        source = c1.text_input("Article URL", "https://en.wikipedia.org/wiki/Diffusion_model")
    style = c2.selectbox("Summary style", list(scraper.STYLES))
    limit = c2.slider("Max words to read", 800, 6000, 3000, 200)

    if st.button("🚀 Run the agent", type="primary") and ui.need_ollama(env.DEFAULT_LLM):
        log = st.status("Agent running…", expanded=True)
        t0 = time.perf_counter()
        try:
            log.write("① Fetching the page…")
            raw, where = scraper.fetch_html(source)
            log.write(f"   ✔ {len(raw):,} bytes HTML from **{where}**")
        except Exception as e:
            log.update(label="Fetch failed", state="error")
            st.error(f"Could not fetch: {e}. Offline? Use a saved article.")
            st.stop()
        log.write("② Parsing with BeautifulSoup and removing scripts, navigation, tables and citations…")
        art = scraper.parse(raw)
        log.write(f"   ✔ “{art['title']}”: {len(art['paragraphs'])} paragraphs, {art['words']:,} words")
        log.write("③ Chunking and map-reduce summarizing with the LLM…")
        res = scraper.summarize(art["text"], style, limit, on_step=lambda m: log.write("   • " + m))
        log.write("④ Verifying the summary against the source…")
        checks = verify(res["summary"], art["text"])
        log.update(label=f"Done in {time.perf_counter() - t0:.0f}s", state="complete", expanded=False)

        ui.metric_row([("Article words", f"{art['words']:,}"), ("Words read", min(art["words"], limit)),
                       ("Chunks", res["chunks"]), ("Summary words", len(res["summary"].split())),
                       ("Compression", f"{len(res['summary'].split()) / max(1, min(art['words'], limit)):.1%}")])
        a, b = st.columns([3, 2])
        with a:
            st.markdown(f"### {html.escape(art['title'])}")
            st.markdown(res["summary"])
            st.markdown(" ".join(f'<span class="chip">{html.escape(k)}</span>' for k in res["keywords"]),
                        unsafe_allow_html=True)
        with b:
            st.markdown("**🔎 Faithfulness check**")
            st.caption("Each summary sentence is compared with every source sentence using MiniLM embeddings. "
                       "A low score means the sentence may not be supported by the source.")
            for s, score, best in checks:
                cls = "ok" if score > .6 else "warn" if score > .45 else "bad"
                st.markdown(f'<div class="trace" style="--accent:{"#22c55e" if cls == "ok" else "#f59e0b" if cls == "warn" else "#ef4444"}">'
                            f'<span class="pill {cls}">{score:.2f}</span> {html.escape(s[:160])}'
                            f'<br><span style="color:#64748b;font-size:.78rem">closest source: “{html.escape(best[:140])}…”</span></div>',
                            unsafe_allow_html=True)
        with st.expander("Scraped text, section headings and per-chunk summaries"):
            st.markdown("**Headings:** " + " · ".join(art["headings"][:20]))
            for i, p in enumerate(res["partials"], 1):
                st.markdown(f"**Chunk {i}:** {p}")
            st.text_area("Clean article text", art["text"][:8000], height=240)
        st.download_button("⬇ Download summary (Markdown)",
                           f"# {art['title']}\n\nSource: {where}\n\n{res['summary']}\n\nKeywords: {', '.join(res['keywords'])}\n",
                           "summary.md")

with tab_agent:
    st.markdown("Say what you want in plain English. The LLM **decides which tools to call**: "
                "`list_articles` → `scrape_article` → `summarize`.")
    TOOLS = [
        {"type": "function", "function": {"name": "list_articles", "description": "List articles available to scrape (saved offline).",
                                          "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "scrape_article", "description": "Scrape an article by its id from list_articles or by URL. Returns title and word count.",
                                          "parameters": {"type": "object", "properties": {"source": {"type": "string"}}, "required": ["source"]}}},
        {"type": "function", "function": {"name": "summarize", "description": "Summarize the most recently scraped article.",
                                          "parameters": {"type": "object", "properties": {"style": {"type": "string", "enum": list(scraper.STYLES)}}, "required": ["style"]}}},
    ]
    req = st.text_input("Request", "Find the article about retrieval augmented generation and give me a TL;DR.")
    if st.button("Ask the agent", type="primary") and ui.need_ollama(env.DEFAULT_LLM):
        msgs = [{"role": "system", "content": "You are a research agent. Use tools to find, scrape and summarize articles. "
                 "Always call list_articles first if you don't know the article id. When done, present the summary."},
                {"role": "user", "content": req}]
        state = {}
        for step in range(1, 7):
            with st.spinner(f"Step {step}: thinking…"):
                m = llm.chat(msgs, tools=TOOLS, options={"temperature": 0})["message"]
            calls = m.get("tool_calls") or []
            if not calls:
                st.markdown("#### ✅ Final answer")
                st.markdown(m.get("content", ""))
                break
            msgs.append(m)
            for c in calls:
                name, args = c["function"]["name"], c["function"].get("arguments") or {}
                if name == "list_articles":
                    out = {"articles": [{"id": k, "url": v} for k, v in saved.items()]}
                elif name == "scrape_article":
                    try:
                        raw, where = scraper.fetch_html(args.get("source", ""))
                        state["art"] = scraper.parse(raw)
                        out = {"title": state["art"]["title"], "words": state["art"]["words"], "from": where}
                    except Exception as e:
                        out = {"error": str(e)}
                elif name == "summarize" and "art" in state:
                    with st.spinner("Summarizing…"):
                        out = {"summary": scraper.summarize(state["art"]["text"], args.get("style", "Bullet points"), 2500)["summary"]}
                else:
                    out = {"error": "scrape an article first"}
                st.markdown(f'<div class="trace" style="--accent:{ACC}"><b>Step {step} · 🔧 {name}</b> '
                            f'<code>{html.escape(json.dumps(args))}</code><br><span style="color:#86efac">→ '
                            f'{html.escape(json.dumps(out)[:350])}</span></div>', unsafe_allow_html=True)
                msgs.append({"role": "tool", "content": json.dumps(out), "tool_name": name})

with tab_code:
    st.markdown("The same agent as a standalone command-line Python script: `labs/lab7_scraper_agent/scrape_summarize_agent.py`")
    st.code((env.ROOT / "labs" / "lab7_scraper_agent" / "scrape_summarize_agent.py").read_text(encoding="utf-8"), language="python")

ui.theory("""
**Web scraping:** downloading a web page (HTTP GET with `requests`) and extracting the useful content from its HTML (here with **BeautifulSoup** CSS selectors and tag filtering). Respect `robots.txt`, the site's terms and rate limits.

**The Python agent's role:** it automates a multi-step goal (*find → fetch → clean → chunk → summarize → verify*). It decides the order of steps and calls tools, so a human doesn't have to copy and paste.

**Components:** source/URL input · fetcher (`requests`) · parser (`BeautifulSoup`) · chunker · LLM summarizer (Ollama Qwen2.5, map-reduce) · verifier (MiniLM sentence embeddings) · UI (Streamlit). Langflow version: `langflow_flows/lab7_scrape_summarize.json` (URL → Parser → Prompt → Ollama).

**Why check a summary against the source?** LLMs can hallucinate facts, numbers or names that aren't in the article. Grounding checks catch unsupported claims.

**Common limitations of article summarization:** context-window limits (long articles need chunking), lost details and nuance, hallucinations, bias toward the start of the text, paywalls and JavaScript-rendered pages, boilerplate noise, and copyright and ethical limits on scraping.
""")
