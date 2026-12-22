"""Shared look & feel: one stylesheet, a lab header, and small building blocks."""
import html

import streamlit as st

from . import llm
from .env import OFFLINE, internet_available

LABS = [
    (1, "Autoencoder", "Image generation on MNIST", "pages/1_Autoencoder.py", "#8b5cf6", "CO1"),
    (2, "Variational Autoencoder", "MNIST + Fashion-MNIST generation", "pages/2_Variational_Autoencoder.py", "#6366f1", "CO1"),
    (3, "Hugging Face NLP", "Transformer models for NLP subtasks", "pages/3_HuggingFace_NLP.py", "#06b6d4", "CO2 · CO4"),
    (4, "GenAI Applications", "Spaces-style apps, five categories", "pages/4_GenAI_Applications.py", "#14b8a6", "CO1 · CO2 · CO4"),
    (5, "Prompt Engineering", "watsonx-style Prompt Lab, 11 exercises", "pages/5_Prompt_Engineering.py", "#f59e0b", "CO2 · CO4 · CO5"),
    (6, "Tool-Calling Agent", "LLM interface + tools", "pages/6_Tool_Calling_Agent.py", "#ef4444", "CO2 · CO4"),
    (7, "Scrape & Summarize", "Python agent for articles", "pages/7_Scrape_and_Summarize.py", "#ec4899", "CO2 · CO4"),
    (8, "RAG Agent", "Retrieve, then generate", "pages/8_RAG_Agent.py", "#22c55e", "CO2 · CO4 · CO5"),
    (9, "Document Search", "Vector database search engine + RAG", "pages/9_Document_Search.py", "#3b82f6", "New assignment"),
]

CSS = """
<style>
:root{
  --bg:#0b0f1a; --panel:#121829; --panel2:#182036; --line:rgba(148,163,184,.14);
  --text:#e6e9f2; --muted:#94a3b8; --violet:#8b5cf6; --cyan:#22d3ee; --green:#22c55e; --amber:#f59e0b; --red:#ef4444;
}
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: "Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,Roboto,sans-serif !important; }
.stApp{ background:
  radial-gradient(1200px 600px at 85% -10%, rgba(139,92,246,.18), transparent 60%),
  radial-gradient(900px 500px at -10% 10%, rgba(34,211,238,.10), transparent 60%), var(--bg); }
.block-container{ padding-top:2.2rem; max-width:1250px; }
header[data-testid="stHeader"]{ background:transparent; }
section[data-testid="stSidebar"]{ background:linear-gradient(180deg,#0f1424,#0b0f1a); border-right:1px solid var(--line); }
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a span{ font-size:.92rem; }

.hero{ position:relative; padding:28px 30px; border-radius:22px; border:1px solid var(--line);
  background:linear-gradient(135deg, rgba(139,92,246,.22), rgba(34,211,238,.08) 60%, rgba(18,24,41,.6));
  overflow:hidden; margin-bottom:18px; }
.hero:after{ content:""; position:absolute; right:-80px; top:-80px; width:260px; height:260px; border-radius:50%;
  background:radial-gradient(circle, var(--accent,#8b5cf6) 0%, transparent 70%); opacity:.35; }
.hero .kicker{ display:inline-flex; gap:8px; align-items:center; font-size:.78rem; letter-spacing:.12em; text-transform:uppercase;
  color:var(--muted); font-weight:600; }
.hero .num{ background:var(--accent,#8b5cf6); color:#fff; border-radius:8px; padding:2px 9px; letter-spacing:0; }
.hero h1{ font-size:2.1rem; line-height:1.15; margin:.35rem 0 .4rem; font-weight:750; color:#fff; padding:0; }
.hero p{ color:#cbd5e1; margin:0; max-width:820px; font-size:1.02rem; }
.chips{ display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; }
.chip{ font-size:.78rem; padding:4px 10px; border-radius:999px; border:1px solid var(--line); background:rgba(255,255,255,.04); color:#cbd5e1; }

.card{ border:1px solid var(--line); background:linear-gradient(180deg,var(--panel2),var(--panel)); border-radius:18px; padding:18px 18px 16px; height:100%; }
.card h3{ margin:.2rem 0 .3rem; font-size:1.08rem; color:#fff; padding:0; }
.card p{ color:var(--muted); font-size:.9rem; margin:0; }
.card .badge{ display:inline-block; font-size:.72rem; font-weight:700; color:#fff; border-radius:8px; padding:2px 8px; }
.labcard{ min-height:150px; transition:transform .15s ease, border-color .15s ease; border-top:3px solid var(--accent); }
.labcard:hover{ transform:translateY(-3px); border-color:var(--accent); }

.metric{ border:1px solid var(--line); background:var(--panel); border-radius:14px; padding:12px 14px; }
.metric .v{ font-size:1.45rem; font-weight:750; color:#fff; }
.metric .l{ font-size:.76rem; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; }

.pill{ display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px; font-size:.78rem; font-weight:600; border:1px solid var(--line); margin:2px 0; }
.pill.ok{ color:#86efac; background:rgba(34,197,94,.10); border-color:rgba(34,197,94,.35); }
.pill.warn{ color:#fcd34d; background:rgba(245,158,11,.10); border-color:rgba(245,158,11,.35); }
.pill.bad{ color:#fca5a5; background:rgba(239,68,68,.10); border-color:rgba(239,68,68,.35); }
.pill.info{ color:#a5b4fc; background:rgba(99,102,241,.12); border-color:rgba(99,102,241,.35); }

.section{ display:flex; align-items:center; gap:10px; margin:26px 0 10px; }
.section .bar{ width:4px; height:22px; border-radius:4px; background:var(--accent,#8b5cf6); }
.section h2{ font-size:1.25rem; margin:0; padding:0; color:#fff; }
.section span{ color:var(--muted); font-size:.88rem; }

.out{ border:1px solid var(--line); background:#0e1322; border-radius:14px; padding:14px 16px; color:#e2e8f0; white-space:pre-wrap; line-height:1.55; }
.trace{ border-left:3px solid var(--accent,#8b5cf6); background:rgba(139,92,246,.07); padding:10px 14px; border-radius:0 12px 12px 0; margin:8px 0; font-size:.9rem; }
.trace b{ color:#fff; }
.ent{ padding:1px 6px; border-radius:6px; margin:0 1px; font-weight:600; }
.ent small{ font-size:.66rem; opacity:.85; margin-left:4px; font-weight:700; }

div[data-testid="stTabs"] button[role="tab"]{ font-weight:600; }
.stButton>button, .stDownloadButton>button, .stFormSubmitButton>button{ border-radius:10px; font-weight:600; }
.stButton>button[kind="primary"], .stFormSubmitButton>button[kind="primary"]{ background:linear-gradient(135deg,#8b5cf6,#6366f1); border:0; }
div[data-testid="stExpander"]{ border:1px solid var(--line); border-radius:14px; background:rgba(18,24,41,.6); }
textarea, input{ border-radius:10px !important; }
footer{ visibility:hidden; }
</style>
"""


def setup(title: str, icon: str = "✨", layout: str = "wide"):
    st.set_page_config(page_title=f"{title} · GenAI Lab", page_icon=icon, layout=layout)
    st.markdown(CSS, unsafe_allow_html=True)
    sidebar_status()


@st.cache_data(ttl=20, show_spinner=False)
def _net():
    return internet_available()


def sidebar_status():
    with st.sidebar:
        st.markdown("#### System status")
        net = _net()
        s = llm.status()
        mode = "Offline mode" if OFFLINE else "Online mode"
        st.markdown(
            f'<span class="pill {"ok" if OFFLINE else "info"}">● {mode}</span><br>'
            f'<span class="pill {"info" if net else "ok"}">{"🌐 Internet reachable" if net else "✈ No internet"}</span><br>'
            f'<span class="pill {"ok" if s["up"] else "bad"}">{"🧠 Ollama running" if s["up"] else "🧠 Ollama not running"}</span>',
            unsafe_allow_html=True,
        )
        if s["up"] and s["models"]:
            st.caption("Local LLMs: " + ", ".join(s["models"]))
        st.caption("MIT-WPU · DCET · Generative AI Lab")


def hero(lab_no, title, subtitle, chips=(), accent=None):
    accent = accent or next((l[4] for l in LABS if l[0] == lab_no), "#8b5cf6")
    chips_html = "".join(f'<span class="chip">{html.escape(c)}</span>' for c in chips)
    num = f'<span class="num">LAB {lab_no}</span>' if lab_no else ""
    st.markdown(
        f'<div class="hero" style="--accent:{accent}"><div class="kicker">{num} Generative AI Laboratory</div>'
        f"<h1>{html.escape(title)}</h1><p>{subtitle}</p><div class=\"chips\">{chips_html}</div></div>",
        unsafe_allow_html=True,
    )


def section(title, sub="", accent="#8b5cf6"):
    st.markdown(
        f'<div class="section" style="--accent:{accent}"><div class="bar"></div><h2>{html.escape(title)}</h2>'
        f"<span>{html.escape(sub)}</span></div>",
        unsafe_allow_html=True,
    )


def metric_row(items):
    cols = st.columns(len(items))
    for c, (label, value) in zip(cols, items):
        c.markdown(f'<div class="metric"><div class="v">{value}</div><div class="l">{html.escape(label)}</div></div>',
                   unsafe_allow_html=True)


def output_box(text):
    st.markdown(f'<div class="out">{html.escape(str(text))}</div>', unsafe_allow_html=True)


def flow(blocks, accent="#8b5cf6"):
    """Horizontal block diagram. blocks = [(title, detail, color or None), ...]"""
    parts = []
    for i, (t, d, c) in enumerate(blocks):
        c = c or accent
        parts.append(
            f'<div style="flex:0 0 auto;min-width:96px;border:1px solid {c}66;background:{c}1f;border-radius:12px;'
            f'padding:8px 10px;text-align:center"><div style="font-weight:700;color:#fff;font-size:.85rem">{html.escape(t)}</div>'
            f'<div style="color:#a5b4c8;font-size:.72rem;margin-top:2px">{html.escape(d)}</div></div>'
        )
        if i < len(blocks) - 1:
            parts.append('<div style="color:#64748b;font-size:1.1rem;align-self:center">➜</div>')
    st.markdown(
        '<div style="display:flex;gap:8px;overflow-x:auto;padding:8px 2px 12px">' + "".join(parts) + "</div>",
        unsafe_allow_html=True,
    )


def theory(md: str, title="📘 Theory, architecture & FAQs"):
    with st.expander(title, expanded=False):
        st.markdown(md)


def need_ollama(model=None) -> bool:
    """Show a friendly message and return False if the local LLM is unavailable."""
    s = llm.status()
    if not s["up"]:
        st.error("The local LLM server (Ollama) is not running. Start it from the Start menu or run `ollama serve`.")
        return False
    if model and not any(m == model or m.split(":")[0] == model for m in s["models"]):
        st.warning(f"Model `{model}` is not downloaded. Run `ollama pull {model}` once while online.")
        return False
    return True
