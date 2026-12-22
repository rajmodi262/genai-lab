import sys, html, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import ui, hf  # noqa: E402

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

ui.setup("Lab 3 · Hugging Face NLP", "🤗")
ui.hero(3, "NLP Subtasks with Hugging Face Transformer Models",
        "One application, eight NLP tasks. Each tab takes your text, sends it to a pretrained Transformer "
        "through a Hugging Face <code>pipeline</code> or model class, and explains the output. "
        "All models load from the local cache.",
        ["transformers · pipeline()", "8 pretrained models", "BERT · DistilBERT · DeBERTa · BART · GPT-2 · MarianMT",
         "Runs on CPU, offline"])

ACC = "#06b6d4"
TASKS = [
    ("😊 Sentiment", "text-classification", hf.SENTIMENT),
    ("🏷 Named entities", "token-classification", hf.NER),
    ("🗂 Zero-shot classify", "zero-shot-classification", hf.ZERO_SHOT),
    ("📝 Summarization", "seq2seq · generate()", hf.SUMMARIZER),
    ("❓ Question answering", "extractive QA · start/end logits", hf.QA),
    ("🌐 Translation", "seq2seq · MarianMT", "Helsinki-NLP/opus-mt-en-*"),
    ("🧩 Fill-mask", "fill-mask", hf.FILL_MASK),
    ("✍ Text generation", "text-generation", hf.TEXT_GEN),
]

ui.section("Hugging Face tasks used in this app", "task → pipeline → model", ACC)
st.dataframe(pd.DataFrame([{"Task": t[0].split(" ", 1)[1], "Pipeline / API": t[1], "Model (Hub id)": t[2]} for t in TASKS]),
             hide_index=True, width="stretch")

with st.expander("🧪 A pipeline example in 3 lines (the code behind the Sentiment tab)"):
    st.code('''from transformers import pipeline
clf = pipeline("text-classification", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")
clf("The lab demo worked perfectly even without internet!")
# → [{'label': 'POSITIVE', 'score': 0.9998}]''', language="python")
    st.markdown("A **pipeline** bundles three steps. The **tokenizer** turns text into token ids, the **model** runs "
                "the forward pass to produce logits, and **post-processing** turns logits into labels and scores.")


def timed(fn, *a, **k):
    t = time.perf_counter()
    r = fn(*a, **k)
    st.caption(f"⏱ {time.perf_counter() - t:.2f} s on CPU")
    return r


def bar(df, x, y, color=ACC, h=260):
    fig = px.bar(df, x=x, y=y, orientation="h", template="plotly_dark", height=h, text_auto=".1%")
    fig.update_traces(marker_color=color)
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", xaxis_tickformat=".0%",
                      yaxis_title="", xaxis_title="", margin=dict(l=0, r=10, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)


ui.section("Try it", "type your own input in any tab", ACC)
tabs = st.tabs([t[0] for t in TASKS])

with tabs[0]:
    txt = st.text_area("Text (one sentence per line for a batch)",
                       "The Generative AI lab was absolutely fantastic!\nThe projector kept failing and the room was too hot.\n"
                       "The VAE images are a bit blurry but still impressive.", height=110)
    if st.button("Analyse sentiment", type="primary"):
        lines = [l for l in txt.splitlines() if l.strip()]
        res = timed(hf.pipe("text-classification", hf.SENTIMENT), lines)
        for line, r in zip(lines, res):
            pos = r["label"] == "POSITIVE"
            st.markdown(f'<div class="trace" style="--accent:{"#22c55e" if pos else "#ef4444"}">'
                        f'<b>{"😊 POSITIVE" if pos else "😞 NEGATIVE"}</b> · {r["score"]:.1%}<br>{html.escape(line)}</div>',
                        unsafe_allow_html=True)

with tabs[1]:
    txt = st.text_area("Text", "Sundar Pichai met students of MIT World Peace University in Pune on Monday "
                       "to discuss how Google and Hugging Face are shaping open AI research in India.", height=100)
    if st.button("Find entities", type="primary"):
        ents = timed(hf.pipe("token-classification", hf.NER), txt, aggregation_strategy="first")
        colors = {"PER": "#f472b6", "ORG": "#60a5fa", "LOC": "#34d399", "MISC": "#fbbf24"}
        out, last = "", 0
        for e in sorted(ents, key=lambda e: e["start"]):
            c = colors.get(e["entity_group"], "#a78bfa")
            out += html.escape(txt[last:e["start"]])
            out += (f'<span class="ent" style="background:{c}33;border:1px solid {c};color:#fff">'
                    f'{html.escape(txt[e["start"]:e["end"]])}<small style="color:{c}">{e["entity_group"]}</small></span>')
            last = e["end"]
        out += html.escape(txt[last:])
        st.markdown(f'<div class="out" style="line-height:2.1">{out}</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([{"entity": e["word"], "type": e["entity_group"], "score": round(float(e["score"]), 4)}
                                   for e in ents]), hide_index=True, width="stretch")
        st.caption("PER = person · ORG = organisation · LOC = location · MISC = miscellaneous")

with tabs[2]:
    txt = st.text_area("Text", "The new phone has an amazing camera but the battery drains within four hours.", height=80)
    labels = st.text_input("Candidate labels (comma separated) — the model was never trained on these",
                           "technology, sports, politics, product review, complaint, food")
    multi = st.toggle("Allow multiple labels to be true", True)
    if st.button("Classify", type="primary"):
        cands = [l.strip() for l in labels.split(",") if l.strip()]
        r = timed(hf.pipe("zero-shot-classification", hf.ZERO_SHOT), txt, candidate_labels=cands, multi_label=multi)
        bar(pd.DataFrame({"label": r["labels"], "score": r["scores"]}).iloc[::-1], "score", "label")
        st.caption("Natural Language Inference: each label becomes the hypothesis \"This example is about {label}.\" "
                   "The model scores how strongly the text entails it.")

with tabs[3]:
    txt = st.text_area("Article / long text", height=220, value=(
        "Generative artificial intelligence is a subfield of artificial intelligence that uses generative models to "
        "produce text, images, videos, or other forms of data. These models learn the underlying patterns and "
        "structures of their training data and use them to produce new data based on the input, which often comes "
        "in the form of natural language prompts. Improvements in transformer-based deep neural networks, "
        "particularly large language models, enabled an AI boom of generative AI systems in the early 2020s. "
        "These include chatbots such as ChatGPT, Copilot, Gemini and LLaMA, text-to-image models such as Stable "
        "Diffusion, Midjourney and DALL-E, and text-to-video models such as Sora. Generative AI has uses across a "
        "wide range of industries, including software development, healthcare, finance, entertainment, customer "
        "service, sales and marketing, art, writing, fashion, and product design. However, concerns have been raised "
        "about the potential misuse of generative AI such as cybercrime, the use of fake news or deepfakes to deceive "
        "or manipulate people, and the mass replacement of human jobs."))
    c1, c2, c3 = st.columns(3)
    mx = c1.slider("Max summary tokens", 40, 200, 110)
    mn = c2.slider("Min summary tokens", 10, 80, 30)
    beams = c3.slider("Beam width", 1, 6, 4)
    if st.button("Summarize", type="primary"):
        s = timed(hf.summarize, txt, mx, mn, beams)
        ui.output_box(s)
        ui.metric_row([("Input words", len(txt.split())), ("Summary words", len(s.split())),
                       ("Compression", f"{len(s.split()) / max(1, len(txt.split())):.0%}")])
        st.caption("Abstractive summarization with DistilBART fine-tuned on CNN/DailyMail (encoder-decoder, beam search).")

with tabs[4]:
    ctx = st.text_area("Context passage", height=150, value=(
        "MIT World Peace University is located in Pune, Maharashtra. The Generative AI course AID4PE54A is a program "
        "elective worth 4 credits for B.Tech students in Artificial Intelligence and Data Science. The laboratory "
        "covers autoencoders, variational autoencoders, Hugging Face Transformers, IBM watsonx prompt engineering, "
        "tool-calling agents and retrieval-augmented generation with Langflow. The prerequisite for the course is "
        "Deep Learning."))
    q = st.text_input("Question", "What is the prerequisite for the course?")
    if st.button("Answer", type="primary"):
        a, p = timed(hf.answer, q, ctx)
        st.markdown(f'<div class="out"><b style="color:#22d3ee;font-size:1.2rem">{html.escape(a)}</b>'
                    f'<br><span style="color:#94a3b8">confidence {p:.1%}</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="out" style="margin-top:8px">{html.escape(ctx).replace(html.escape(a), f"<mark>{html.escape(a)}</mark>", 1)}</div>',
                    unsafe_allow_html=True)
        st.caption("Extractive QA: the model predicts the start and end token of the answer span inside the context.")

with tabs[5]:
    txt = st.text_area("English text", "Generative AI can create new images, text and music. "
                       "Our lab runs completely offline on a laptop.", height=90)
    langs = st.multiselect("Translate to", list(hf.TRANSLATE), ["Hindi", "French", "German"])
    if st.button("Translate", type="primary"):
        for lang in [l for l in langs if not hf.missing_notice(hf.TRANSLATE[l])]:
            t0 = time.perf_counter()
            out = hf.translate(txt, lang)
            st.markdown(f'<div class="trace" style="--accent:#06b6d4"><b>{lang}</b> '
                        f'<span style="color:#64748b;font-size:.75rem">({time.perf_counter() - t0:.1f}s · {hf.TRANSLATE[lang]})</span>'
                        f'<br>{html.escape(out)}</div>', unsafe_allow_html=True)

with tabs[6]:
    txt = st.text_input("Sentence with [MASK]", "Generative models can [MASK] realistic images from noise.")
    if st.button("Predict masked word", type="primary"):
        if "[MASK]" not in txt:
            st.error("Include the token [MASK] in your sentence.")
        else:
            r = timed(hf.pipe("fill-mask", hf.FILL_MASK), txt, top_k=8)
            bar(pd.DataFrame({"token": [x["token_str"] for x in r], "score": [x["score"] for x in r]}).iloc[::-1],
                "score", "token", "#a855f7", 300)
            st.caption("BERT-style masked language modelling: predict the hidden word from context on both sides.")

with tabs[7]:
    txt = st.text_input("Prompt", "In the future, artificial intelligence will")
    c1, c2, c3 = st.columns(3)
    n = c1.slider("New tokens", 20, 120, 60)
    temp = c2.slider("Temperature", 0.1, 1.5, 0.8, 0.1)
    k = c3.slider("Return sequences", 1, 3, 2)
    if st.button("Generate", type="primary"):
        g = hf.pipe("text-generation", hf.TEXT_GEN)
        res = timed(g, txt, max_new_tokens=n, do_sample=True, temperature=temp, top_k=50, top_p=0.95,
                    num_return_sequences=k, pad_token_id=g.tokenizer.eos_token_id, repetition_penalty=1.3)
        for i, r in enumerate(res, 1):
            gen = r["generated_text"]
            st.markdown(f'<div class="trace"><b>#{i}</b> {html.escape(txt)}<span style="color:#22d3ee">'
                        f'{html.escape(gen[len(txt):])}</span></div>', unsafe_allow_html=True)
        st.caption("DistilGPT-2 is a small decoder-only causal language model. It predicts one token at a time, left to right.")

ui.theory("""
**Hugging Face** is an open platform and library ecosystem for machine learning:
* **Hub:** a git-based hosting service with more than a million models, datasets and Spaces, each with a model card.
* **Transformers library:** `AutoTokenizer`, `AutoModel*` classes and `pipeline()` for hundreds of architectures.
* **Spaces:** hosted demo apps built with Gradio, Streamlit or Docker, used to share models interactively (Lab 4).

**Hugging Face NLP tasks:** text classification, token classification (NER, POS), zero-shot classification, question answering, summarization, translation, fill-mask, text generation, feature extraction / sentence similarity, table QA and conversational chat.

**Transformer:** a neural architecture built on **self-attention**. Every token attends to every other token. BERT-style models use the encoder, GPT-style models use the decoder, and BART/T5/Marian are encoder–decoder (seq2seq) models.

**Pipeline:** `pipeline(task, model)` wraps tokenization, the forward pass and post-processing in one call.

**FAQs**
* *What is Hugging Face?* An AI community and platform: the Hub, libraries (transformers, datasets, diffusers) and Spaces.
* *What is a Transformer?* An attention-based sequence model with no recurrence, so it parallelises well and captures long-range context.
* *What is a pipeline?* A high-level API that runs tokenize → model → post-process for a given task.
* *What is the Hub?* The central repository for sharing models, datasets and demos, with versioning.
* *What are Spaces for?* Hosting interactive ML demo apps that anyone can try in a browser.
""")
