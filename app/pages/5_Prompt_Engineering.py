import sys, json, time, html
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import env, ui, llm  # noqa: E402

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

ui.setup("Lab 5 · Prompt Engineering", "🎯")
ui.hero(5, "Prompt Engineering: a watsonx.ai-style Prompt Lab",
        "A copy of IBM watsonx.ai Prompt Lab with <b>Freeform</b> and <b>Structured</b> modes, the same decoding "
        "parameters and 11 guided exercises. It runs on a local LLM so it works offline. The online watsonx "
        "version is in the last tab.",
        ["Zero / one / few-shot", "Greedy vs sampling", "Temperature · top-p · top-k", "RAG · extraction · classification"])

ACC = "#f59e0b"
EX = [
    ("1 · Text generation (zero-shot)", "Generation",
     "Write a short, friendly email to students announcing that the Generative AI lab exam will be held on Friday "
     "at 10 AM in Lab 302. Mention that they should bring their lab manual.", {}),
    ("2 · One-shot prompting", "Generation",
     "Convert the product name into a catchy tagline.\n\nProduct: Solar power bank\nTagline: Charge your world with "
     "sunshine, anywhere you go.\n\nProduct: Noise-cancelling headphones\nTagline:", {"stop": "\n"}),
    ("3 · Few-shot classification", "Classification",
     "Classify each customer message as Billing, Technical, Delivery or Other.\n\n"
     "Message: I was charged twice for my order.\nClass: Billing\n\n"
     "Message: The app crashes when I open settings.\nClass: Technical\n\n"
     "Message: My parcel has been stuck in Mumbai for 5 days.\nClass: Delivery\n\n"
     "Message: The screen flickers after the latest update.\nClass:", {"greedy": True, "max": 5}),
    ("4 · Summarization", "Summarization",
     "Summarize this meeting transcript in 3 bullet points with action items.\n\nTranscript:\n"
     "Asha: The dataset cleaning is 80% done, the rest needs two more days.\n"
     "Rohan: The VAE model is trained but the images look blurry; I will try a larger latent size.\n"
     "Meera: The client wants a demo next Wednesday, so the UI must be ready by Monday.\n"
     "Asha: I can help Meera with the UI after the cleaning is finished.\n\nSummary:", {}),
    ("5 · Information extraction", "Extraction",
     "Extract the following fields from the email as JSON: name, company, order_id, product, issue, phone.\n\n"
     "Email: Hello, this is Priya Sharma from Infosys. Our order #ORD-55821 for 20 Dell Latitude laptops arrived "
     "with 3 damaged units. Please call me at 98765 43210 to arrange a replacement.\n\nJSON:", {"greedy": True}),
    ("6 · Retrieval-augmented QA (RAG)", "RAG",
     "Answer the question using ONLY the document. If the answer is not present, say \"Not in the document.\"\n\n"
     "Document:\nThe MIT-WPU library is open from 8 AM to 10 PM on weekdays and 9 AM to 5 PM on Saturdays. "
     "It is closed on Sundays and public holidays. Students can borrow up to 4 books for 14 days. "
     "The late fee is Rs. 5 per book per day.\n\nQuestion: How much will I pay if I return 2 books 3 days late?\nAnswer:",
     {"greedy": True}),
    ("7 · Compare two texts", "Comparison",
     "Compare the two laptops in a markdown table (price, battery, weight, best for) and then recommend one for a "
     "student who travels a lot.\n\nLaptop A: Rs. 62,000, 8-hour battery, 1.9 kg, RTX 3050 GPU, great for gaming "
     "and ML.\nLaptop B: Rs. 58,000, 15-hour battery, 1.2 kg, integrated graphics, very portable.", {}),
    ("8 · Search (find the relevant passage)", "Search",
     "Which passage best answers the query? Reply with the passage number and a one-line reason.\n\n"
     "Query: how to reduce overfitting in neural networks\n\n"
     "[1] Learning rate controls the step size of gradient descent.\n"
     "[2] Dropout randomly disables neurons during training, which acts as regularisation.\n"
     "[3] GPUs accelerate matrix multiplication.\n"
     "[4] Tokenizers split text into subword units.", {"greedy": True}),
    ("9 · Sentiment classification (zero-shot)", "Classification",
     "Classify the sentiment of the review as Positive, Negative or Mixed, and give the reason in one line.\n\n"
     "Review: The food was delicious and the staff were kind, but we waited 45 minutes for a table.\n\nSentiment:",
     {"greedy": True}),
    ("10 · Chain-of-thought reasoning", "Reasoning",
     "A lab has 4 rows of 9 computers. 7 computers are under repair and 3 new ones were added. "
     "If each student needs one computer, how many students can work at the same time? "
     "Let's think step by step.", {"greedy": True}),
    ("11 · Parameter tuning (creativity)", "Generation",
     "Write a four-line poem about a robot learning to paint.", {"temp": 1.2}),
]

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------------------------------------------------------- parameters (right-hand panel, like watsonx)
with st.sidebar:
    st.markdown("#### ⚙ Model parameters")
    status = llm.status()
    models = status["models"] or [env.DEFAULT_LLM]
    model = st.selectbox("Foundation model", models, index=models.index(env.DEFAULT_LLM) if env.DEFAULT_LLM in models else 0)
    decoding = st.radio("Decoding", ["Greedy", "Sampling"], horizontal=True, key="decoding")
    temp = st.slider("Temperature", 0.0, 2.0, 0.7, 0.05, disabled=decoding == "Greedy", key="temp")
    top_p = st.slider("Top P (nucleus)", 0.0, 1.0, 0.9, 0.05, disabled=decoding == "Greedy")
    top_k = st.slider("Top K", 1, 100, 50, disabled=decoding == "Greedy")
    seed = st.number_input("Random seed", 0, 99999, 42)
    rep = st.slider("Repetition penalty", 1.0, 2.0, 1.1, 0.05)
    max_new = st.slider("Max new tokens", 5, 1024, 300, key="max_new")
    stop = st.text_input("Stop sequence", key="stop", help="Generation ends when this text appears. Use \\n for a newline.")


def options():
    o = {"seed": int(seed), "repeat_penalty": rep, "num_predict": max_new}
    if decoding == "Greedy":
        o.update(temperature=0, top_k=1)
    else:
        o.update(temperature=temp, top_p=top_p, top_k=top_k)
    if stop:
        o["stop"] = [stop.replace("\\n", "\n")]
    return o


def run(prompt, opts=None, label=""):
    opts = opts or options()
    stats = {}
    out = st.write_stream(llm.chat_stream([{"role": "user", "content": prompt}], model=model, options=opts, stats=stats))
    if stats:
        ui.metric_row([("Input tokens", stats["prompt_tokens"]), ("Output tokens", stats["output_tokens"]),
                       ("Time (s)", stats["seconds"]),
                       ("Tokens / s", round(stats["output_tokens"] / max(stats["seconds"], .01), 1))])
    st.session_state.history.insert(0, {"time": datetime.now().strftime("%H:%M:%S"), "exercise": label, "model": model,
                                        "params": json.dumps(opts), "prompt": prompt, "output": out, **stats})
    return out


def load_exercise():
    name = st.session_state.ex_pick
    _, _, prompt, p = next(e for e in EX if e[0] == name)
    st.session_state.prompt = prompt
    st.session_state.decoding = "Greedy" if p.get("greedy") else "Sampling"
    st.session_state.temp = p.get("temp", 0.7)
    st.session_state.max_new = p.get("max", 300)
    st.session_state.stop = p.get("stop", "").replace("\n", "\\n")


tab_free, tab_struct, tab_cmp, tab_tok, tab_hist, tab_online = st.tabs(
    ["📝 Freeform", "🧱 Structured (few-shot)", "🔬 Parameter comparison", "🔢 Tokens", "🗒 Session log", "☁ IBM watsonx (online)"])

with tab_free:
    c1, c2 = st.columns([3, 1])
    c1.selectbox("Exercise", [e[0] for e in EX], key="ex_pick", on_change=load_exercise)
    c2.markdown(f'<div style="margin-top:30px"><span class="pill warn">Task: '
                f'{next(e[1] for e in EX if e[0] == st.session_state.get("ex_pick", EX[0][0]))}</span></div>',
                unsafe_allow_html=True)
    if "prompt" not in st.session_state:
        st.session_state.prompt = EX[0][2]
    prompt = st.text_area("Prompt", key="prompt", height=240)
    if st.button("▶ Generate", type="primary") and ui.need_ollama():
        st.markdown("**Model output**")
        run(prompt, label=st.session_state.ex_pick)

with tab_struct:
    st.caption("Structured mode builds the prompt from an instruction, example input/output pairs and a test input, "
               "the same way watsonx does.")
    instr = st.text_input("Instruction", "Convert the informal sentence into a formal one.")
    n_ex = st.slider("Number of examples (0 = zero-shot, 1 = one-shot, 2+ = few-shot)", 0, 4, 2)
    defaults = [("gonna be late, traffic is crazy", "I will be arriving late due to heavy traffic."),
                ("can u send the file asap", "Could you please send the file at your earliest convenience?"),
                ("the demo was awesome", "The demonstration was excellent."),
                ("i dunno the answer", "I am not certain of the answer.")]
    exs = []
    for i in range(n_ex):
        a, b = st.columns(2)
        exs.append((a.text_input(f"Example {i + 1} input", defaults[i][0], key=f"si{i}"),
                    b.text_input(f"Example {i + 1} output", defaults[i][1], key=f"so{i}")))
    test = st.text_input("Test input", "hey, the lab's wifi is down again lol")
    built = instr + "\n\n" + "".join(f"Input: {i}\nOutput: {o}\n\n" for i, o in exs) + f"Input: {test}\nOutput:"
    with st.expander("Prompt that will be sent"):
        st.code(built, language="text")
    if st.button("▶ Generate", type="primary", key="sgen") and ui.need_ollama():
        o = options()
        o.setdefault("stop", ["\nInput:"])
        run(built, o, label=f"Structured {n_ex}-shot")

with tab_cmp:
    st.markdown("Run **the same prompt** with different decoding settings side by side to see how each parameter changes the output.")
    cp = st.text_area("Prompt", "Write a one-sentence slogan for an AI-powered college library.", key="cmp_prompt")
    preset = st.radio("Compare", ["Temperature 0 / 0.7 / 1.5", "Greedy vs sampling", "Top-k 1 / 10 / 100",
                                  "Max tokens 15 / 60 / 200"], horizontal=True)
    if st.button("▶ Run comparison", type="primary") and ui.need_ollama():
        base = {"seed": int(seed), "num_predict": 120, "repeat_penalty": rep}
        sets = {
            "Temperature 0 / 0.7 / 1.5": [("T = 0", {"temperature": 0}), ("T = 0.7", {"temperature": .7}), ("T = 1.5", {"temperature": 1.5})],
            "Greedy vs sampling": [("Greedy", {"temperature": 0, "top_k": 1}), ("Sampling seed 1", {"temperature": 1, "seed": 1}),
                                   ("Sampling seed 2", {"temperature": 1, "seed": 2})],
            "Top-k 1 / 10 / 100": [("top_k = 1", {"temperature": 1, "top_k": 1}), ("top_k = 10", {"temperature": 1, "top_k": 10}),
                                   ("top_k = 100", {"temperature": 1, "top_k": 100})],
            "Max tokens 15 / 60 / 200": [("15 tokens", {"num_predict": 15}), ("60 tokens", {"num_predict": 60}),
                                         ("200 tokens", {"num_predict": 200})],
        }[preset]
        cols = st.columns(3)
        for col, (name, o) in zip(cols, sets):
            with col:
                st.markdown(f'<span class="pill warn">{name}</span>', unsafe_allow_html=True)
                t0 = time.perf_counter()
                r = llm.chat([{"role": "user", "content": cp}], model=model, options={**base, **o})
                ui.output_box(r["message"]["content"])
                st.caption(f'{r.get("eval_count", 0)} tokens · {time.perf_counter() - t0:.1f}s')
                st.session_state.history.insert(0, {"time": datetime.now().strftime("%H:%M:%S"), "exercise": f"Compare: {name}",
                                                    "model": model, "params": json.dumps({**base, **o}), "prompt": cp,
                                                    "output": r["message"]["content"]})

with tab_tok:
    st.markdown("A **token** is the unit the model reads and writes: a whole word, part of a word or a symbol. "
                "Models are limited and billed by tokens. In English, 1 token ≈ ¾ of a word.")
    tt = st.text_area("Text", "Tokenization splits unbelievably long words like 'antidisestablishmentarianism' into pieces.")
    if st.button("Count tokens") and ui.need_ollama():
        n = llm.tokenize_count(tt, model)
        ui.metric_row([("Tokens (model tokenizer)", n), ("Words", len(tt.split())), ("Characters", len(tt)),
                       ("Chars / token", round(len(tt) / max(n, 1), 2))])
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained("distilbert/distilgpt2")
            pieces = tok.tokenize(tt)
            colors = ["#f59e0b", "#06b6d4", "#a855f7", "#22c55e", "#ef4444"]
            st.markdown("**How GPT-2's BPE tokenizer splits it** (Ġ marks a leading space):")
            st.markdown("".join(f'<span class="ent" style="background:{colors[i % 5]}33;border:1px solid {colors[i % 5]}">'
                                f'{html.escape(p)}</span>' for i, p in enumerate(pieces)), unsafe_allow_html=True)
        except Exception:
            pass

with tab_hist:
    h = st.session_state.history
    if not h:
        st.info("Every generation is logged here with its prompt, parameters and output. Use it for your lab record.")
    else:
        df = pd.DataFrame(h)
        st.dataframe(df, width="stretch", hide_index=True, height=420)
        st.download_button("⬇ Download log (CSV)", df.to_csv(index=False), "lab5_prompt_log.csv", "text/csv")

with tab_online:
    from common import watsonx
    watsonx.render(EX)

ui.theory("""
**Prompt engineering:** designing the input text (instruction, context, examples and format cues) so that a foundation model produces the output you want without retraining it.

| Parameter | Effect |
|---|---|
| **Decoding: greedy** | always picks the most likely token. Deterministic, good for extraction and classification |
| **Decoding: sampling** | picks randomly from the probability distribution. Creative and varied |
| **Temperature** | flattens (>1) or sharpens (<1) the distribution. Higher means more random |
| **Top-K** | sample only from the K most likely tokens |
| **Top-P (nucleus)** | sample from the smallest set of tokens whose probabilities sum to P |
| **Random seed** | makes sampling reproducible |
| **Repetition penalty** | discourages repeating the same tokens |
| **Max new tokens / stop sequence** | control where the output ends |

* **Token:** a sub-word unit. Context length and cost are counted in tokens.
* **Zero-shot / one-shot / few-shot:** 0, 1 or several solved examples inside the prompt. Examples teach the format and the task in context.
* **RAG (retrieval-augmented generation):** retrieve relevant documents and put them in the prompt, so the model answers from facts instead of memory. This reduces hallucination (see Lab 8).
* **Why evaluate generated responses?** LLMs can hallucinate, show bias or ignore format, so outputs need checks for accuracy, grounding, safety and consistency.
""")
