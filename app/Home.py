import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import env  # noqa: E402  (sets offline flags first)
from common import ui, llm  # noqa: E402

import streamlit as st  # noqa: E402

ui.setup("Home", "🧪")

st.markdown(
    """
<div class="hero" style="--accent:#8b5cf6;padding:38px 34px">
  <div class="kicker">MIT-WPU · DCET · AID4PE54A · Batch 2023–2027</div>
  <h1 style="font-size:2.6rem">Generative AI Laboratory</h1>
  <p>All nine lab assignments in one place. Everything runs on this laptop: the datasets, Transformer models,
  the local LLM and the vector database. No internet is needed during the demo.</p>
  <div class="chips">
    <span class="chip">Keras · TensorFlow</span><span class="chip">Hugging Face Transformers</span>
    <span class="chip">Ollama local LLM</span><span class="chip">ChromaDB</span><span class="chip">Langflow</span>
    <span class="chip">Streamlit</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

ui.section("Laboratory exercises", "click a card to open the lab")
for row in (ui.LABS[:3], ui.LABS[3:6], ui.LABS[6:]):
    cols = st.columns(3)
    for col, (n, title, sub, page, color, cos) in zip(cols, row):
        with col:
            st.markdown(
                f'<div class="card labcard" style="--accent:{color}">'
                f'<span class="badge" style="background:{color}">LAB {n}</span>'
                f'<h3>{title}</h3><p>{sub}</p><p style="margin-top:8px;font-size:.75rem">Mapped: {cos}</p></div>',
                unsafe_allow_html=True,
            )
            st.page_link(page, label=f"Open Lab {n}", icon="➡️")

ui.section("Offline readiness", "what this laptop already has")
s = llm.status()
checks = [
    ("MNIST dataset", (env.DATA / "mnist.npz").exists()),
    ("Fashion-MNIST dataset", (env.DATA / "fashion_mnist.npz").exists()),
    ("Lab 1 trained autoencoder", (env.MODELS / "lab1_autoencoder.keras").exists()),
    ("Lab 2 trained VAEs", (env.MODELS / "lab2_vae_mnist.weights.h5").exists()
     and (env.MODELS / "lab2_vae_fashion_mnist.weights.h5").exists()),
    ("Saved articles (Lab 7)", any((env.DATA / "articles").glob("*.html"))),
    ("Sample images and video (Lab 4)", (env.DATA / "media" / "sample_video.mp4").exists()),
    ("Ollama server", s["up"]),
    (f"LLM `{env.DEFAULT_LLM}`", env.DEFAULT_LLM in s["models"]),
    (f"Code LLM `{env.CODE_LLM}`", env.CODE_LLM in s["models"]),
]
cols = st.columns(3)
for i, (name, ok) in enumerate(checks):
    cols[i % 3].markdown(f'<span class="pill {"ok" if ok else "bad"}">{"✔" if ok else "✖"} {name}</span>',
                         unsafe_allow_html=True)

with st.expander("How to run this in the lab"):
    st.markdown(
        """
1. Double-click **`START_OFFLINE.bat`** in the project folder. It starts Ollama and opens this hub.
2. For the Langflow versions of Labs 6–8, double-click **`START_LANGFLOW.bat`**. The flows are in `langflow_flows/`.
3. Turn Wi-Fi off and open any lab. The sidebar confirms **Offline mode** and **No internet**.
"""
    )
