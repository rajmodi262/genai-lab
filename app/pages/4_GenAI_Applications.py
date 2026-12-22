import sys, json, re, time, tempfile, html
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import env, ui, llm, hf  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

ui.setup("Lab 4 · GenAI Applications", "🚀")
ui.hero(4, "Study of GenAI Applications from Hugging Face Spaces",
        "Five application categories, each rebuilt here as a local Space. Every app records its input, output, "
        "architecture and real-world uses. Online mode also opens the original Hugging Face Space for comparison.",
        ["Synthetic data", "Code generation", "Depth estimation", "Text summarization", "Video processing"])

MEDIA = env.DATA / "media"
ACC = "#14b8a6"

APPS = {
    "synthetic": dict(
        icon="🧬", title="Synthetic Data Generation", space="https://huggingface.co/spaces/mostlyai/synthetic-sdk-demo",
        input="A schema (column names + types), a domain description and a row count, or a random latent vector z for images",
        output="A brand-new table of realistic, privacy-safe records (CSV), or brand-new images",
        arch="Decoder-only Transformer LLM (Qwen2.5-3B) with JSON-constrained decoding; VAE decoder from Lab 2 for images",
        uses="Training data when real data is private (healthcare, banking), testing software, balancing rare classes, demos without PII"),
    "code": dict(
        icon="💻", title="Code Generation", space="https://huggingface.co/spaces/Qwen/Qwen2.5-Coder-demo",
        input="A natural-language description of a programming task, plus the target language",
        output="Working source code with comments, and an explanation",
        arch="Qwen2.5-Coder-1.5B: a decoder-only Transformer (RoPE, GQA, SwiGLU) trained on 5.5T tokens of code",
        uses="IDE copilots, boilerplate and test generation, code explanation, language translation, learning to program"),
    "depth": dict(
        icon="🏔", title="Depth Estimation", space="https://huggingface.co/spaces/depth-anything/Depth-Anything-V2",
        input="A single ordinary RGB photo",
        output="A dense relative depth map (near = bright), and a 3-D point surface",
        arch="Depth Anything V2 (Small): DINOv2 Vision Transformer encoder + DPT (Dense Prediction Transformer) decoder",
        uses="Self-driving and robotics, AR/VR occlusion, portrait-mode blur, 3-D scene reconstruction, drones"),
    "summary": dict(
        icon="📰", title="Text Summarization", space="https://huggingface.co/spaces/sshleifer/distilbart-cnn-12-6",
        input="A long article or document",
        output="A short abstractive summary, and the compression ratio",
        arch="DistilBART-CNN-12-6: an encoder-decoder (seq2seq) Transformer with beam search; compared against a local LLM",
        uses="News digests, meeting minutes, legal and medical record summaries, research paper TL;DRs, email triage"),
    "video": dict(
        icon="🎬", title="Video Processing", space="https://huggingface.co/spaces/MCG-NJU/VideoMAE",
        input="A short video clip (MP4)",
        output="The recognised human action (top-5), plus per-frame object detection with bounding boxes",
        arch="VideoMAE (ViT with tube masking, fine-tuned on Kinetics-400) + YOLOS-tiny (ViT-based object detector)",
        uses="CCTV analytics, sports highlights, content moderation, traffic monitoring, gesture recognition"),
}


def space_embed_url(url):
    """https://huggingface.co/spaces/Owner/Name -> https://owner-name.hf.space (the Space's direct app URL)."""
    owner, name = url.rstrip("/").split("/spaces/")[1].split("/")[:2]
    return "https://" + re.sub(r"[^a-z0-9-]", "-", f"{owner}-{name}".lower()) + ".hf.space"


def app_card(key):
    a = APPS[key]
    st.markdown(
        f'<div class="card" style="border-left:4px solid {ACC}">'
        f'<h3>{a["icon"]} {a["title"]}</h3>'
        f'<table style="width:100%;font-size:.88rem;color:#cbd5e1;border-collapse:collapse">'
        + "".join(f'<tr><td style="padding:4px 10px 4px 0;color:#5eead4;font-weight:700;white-space:nowrap;vertical-align:top">{k}</td>'
                  f'<td style="padding:4px 0">{html.escape(v)}</td></tr>'
                  for k, v in [("Input", a["input"]), ("Output", a["output"]), ("Architecture", a["arch"]),
                               ("Real-time uses", a["uses"]), ("Reference Space", a["space"])])
        + "</table></div>", unsafe_allow_html=True)
    if not env.OFFLINE and env.internet_available():
        with st.expander("🌐 Open the original Hugging Face Space (online)"):
            st.link_button("Open in a new tab", a["space"])
            st.components.v1.iframe(space_embed_url(a["space"]), height=760, scrolling=True)


def dark(fig, h=420):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=0, r=0, t=30, b=0))
    return fig


tabs = st.tabs([f'{a["icon"]} {a["title"]}' for a in APPS.values()] + ["📋 Comparison table"])

# ------------------------------------------------------------------ 1. Synthetic data
with tabs[0]:
    app_card("synthetic")
    mode = st.radio("Generator", ["Tabular data with the local LLM", "Images with the Lab 2 VAE"], horizontal=True)
    if mode.startswith("Tabular"):
        c1, c2 = st.columns([2, 1])
        domain = c1.text_input("Domain", "Hospital patient admissions in Pune")
        rows = c2.slider("Rows", 5, 25, 12)
        cols = st.text_input("Columns (name:type)", "patient_id:string, age:int, gender:string, diagnosis:string, "
                             "admission_date:date, days_admitted:int, bill_inr:float, insurance:bool")
        if st.button("Generate synthetic table", type="primary") and ui.need_ollama(env.DEFAULT_LLM):
            fields = [c.split(":") for c in cols.split(",") if ":" in c]
            tmap = {"int": "integer", "float": "number", "bool": "boolean"}
            schema = {"type": "object", "properties": {"rows": {"type": "array", "items": {
                "type": "object", "properties": {n.strip(): {"type": tmap.get(t.strip(), "string")} for n, t in fields},
                "required": [n.strip() for n, _ in fields]}}}, "required": ["rows"]}
            prompt = (f"Generate {rows} diverse, realistic but entirely FICTIONAL records for: {domain}. "
                      f"Columns: {cols}. Vary the values realistically. Return JSON {{\"rows\": [...]}}.")
            with st.spinner("The LLM is generating the records…"):
                t0 = time.perf_counter()
                r = llm.chat([{"role": "user", "content": prompt}], fmt=schema, options={"temperature": 0.9})
                data = json.loads(r["message"]["content"])["rows"]
            df = pd.DataFrame(data)
            st.success(f"Generated {len(df)} synthetic rows in {time.perf_counter() - t0:.1f}s. No real person's data was used.")
            st.dataframe(df, width="stretch", hide_index=True)
            num = df.select_dtypes("number")
            if not num.empty:
                st.caption("Quick statistical profile of the synthetic data")
                st.dataframe(num.describe().T.round(2), width="stretch")
            st.download_button("⬇ Download CSV", df.to_csv(index=False), "synthetic_data.csv", "text/csv")
    else:
        if not (env.MODELS / "lab2_vae_fashion_mnist.weights.h5").exists():
            st.warning("Train Lab 2 first.")
        else:
            ds = st.selectbox("Dataset", ["fashion_mnist", "mnist"])
            n = st.slider("Images", 16, 64, 32, 8)

            @st.cache_resource(show_spinner="Loading VAE…")
            def vae(ds):
                from common.vae_model import load_vae
                return load_vae(env.MODELS / f"lab2_vae_{ds}.weights.h5")

            if st.button("Generate synthetic images", type="primary"):
                z = np.random.default_rng().normal(size=(n, 2)).astype("float32")
                imgs = vae(ds).decoder.predict(z, verbose=0)[..., 0]
                cols_ = 8
                canvas = np.zeros((int(np.ceil(n / cols_)) * 28, cols_ * 28))
                for i, im in enumerate(imgs):
                    r, c = divmod(i, cols_)
                    canvas[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = im
                st.image(np.kron(canvas, np.ones((3, 3))), clamp=True, width="stretch")

# ------------------------------------------------------------------ 2. Code generation
with tabs[1]:
    app_card("code")
    c1, c2 = st.columns([3, 1])
    task = c1.text_area("Describe the program", "Write a function that checks whether a string is a palindrome, "
                        "ignoring spaces and case, with three test cases.", height=90)
    lang = c2.selectbox("Language", ["Python", "Java", "C++", "JavaScript", "SQL", "C"])
    temp = c2.slider("Temperature", 0.0, 1.0, 0.2, 0.1, key="ctemp")
    if st.button("Generate code", type="primary") and ui.need_ollama(env.CODE_LLM):
        sys_p = (f"You are an expert {lang} programmer. Reply with ONE fenced {lang.lower()} code block that is complete "
                 "and runnable, with helpful comments, followed by a 2-3 line explanation.")
        stats = {}
        st.write_stream(llm.chat_stream([{"role": "system", "content": sys_p}, {"role": "user", "content": task}],
                                        model=env.CODE_LLM, options={"temperature": temp}, stats=stats))
        if stats:
            ui.metric_row([("Output tokens", stats["output_tokens"]), ("Seconds", stats["seconds"]),
                           ("Tokens / s", round(stats["output_tokens"] / max(stats["seconds"], .01), 1))])

# ------------------------------------------------------------------ 3. Depth estimation
with tabs[2]:
    app_card("depth")
    samples = sorted(p.name for p in MEDIA.glob("*.jpg"))
    c1, c2 = st.columns([1, 1])
    up = c1.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"], key="dup")
    pick = c2.selectbox("…or use a sample", samples)
    img = Image.open(up if up else MEDIA / pick).convert("RGB")
    img.thumbnail((640, 640))
    if st.button("Estimate depth", type="primary") and not hf.missing_notice(hf.DEPTH):
        t0 = time.perf_counter()
        out = hf.pipe("depth-estimation", hf.DEPTH)(img)
        depth = np.array(out["predicted_depth"]).squeeze()
        dimg = np.array(out["depth"].resize(img.size))
        st.caption(f"⏱ {time.perf_counter() - t0:.1f}s on CPU · depth map {depth.shape[1]}×{depth.shape[0]}")
        import matplotlib.cm as cm
        colored = (cm.get_cmap("inferno")(dimg / 255.0)[..., :3] * 255).astype("uint8")
        a, b = st.columns(2)
        a.image(img, caption="Input RGB image", width="stretch")
        b.image(colored, caption="Predicted depth (bright = closer)", width="stretch")
        small = np.array(Image.fromarray(dimg).resize((120, int(120 * img.size[1] / img.size[0]))), dtype="float32")
        fig = go.Figure(go.Surface(z=small[::-1], colorscale="Inferno", showscale=False))
        fig.update_layout(scene=dict(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
                                     camera=dict(eye=dict(x=0.1, y=-1.6, z=1.1)), aspectratio=dict(x=1.3, y=1, z=.45)),
                          title="3-D relief reconstructed from a single photo")
        st.plotly_chart(dark(fig, 480), use_container_width=True)

# ------------------------------------------------------------------ 4. Summarization
with tabs[3]:
    app_card("summary")
    arts = sorted((env.DATA / "articles").glob("*.html"))
    src = st.selectbox("Pick a saved article (or paste your own below)", ["(paste my own)"] + [a.stem for a in arts])
    default = ""
    if src != "(paste my own)":
        from bs4 import BeautifulSoup
        soup = BeautifulSoup((env.DATA / "articles" / f"{src}.html").read_text(encoding="utf-8"), "html.parser")
        body = soup.select_one("#mw-content-text") or soup
        default = "\n".join(p.get_text(" ", strip=True) for p in body.find_all("p") if len(p.get_text()) > 80)[:3500]
    text = st.text_area("Text to summarize", default, height=200)
    both = st.toggle("Also summarize with the local LLM, for comparison", True)
    if st.button("Summarize", type="primary", key="sumbtn") and text.strip():
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**DistilBART (encoder-decoder, 306M parameters)**")
            t0 = time.perf_counter()
            s = hf.summarize(text, 150, 40, 4)
            ui.output_box(s)
            st.caption(f"{len(s.split())} words · {time.perf_counter() - t0:.1f}s")
        if both and ui.need_ollama(env.DEFAULT_LLM):
            with c2:
                st.markdown("**Qwen2.5-3B (decoder-only LLM, prompted)**")
                st.write_stream(llm.chat_stream([{"role": "user", "content":
                                f"Summarize the following text in 4-5 sentences:\n\n{text}"}], options={"temperature": 0.3}))
        ui.metric_row([("Input words", len(text.split())), ("BART summary words", len(s.split())),
                       ("Compression", f"{len(s.split()) / max(1, len(text.split())):.0%}")])

# ------------------------------------------------------------------ 5. Video processing
with tabs[4]:
    app_card("video")
    up = st.file_uploader("Upload a short video (mp4)", type=["mp4", "avi", "mov"], key="vup")
    vpath = MEDIA / "sample_video.mp4"
    if up:
        tmp = Path(tempfile.gettempdir()) / f"genai_lab_{up.name}"
        tmp.write_bytes(up.read())
        vpath = tmp
    st.video(str(vpath))
    if st.button("Analyse video", type="primary") and not hf.missing_notice(hf.VIDEO_CLS)             and not hf.missing_notice(hf.DETECT):
        import cv2
        import torch
        cap = cv2.VideoCapture(str(vpath))
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        cap.release()
        ui.metric_row([("Frames", len(frames)), ("FPS", round(fps, 1)), ("Duration", f"{len(frames) / fps:.1f}s"),
                       ("Resolution", f"{frames[0].shape[1]}×{frames[0].shape[0]}")])

        @st.cache_resource(show_spinner="Loading VideoMAE…")
        def videomae():
            from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
            return (VideoMAEImageProcessor.from_pretrained(hf.VIDEO_CLS),
                    VideoMAEForVideoClassification.from_pretrained(hf.VIDEO_CLS).eval())

        with st.spinner("Recognising the action with VideoMAE (16 frames)…"):
            proc, model = videomae()
            idx = np.linspace(0, len(frames) - 1, 16).astype(int)
            inputs = proc([frames[i] for i in idx], return_tensors="pt")
            with torch.no_grad():
                probs = model(**inputs).logits.softmax(-1)[0]
            top = probs.topk(5)
            df = pd.DataFrame({"action": [model.config.id2label[int(i)] for i in top.indices], "p": top.values.numpy()})
        st.markdown(f"#### 🎯 Detected action: **{df.action[0]}** ({df.p[0]:.1%})")
        fig = go.Figure(go.Bar(x=df.p[::-1], y=df.action[::-1], orientation="h", marker_color=ACC,
                               text=[f"{p:.1%}" for p in df.p[::-1]], textposition="auto"))
        st.plotly_chart(dark(fig, 260), use_container_width=True)

        with st.spinner("Detecting objects frame by frame with YOLOS…"):
            det = hf.pipe("object-detection", hf.DETECT)
            picks = np.linspace(0, len(frames) - 1, 6).astype(int)
            shown, counts = [], {}
            for i in picks:
                im = Image.fromarray(frames[i])
                d = ImageDraw.Draw(im)
                for o in det(im, threshold=0.6):
                    b = o["box"]
                    d.rectangle([b["xmin"], b["ymin"], b["xmax"], b["ymax"]], outline=(20, 184, 166), width=3)
                    d.text((b["xmin"] + 4, b["ymin"] + 2), f'{o["label"]} {o["score"]:.0%}', fill=(255, 255, 255))
                    counts[o["label"]] = counts.get(o["label"], 0) + 1
                shown.append((i, im))
        cols = st.columns(3)
        for k, (i, im) in enumerate(shown):
            cols[k % 3].image(im, caption=f"frame {i} · t={i / fps:.1f}s", width="stretch")
        if counts:
            st.caption("Objects detected across sampled frames: " + ", ".join(f"{k} ×{v}" for k, v in counts.items()))

# ------------------------------------------------------------------ comparison
with tabs[5]:
    st.dataframe(pd.DataFrame([{"Category": a["title"], "Input": a["input"], "Output": a["output"],
                                "Architecture": a["arch"], "Real-time uses": a["uses"]} for a in APPS.values()]),
                 hide_index=True, width="stretch", height=420)

ui.theory("""
**Hugging Face Space:** a hosted web app (Gradio, Streamlit or Docker) on huggingface.co that shows a model interactively. Every Space has its own URL, hardware tier and git repo. This page rebuilds five Spaces locally so they work offline. In online mode each card also opens the original Space.

**How do GenAI applications use different architectures?**
| Category | Architecture family | Why |
|---|---|---|
| Synthetic data | LLM (decoder-only Transformer) / VAE / GAN | learns the joint distribution and samples new records |
| Code generation | decoder-only Transformer trained on code | next-token prediction over source code |
| Depth estimation | ViT encoder + dense prediction head | per-pixel regression needs global context |
| Summarization | encoder-decoder Transformer | reads the whole input, then writes a shorter output |
| Video | spatio-temporal ViT (VideoMAE) | attention over space *and* time patches |

**FAQs**
* *What is synthetic data generation?* Creating artificial data that has the statistical properties of real data but contains no real individuals.
* *How does summarization differ from text generation?* Summarization is conditioned on a source text and must stay faithful and shorter. Open-ended generation continues a prompt freely.
* *What should you consider when choosing a GenAI application?* Task fit, model size and latency, hardware, licence, accuracy and hallucination risk, data privacy, cost, and whether it can run offline.
""")
