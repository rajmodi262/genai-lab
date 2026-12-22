import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import env, ui  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

ui.setup("Lab 1 · Autoencoder", "🧩")
ui.hero(1, "Autoencoder for Image Generation on MNIST",
        "A convolutional encoder compresses each 28×28 digit to a 32-number latent code. A mirrored decoder "
        "rebuilds it. Sampling that latent space then generates brand-new digits.",
        ["Keras 3 · TensorFlow", "MNIST · 70,000 images", "Latent dim = 32", "MaxPooling + UpSampling"])

MODEL = env.MODELS / "lab1_autoencoder.keras"
if not MODEL.exists():
    st.warning("The trained model isn't there yet. Run `labs/lab1_autoencoder/lab1_autoencoder.ipynb` once to train it.")
    st.stop()


@st.cache_resource(show_spinner="Loading the trained autoencoder…")
def load():
    import keras
    enc = keras.models.load_model(env.MODELS / "lab1_encoder.keras")
    dec = keras.models.load_model(env.MODELS / "lab1_decoder.keras")
    stats = np.load(env.MODELS / "lab1_latent_stats.npz")
    d = np.load(env.DATA / "mnist.npz")
    x = (d["x_test"].astype("float32") / 255.0)[..., None]
    return enc, dec, stats["mu"], stats["cov"], x, d["y_test"]


enc, dec, mu, cov, x_test, y_test = load()


def grid(imgs, cols, scale=2):
    """Tile N×28×28 images into one big array for st.image."""
    n = len(imgs)
    rows = int(np.ceil(n / cols))
    canvas = np.full((rows * 30, cols * 30), 0.13, dtype="float32")
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        canvas[r * 30 + 1:r * 30 + 29, c * 30 + 1:c * 30 + 29] = im
    canvas = np.kron(canvas, np.ones((scale, scale)))
    return np.clip(canvas, 0, 1)


ui.section("Architecture", "encoder → 32-d latent → decoder")
ui.flow([("Input", "28×28×1", "#64748b"), ("Conv 32", "3×3 ReLU", None), ("MaxPool", "→14×14", "#a855f7"),
         ("Conv 64", "3×3 ReLU", None), ("MaxPool", "→7×7", "#a855f7"), ("Dense", "latent z = 32", "#f59e0b"),
         ("Dense+Reshape", "7×7×64", "#06b6d4"), ("Conv 64", "3×3", "#06b6d4"), ("UpSample", "→14×14", "#22d3ee"),
         ("Conv 32", "3×3", "#06b6d4"), ("UpSample", "→28×28", "#22d3ee"), ("Conv 1", "sigmoid", "#22c55e")])

hist = json.load(open(env.MODELS / "lab1_history.json"))
ui.metric_row([("Epochs trained", len(hist["loss"])), ("Final train loss", f'{hist["loss"][-1]:.4f}'),
               ("Final val loss", f'{hist["val_loss"][-1]:.4f}'), ("Val MSE", f'{hist["val_mse"][-1]:.4f}'),
               ("Parameters", f"{enc.count_params() + dec.count_params():,}")])

t1, t2, t3, t4, t5 = st.tabs(["🔁 Reconstruct", "✨ Generate new digits", "🌈 Interpolate", "🗺 Latent space", "📉 Training"])

with t1:
    c1, c2 = st.columns([1, 3])
    with c1:
        digit = st.selectbox("Pick a digit class", ["any"] + list(range(10)))
        n = st.slider("How many images", 6, 24, 12, 6)
        noise = st.slider("Add noise to input", 0.0, 0.6, 0.0, 0.05, help="Shows how robust the learned code is")
        seed = st.number_input("Random seed", 0, 9999, 3)
    rng = np.random.default_rng(int(seed))
    pool = np.arange(len(x_test)) if digit == "any" else np.where(y_test == digit)[0]
    idx = rng.choice(pool, n, replace=False)
    xin = np.clip(x_test[idx] + noise * rng.normal(size=x_test[idx].shape), 0, 1).astype("float32")
    rec = dec.predict(enc.predict(xin, verbose=0), verbose=0)
    with c2:
        st.caption("Input images")
        st.image(grid(xin[..., 0], n // 2 if n > 12 else n), clamp=True, width="stretch")
        st.caption("Reconstructed by the autoencoder")
        st.image(grid(rec[..., 0], n // 2 if n > 12 else n), clamp=True, width="stretch")
        st.metric("Mean squared reconstruction error", f"{float(np.mean((rec - x_test[idx]) ** 2)):.5f}")

with t2:
    st.markdown("A plain autoencoder has no built-in prior, so we fit a **Gaussian to the training latent codes** and "
                "sample new codes from it. The decoder turns each code into an image that was **never in the dataset**.")
    c1, c2 = st.columns([1, 3])
    with c1:
        temp = st.slider("Temperature (spread of samples)", 0.2, 2.0, 1.0, 0.1)
        count = st.select_slider("Number of samples", [16, 32, 48, 64], 32)
        gseed = st.number_input("Seed", 0, 9999, 42, key="gseed")
        st.button("🎲 Generate again", key="regen", on_click=lambda: st.session_state.update(gseed=int(gseed) + 1))
    rng = np.random.default_rng(int(gseed))
    z = mu + temp * (rng.multivariate_normal(np.zeros_like(mu), cov, size=count))
    gen = dec.predict(z.astype("float32"), verbose=0)
    with c2:
        st.image(grid(gen[..., 0], 8, 3), clamp=True, width="stretch")

with t3:
    c1, c2, c3 = st.columns(3)
    a = c1.selectbox("From digit", range(10), 0)
    b = c2.selectbox("To digit", range(10), 8)
    steps = c3.slider("Steps", 6, 16, 10)
    ia = np.where(y_test == a)[0][0]
    ib = np.where(y_test == b)[0][0]
    za, zb = enc.predict(x_test[[ia, ib]], verbose=0)
    w = np.linspace(0, 1, steps)[:, None]
    morph = dec.predict(((1 - w) * za + w * zb).astype("float32"), verbose=0)
    st.image(grid(morph[..., 0], steps, 3), clamp=True, width="stretch")
    st.caption("Walking in a straight line through the 32-d latent space and decoding each point.")

with t4:
    @st.cache_data(show_spinner="Encoding 10,000 test images…")
    def pca_codes():
        c = enc.predict(x_test, batch_size=1024, verbose=0)
        c = c - c.mean(0)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        return c @ vt[:2].T

    p = pca_codes()
    df = pd.DataFrame({"PC1": p[:, 0], "PC2": p[:, 1], "digit": y_test.astype(str)})
    fig = px.scatter(df.sample(5000, random_state=0), x="PC1", y="PC2", color="digit", opacity=.75,
                     color_discrete_sequence=px.colors.qualitative.Bold, template="plotly_dark", height=520,
                     category_orders={"digit": [str(i) for i in range(10)]})
    fig.update_traces(marker_size=4)
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend_title="digit")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("32-d latent codes projected to 2-D with PCA. The same digits cluster together even though no labels were used in training.")

with t5:
    df = pd.DataFrame({"epoch": range(1, len(hist["loss"]) + 1), "train": hist["loss"], "validation": hist["val_loss"]})
    fig = px.line(df, x="epoch", y=["train", "validation"], markers=True, template="plotly_dark", height=380,
                  labels={"value": "binary cross-entropy", "variable": ""})
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

ui.theory("""
**Autoencoder:** an unsupervised network trained so that output ≈ input through a narrow bottleneck. Loss is binary cross-entropy(x, x̂).

| Part | Layers | Role |
|---|---|---|
| Encoder | Conv(32) → MaxPool → Conv(64) → MaxPool → Dense(32) | compresses 784 pixels into 32 numbers |
| Latent z | 32-d vector | compact representation of the important features |
| Decoder | Dense → Reshape → Conv(64) → UpSample → Conv(32) → UpSample → Conv(1, sigmoid) | reconstructs the image |

* **Max-pooling** keeps the maximum of each 2×2 window. It halves the resolution, adds translation invariance and reduces computation.
* **Up-sampling** repeats pixels to double the resolution. The next convolution learns to sharpen the result.

**FAQs**
* *What is an autoencoder?* A network that learns to reproduce its input through a low-dimensional code.
* *What do the encoder and decoder do?* The encoder compresses (x → z). The decoder reconstructs (z → x̂).
* *Why use a latent representation?* It forces the network to learn the essential factors of variation, which helps compression, denoising and generation.
* *What is max-pooling for?* Downsampling and robustness to small shifts.
* *What is up-sampling for?* Restoring spatial size in the decoder.

**Full implementation:** `labs/lab1_autoencoder/lab1_autoencoder.ipynb`
""")
