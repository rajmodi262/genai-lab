import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import env, ui  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

ui.setup("Lab 2 · VAE", "🌌")
ui.hero(2, "Variational Autoencoder on MNIST & Fashion-MNIST",
        "The encoder outputs a <b>distribution</b> N(μ, σ²) for each image instead of a single point. A KL-divergence "
        "term pulls the latent space toward N(0, I), so <b>any random point decodes to a realistic new image</b>.",
        ["Keras 3 · custom train_step", "Reparameterisation trick", "Latent dim = 2", "Loss = BCE + KL"])

FASHION = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
DATASETS = {"MNIST digits": "mnist", "Fashion-MNIST clothing": "fashion_mnist"}

missing = [n for n in DATASETS.values() if not (env.MODELS / f"lab2_vae_{n}.weights.h5").exists()]
if missing:
    st.warning(f"Models not trained yet for: {', '.join(missing)}. Run `labs/lab2_vae/lab2_vae.ipynb` once.")
    st.stop()

choice = st.radio("Dataset", list(DATASETS), horizontal=True, label_visibility="collapsed")
name = DATASETS[choice]
labels = FASHION if name == "fashion_mnist" else [str(i) for i in range(10)]


@st.cache_resource(show_spinner="Loading the trained VAE…")
def load(name):
    from common.vae_model import load_vae
    vae = load_vae(env.MODELS / f"lab2_vae_{name}.weights.h5")
    d = np.load(env.DATA / f"{name}.npz")
    x = (d["x_test"].astype("float32") / 255.0)[..., None]
    return vae, x, d["y_test"]


vae, x_test, y_test = load(name)
hist = json.load(open(env.MODELS / f"lab2_history_{name}.json"))


def decode(z):
    return vae.decoder.predict(np.asarray(z, dtype="float32"), verbose=0)[..., 0]


def tile(imgs, cols, scale=3):
    rows = int(np.ceil(len(imgs) / cols))
    canvas = np.zeros((rows * 28, cols * 28), dtype="float32")
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        canvas[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = im
    return np.clip(np.kron(canvas, np.ones((scale, scale))), 0, 1)


ui.section("Architecture", "probabilistic encoder → sample z → decoder", "#6366f1")
ui.flow([("Input", "28×28×1", "#64748b"), ("Conv 32", "stride 2 → 14×14", "#6366f1"),
         ("Conv 64", "stride 2 → 7×7", "#6366f1"), ("Dense 128", "ReLU", "#6366f1"),
         ("μ  and  log σ²", "2 + 2", "#f59e0b"), ("z = μ + σ·ε", "ε ~ N(0, I)", "#ef4444"),
         ("Dense+Reshape", "7×7×64", "#06b6d4"), ("ConvT 64", "→14×14", "#06b6d4"),
         ("ConvT 32", "→28×28", "#06b6d4"), ("ConvT 1", "sigmoid", "#22c55e")], "#6366f1")
ui.metric_row([("Epochs", len(hist["loss"])), ("Total loss", f'{hist["val_loss"][-1]:.1f}'),
               ("Reconstruction", f'{hist["val_reconstruction"][-1]:.1f}'), ("KL-divergence", f'{hist["val_kl"][-1]:.2f}'),
               ("Parameters", f"{vae.encoder.count_params() + vae.decoder.count_params():,}")])

t1, t2, t3, t4, t5 = st.tabs(["🎛 Latent explorer", "🗺 Generated manifold", "🎲 Sample from N(0, I)",
                              "📍 Latent space", "📉 Training losses"])

with t1:
    st.markdown("Drag the two sliders to move through the 2-D latent space. Every position decodes to a new image.")
    c1, c2 = st.columns([2, 1])
    with c2:
        z0 = st.slider("z[0]", -3.0, 3.0, 0.0, 0.05)
        z1 = st.slider("z[1]", -3.0, 3.0, 0.0, 0.05)
        img = decode([[z0, z1]])[0]
        st.image(np.kron(img, np.ones((9, 9))), clamp=True, caption=f"decoder(z = [{z0:.2f}, {z1:.2f}])")
    with c1:
        @st.cache_data(show_spinner=False)
        def latent_means(name):
            zm, zlv, _ = vae.encoder.predict(x_test, batch_size=1024, verbose=0)
            return zm

        zm = latent_means(name)
        df = pd.DataFrame({"z0": zm[:, 0], "z1": zm[:, 1], "class": [labels[i] for i in y_test]}).sample(4000, random_state=0)
        fig = px.scatter(df, x="z0", y="z1", color="class", opacity=.6, template="plotly_dark", height=460,
                         color_discrete_sequence=px.colors.qualitative.Bold, category_orders={"class": labels})
        fig.add_scatter(x=[z0], y=[z1], mode="markers", marker=dict(size=18, color="white", symbol="x",
                        line=dict(width=2, color="black")), name="you are here")
        fig.update_traces(marker_size=4, selector=dict(mode="markers", name=None))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          xaxis_range=[-3.2, 3.2], yaxis_range=[-3.2, 3.2])
        st.plotly_chart(fig, use_container_width=True)

with t2:
    n = st.slider("Grid size", 8, 25, 18)
    span = st.slider("Latent range ±", 1.0, 4.0, 2.5, 0.25)
    g = np.linspace(-span, span, n)
    zs = np.array([[xi, yi] for yi in g[::-1] for xi in g])
    st.image(tile(decode(zs), n, 2), clamp=True, width="stretch",
             caption="Every tile is generated. The decoder turns an evenly spaced grid of z values into images "
                     "that blend smoothly between classes.")

with t3:
    c1, c2 = st.columns([1, 3])
    with c1:
        k = st.select_slider("Samples", [16, 32, 48], 32)
        s = st.number_input("Seed", 0, 9999, 1)
        temp = st.slider("Temperature", 0.3, 2.0, 1.0, 0.1)
    z = np.random.default_rng(int(s)).normal(size=(k, 2)) * temp
    with c2:
        st.image(tile(decode(z), 8, 3), clamp=True, width="stretch",
                 caption="z ~ N(0, I) · decoder(z). These images are not in the dataset.")

with t4:
    c1, c2 = st.columns([1, 3])
    with c1:
        cls = st.selectbox("Class", range(10), format_func=lambda i: labels[i])
        idx = np.where(y_test == cls)[0][:8]
        zm, zlv, _ = vae.encoder.predict(x_test[idx], verbose=0)
    with c2:
        st.caption("Originals")
        st.image(tile(x_test[idx, ..., 0], 8, 3), clamp=True, width="stretch")
        st.caption("Reconstructions (decoded from μ)")
        st.image(tile(decode(zm), 8, 3), clamp=True, width="stretch")
    st.dataframe(pd.DataFrame({"μ₀": zm[:, 0], "μ₁": zm[:, 1], "σ₀": np.exp(.5 * zlv[:, 0]), "σ₁": np.exp(.5 * zlv[:, 1])})
                 .style.format("{:.3f}"), width="stretch")

with t5:
    df = pd.DataFrame({"epoch": range(1, len(hist["loss"]) + 1),
                       "reconstruction": hist["val_reconstruction"], "KL": hist["val_kl"], "total": hist["val_loss"]})
    c1, c2 = st.columns(2)
    f1 = px.line(df, x="epoch", y=["total", "reconstruction"], markers=True, template="plotly_dark", height=340,
                 title="Validation loss")
    f2 = px.line(df, x="epoch", y="KL", markers=True, template="plotly_dark", height=340, title="KL-divergence")
    for f in (f1, f2):
        f.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    c1.plotly_chart(f1, use_container_width=True)
    c2.plotly_chart(f2, use_container_width=True)

ui.theory("""
**Loss:** `L = BCE(x, x̂) + KL( N(μ, σ²) ‖ N(0, I) )`, where `KL = −½ Σ (1 + log σ² − μ² − σ²)`

**Reparameterisation trick:** `z = μ + σ ⊙ ε`, with `ε ~ N(0, I)`. The randomness sits in ε, so gradients can flow through μ and σ.

| | Autoencoder (Lab 1) | VAE (Lab 2) |
|---|---|---|
| Encoder output | a single point z | a distribution N(μ, σ²) |
| Latent space | has gaps, irregular | continuous, centred on N(0, I) |
| Generating new data | needs a fitted prior | sample z ~ N(0, I) directly |
| Loss | reconstruction | reconstruction + KL |

**FAQs**
* *What is a VAE?* A generative autoencoder trained on the ELBO (reconstruction − KL).
* *How is it different from an autoencoder?* It encodes each input as a probability distribution regularised toward N(0, I).
* *What is the latent space?* The low-dimensional space of codes that capture the factors of variation.
* *What is KL-divergence for?* It keeps the posterior close to the prior, so the latent space is smooth and can be sampled.
* *Why can a VAE generate new samples?* Any z ~ N(0, I) falls in a region the decoder learned to turn into a realistic image.

**Full implementation:** `labs/lab2_vae/lab2_vae.ipynb`
""")
