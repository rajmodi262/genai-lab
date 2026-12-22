"""Generates the Lab 1 and Lab 2 notebooks. Execute them with nbconvert to train + save the models."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

COMMON_SETUP = r'''import os, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import layers

ROOT = Path.cwd().parents[1] if Path.cwd().name.startswith("lab") else Path.cwd()
DATA, MODELS, OUT = ROOT / "data", ROOT / "models", ROOT / "outputs"
MODELS.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
keras.utils.set_random_seed(42)
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 10})
print("TensorFlow", tf.__version__, "| Keras", keras.__version__, "| data folder:", DATA)'''

# ----------------------------------------------------------------------------- Lab 1
lab1 = nbf.v4.new_notebook()
lab1.cells = [
    md("""# Lab 1: Autoencoder for Image Generation on MNIST
**Course:** Generative Artificial Intelligence (AID4PE54A) · **Mapped CO:** CO1

**Problem statement:** Implement an Autoencoder for image generation on the MNIST dataset.

**Objectives**
* To understand the Autoencoder architecture.
* To study and use the Autoencoder for Generative AI.

> Runs fully **offline**: MNIST is read from the local file `data/mnist.npz`."""),
    md("""## Theory
An **autoencoder** learns to copy its input to its output through a narrow **bottleneck** (the latent code *z*).

```
 input x (28×28×1) ──► ENCODER ──► z (32-d latent) ──► DECODER ──► x̂ (28×28×1)
                        compress                        reconstruct
           loss = binary cross-entropy(x, x̂)
```
* **Encoder** `Conv(32) → MaxPool → Conv(64) → MaxPool → Flatten → Dense(32)` reduces 784 pixels to 32 numbers.
* **Decoder** `Dense(7·7·64) → Reshape → Conv(64) → UpSampling → Conv(32) → UpSampling → Conv(1, sigmoid)` mirrors the encoder.
* **Max-pooling** keeps the strongest activation in each 2×2 window. It halves the spatial size, adds a little translation invariance and cuts computation.
* **Up-sampling** repeats each pixel 2×2 to double the spatial size. The following convolution then learns to fill in detail. It is the decoder's counterpart to pooling."""),
    md("## Step 1: Load the MNIST dataset"),
    code(COMMON_SETUP + r'''

d = np.load(DATA / "mnist.npz")
x_train, y_train, x_test, y_test = d["x_train"], d["y_train"], d["x_test"], d["y_test"]
print("train:", x_train.shape, " test:", x_test.shape, " pixel range:", x_train.min(), "-", x_train.max())

fig, ax = plt.subplots(2, 10, figsize=(10, 2.3))
for i, a in enumerate(ax.flat):
    a.imshow(x_train[i], cmap="gray"); a.set_title(int(y_train[i])); a.axis("off")
plt.suptitle("Sample MNIST digits"); plt.tight_layout(); plt.show()'''),
    md("## Step 2: Preprocess and normalise\nScale pixels to [0, 1] and add a channel axis, giving shape (N, 28, 28, 1)."),
    code(r'''x_train = (x_train.astype("float32") / 255.0)[..., None]
x_test = (x_test.astype("float32") / 255.0)[..., None]
print(x_train.shape, x_train.dtype, float(x_train.max()))'''),
    md("## Step 3: Define the encoder"),
    code(r'''LATENT_DIM = 32

enc_in = keras.Input(shape=(28, 28, 1), name="image")
x = layers.Conv2D(32, 3, activation="relu", padding="same", name="conv1")(enc_in)      # 28x28x32
x = layers.MaxPooling2D(2, name="maxpool1")(x)                                          # 14x14x32
x = layers.Conv2D(64, 3, activation="relu", padding="same", name="conv2")(x)           # 14x14x64
x = layers.MaxPooling2D(2, name="maxpool2")(x)                                          # 7x7x64
x = layers.Flatten(name="flatten")(x)                                                   # 3136
z = layers.Dense(LATENT_DIM, name="latent")(x)                                          # 32
encoder = keras.Model(enc_in, z, name="encoder")
encoder.summary()'''),
    md("## Step 4: Define the decoder and connect it to the encoder"),
    code(r'''dec_in = keras.Input(shape=(LATENT_DIM,), name="z")
x = layers.Dense(7 * 7 * 64, activation="relu", name="expand")(dec_in)
x = layers.Reshape((7, 7, 64), name="reshape")(x)                                       # 7x7x64
x = layers.Conv2D(64, 3, activation="relu", padding="same", name="deconv1")(x)
x = layers.UpSampling2D(2, name="upsample1")(x)                                         # 14x14x64
x = layers.Conv2D(32, 3, activation="relu", padding="same", name="deconv2")(x)
x = layers.UpSampling2D(2, name="upsample2")(x)                                         # 28x28x32
dec_out = layers.Conv2D(1, 3, activation="sigmoid", padding="same", name="pixels")(x)  # 28x28x1
decoder = keras.Model(dec_in, dec_out, name="decoder")
decoder.summary()

autoencoder = keras.Model(enc_in, decoder(encoder(enc_in)), name="autoencoder")
autoencoder.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["mse"])
autoencoder.summary()'''),
    md("## Step 5: Train the autoencoder\nThe **input is also the target**: the network learns to reconstruct its own input."),
    code(r'''EPOCHS, BATCH = 12, 256
t0 = time.time()
history = autoencoder.fit(x_train, x_train, epochs=EPOCHS, batch_size=BATCH, shuffle=True,
                          validation_data=(x_test, x_test), verbose=2)
print(f"Training time: {time.time() - t0:.0f} s")

h = history.history
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].plot(h["loss"], "o-", label="train"); ax[0].plot(h["val_loss"], "o-", label="validation")
ax[0].set_title("Binary cross-entropy loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
ax[1].plot(h["mse"], "o-", label="train"); ax[1].plot(h["val_mse"], "o-", label="validation")
ax[1].set_title("Mean squared error"); ax[1].set_xlabel("epoch"); ax[1].legend()
plt.tight_layout(); plt.savefig(OUT / "lab1_loss.png"); plt.show()'''),
    md("## Step 6: Reconstruct test images"),
    code(r'''recon = autoencoder.predict(x_test[:12], verbose=0)
fig, ax = plt.subplots(2, 12, figsize=(12, 2.4))
for i in range(12):
    ax[0, i].imshow(x_test[i, ..., 0], cmap="gray"); ax[0, i].axis("off")
    ax[1, i].imshow(recon[i, ..., 0], cmap="gray"); ax[1, i].axis("off")
ax[0, 0].set_title("original", loc="left"); ax[1, 0].set_title("reconstructed", loc="left")
plt.tight_layout(); plt.savefig(OUT / "lab1_reconstruction.png"); plt.show()
print("Test reconstruction MSE:", float(np.mean((autoencoder.predict(x_test, verbose=0) - x_test) ** 2)))'''),
    md("## Step 7: Generate new digits from the latent space\n"
       "A plain autoencoder has no prior over *z*. To generate, we fit a Gaussian to the training codes, "
       "sample new *z* vectors from it and decode them. We also **interpolate** between two digits in latent space."),
    code(r'''codes = encoder.predict(x_train, batch_size=1024, verbose=0)
mu, cov = codes.mean(0), np.cov(codes, rowvar=False)
np.savez(MODELS / "lab1_latent_stats.npz", mu=mu, cov=cov)

rng = np.random.default_rng(7)
z_new = rng.multivariate_normal(mu, cov, size=32).astype("float32")
gen = decoder.predict(z_new, verbose=0)
fig, ax = plt.subplots(4, 8, figsize=(8, 4.2))
for i, a in enumerate(ax.flat):
    a.imshow(gen[i, ..., 0], cmap="gray"); a.axis("off")
plt.suptitle("Brand-new digits sampled from the latent space"); plt.tight_layout()
plt.savefig(OUT / "lab1_generated.png"); plt.show()

za, zb = encoder.predict(x_test[[3, 2]], verbose=0)  # a '0' and a '1'
steps = np.linspace(0, 1, 10)[:, None]
interp = decoder.predict(((1 - steps) * za + steps * zb).astype("float32"), verbose=0)
fig, ax = plt.subplots(1, 10, figsize=(10, 1.4))
for i, a in enumerate(ax):
    a.imshow(interp[i, ..., 0], cmap="gray"); a.axis("off")
plt.suptitle("Latent-space interpolation"); plt.tight_layout(); plt.savefig(OUT / "lab1_interpolation.png"); plt.show()'''),
    md("## Step 8: Visualise the latent space (PCA to 2-D)"),
    code(r'''test_codes = encoder.predict(x_test, batch_size=1024, verbose=0)
c = test_codes - test_codes.mean(0)
_, _, vt = np.linalg.svd(c, full_matrices=False)
p2 = c @ vt[:2].T
plt.figure(figsize=(6.5, 5.5))
sc = plt.scatter(p2[:, 0], p2[:, 1], c=y_test, cmap="tab10", s=3)
plt.colorbar(sc, label="digit"); plt.title("32-d latent codes projected to 2-D (PCA)")
plt.tight_layout(); plt.savefig(OUT / "lab1_latent_pca.png"); plt.show()'''),
    md("## Step 9: Save the trained model"),
    code(r'''autoencoder.save(MODELS / "lab1_autoencoder.keras")
encoder.save(MODELS / "lab1_encoder.keras"); decoder.save(MODELS / "lab1_decoder.keras")
json.dump(history.history, open(MODELS / "lab1_history.json", "w"))
print("saved to", MODELS)'''),
    md("""## Result and conclusion
The convolutional autoencoder compressed each 784-pixel MNIST digit into a **32-dimensional latent vector** and reconstructed it with low error. Decoding vectors sampled from the latent distribution produced **new digit-like images**, and interpolating between two codes gave a smooth morph between digits. The latent space is not regularised, so some samples are blurry or ambiguous. This limitation motivates the **Variational Autoencoder** in Lab 2.

## FAQs
* **What is an autoencoder?** A neural network trained to reproduce its input through a low-dimensional bottleneck. It is unsupervised, because the label is the input itself.
* **What do the encoder and decoder do?** The encoder compresses the input into a latent code. The decoder reconstructs the input from that code.
* **Why use a latent representation?** It forces the network to keep only the most important factors of variation. This is useful for compression, denoising, anomaly detection and generation.
* **What is max-pooling for?** It downsamples feature maps by taking the maximum in each window. This reduces size and computation and adds some translation invariance.
* **What is up-sampling for?** It increases spatial resolution in the decoder, by repeating pixels, so the image can be rebuilt back to 28×28."""),
]

# ----------------------------------------------------------------------------- Lab 2
VAE_DEF = r'''LATENT_DIM = 2   # 2-D latent space so the learned manifold can be drawn directly

class Sampling(layers.Layer):
    """Reparameterisation trick: z = mu + sigma * eps, eps ~ N(0, I)."""
    def call(self, inputs):
        z_mean, z_log_var = inputs
        eps = keras.random.normal(tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * eps

def build_encoder():
    i = keras.Input(shape=(28, 28, 1), name="image")
    x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu", name="conv1")(i)   # 14x14x32
    x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu", name="conv2")(x)   # 7x7x64
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu", name="dense")(x)
    z_mean = layers.Dense(LATENT_DIM, name="z_mean")(x)
    z_log_var = layers.Dense(LATENT_DIM, name="z_log_var")(x)
    z = Sampling(name="sampling")([z_mean, z_log_var])
    return keras.Model(i, [z_mean, z_log_var, z], name="encoder")

def build_decoder():
    i = keras.Input(shape=(LATENT_DIM,), name="z")
    x = layers.Dense(7 * 7 * 64, activation="relu")(i)
    x = layers.Reshape((7, 7, 64))(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu", name="deconv1")(x)  # 14x14
    x = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu", name="deconv2")(x)  # 28x28
    o = layers.Conv2DTranspose(1, 3, padding="same", activation="sigmoid", name="pixels")(x)
    return keras.Model(i, o, name="decoder")

class VAE(keras.Model):
    def __init__(self, encoder, decoder, **kw):
        super().__init__(**kw)
        self.encoder, self.decoder = encoder, decoder
        self.total = keras.metrics.Mean(name="loss")
        self.rec = keras.metrics.Mean(name="reconstruction")
        self.kl = keras.metrics.Mean(name="kl")

    @property
    def metrics(self):
        return [self.total, self.rec, self.kl]

    def vae_losses(self, x):
        z_mean, z_log_var, z = self.encoder(x)
        x_hat = self.decoder(z)
        rec = tf.reduce_mean(tf.reduce_sum(keras.losses.binary_crossentropy(x, x_hat), axis=(1, 2)))
        kl = tf.reduce_mean(tf.reduce_sum(-0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)), axis=1))
        return rec + kl, rec, kl

    def train_step(self, data):
        with tf.GradientTape() as tape:
            loss, rec, kl = self.vae_losses(data)
        grads = tape.gradient(loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        for m, v in zip(self.metrics, (loss, rec, kl)):
            m.update_state(v)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        loss, rec, kl = self.vae_losses(data)
        for m, v in zip(self.metrics, (loss, rec, kl)):
            m.update_state(v)
        return {m.name: m.result() for m in self.metrics}

    def call(self, x):
        return self.decoder(self.encoder(x)[2])'''

TRAIN_ONE = r'''def train_vae(name, epochs):
    d = np.load(DATA / f"{name}.npz")
    xtr = (d["x_train"].astype("float32") / 255.0)[..., None]
    xte = (d["x_test"].astype("float32") / 255.0)[..., None]
    vae = VAE(build_encoder(), build_decoder())
    vae.compile(optimizer=keras.optimizers.Adam(1e-3))
    t0 = time.time()
    h = vae.fit(xtr, epochs=epochs, batch_size=128, validation_data=(xte,), verbose=2)
    print(f"{name}: trained in {time.time() - t0:.0f} s")
    vae(xte[:1])  # build the subclassed model so its weights can be saved
    vae.save_weights(MODELS / f"lab2_vae_{name}.weights.h5")
    json.dump(h.history, open(MODELS / f"lab2_history_{name}.json", "w"))
    return vae, h.history, xte, d["y_test"]'''

PLOTS = r'''def plot_all(name, vae, hist, xte, yte, class_names=None):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
    for a, k, t in zip(ax, ["loss", "reconstruction", "kl"], ["Total loss", "Reconstruction loss", "KL-divergence"]):
        a.plot(hist[k], "o-", label="train"); a.plot(hist["val_" + k], "o-", label="validation")
        a.set_title(f"{name}: {t}"); a.set_xlabel("epoch"); a.legend()
    plt.tight_layout(); plt.savefig(OUT / f"lab2_{name}_loss.png"); plt.show()

    # reconstructions
    r = vae.predict(xte[:10], verbose=0)
    fig, ax = plt.subplots(2, 10, figsize=(10, 2.2))
    for i in range(10):
        ax[0, i].imshow(xte[i, ..., 0], cmap="gray"); ax[0, i].axis("off")
        ax[1, i].imshow(r[i, ..., 0], cmap="gray"); ax[1, i].axis("off")
    plt.suptitle(f"{name}: original (top) vs reconstruction (bottom)"); plt.tight_layout(); plt.show()

    # latent space coloured by class
    zm, _, _ = vae.encoder.predict(xte, batch_size=1024, verbose=0)
    plt.figure(figsize=(6.5, 5.5))
    sc = plt.scatter(zm[:, 0], zm[:, 1], c=yte, cmap="tab10", s=3)
    cb = plt.colorbar(sc, ticks=range(10))
    if class_names: cb.ax.set_yticklabels(class_names)
    plt.xlabel("z[0]"); plt.ylabel("z[1]"); plt.title(f"{name}: latent means of the test set")
    plt.tight_layout(); plt.savefig(OUT / f"lab2_{name}_latent.png"); plt.show()

    # generated manifold: decode a grid of z values drawn from the prior N(0, I)
    n, s = 20, 28
    grid = np.linspace(-2.5, 2.5, n)
    zs = np.array([[xi, yi] for yi in grid[::-1] for xi in grid], dtype="float32")
    imgs = vae.decoder.predict(zs, verbose=0)[..., 0]
    canvas = imgs.reshape(n, n, s, s).transpose(0, 2, 1, 3).reshape(n * s, n * s)
    plt.figure(figsize=(8, 8)); plt.imshow(canvas, cmap="gray"); plt.axis("off")
    plt.title(f"{name}: images GENERATED by decoding a 20×20 grid of the latent space")
    plt.tight_layout(); plt.savefig(OUT / f"lab2_{name}_manifold.png"); plt.show()

    # random samples from the prior
    z = np.random.default_rng(1).normal(size=(24, LATENT_DIM)).astype("float32")
    g = vae.decoder.predict(z, verbose=0)
    fig, ax = plt.subplots(3, 8, figsize=(8, 3.2))
    for i, a in enumerate(ax.flat):
        a.imshow(g[i, ..., 0], cmap="gray"); a.axis("off")
    plt.suptitle(f"{name}: new samples, z ~ N(0, I)"); plt.tight_layout(); plt.show()'''

lab2 = nbf.v4.new_notebook()
lab2.cells = [
    md("""# Lab 2: Variational Autoencoder for Image Generation on MNIST and Fashion-MNIST
**Course:** Generative Artificial Intelligence (AID4PE54A) · **Mapped CO:** CO1

**Problem statement:** Implement a Variational Autoencoder for image generation on the MNIST and Fashion-MNIST datasets.

> Runs fully **offline**: both datasets are read from `data/*.npz`."""),
    md("""## Theory
A **VAE** is a probabilistic autoencoder. The encoder outputs a *distribution* q(z|x) = N(μ, σ²) instead of a single point. A sample z is decoded by p(x|z).

```
 x ──► Conv(32,s2) ► Conv(64,s2) ► Dense(128) ─┬─► μ (2)        ┐
                                                └─► log σ² (2)  ┴─► z = μ + σ·ε  ──► Dense ► ConvT(64) ► ConvT(32) ► ConvT(1) ──► x̂
                                                                  ε ~ N(0, I)  (reparameterisation trick)
 loss = reconstruction BCE(x, x̂)  +  KL( N(μ,σ²) ‖ N(0,I) )
```
* The **KL-divergence** term pulls every q(z|x) toward the standard normal prior. The latent space becomes **continuous and densely packed**.
* Because the latent space matches N(0, I), we can **sample any z ~ N(0, I) and decode it into a new, realistic image**. A plain autoencoder (Lab 1) cannot do this reliably.
* The **reparameterisation trick** moves randomness into ε. Gradients can then flow through μ and σ.

### Pseudocode
```
load MNIST / Fashion-MNIST, scale to [0,1]
encoder(x) -> mu, logvar ; z = mu + exp(0.5*logvar) * eps
decoder(z) -> x_hat
loss = sum BCE(x, x_hat) + (-0.5) * sum(1 + logvar - mu^2 - exp(logvar))
train with Adam ; generate: z ~ N(0,I) -> decoder(z)
```"""),
    md("## Step 1: Setup and data preview"),
    code(COMMON_SETUP + r'''

FASHION = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
fig, ax = plt.subplots(2, 10, figsize=(10, 2.4))
for row, name in enumerate(["mnist", "fashion_mnist"]):
    d = np.load(DATA / f"{name}.npz")
    for i in range(10):
        ax[row, i].imshow(d["x_train"][i], cmap="gray"); ax[row, i].axis("off")
        ax[row, i].set_title(FASHION[d["y_train"][i]] if row else int(d["y_train"][i]), fontsize=7)
plt.suptitle("MNIST (top) and Fashion-MNIST (bottom)"); plt.tight_layout(); plt.show()'''),
    md("## Step 2: Encoder, sampling layer, decoder and the VAE model with a custom training step"),
    code(VAE_DEF + r'''

build_encoder().summary()
build_decoder().summary()'''),
    md("## Step 3: Train on MNIST"),
    code(TRAIN_ONE + "\n\n" + PLOTS + r'''

EPOCHS = 10
vae_m, hist_m, xte_m, yte_m = train_vae("mnist", EPOCHS)'''),
    md("## Step 4: MNIST results (loss, reconstruction, latent space, generated images)"),
    code(r'''plot_all("mnist", vae_m, hist_m, xte_m, yte_m)'''),
    md("## Step 5: Train on Fashion-MNIST"),
    code(r'''vae_f, hist_f, xte_f, yte_f = train_vae("fashion_mnist", EPOCHS)'''),
    md("## Step 6: Fashion-MNIST results"),
    code(r'''plot_all("fashion_mnist", vae_f, hist_f, xte_f, yte_f, FASHION)'''),
    md("""## Result and conclusion
Two VAEs with a 2-D latent space were trained, one on MNIST and one on Fashion-MNIST. The latent plots show each class in its own region of a **smooth, continuous** space centred on the origin. Decoding a grid of latent points **generates new images that morph gradually** between classes, such as a 0 turning into a 6 or a sneaker turning into an ankle boot. Samples drawn directly from N(0, I) are realistic, which shows the VAE is a true **generative model**. Outputs are slightly blurry. This is a known effect of the pixel-wise likelihood and the small 2-D latent space.

## FAQs
* **What is a VAE?** A generative autoencoder whose encoder outputs the mean and variance of a Gaussian over the latent space. It is trained to maximise the evidence lower bound (ELBO): reconstruction minus KL.
* **How is a VAE different from a conventional autoencoder?** An AE maps each input to a single point and its latent space has gaps. A VAE maps each input to a distribution regularised toward N(0, I), so the space is continuous and can be sampled.
* **What is the latent space?** The low-dimensional space of codes z that captures the factors of variation in the data, such as stroke thickness, slant and garment type.
* **What is the KL-divergence for?** It measures how far q(z|x) is from the prior N(0, I). Penalising it organises the latent space so that random samples decode to valid images.
* **Why can a VAE generate new samples?** Training forces the aggregate posterior to match N(0, I). Any z drawn from N(0, I) therefore lands in a region the decoder has learned to turn into a realistic image."""),
]

for nb, name in [(lab1, "lab1_autoencoder"), (lab2, "lab2_vae")]:
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    d = ROOT / "labs" / name
    d.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, d / f"{name}.ipynb")
    print("wrote", d / f"{name}.ipynb")
