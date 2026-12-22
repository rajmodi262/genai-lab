"""Same VAE definition as labs/lab2_vae/lab2_vae.ipynb, used to load the trained weights."""
import tensorflow as tf
import keras
from keras import layers

LATENT_DIM = 2   # 2-D latent space so the learned manifold can be drawn directly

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
        return self.decoder(self.encoder(x)[2])


def load_vae(path):
    vae = VAE(build_encoder(), build_decoder())
    vae(tf.zeros((1, 28, 28, 1)))
    vae.load_weights(path)
    return vae
