import os
import sys

# ✅ Fix path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import layers, models

from gan.generator import build_generator
from gan.discriminator import build_discriminator
from utils.preprocessing import load_data

latent_dim = 100

# Paths
base_path = os.path.join(os.path.dirname(__file__), "..")
data_path = os.path.join(base_path, "data", "Training")
gen_path = os.path.join(base_path, "outputs", "generated")
model_path = os.path.join(base_path, "outputs", "models")
plot_path = os.path.join(base_path, "outputs", "plots")

os.makedirs(gen_path, exist_ok=True)
os.makedirs(model_path, exist_ok=True)
os.makedirs(plot_path, exist_ok=True)

# ===============================
# LOAD DATA (IMPORTANT FIX)
# ===============================
X_train, _ = load_data(data_path)

# Normalize to [-1, 1] for GAN
X_train = (X_train - 0.5) * 2.0

# ===============================
# MODELS
# ===============================
generator = build_generator()
discriminator = build_discriminator()

discriminator.compile(loss='binary_crossentropy', optimizer=Adam(0.0002, 0.5))

# GAN Model
discriminator.trainable = False

z = layers.Input(shape=(latent_dim,))
img = generator(z)
validity = discriminator(img)

gan = models.Model(z, validity)
gan.compile(loss='binary_crossentropy', optimizer=Adam(0.0002, 0.5))

# ===============================
# LOSS TRACKING
# ===============================
d_losses = []
g_losses = []

# ===============================
# SAVE IMAGES
# ===============================
def save_images(epoch):
    noise = np.random.normal(0, 1, (5, latent_dim))
    gen_imgs = generator.predict(noise)

    for i, img in enumerate(gen_imgs):
        img = ((img + 1) * 127.5).astype('uint8')
        cv2.imwrite(os.path.join(gen_path, f"{epoch}_{i}.png"), img)

# ===============================
# TRAINING LOOP
# ===============================
def train(epochs=2000, batch_size=32):

    for epoch in range(epochs):

        idx = np.random.randint(0, X_train.shape[0], batch_size)
        real_imgs = X_train[idx]

        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        fake_imgs = generator.predict(noise, verbose=0)

        # Train Discriminator
        discriminator.trainable = True
        d_loss_real = discriminator.train_on_batch(real_imgs, np.ones((batch_size, 1)))
        d_loss_fake = discriminator.train_on_batch(fake_imgs, np.zeros((batch_size, 1)))

        # Handle list outputs safely
        d_loss = 0.5 * (float(d_loss_real) + float(d_loss_fake))

        # Train Generator
        discriminator.trainable = False
        g_loss = gan.train_on_batch(noise, np.ones((batch_size, 1)))

        g_loss = float(g_loss)

        d_losses.append(d_loss)
        g_losses.append(g_loss)

        if epoch % 200 == 0:
            print(f"Epoch {epoch} | D Loss: {d_loss:.4f} | G Loss: {g_loss:.4f}")
            save_images(epoch)

    # ===============================
    # SAVE MODEL
    # ===============================
    generator.save(os.path.join(model_path, "generator.h5"))

    # ===============================
    # PLOT GENERATOR LOSS
    # ===============================
    plt.figure()
    plt.plot(g_losses)
    plt.title("Generator Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig(os.path.join(plot_path, "generator_loss.png"))
    plt.close()

    # ===============================
    # PLOT DISCRIMINATOR LOSS
    # ===============================
    plt.figure()
    plt.plot(d_losses)
    plt.title("Discriminator Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig(os.path.join(plot_path, "discriminator_loss.png"))
    plt.close()

    print("✅ GAN training + plots completed!")

# ===============================
# RUN
# ===============================
if __name__ == "__main__":
    train()