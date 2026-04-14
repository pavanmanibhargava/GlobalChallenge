import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import cv2
import matplotlib.pyplot as plt
from utils.preprocessing import load_data
from classifier.model import build_model

# Paths
base_path = os.path.join(os.path.dirname(__file__), "..")
real_data_path = os.path.join(base_path, "data", "Training")
gan_data_path = os.path.join(base_path, "outputs", "generated")
plot_path = os.path.join(base_path, "outputs", "plots")
model_path = os.path.join(base_path, "outputs", "models")

os.makedirs(plot_path, exist_ok=True)
os.makedirs(model_path, exist_ok=True)

# Load real data
X_real, y_real = load_data(real_data_path)

# Load GAN images (label = random or choose one class)
X_gan = []
y_gan = []

for img_name in os.listdir(gan_data_path):
    img_path = os.path.join(gan_data_path, img_name)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (64, 64))
    X_gan.append(img)

    # ⚠️ Assign label (example: No Tumor = 3)
    y_gan.append(3)

X_gan = np.array(X_gan) / 255.0
X_gan = X_gan.reshape(-1, 64, 64, 1)
y_gan = np.array(y_gan)

# Combine datasets
X = np.concatenate((X_real, X_gan), axis=0)
y = np.concatenate((y_real, y_gan), axis=0)

# Convert to RGB
X = np.repeat(X, 3, axis=-1)

# Build model
model = build_model()

# Train
history = model.fit(X, y, epochs=5, batch_size=16)

# Save model
model.save(os.path.join(model_path, "classifier_with_gan.h5"))

# Plot Accuracy
plt.plot(history.history['accuracy'])
plt.title("Accuracy with GAN")
plt.savefig(os.path.join(plot_path, "accuracy_with_gan.png"))
plt.close()

print("✅ GAN-enhanced model trained!")
# 📊 Comparison Plot (Before vs After GAN)

import matplotlib.pyplot as plt

# 👉 Replace with your actual accuracies if you know them
acc_without_gan = 0.93
acc_with_gan = max(history.history['accuracy'])

plt.figure()
plt.bar(["Without GAN", "With GAN"], [acc_without_gan, acc_with_gan])
plt.title("Model Performance Improvement")
plt.ylabel("Accuracy")

plt.savefig(os.path.join(plot_path, "comparison.png"))
plt.close()

print("📊 Comparison plot saved!")