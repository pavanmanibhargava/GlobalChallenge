import sys
import os

# ✅ Fix path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.preprocessing import load_data
from classifier.model import build_model
import numpy as np
import matplotlib.pyplot as plt

# 📊 NEW IMPORTS (for confusion matrix)
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Paths
data_path = os.path.join(os.path.dirname(__file__), "..", "data", "Training")
output_model_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "models")
plot_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "plots")

os.makedirs(output_model_path, exist_ok=True)
os.makedirs(plot_path, exist_ok=True)

# Load data
X, y = load_data(data_path)

# Convert grayscale → RGB
X = np.repeat(X, 3, axis=-1)

# Build model
model = build_model()

# Train
history = model.fit(X, y, epochs=5, batch_size=16)

# Save model
model.save(os.path.join(output_model_path, "classifier.h5"))

# ===============================
# 📊 LOSS PLOT
# ===============================
plt.figure()
plt.plot(history.history['loss'])
plt.title("Classifier Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig(os.path.join(plot_path, "classifier_loss.png"))
plt.close()

# ===============================
# 📊 ACCURACY PLOT
# ===============================
plt.figure()
plt.plot(history.history['accuracy'])
plt.title("Classifier Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.savefig(os.path.join(plot_path, "classifier_accuracy.png"))
plt.close()

# ===============================
# 📊 CONFUSION MATRIX (IMPORTANT)
# ===============================

# Predict on training data
y_pred = model.predict(X)
y_pred_classes = np.argmax(y_pred, axis=1)

# Handle labels (one-hot or integer)
if len(y.shape) > 1:
    y_true = np.argmax(y, axis=1)
else:
    y_true = y

cm = confusion_matrix(y_true, y_pred_classes)

# Plot confusion matrix
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig(os.path.join(plot_path, "confusion_matrix.png"))
plt.close()

print("✅ Model saved + plots + confusion matrix generated!")