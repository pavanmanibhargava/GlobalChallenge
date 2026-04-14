import streamlit as st
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# ✅ Load model safely
model_path = os.path.join("outputs", "models", "classifier.h5")

if not os.path.exists(model_path):
    st.error("❌ Model not found! Please train the model first.")
    st.stop()

model = load_model(model_path)

# ✅ Class labels (IMPORTANT)
class_names = ["Glioma", "Meningioma", "Pituitary", "No Tumor"]

st.title("🧠 Brain Tumor Detector")

# Upload
file = st.file_uploader("📤 Upload MRI Image", type=["jpg", "png", "jpeg"])

if file:
    # ✅ Show image
    st.image(file, caption="Uploaded MRI", use_column_width=True)

    # Preprocess
    img = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img, 0)
    img = cv2.resize(img, (64, 64)) / 255.0
    img = img.reshape(1, 64, 64, 1)
    img = np.repeat(img, 3, axis=-1)

    # Prediction
    pred = model.predict(img)
    pred_class = np.argmax(pred)
    confidence = np.max(pred)

    # ✅ Show result
    st.subheader("🧾 Prediction Result")
    st.success(f"Prediction: {class_names[pred_class]}")
    st.write(f"Confidence: {confidence:.2%}")

    # ✅ Confidence message
    if confidence > 0.85:
        st.success("✅ High confidence prediction")
    elif confidence > 0.6:
        st.warning("⚠️ Medium confidence")
    else:
        st.error("❌ Low confidence prediction")

    # ✅ Show probability chart
    st.subheader("📊 Class Probabilities")

    fig, ax = plt.subplots()
    ax.bar(class_names, pred[0])
    ax.set_ylabel("Probability")
    ax.set_title("Prediction Distribution")

    st.pyplot(fig)