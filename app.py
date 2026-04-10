import streamlit as st
import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("model/emotion_model.h5")

labels = ['angry','disgust','fear','happy','neutral','sad','surprise']

st.title("🎭 Emotion Detection AI App")

uploaded_file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face = cv2.resize(gray, (48,48))
    face = face.astype("float32") / 255.0
    face = np.expand_dims(face, axis=(0,-1))

    pred = model.predict(face)
    label = labels[np.argmax(pred)]

    st.image(image, channels="BGR")
    st.success(f"Detected Emotion: {label}")