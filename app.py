import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Tomato Leaf Disease Detection", page_icon="🌱")

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        BASE_DIR / "EfficientNetB0.keras", compile=False
    )
    with open(BASE_DIR / "classes.json", encoding="utf-8") as file:
        classes = json.load(file)
    if len(classes) != model.output_shape[-1]:
        raise ValueError("Class labels do not match the model output.")
    return model, classes

st.title("🌱 Tomato Leaf Disease Detection")
st.subheader("AI-Powered Smart Agriculture")
st.caption("MIS5306 - Machine Learning Assessment 3")
st.write("Upload a tomato leaf image to identify its possible disease category.")
st.caption("EfficientNetB0 | Test accuracy: 97.32%")

uploaded_image = st.file_uploader(
    "Upload tomato leaf image", type=["jpg", "jpeg", "png"]
)

if uploaded_image is not None:
    try:
        image = Image.open(uploaded_image).convert("RGB")
        st.image(image, caption="Uploaded tomato leaf", width=350)

        if st.button("Detect Disease", type="primary"):
            with st.spinner("Analysing image..."):
                model, classes = load_model()
                pixels = np.asarray(image, dtype=np.float32)
                pixels = tf.image.resize(pixels, (224, 224))
                batch = tf.expand_dims(pixels, axis=0)
                probabilities = model.predict(batch, verbose=0)[0]
                top_three = np.argsort(probabilities)[::-1][:3]

            index = int(top_three[0])
            category = classes[index].replace("_", " ")
            confidence = float(probabilities[index])

            if category.lower() == "healthy":
                st.success(f"Predicted category: {category}")
            else:
                st.warning(f"Predicted category: {category}")

            st.metric("Model confidence", f"{confidence:.2%}")
            st.progress(float(np.clip(confidence, 0, 1)))
            st.subheader("Top 3 classification probabilities")
            for i in top_three:
                name = classes[int(i)].replace("_", " ")
                st.write(f"{name}: {probabilities[i]:.2%}")

    except Exception as error:
        st.error(f"Unable to process the image: {error}")

st.caption("Educational prototype. Model confidence is not a confirmed agricultural diagnosis.")
st.divider()
st.caption("EfficientNetB0 | TensorFlow | Streamlit")
