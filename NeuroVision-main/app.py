
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="NeuroVision AI",
    page_icon="🧠",
    layout="wide"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("neurovision_cnn.keras")

model = load_model()

st.title("🧠 NeuroVision AI")
st.subheader("An Explainable Handwriting Recognition System")

st.write("### Developed by HYDER NAVEED & HAMZA NAVEED")
st.write("**The University of Lahore**")
st.write("**Department of Artificial Intelligence**")

st.divider()

st.write(
    "Upload a handwritten digit image and NeuroVision "
    "will classify it using a Convolutional Neural Network."
)

uploaded_file = st.file_uploader(
    "Upload a digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.image(
        image,
        caption="Input Image",
        width=300
    )

    image = image.resize((28, 28))

    image_array = np.array(image)
    image_array = image_array.astype("float32") / 255.0
    image_array = image_array.reshape(1, 28, 28, 1)

    probabilities = model.predict(
        image_array,
        verbose=0
    )[0]

    prediction = np.argmax(probabilities)
    confidence = probabilities[prediction]

    st.success(f"Prediction: {prediction}")

    st.write(
        f"**Confidence: {confidence * 100:.2f}%**"
    )

    st.subheader("Top 3 Predictions")

    top_indices = np.argsort(probabilities)[-3:][::-1]

    for index in top_indices:

        st.write(
            f"Digit **{index}** — "
            f"{probabilities[index] * 100:.2f}%"
        )

        st.progress(float(probabilities[index]))

st.divider()

st.caption(
    "NeuroVision AI | The University of Lahore | "
    "Department of Artificial Intelligence"
)
