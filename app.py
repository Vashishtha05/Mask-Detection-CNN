import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2 # type: ignore

st.set_page_config(
    page_title="Face Mask Detection",
    page_icon="😷",
    layout="wide"
)


st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 15% 20%, rgba(59,130,246,0.12), transparent 40%),
        radial-gradient(circle at 80% 80%, rgba(16,185,129,0.12), transparent 40%),
        linear-gradient(120deg,#f8fafc,#eef2f7);
}

.title {
    font-size:40px;
    font-weight:700;
    text-align:center;
    color:#0f172a;
}

.subtitle {
    text-align:center;
    color:#475569;
    margin-bottom:30px;
}

.card {
    background:white;
    padding:25px;
    border-radius:14px;
    box-shadow:0 8px 20px rgba(0,0,0,0.05);
}

.result-good {
    background:#dcfce7;
    padding:20px;
    border-radius:10px;
    text-align:center;
    font-size:22px;
    color:#166534;
    font-weight:600;
}

.result-bad {
    background:#fee2e2;
    padding:20px;
    border-radius:10px;
    text-align:center;
    font-size:22px;
    color:#991b1b;
    font-weight:600;
}

</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">😷 Face Mask Detection CNN</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Deep Learning Computer Vision Project using TensorFlow</div>', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model.h5")
    return model

model = load_model()

col1, col2 = st.columns([1,1])

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload Face Image",
        type=["jpg","png","jpeg"]
    )

    st.markdown('</div>', unsafe_allow_html=True)

def preprocess_image(image):
    image = image.resize((128,128))
    image = np.array(image)
    image = image / 255.0
    image = np.reshape(image, [1,128,128,3])
    return image

with col2:

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(image, caption="Uploaded Image", use_column_width=True)

        processed_image = preprocess_image(image)

        prediction = model.predict(processed_image)
        pred_label = np.argmax(prediction)

        st.progress(float(np.max(prediction)))

        if pred_label == 0:
            st.markdown(
                '<div class="result-good">✅ Person is Wearing a Mask</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="result-bad">⚠️ Person is NOT Wearing a Mask</div>',
                unsafe_allow_html=True
            )

st.write("")
st.markdown("---")
st.caption("CNN Computer Vision Project • Built with TensorFlow + Streamlit")
