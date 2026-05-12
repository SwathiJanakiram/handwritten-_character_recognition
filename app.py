import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from streamlit_drawable_canvas import st_canvas
import cv2

# ==============================
# Page Config
# ==============================
st.set_page_config(
    page_title="Handwritten Character Recognition",
    page_icon="✍",
    layout="wide"
)

# ==============================
# Custom CSS Styling
# ==============================
st.markdown("""
    <style>
    .title {
        font-size:40px !important;
        font-weight:700;
        text-align:center;
        color:#2E86C1;
    }
    .subtitle {
        text-align:center;
        font-size:18px;
        color:gray;
        margin-bottom:30px;
    }
    .prediction-box {
        padding:20px;
        border-radius:15px;
        background-color:#F4F6F7;
        text-align:center;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# ==============================
# Load Model
# ==============================
model = tf.keras.models.load_model("character_model_36.h5")

classes = ['0','1','2','3','4','5','6','7','8','9'] + [chr(i) for i in range(65,91)]

# ==============================
# Preprocessing Functions
# ==============================

# For uploaded dataset-style images (white on black)
def preprocess_upload(img):
    img = img.convert("L")
    img = np.array(img)
    img = cv2.resize(img, (28, 28))
    img = img / 255.0
    img = img.reshape(1, 28, 28, 1)
    return img


# For drawn images (black on white → needs inversion)
def preprocess_draw(img):
    img = img.convert("L")
    img = np.array(img)
    img = cv2.resize(img, (28, 28))

    # Invert because canvas is black on white
    img = 255 - img

    img = img / 255.0
    img = img.reshape(1, 28, 28, 1)
    return img


# ==============================
# Header
# ==============================
st.markdown('<p class="title">✍ Handwritten Character Recognition</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Deep Learning Mini Project | CNN Model (0–9 + A–Z)</p>', unsafe_allow_html=True)

# ==============================
# Sidebar
# ==============================
st.sidebar.title("Navigation")
page = st.sidebar.radio("Choose Input Method", ["Upload Image", "Draw Character"])

# ==============================
# Prediction Display
# ==============================
def show_prediction(prediction):
    pred_class = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
    st.markdown(f"## Prediction: **{classes[pred_class]}**")
    st.markdown(f"### Confidence: {confidence:.2f}%")
    st.markdown('</div>', unsafe_allow_html=True)

    st.subheader("Top 3 Predictions")
    top3 = np.argsort(prediction[0])[-3:][::-1]

    for idx in top3:
        st.write(f"{classes[idx]}")
        st.progress(float(prediction[0][idx]))

# ==============================
# PAGE 1: Upload Image
# ==============================
if page == "Upload Image":

    col1, col2 = st.columns([1,1])

    with col1:
        uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, width=250)

    with col2:
        if uploaded_file:
            processed = preprocess_upload(image)
            prediction = model.predict(processed, verbose=0)
            show_prediction(prediction)

# ==============================
# PAGE 2: Draw Character
# ==============================
elif page == "Draw Character":

    col1, col2 = st.columns([1,1])

    with col1:
        canvas_result = st_canvas(
            fill_color="white",
            stroke_width=8,
            stroke_color="black",
            background_color="white",
            height=280,
            width=280,
            drawing_mode="freedraw",
            key="canvas",
        )

    with col2:
        if canvas_result.image_data is not None:
            img = canvas_result.image_data.astype("uint8")
            img = Image.fromarray(img)

            processed = preprocess_draw(img)
            prediction = model.predict(processed, verbose=0)
            show_prediction(prediction)

# ==============================
# Footer
# ==============================
st.markdown("---")
st.markdown("Developed as a Deep Learning Mini Project using CNN Architecture.")