import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="🔢", layout="wide")

st.markdown("""
    <style>
    .main-header { font-size: 42px; font-weight: 800; color: #4B6BFF; text-align: center; margin-bottom: 0px; }
    .sub-header { font-size: 18px; color: #A0A0A0; text-align: center; margin-bottom: 30px; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">🔢 Handwritten Digit Recognition</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Multi-Model Deep Learning App: CNN, RNN & LSTM</p>', unsafe_allow_html=True)

@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model('mnist_model.h5')
    rnn = tf.keras.models.load_model('rnn_model.h5')
    lstm = tf.keras.models.load_model('lstm_model.h5')
    return cnn, rnn, lstm

with st.spinner("Loading CNN, RNN & LSTM models..."):
    cnn_model, rnn_model, lstm_model = load_models()

# Sidebar Model Selection
with st.sidebar:
    st.title("⚙️ Model Settings")
    selected_model = st.selectbox(
        "Choose Architecture:",
        ("CNN (Part A - Spatial)", "LSTM (Part B - Sequential)", "SimpleRNN (Part B - Sequential)")
    )
    st.markdown("---")
    st.markdown("### 📊 Architecture Comparison")
    st.write("- **CNN:** ~99% Accuracy (2D Image Grid)")
    st.write("- **LSTM:** ~98% Accuracy (28x28 Sequence with Gates)")
    st.write("- **SimpleRNN:** ~95% Accuracy (28x28 Basic Sequence)")

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("### 📤 Upload Digit Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Digit Image", width=280)

with col2:
    st.markdown("### 🔍 Prediction & Analytics")
    if uploaded_file is not None:
        processed_img = image.convert('L').resize((28, 28))
        img_array = np.array(processed_img) / 255.0

        # Shape adjustment based on selected model
        if "CNN" in selected_model:
            input_data = img_array.reshape(1, 28, 28, 1)
            model = cnn_model
        elif "LSTM" in selected_model:
            input_data = img_array.reshape(1, 28, 28)
            model = lstm_model
        else:
            input_data = img_array.reshape(1, 28, 28)
            model = rnn_model

        preds = model.predict(input_data)
        pred_idx = np.argmax(preds[0])
        confidence = float(np.max(preds[0])) * 100

        st.info(f"**Active Model:** {selected_model}")
        st.success(f"### Predicted Digit: **{pred_idx}**")
        st.metric(label="Confidence Score", value=f"{confidence:.2f}%")
        st.progress(int(confidence))
    else:
        st.info("👈 Left panel se digit image upload karein aur sidebar se CNN, RNN ya LSTM select karein.")
