import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------

st.set_page_config(
    page_title="AI Waste Management System",
    page_icon="♻️",
    layout="centered"
)

# ------------------------------------------
# LOAD MODEL
# ------------------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model/waste_classifier.keras")

model = load_model()

# ------------------------------------------
# CLASS NAMES
# ------------------------------------------

class_names = [
    "Cardboard",
    "Glass",
    "Metal",
    "Paper",
    "Plastic",
    "Trash"
]

# ------------------------------------------
# DISPOSAL RECOMMENDATIONS
# ------------------------------------------

recommendations = {
    "Cardboard": "Flatten cardboard boxes and keep them clean and dry before placing them in recyclable waste.",
    "Glass": "Separate glass containers from other waste. Rinse them and send them for glass recycling.",
    "Metal": "Clean metal cans and containers before placing them in the recyclable metal waste stream.",
    "Paper": "Keep paper dry and clean. Dispose of it in the paper recycling category.",
    "Plastic": "Empty and clean plastic containers before placing them in recyclable plastic waste.",
    "Trash": "Dispose of contaminated or non-recyclable waste through the general waste disposal system."
}

# ------------------------------------------
# HEADER
# ------------------------------------------

st.title("♻️ AI Waste Management System")

st.write(
    "Upload an image of waste and the deep learning model will identify its category and suggest the proper disposal method."
)

st.divider()

# ------------------------------------------
# IMAGE UPLOAD
# ------------------------------------------

uploaded_file = st.file_uploader(
    "📷 Upload a waste image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Waste Image",
        use_container_width=True
    )

    # ------------------------------------------
    # PREPROCESS IMAGE
    # ------------------------------------------

    resized = image.resize((224, 224))

    image_array = np.array(resized) / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    # ------------------------------------------
    # PREDICTION
    # ------------------------------------------

    prediction = model.predict(image_array, verbose=0)

    predicted_index = np.argmax(prediction)

    confidence = float(prediction[0][predicted_index] * 100)

    predicted_class = class_names[predicted_index]

    # ------------------------------------------
    # RESULT
    # ------------------------------------------

    st.divider()

    st.subheader("🤖 AI Prediction")

    st.success(f"Predicted Waste Type: **{predicted_class}**")

    st.info(f"Confidence Score: **{confidence:.2f}%**")

    # ------------------------------------------
    # CONFIDENCE MESSAGE
    # ------------------------------------------

    if confidence >= 80:
        st.success("🟢 High confidence prediction")
    elif confidence >= 60:
        st.warning("🟡 Moderate confidence prediction")
    else:
        st.error("🔴 Low confidence. Try uploading a clearer image.")

    # ------------------------------------------
    # DISPOSAL
    # ------------------------------------------

    st.subheader("♻️ Recommended Disposal")

    st.success(recommendations[predicted_class])

    # ------------------------------------------
    # PROBABILITIES
    # ------------------------------------------

    st.subheader("📊 Class Probabilities")

    for i, name in enumerate(class_names):

        probability = float(prediction[0][i] * 100)

        st.write(f"**{name}** — {probability:.2f}%")

        st.progress(int(probability))

# ------------------------------------------
# PROJECT INFORMATION
# ------------------------------------------

st.divider()

st.subheader("ℹ️ About This Project")

st.write("""
This AI Waste Management System is developed using Deep Learning and MobileNetV2 Transfer Learning.

The application classifies waste into six categories:

• Cardboard

• Glass

• Metal

• Paper

• Plastic

• Trash

It also provides a recommended disposal method to encourage proper waste segregation and recycling.
""")

st.caption("Developed as an AI & Machine Learning academic project.")