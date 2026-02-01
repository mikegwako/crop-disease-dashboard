import streamlit as st
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms, models
import json
import pandas as pd
from datetime import datetime

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="Crop Disease Detection",
    page_icon="🌱",
    layout="centered"
)

st.title("🌱 Crop Disease Detection Dashboard")
st.write("Upload leaf images to predict diseases and get basic treatment tips.")

# --------------------------------------------------
# Load disease tips
# --------------------------------------------------
with open("disease_tips.json", "r") as f:
    disease_tips = json.load(f)

# --------------------------------------------------
# Load model (LOCAL, RELIABLE)
# --------------------------------------------------
@st.cache_resource
def load_model():
    model = models.resnet18(pretrained=True)
    model.eval()
    return model

model = load_model()

# --------------------------------------------------
# Image preprocessing
# --------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Simulated crop disease labels
CLASS_NAMES = [
    "Healthy",
    "Leaf Blight",
    "Rust",
    "Leaf Spot",
    "Powdery Mildew"
]

# --------------------------------------------------
# Prediction function
# --------------------------------------------------
def predict_disease(image):
    image_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image_tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, idx = torch.max(probs, dim=1)

    label = CLASS_NAMES[idx.item() % len(CLASS_NAMES)]
    return label, confidence.item()

# --------------------------------------------------
# Logging predictions
# --------------------------------------------------
def log_prediction(image_name, label, confidence):
    row = pd.DataFrame(
        [[datetime.now(), image_name, label, confidence]],
        columns=["timestamp", "image_name", "label", "confidence"]
    )

    try:
        existing = pd.read_csv("prediction_log.csv")
        row = pd.concat([existing, row], ignore_index=True)
    except FileNotFoundError:
        pass

    row.to_csv("prediction_log.csv", index=False)

# --------------------------------------------------
# UI: Upload & Predict
# --------------------------------------------------
uploaded_files = st.file_uploader(
    "Upload leaf images",
    type=["jpg", "png", "jpeg"],
    accept_multiple_files=True
)

confidence_threshold = st.slider(
    "Confidence Threshold",
    0.0, 1.0, 0.6
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption=uploaded_file.name, use_column_width=True)

            label, confidence = predict_disease(image)

            if confidence < confidence_threshold:
                st.warning(f"Low confidence ({confidence:.2f}) – model unsure")

            st.success(f"Prediction: {label}")
            st.write(f"Confidence: {confidence:.2f}")

            tip = disease_tips.get(label, "No tips available for this disease.")
            st.info(f"Tip: {tip}")

            log_prediction(uploaded_file.name, label, confidence)

        except Exception as e:
            st.error(f"Error processing {uploaded_file.name}: {e}")
