# app/streamlit_app.py
import os
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input as effv2_preprocess

from gradcam import make_gradcam_heatmap, overlay_heatmap  # from app/gradcam.py

# ----------------------------
# Paths (repo-root aware)
# ----------------------------
APP_DIR  = os.path.dirname(os.path.abspath(__file__))      # .../app
BASE_DIR = os.path.dirname(APP_DIR)                        # repo root

MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model_efficientnetv2b0.h5")
DATA_DIR   = os.path.join(BASE_DIR, "data", "plant_resized")
CLASS_FILE = os.path.join(BASE_DIR, "class_names.txt")

IMG_SIZE = (224, 224)  # EfficientNetV2B0 input size

# ----------------------------
# Load model (cached)
# ----------------------------
@st.cache_resource
def load_my_model():
    model = load_model(MODEL_PATH)
    return model

model = load_my_model()

# ----------------------------
# Class names (robust loading)
# ----------------------------
if os.path.exists(CLASS_FILE):
    with open(CLASS_FILE, "r", encoding="utf-8") as f:
        class_names = [ln.strip() for ln in f if ln.strip()]
elif os.path.exists(DATA_DIR):
    # Derive from present dataset (folder order must match training)
    class_names = sorted(
        d for d in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, d))
    )
else:
    st.warning(
        "Class names file and dataset folder not found. "
        "Predictions will show class indices (class_0, class_1, ...)."
    )
    class_names = None

# ----------------------------
# Recommendations dictionary
# Keys must match your training labels exactly
# ----------------------------
RECOMMENDATIONS = {
    # Pepper
    "Pepper__bell___Bacterial_spot": "Apply copper-based bactericides; rotate crops; avoid overhead watering.",
    "Pepper__bell___healthy": "No action needed. Maintain good irrigation and nutrient balance.",

    # Potato
    "Potato___Early_blight": "Apply Chlorothalonil or Mancozeb; remove infected leaves; follow crop rotation.",
    "Potato___healthy": "No treatment needed. Continue regular scouting and proper irrigation.",
    "Potato___Late_blight": "Use Copper Oxychloride or Metalaxyl-based fungicides; avoid leaf wetness and waterlogging.",

    # Tomato
    "Tomato__Target_Spot": "Use Azoxystrobin; improve spacing and airflow.",
    "Tomato__Tomato_mosaic_virus": "Remove infected plants; disinfect tools; use resistant varieties.",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Control whiteflies (vectors); use resistant hybrids.",
    "Tomato_Bacterial_spot": "Apply copper sprays; use certified seeds; avoid handling wet foliage.",
    "Tomato_Early_blight": "Use Mancozeb or Chlorothalonil; rotate crops; remove lower leaves.",
    "Tomato_healthy": "Healthy leaf—no action required.",
    "Tomato_Late_blight": "Apply Metalaxyl-based fungicides; avoid overhead irrigation.",
    "Tomato_Leaf_Mold": "Improve air circulation; apply copper-based fungicides.",
    "Tomato_Septoria_leaf_spot": "Remove affected leaves; use Chlorothalonil-based fungicide.",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Use insecticidal soap or neem oil; encourage natural predators.",
}

# ----------------------------
# Utilities
# ----------------------------
def preprocess_pil(img_pil: Image.Image) -> np.ndarray:
    """Convert PIL image to EfficientNetV2-ready batch tensor."""
    img = img_pil.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)           # (1, H, W, 3)
    arr = effv2_preprocess(arr)                 # EfficientNetV2 preprocessing
    return arr

def topk_from_probs(probs: np.ndarray, k: int = 3):
    """Return top-k (label, prob) from a softmax probability vector."""
    idxs = probs.argsort()[::-1][:k]
    out = []
    for i in idxs:
        lbl = class_names[i] if class_names else f"class_{i}"
        out.append((lbl, float(probs[i])))
    return out

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("Plant Disease Detector🌿")
st.subheader("AI-powered leaf disease classification and visualization")


uploaded = st.file_uploader("Upload a leaf image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded:
    img_pil = Image.open(uploaded)
    st.image(img_pil, caption="Input Leaf", use_container_width=False, width=320)

    if st.button("Predict"):
        # Preprocess and predict
        x_in = preprocess_pil(img_pil)
        preds = model.predict(x_in, verbose=0)[0]  # shape: (num_classes,)
        idx = int(np.argmax(preds))
        conf = float(preds[idx])

        pred_label = class_names[idx] if class_names else f"class_{idx}"
        st.subheader(f"Prediction: {pred_label}")
        st.write(f"Confidence: {conf:.2f}")

        # Confidence guidance
        if conf < 0.60:
            st.info(
                "Low confidence — try a sharper, single-leaf photo on a plain background with good lighting."
            )

        # Top-3 display
        st.caption("Top-3 predictions:")
        for lbl, p in topk_from_probs(preds, k=3):
            st.write(f"- {lbl}: {p:.2f}")

        # Recommendation (only if we have real label text)
        if class_names and pred_label in RECOMMENDATIONS:
            st.success(f"Suggested Action: {RECOMMENDATIONS[pred_label]}")
        elif class_names:
            st.info("No specific recommendation available for this class.")

        # Grad-CAM
        try:
            # EfficientNetV2B0 last conv layer name:
            last_conv = "top_conv"
            heatmap = make_gradcam_heatmap(x_in, model, last_conv)
            overlay = overlay_heatmap(np.array(img_pil.convert("RGB")), heatmap)
            st.image(overlay, caption="Grad-CAM Heatmap", use_container_width=False, width=320)
        except Exception as e:
            st.warning(f"Grad-CAM generation skipped: {e}")

# Footer note for reproducibility
#st.write("---")
#st.caption(
#    "Tip: If running without the dataset, include 'class_names.txt' at repo root "
#    "to map class indices to labels. The app automatically falls back to indices if missing."
#)
