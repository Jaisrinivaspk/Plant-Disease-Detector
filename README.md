## Plant Disease Detector (EfficientNetV2B0 + Grad-CAM)

### Overview
This project is a deep learning–based web application that automatically detects plant diseases from leaf images using **Convolutional Neural Networks (CNNs)**.  
The system first began with a **ResNet50** model and was later improved using **EfficientNetV2B0**, which achieved higher accuracy and better generalization.  

Users can upload a plant leaf image through a **Streamlit web interface** to instantly view:
- Predicted disease name  
- Confidence score  
- Grad-CAM heatmap showing the affected region  

This application runs seamlessly both locally and inside **GitHub Codespaces**.

---

## Model Evolution

| Model | Script | Accuracy | Comments |
|--------|---------|-----------|-----------|
| **ResNet50** | `src/train.py` | Moderate | Initial baseline; lower accuracy and confidence |
| **EfficientNetV2B0** | `src/train_efficientnet.py` | High | Improved accuracy, stable predictions, and better Grad-CAM visualization |

The current Streamlit app uses the trained **EfficientNetV2B0** model (`models/best_model_efficientnetv2b0.h5`) by default, but users can easily switch to ResNet or train new models using the provided scripts.

---

## Dataset
The model was trained using the **PlantVillage Dataset**, a public dataset containing 50,000+ images of healthy and diseased leaves.

- Dataset Source: [PlantVillage Dataset on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)

> The dataset is not included in this repository due to its large size.  
> To retrain the model, download and place the processed images inside:
> ```
> data/plant_village/
> ```

---

## Project Structure
```
Plant-Disease-Detector/
│
├── app/
│   ├── gradcam.py                # Grad-CAM heatmap generation
│   └── streamlit_app.py          # Streamlit web application
│
├── data/
│   ├── plant_village/            # Original dataset (excluded)
│   └── plant_resized/            # Preprocessed dataset (excluded)
│
├── models/
│   ├── best_model_efficientnetv2b0.h5   # Trained EfficientNetV2B0 model
│   └── .gitkeep
│
├── notebooks/
│   └── EDA.ipynb                 # Exploratory data analysis
│
├── src/
│   ├── preprocess.py             # Dataset preprocessing
│   ├── train.py                  # ResNet model training (baseline)
│   └── train_efficientnet.py     # EfficientNetV2B0 model training (final)
│
├── confusion_matrix.png
├── confusion_matrix_efficientnetv2b0.png
├── requirements.txt
└── README.md
```

---

## Workflow

1. **Data Preprocessing**  
   Run `src/preprocess.py` to resize and prepare raw PlantVillage images.

2. **Model Training**
   - **ResNet (baseline)**  
     ```bash
     python src/train.py
     ```
   - **EfficientNetV2B0 (final model)**  
     ```bash
     python src/train_efficientnet.py
     ```
   The resulting trained model is saved in the `models/` folder.

3. **Streamlit Web App**
   - Update the model path in `app/streamlit_app.py` if you switch between ResNet and EfficientNet models.
   - Launch the app:
     ```bash
     streamlit run app/streamlit_app.py
     ```
   - Upload a leaf image → click **Predict** → view predicted disease, confidence score, and Grad-CAM visualization.

> You can either use the pretrained EfficientNetV2B0 model provided in this repository or train your own model using the scripts above.

---

## Local Setup

### 1. Clone the repository
```bash
git clone https://github.com/Jaisrinivaspk/Plant-Disease-Detector.git
cd Plant-Disease-Detector
```

### 2. Create and activate a virtual environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app/streamlit_app.py
```

---

## Run in GitHub Codespaces

Launch this repository directly in a cloud-based environment using Codespaces:

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Jaisrinivaspk/Plant-Disease-Detector?quickstart=1)

Inside the Codespace:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8080
```

Once started, open the forwarded port (8080) to access the Streamlit app in your browser.

---

## Troubleshooting

| Issue | Cause | Fix |
|-------|--------|-----|
| `No module named cv2` | OpenCV not installed | `pip install opencv-python-headless==4.10.0.84` |
| `numpy.core.multiarray failed to import` | Version mismatch | `pip install numpy==1.26.4` |
| `FileNotFoundError: best_model_efficientnetv2b0.h5` | Missing model file | Upload to `models/` or update `.gitignore` as shown |
| `libGL.so.1: cannot open shared object file` | GUI dependencies missing | Use `opencv-python-headless` instead of `opencv-python` |

---

## Requirements
Main dependencies:
```
tensorflow
streamlit
opencv-python-headless==4.10.0.84
numpy==1.26.4
pillow
matplotlib
```

See `requirements.txt` for the complete list.

---

## Author
**Developed by Jaisrinivas P K**  
GUVI Data Science Program
