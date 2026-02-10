import streamlit as st
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import joblib

# ==========================================
# 1. MODEL LOADING (CACHED)
# ==========================================

@st.cache_resource
def load_all_models():
    # Face Model: MobileNetV3-Large (1-node output)
    face_model = models.mobilenet_v3_large(weights=None)
    num_ftrs_face = face_model.classifier[3].in_features
    face_model.classifier[3] = nn.Linear(num_ftrs_face, 1)
    face_model.load_state_dict(torch.load('best_face_model.pth', map_location='cpu'))
    face_model.eval()

    # Retina Model: EfficientNet-B0 (1-node output)
    eye_model = models.efficientnet_b0(weights=None)
    num_ftrs_eye = eye_model.classifier[1].in_features
    eye_model.classifier[1] = nn.Linear(num_ftrs_eye, 1)
    eye_model.load_state_dict(torch.load('eye_model_final.pth', map_location='cpu'))
    eye_model.eval()

    # Tabular Model & Master Feature List
    tab_model = joblib.load('final_tabular_autism_model.pkl')
    tab_features = joblib.load('tabular_feature_order.pkl')

    return face_model, eye_model, tab_model, tab_features

# Initialize all models
try:
    face_net, eye_net, tab_clf, tab_cols = load_all_models()
except Exception as e:
    st.error(f"Initialization Error: {e}")
    st.stop()

# ==========================================
# 2. INFERENCE LOGIC (PROBABILITY-BASED)
# ==========================================

IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def predict_image(image, model, threshold=0.5):
    """Inference for images with confidence and adjustable threshold"""
    img_tensor = IMG_TRANSFORM(image).unsqueeze(0)
    with torch.no_grad():
        output = model(img_tensor)
        probability = torch.sigmoid(output).item()
    
    label = "Autistic" if probability >= threshold else "Non-Autistic"
    # Confidence is how sure it is of the chosen label
    confidence = probability if label == "Autistic" else (1 - probability)
    return label, confidence * 100

def predict_tabular(df_input):
    """Robust preprocessing for behavioral CSVs"""
    binary_map = {'yes': 1, 'no': 0, 'm': 1, 'f': 0, 'others': 0, 'true': 1, 'false': 0}
    
    # Map only binary-style columns
    for col in df_input.select_dtypes(include=['object']).columns:
        if df_input[col].str.lower().iloc[0] in binary_map:
            df_input[col] = df_input[col].str.lower().map(binary_map).fillna(0)

    # One-Hot Encoding and Column Alignment
    df_encoded = pd.get_dummies(df_input)
    final_df = df_encoded.reindex(columns=tab_cols, fill_value=0)
            
    prediction = tab_clf.predict(final_df)
    return "Autistic" if prediction[0] == 1 else "Non-Autistic"

def weighted_fusion(res_eye, res_face, res_tab):
    """
    Weighted Decision Logic:
    Eye (Retina) = 45% weight
    Tabular (Behavioral) = 40% weight
    Face = 15% weight (low weight to mitigate bias)
    """
    score = 0.0
    if res_eye == "Autistic": score += 0.45
    if res_tab == "Autistic": score += 0.40
    if res_face == "Autistic": score += 0.15
    
    final_label = "Autistic" if score >= 0.5 else "Non-Autistic"
    return final_label, score

# ==========================================
# 3. STREAMLIT UI (PREVIOUS STYLE)
# ==========================================

st.set_page_config(page_title="Multi-Modal Autism Diagnosis", layout="wide")
st.title("🧩 Multi-Modal Autism Detection System")
st.markdown("Integrated Diagnostic Framework: Face + Retina + Behavioral Analysis")

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.header("👁️ Retina Scan")
    retina_file = st.file_uploader("Upload Eye Image", type=['jpg', 'jpeg', 'png'], key="ret_ui")
    if retina_file:
        st.image(retina_file, use_container_width=True)

with col2:
    st.header("👤 Face Image")
    face_file = st.file_uploader("Upload Face Image", type=['jpg', 'jpeg', 'png'], key="face_ui")
    if face_file:
        st.image(face_file, use_container_width=True)

with col3:
    st.header("📊 Behavioral Data")
    tab_file = st.file_uploader("Upload CSV Data", type=['csv'], key="tab_ui")
    if tab_file:
        df_preview = pd.read_csv(tab_file)
        st.write("Data Preview:")
        st.dataframe(df_preview.head(5))

st.divider()

# ==========================================
# 4. EXECUTION & RESULTS
# ==========================================

if st.button("Generate Final Diagnostic Assessment", type="primary", use_container_width=True):
    if all([retina_file, face_file, tab_file]):
        with st.spinner('Synchronizing Multi-Modal Analysis...'):
            
            # Prepare data
            tab_file.seek(0)
            df_for_pred = pd.read_csv(tab_file)
            
            # 1. Run Predictions
            # Face has a strict 0.7 threshold to stop "Always Autistic" errors
            res_eye, conf_eye = predict_image(Image.open(retina_file).convert('RGB'), eye_net, threshold=0.5)
            res_face, conf_face = predict_image(Image.open(face_file).convert('RGB'), face_net, threshold=0.7)
            res_tab = predict_tabular(df_for_pred)
            
            # 2. Individual Model Feedback
            st.subheader("Model Assessment Results")
            m1, m2, m3 = st.columns(3)
            
            with m1:
                st.metric("Retina Analysis", res_eye)
                st.progress(conf_eye / 100)
                st.caption(f"Confidence: {conf_eye:.2f}%")

            with m2:
                st.metric("Facial Analysis", res_face)
                st.progress(conf_face / 100)
                st.caption(f"Confidence: {conf_face:.2f}%")

            with m3:
                st.metric("Behavioral Analysis", res_tab)
                st.caption("Binary Classification (Yes/No)")
            
            # 3. Weighted Final Decision
            final_label, fusion_score = weighted_fusion(res_eye, res_face, res_tab)
            
            st.divider()
            
            if final_label == "Autistic":
                st.error(f"## Final Diagnosis: **Autistic**")
            else:
                st.success(f"## Final Diagnosis: **Non-Autistic**")
            
            st.write(f"**Fusion Confidence Score:** {fusion_score:.2f} (Confidence-weighted multimodal decision)")
            st.info("Medical Disclaimer: This software is an experimental decision-support tool. Please consult a professional.")
    else:
        st.warning("⚠️ Action Required: Please upload all three datasets to generate a prediction.")