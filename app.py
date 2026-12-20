import os
import glob
import torch
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from utils.model_registry import get_available_models, get_class_description
from utils.torch_infer import predict_torch, get_inference_transform
from utils.torch_model import load_torch_model
from utils.gradcam_torch import generate_gradcam

st.set_page_config(
    page_title="Classif_AI_lesion — Dermoscopic AI & GradCAM++",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

if torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DATA_DIR = os.path.join(BASE_DIR, "sample_data", "test")

st.markdown("""
<style>
    .hero-skin {
        background: linear-gradient(135deg, #0f172a 0%, #312e81 55%, #be185d 100%);
        color: #ffffff;
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.4rem;
        box-shadow: 0 12px 28px -10px rgba(15, 23, 42, 0.35);
    }
    .hero-skin h1 { color: #ffffff !important; margin: 0 0 0.35rem 0; font-size: 2rem; }
    .hero-skin p { color: #fce7f3 !important; margin: 0; font-size: 1rem; }
</style>
""", unsafe_allow_html=True)

MODELS = get_available_models()

st.sidebar.title("🔬 Classif_AI_lesion")
model_name = st.sidebar.selectbox("Primary Model", list(MODELS.keys()))
model_info = MODELS[model_name]
CLASS_NAMES = model_info["classes"]


@st.cache_resource
def load_cached_model(selected_name):
    info = MODELS[selected_name]
    if info["framework"] == "torch":
        return load_torch_model(
            path=info["path"],
            num_classes=len(info["classes"]),
            device=DEVICE
        )
    raise ValueError(f"Unsupported framework: {info['framework']}")


model = load_cached_model(model_name)

st.sidebar.caption(f"**Framework:** PyTorch  |  **Device:** `{DEVICE.upper()}`  |  **Classes:** `{len(CLASS_NAMES)}`")

# Sample Data Browser (enabled by default for instant live demo)
st.sidebar.markdown("---")
st.sidebar.subheader("📁 Dermoscopic Sample Browser")

sample_classes = []
if os.path.isdir(SAMPLE_DATA_DIR):
    sample_classes = sorted([
        d for d in os.listdir(SAMPLE_DATA_DIR)
        if os.path.isdir(os.path.join(SAMPLE_DATA_DIR, d))
    ])

use_sample = st.sidebar.checkbox("Use bundled dermoscopic sample", value=True)

selected_sample = None
selected_true_class = None
if sample_classes:
    selected_class = st.sidebar.selectbox(
        "Lesion Category Folder",
        sample_classes,
        format_func=lambda x: f"{x.upper()} — {get_class_description(x).split(' - ')[0]}"
    )
    selected_true_class = selected_class.upper()
    class_folder = os.path.join(SAMPLE_DATA_DIR, selected_class)
    sample_images = sorted(glob.glob(os.path.join(class_folder, "*.jpg")))
    if use_sample and sample_images:
        sample_names = [os.path.basename(p) for p in sample_images[:50]]
        selected_sample_name = st.sidebar.selectbox("Sample Dermoscopic Image", sample_names)
        selected_sample = os.path.join(class_folder, selected_sample_name)

st.sidebar.markdown("---")
st.sidebar.subheader("🔍 Explainability")
enable_gradcam = st.sidebar.checkbox("Enable GradCAM++ Saliency", value=True)

# Hero Banner
st.markdown("""
<div class="hero-skin">
    <h1>🔬 Classif_AI_lesion — Dermoscopic AI & GradCAM++</h1>
    <p>Multi-checkpoint EfficientNet-B2 dermoscopic lesion classification across 8 clinical categories with gradient-weighted visual explanations.</p>
</div>
""", unsafe_allow_html=True)

up_col1, up_col2 = st.columns([1.2, 1])
with up_col1:
    uploaded_file = st.file_uploader(
        "📤 Upload Custom Dermoscopic Image (JPG/PNG — overrides sidebar sample when provided)",
        type=["jpg", "jpeg", "png"]
    )
with up_col2:
    st.info(
        "**Instant Live Demo:** Browse **1,416 real test dermoscopic images** across all 8 lesion classes "
        "from the left sidebar, or upload your own image to run EfficientNet-B2 + GradCAM++ live."
    )

image = None
image_source = None
ground_truth_badge = None

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_source = f"Uploaded: {uploaded_file.name}"
elif use_sample and selected_sample:
    image = Image.open(selected_sample).convert("RGB")
    image_source = f"Sample ({selected_true_class}): {os.path.basename(selected_sample)}"
    ground_truth_badge = selected_true_class

if image is not None:
    tab_single, tab_compare = st.tabs([
        "🎯 Single-Model Diagnosis & GradCAM++",
        "⚖️ Compare All 3 EfficientNet-B2 Checkpoints"
    ])

    with tab_single:
        probs = predict_torch(model, image, DEVICE)
        pred_idx = int(np.argmax(probs))
        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🎯 Predicted Class", pred_class)
        m2.metric("📊 Confidence", f"{confidence * 100:.1f}%")
        m3.metric("🏷️ Sample Folder Label", ground_truth_badge if ground_truth_badge else "Custom Upload")
        m4.metric("🧠 Checkpoint", model_name.replace("EfficientNet-B2 ", ""))

        if pred_class in ("MEL", "BCC", "SCC"):
            st.warning(f"**{pred_class}** — {get_class_description(pred_class)}")
        else:
            st.info(f"**{pred_class}** — {get_class_description(pred_class)}")

        left_col, right_col = st.columns([1, 1.4])
        with left_col:
            st.image(image, caption=image_source, use_container_width=True)

        with right_col:
            prob_df = pd.DataFrame({
                "Condition": CLASS_NAMES,
                "Probability": [float(p) for p in probs],
                "Description": [get_class_description(c) for c in CLASS_NAMES],
                "Highlight": ["Predicted" if i == pred_idx else "Other" for i in range(len(CLASS_NAMES))],
            }).sort_values("Probability", ascending=True)

            fig = px.bar(
                prob_df,
                x="Probability",
                y="Condition",
                orientation="h",
                color="Highlight",
                hover_data=["Description"],
                color_discrete_map={"Predicted": "#e11d48", "Other": "#0ea5e9"},
                range_x=[0, 1.02],
                title="8-Class Dermoscopic Probability Distribution"
            )
            fig.update_layout(showlegend=False, height=340, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("**🏆 Top-3 Differential Predictions:**")
            top_indices = np.argsort(probs)[::-1][:3]
            for rank, idx in enumerate(top_indices):
                medal = ["🥇", "🥈", "🥉"][rank]
                st.write(f"{medal} **{CLASS_NAMES[idx]}** (`{probs[idx]*100:.2f}%`) — {get_class_description(CLASS_NAMES[idx])}")

        if enable_gradcam and model_info["supports_gradcam"]:
            st.markdown("---")
            st.subheader("🔍 GradCAM++ Saliency & Lesion Localization")
            with st.spinner("Computing GradCAM++ activation maps..."):
                transform = get_inference_transform()
                input_tensor = transform(image).unsqueeze(0).to(DEVICE)
                input_tensor.requires_grad = True
                heatmap_img, overlay_img = generate_gradcam(
                    model, input_tensor, image, target_class=pred_idx
                )

            g1, g2, g3 = st.columns(3)
            with g1:
                st.image(image, caption="Original Dermoscopic Input", use_container_width=True)
            with g2:
                st.image(heatmap_img, caption=f"GradCAM++ Activation ({pred_class})", use_container_width=True)
            with g3:
                st.image(overlay_img, caption="Saliency Overlay on Lesion", use_container_width=True)

            st.caption(
                "**Clinical AI Interpretability:** Warm regions (red/yellow) highlight spatial lesion structures "
                "(pigment network, border irregularity, vascular patterns) driving the EfficientNet-B2 logit score."
            )

    with tab_compare:
        st.subheader("⚖️ Side-by-Side Checkpoint Ensemble Comparison")
        comp_rows = []
        ensemble_probs = np.zeros(len(CLASS_NAMES), dtype=np.float64)
        overlay_cols = st.columns(len(MODELS))

        for idx, (m_name, m_cfg) in enumerate(MODELS.items()):
            m_obj = load_cached_model(m_name)
            p_vec = predict_torch(m_obj, image, DEVICE)
            ensemble_probs += p_vec / len(MODELS)
            top_i = int(np.argmax(p_vec))
            comp_rows.append({
                "Model Variant": m_name,
                "Predicted Class": CLASS_NAMES[top_i],
                "Confidence": f"{p_vec[top_i]*100:.2f}%",
                "Description": get_class_description(CLASS_NAMES[top_i]),
            })
            with overlay_cols[idx]:
                if enable_gradcam:
                    t_in = get_inference_transform()(image).unsqueeze(0).to(DEVICE)
                    t_in.requires_grad = True
                    _, ov = generate_gradcam(m_obj, t_in, image, target_class=top_i)
                    st.image(ov, caption=f"{m_name.replace('EfficientNet-B2 ', '')} → {CLASS_NAMES[top_i]} ({p_vec[top_i]*100:.1f}%)", use_container_width=True)

        ens_idx = int(np.argmax(ensemble_probs))
        st.success(
            f"**3-Model Ensemble Consensus:** **{CLASS_NAMES[ens_idx]}** "
            f"(`{ensemble_probs[ens_idx]*100:.2f}%` mean probability) — {get_class_description(CLASS_NAMES[ens_idx])}"
        )
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

with st.expander("📚 8-Class Dermoscopic Reference Guide"):
    st.markdown("""
    | Code | Condition | Clinical Summary |
    |------|-----------|------------------|
    | **AKIEC** | Actinic Keratoses / Intraepithelial Carcinoma | Sun-induced precancerous scaly plaque (Bowen's disease) |
    | **BCC** | Basal Cell Carcinoma | Most frequent malignant skin tumor; locally invasive |
    | **BKL** | Benign Keratosis-like Lesion | Non-cancerous seborrheic keratosis / solar lentigo |
    | **DF** | Dermatofibroma | Benign fibrous cutaneous nodule |
    | **MEL** | Melanoma | Aggressive melanocytic malignancy requiring urgent excision |
    | **NV** | Melanocytic Nevus | Benign melanocytic proliferation (common mole) |
    | **SCC** | Squamous Cell Carcinoma | Keratinocyte malignancy with metastatic potential |
    | **VASC** | Vascular Lesion | Angioma, angiokeratoma, or pyogenic granuloma |
    """)

st.caption("⚠️ **Research & Educational Use Only:** Not intended for clinical diagnosis or patient management.")
