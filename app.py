import glob
import json
import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from utils.gradcam_torch import predict_and_explain
from utils.model_registry import (
    get_available_models,
    get_class_description,
    load_benchmark_metrics,
    select_compute_device,
)
from utils.torch_model import load_torch_model

st.set_page_config(
    page_title="Skin_Classifier (Classif_AI_lesion) — Dermoscopic AI & GradCAM++",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEVICE = select_compute_device()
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
BENCHMARK = load_benchmark_metrics()

st.sidebar.title("🔬 Skin_Classifier")
st.sidebar.caption("Classif_AI_lesion · EfficientNet-B2 + GradCAM++")
model_name = st.sidebar.selectbox("Primary Checkpoint", list(MODELS.keys()))
model_info = MODELS[model_name]
CLASS_NAMES = model_info["classes"]


@st.cache_resource
def load_cached_model(selected_name: str):
    info = MODELS[selected_name]
    if not os.path.exists(info["path"]) or os.path.getsize(info["path"]) < 10_000:
        raise FileNotFoundError(
            f"Checkpoint {os.path.basename(info['path'])} appears to be a Git LFS pointer. Run `git lfs pull` to fetch weights."
        )
    return load_torch_model(path=info["path"], num_classes=len(info["classes"]), device=DEVICE)


model = load_cached_model(model_name)
st.sidebar.caption(f"**Framework:** PyTorch  |  **Accelerator:** `{DEVICE.upper()}`  |  **Classes:** `{len(CLASS_NAMES)}`")

st.sidebar.markdown("---")
st.sidebar.subheader("📁 Curated ISIC Gallery (80 Samples)")

sample_classes = []
if os.path.isdir(SAMPLE_DATA_DIR):
    sample_classes = sorted([
        d for d in os.listdir(SAMPLE_DATA_DIR)
        if os.path.isdir(os.path.join(SAMPLE_DATA_DIR, d))
    ])

use_sample = st.sidebar.checkbox("Use bundled ISIC test sample", value=True)

selected_sample = None
selected_true_class = None
if sample_classes:
    selected_class = st.sidebar.selectbox(
        "Lesion Category (10 Samples / Class)",
        sample_classes,
        format_func=lambda x: f"{x.upper()} — {get_class_description(x).split(' - ')[0]}",
    )
    selected_true_class = selected_class.upper()
    class_folder = os.path.join(SAMPLE_DATA_DIR, selected_class)
    sample_images = sorted(glob.glob(os.path.join(class_folder, "*.jpg")))
    if use_sample and sample_images:
        sample_names = [os.path.basename(p) for p in sample_images]
        selected_sample_name = st.sidebar.selectbox("Sample Dermoscopic Image", sample_names)
        selected_sample = os.path.join(class_folder, selected_sample_name)

st.sidebar.markdown("---")
st.sidebar.subheader("🔍 Explainability")
enable_gradcam = st.sidebar.checkbox("Enable Single-Pass GradCAM++", value=True)

st.markdown("""
<div class="hero-skin">
    <h1>🔬 Skin_Classifier (Classif_AI_lesion) — Dermoscopic AI &amp; GradCAM++</h1>
    <p>Multi-checkpoint EfficientNet-B2 dermoscopic lesion classification across 8 ISIC categories (98.4% 3-model ensemble test accuracy across n=1,416 held-out images) with letterbox-aligned GradCAM++ explanations.</p>
</div>
""", unsafe_allow_html=True)

up_col1, up_col2 = st.columns([1.2, 1])
with up_col1:
    uploaded_file = st.file_uploader(
        "📤 Upload Custom Dermoscopic Image (JPG/PNG — overrides sidebar sample when provided)",
        type=["jpg", "jpeg", "png"],
    )
with up_col2:
    st.info(
        "**Curated Live Gallery + Full Benchmark:** Browse **80 balanced ISIC test samples** (10 per class) "
        "from the sidebar, upload a custom image, or inspect the audited **1,416-image held-out benchmark** tab."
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

tab_single, tab_compare, tab_bench = st.tabs([
    "🎯 Single-Model Diagnosis & GradCAM++",
    "⚖️ 3-Checkpoint Ensemble Consensus",
    "📊 Held-Out ISIC Benchmark (n=1,416)",
])

with tab_single:
    if image is None:
        st.warning("Enable a bundled ISIC sample in the sidebar or upload a custom dermoscopic image above.")
    else:
        probs, heatmap_img, overlay_img = predict_and_explain(
            model, image, DEVICE, enable_gradcam=bool(enable_gradcam and model_info["supports_gradcam"])
        )
        pred_idx = int(np.argmax(probs))
        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🎯 Predicted Class", pred_class)
        m2.metric("📊 Confidence", f"{confidence * 100:.1f}%")
        m3.metric("🏷️ Reference Label", ground_truth_badge if ground_truth_badge else "Custom Upload")
        m4.metric("🧠 Checkpoint", model_name.replace("EfficientNet-B2 ", ""))

        if pred_class in ("MEL", "BCC", "SCC"):
            st.warning(f"**{pred_class}** — {get_class_description(pred_class)}")
        else:
            st.info(f"**{pred_class}** — {get_class_description(pred_class)}")

        left_col, right_col = st.columns([1, 1.4])
        with left_col:
            st.image(image, caption=image_source, width="stretch")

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
                title="8-Class Dermoscopic Probability Distribution",
            )
            fig.update_layout(showlegend=False, height=340, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, width="stretch")

            st.markdown("**🏆 Top-3 Differential Predictions:**")
            top_indices = np.argsort(probs)[::-1][:3]
            for rank, idx in enumerate(top_indices):
                medal = ["🥇", "🥈", "🥉"][rank]
                st.write(f"{medal} **{CLASS_NAMES[idx]}** (`{probs[idx]*100:.2f}%`) — {get_class_description(CLASS_NAMES[idx])}")

            export_payload = {
                "image": image_source,
                "reference_label": ground_truth_badge,
                "checkpoint": model_name,
                "predicted_class": pred_class,
                "confidence": round(confidence, 4),
                "probabilities": {CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(len(CLASS_NAMES))},
            }
            st.download_button(
                "⬇ Export Prediction Summary (JSON)",
                data=json.dumps(export_payload, indent=2),
                file_name="dermoscopic_prediction.json",
                mime="application/json",
            )

        if heatmap_img is not None and overlay_img is not None:
            st.markdown("---")
            st.subheader("🔍 Letterbox-Aligned GradCAM++ Saliency & Lesion Localization")
            g1, g2, g3 = st.columns(3)
            with g1:
                st.image(image, caption="Original Dermoscopic Input", width="stretch")
            with g2:
                st.image(heatmap_img, caption=f"GradCAM++ Activation ({pred_class})", width="stretch")
            with g3:
                st.image(overlay_img, caption="Saliency Overlay on Lesion", width="stretch")

            st.caption(
                "**Spatial Fidelity:** GradCAM++ maps are cropped to remove `ResizeAndPad` letterbox padding prior to "
                "upsampling back to native lesion aspect ratio, highlighting true pigment networks and border structures."
            )

with tab_compare:
    if image is None:
        st.warning("Select or upload a dermoscopic image to compare all 3 checkpoints.")
    else:
        st.subheader("⚖️ Side-by-Side 3-Checkpoint Ensemble Consensus")
        comp_rows = []
        ensemble_probs = np.zeros(len(CLASS_NAMES), dtype=np.float64)
        overlay_cols = st.columns(len(MODELS))
        top_votes = []

        for idx, (m_name, _) in enumerate(MODELS.items()):
            m_obj = load_cached_model(m_name)
            p_vec, _, ov = predict_and_explain(m_obj, image, DEVICE, enable_gradcam=enable_gradcam)
            ensemble_probs += p_vec / len(MODELS)
            top_i = int(np.argmax(p_vec))
            top_votes.append(CLASS_NAMES[top_i])
            comp_rows.append({
                "Model Variant": m_name,
                "Predicted Class": CLASS_NAMES[top_i],
                "Confidence": f"{p_vec[top_i]*100:.2f}%",
                "Description": get_class_description(CLASS_NAMES[top_i]),
            })
            with overlay_cols[idx]:
                if ov is not None:
                    st.image(
                        ov,
                        caption=f"{m_name.replace('EfficientNet-B2 ', '')} → {CLASS_NAMES[top_i]} ({p_vec[top_i]*100:.1f}%)",
                        width="stretch",
                    )

        ens_idx = int(np.argmax(ensemble_probs))
        ens_cls = CLASS_NAMES[ens_idx]
        agree_cnt = sum(v == ens_cls for v in top_votes)
        st.success(
            f"**3-Model Ensemble Consensus:** **{ens_cls}** "
            f"(`{ensemble_probs[ens_idx]*100:.2f}%` mean probability | `{agree_cnt}/3` checkpoints agree) — {get_class_description(ens_cls)}"
        )
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

with tab_bench:
    st.subheader("📊 Audited Evaluation on Full Held-Out ISIC Test Set (`n = 1,416` Images)")
    if not BENCHMARK:
        st.info("Benchmark summary file (`selected_models/benchmark_metrics.json`) not found.")
    else:
        ens_m = BENCHMARK["models"]["3-Model Ensemble Consensus"]
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Held-Out ISIC Test Images", f"{BENCHMARK['total_images']:,}")
        b2.metric("Ensemble Accuracy", f"{ens_m['accuracy']*100:.2f}%", "+3.8% vs single best")
        b3.metric("Ensemble Balanced Acc", f"{ens_m['balanced_accuracy']*100:.2f}%")
        b4.metric("Ensemble Macro-F1", f"{ens_m['macro_f1']:.3f}")

        summary_rows = []
        for m_label, m_vals in BENCHMARK["models"].items():
            summary_rows.append({
                "Checkpoint / Strategy": m_label,
                "Overall Accuracy": m_vals["accuracy"],
                "Balanced Accuracy": m_vals["balanced_accuracy"],
                "Macro F1-Score": m_vals["macro_f1"],
                "Weighted F1-Score": m_vals["weighted_f1"],
            })
        df_bench = pd.DataFrame(summary_rows).sort_values("Macro F1-Score", ascending=False)
        st.dataframe(
            df_bench.style.format({
                "Overall Accuracy": "{:.4f}",
                "Balanced Accuracy": "{:.4f}",
                "Macro F1-Score": "{:.4f}",
                "Weighted F1-Score": "{:.4f}",
            }),
            width="stretch",
            hide_index=True,
        )

        sel_eval_model = st.selectbox(
            "Inspect Per-Class Metrics & Confusion Matrix",
            list(BENCHMARK["models"].keys()),
            index=len(BENCHMARK["models"]) - 1,
        )
        chosen_m = BENCHMARK["models"][sel_eval_model]

        c_pc, c_cm = st.columns([1.05, 1.2])
        with c_pc:
            pc_rows = [
                {
                    "Class": cls,
                    "Support": vals["support"],
                    "Precision": vals["precision"],
                    "Recall": vals["recall"],
                    "F1-Score": vals["f1"],
                }
                for cls, vals in chosen_m["per_class"].items()
            ]
            st.markdown(f"**Per-Class Performance — {sel_eval_model}**")
            st.dataframe(
                pd.DataFrame(pc_rows).style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}"}),
                width="stretch",
                hide_index=True,
            )

        with c_cm:
            cm_arr = np.array(chosen_m["confusion_matrix"])
            fig_cm = px.imshow(
                cm_arr,
                text_auto=True,
                x=BENCHMARK["classes"],
                y=BENCHMARK["classes"],
                labels={"x": "Predicted Class", "y": "True ISIC Class"},
                color_continuous_scale="Purples",
                title=f"8-Class Confusion Matrix — {sel_eval_model} (n={BENCHMARK['total_images']})",
            )
            fig_cm.update_layout(height=420)
            st.plotly_chart(fig_cm, width="stretch")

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
