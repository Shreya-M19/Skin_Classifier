# 🔬 Classif_AI_lesion — Dermoscopic Lesion Classification & GradCAM++ Interpretability

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=Shreya-M19/Classif_AI_lesion&branch=main&mainModule=app.py)

**Classif_AI_lesion** is an end-to-end interactive **dermoscopic skin lesion classification and clinical AI explainability platform** built with **PyTorch (EfficientNet-B2)**, **GradCAM++**, **Plotly**, and **Streamlit**.

---

## ✨ Key Features

- **1,416 Real Dermoscopic Test Images**: Browse real ISIC test samples across all **8 lesion classes** (`AKIEC`, `BCC`, `BKL`, `DF`, `MEL`, `NV`, `SCC`, `VASC`) or upload custom JPG/PNG dermoscopic images.
- **3 Trained EfficientNet-B2 Checkpoints**: `Combo Balanced`, `Golden Combo`, and `Smart Combo v2`.
- **GradCAM++ Visual Explainability**: Leak-free PyTorch activation hooks localize discriminative pigment networks, border irregularities, and vascular structures.
- **3-Checkpoint Ensemble Consensus**: Side-by-side comparison of predictions and GradCAM++ overlays across all 3 models.

---

## 🚀 Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## ⚠️ Disclaimer

Intended strictly for **academic research and educational demonstrations**—not for clinical diagnosis or patient treatment decisions.
