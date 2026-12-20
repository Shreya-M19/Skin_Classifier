# 🔬 Skin Cancer Detection, GradCAM++ Interpretation & Ensemble Analysis

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=Shreya-M19/Skin_Classifier&branch=main&mainModule=app.py)

An end-to-end interactive **dermoscopic skin lesion classification and clinical AI explainability platform** built with **PyTorch (EfficientNet-B2)**, **GradCAM++**, **Plotly**, and **Streamlit**.

---

## ✨ Key Features

- **Instant Live Demo with 1,416 Dermoscopic Test Images**: Automatically loads real dermoscopic samples across all **8 lesion classes** (`AKIEC`, `BCC`, `BKL`, `DF`, `MEL`, `NV`, `SCC`, `VASC`) or accepts custom uploaded JPG/PNG images.
- **3 Trained EfficientNet-B2 Checkpoints**:
  - `Combo Balanced`
  - `Golden Combo`
  - `Smart Combo v2`
- **GradCAM++ Visual Explainability**: Leak-free PyTorch forward/backward activation hooks localize discriminative pigment networks, borders, and vascular structures driving model predictions.
- **Side-by-Side 3-Checkpoint Ensemble Comparison**: Compare individual model predictions, GradCAM++ saliency overlays, and 3-model ensemble consensus probability on any lesion.

---

## 🚀 Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## ☁️ Deploy on Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io) and select `Shreya-M19/Skin_Classifier` (ensure Git LFS weights are pulled, or click the badge above)
2. Set **Main file path** to `app.py`
3. Click **Deploy**

---

## ⚠️ Disclaimer

Intended strictly for **academic research and educational demonstrations**—not for clinical diagnosis or patient treatment decisions.
