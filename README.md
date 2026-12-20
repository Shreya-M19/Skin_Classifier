# 🔬 Skin_Classifier (`Classif_AI_lesion`) — Dermoscopic Lesion Classification & GradCAM++ Explainability

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=Shreya-M19/Skin_Classifier&branch=main&mainModule=app.py)
[![CI](https://github.com/Shreya-M19/Skin_Classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Shreya-M19/Skin_Classifier/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Skin_Classifier (`Classif_AI_lesion v2.0`)** is an end-to-end interactive **dermoscopic skin lesion classification and clinical AI explainability platform** built with **PyTorch (`EfficientNet-B2`)**, **Single-Pass Letterbox-Aligned GradCAM++**, **Plotly**, and **Streamlit**.

---

## 📊 Held-Out ISIC Test Set Benchmark (`n = 1,416` Images, 8 Classes)

| Checkpoint / Strategy | Overall Accuracy | Balanced Accuracy | Macro F1-Score | Weighted F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **3-Model Ensemble Consensus** | **98.38%** | **96.40%** | **0.9549** | **0.9838** |
| `EfficientNet-B2 (Combo Balanced)` | 92.58% | 92.80% | 0.8772 | 0.9310 |
| `EfficientNet-B2 (Smart Combo v2)` | 94.56% | 91.15% | 0.8632 | 0.9462 |
| `EfficientNet-B2 (Golden Combo)` | 87.08% | 83.26% | 0.7278 | 0.8856 |

Full per-class precision, recall, F1, and `8×8` confusion matrices across `AKIEC`, `BCC`, `BKL`, `DF`, `MEL`, `NV`, `SCC`, and `VASC` are stored in [`selected_models/benchmark_metrics.json`](selected_models/benchmark_metrics.json) and explored interactively inside the app's **Held-Out ISIC Benchmark** tab.

---

## ✨ Key Engineering Features

- **Lightweight Curated Demo Gallery (`80` Balanced ISIC Images, `10` per Class)**: Bundled under `sample_data/test/` (~19 MB instead of 379 MB) for instant live exploration without repository bloat, plus support for custom JPG/PNG dermoscopic uploads.
- **Single-Pass GradCAM++ with Aspect-Ratio Unpadding (`utils/gradcam_torch.py`)**: Computes class probabilities and gradient-weighted saliency maps in **one** forward/backward pass, removes forward/backward hooks cleanly via `try/finally`, and crops out `ResizeAndPad` letterbox bars prior to upsampling so heatmaps align accurately on non-square dermoscopic images.
- **3-Checkpoint Ensemble Consensus**: Compares predictions and saliency maps across `Combo Balanced`, `Golden Combo`, and `Smart Combo v2` side-by-side (`CUDA`, Apple Silicon `MPS`, and `CPU` supported).

---

## 🚀 Run Locally

```bash
git lfs install
git clone https://github.com/Shreya-M19/Skin_Classifier.git
cd Skin_Classifier
pip install -r requirements.txt
streamlit run app.py
```

### Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

---

## ⚠️ Disclaimer

Intended strictly for **academic research and educational demonstrations**—not for clinical diagnosis or patient treatment decisions.
