# Hexagonal 3D-Pixel Position Reconstruction via Half-Hex CNN

This repository contains the deep-learning pipeline for high-precision hit
reconstruction in **hexagonal 3D-trench silicon pixels** of the **W4 (16069) 2×1**
sensor, characterised with the **Two-Photon Absorption Transient Current
Technique (TPA-TCT)**.

It is the **hexagonal-geometry counterpart** of my previous square-pixel work
[Sub-Micron-Position-Reconstruction-in-3D-Silicon-Detectors-via-Multi-Domain-CNN](https://github.com/igarciagomez/Sub-Micron-Position-Reconstruction-in-3D-Silicon-Detectors-via-Multi-Domain-CNN),
and exploits the full **D₆ₕ point-group symmetry** of the hex unit cell to
collapse the prediction space to one **fundamental sextant** (60°), which is
then folded back to the physical (x, y) by the inverse symmetry transform.

> 📝 **Status:** A scientific paper presenting this pipeline and results is
> currently in preparation for publication.

---

## 🚀 Key Achievements

- **Fundamental-domain resolution:** mean **2.80 µm**, P50 **1.97 µm**,
  P90 **6.16 µm** (single seed, full test set).
- **Sextant classification accuracy: 97.6 %** — the σ_h-mirror folding works
  almost perfectly; the dominant residual confusions stay inside the mirror
  pair, as predicted by the symmetry.
- **u_sign accuracy: 100 %** on the test set (fully solved by the half-hex
  feature space).
- **Symmetry-aware AI:** geometric reduction from full hex (12 fundamental
  triangles, D₆ₕ) to a **half-hex open arc 90°→270°** with **σ_h mirror**, then
  to **6 sextants of 30° each** indexed by the C₆ rotation.
- **Two-phase optimisation:** OneCycleLR (200 ep) → ReduceLROnPlateau fine-tune
  (early-stopped at ep 67/120). Best test loss **0.5829**.
- **Multi-task training:** fundamental-domain regression + u_sign classifier +
  radial regression + physical-XY reconstruction loss.

---

## 📂 Project Pipeline

The four notebooks follow the data flow from raw SSD files to the trained
network:

### 1. [`01_W4_2x1_SSD_Processing.ipynb`](notebooks/01_W4_2x1_SSD_Processing.ipynb)
Raw SSD data explorer. Discovers the 18/07/2024 scans on CERNBox, parses the
scan geometry, performs SNR analysis on the TPA-TCT current waveforms, and
classifies events by their location in the hexagonal half-pixel.

### 2. [`02_W4_Geometry_Explorer.ipynb`](notebooks/02_W4_Geometry_Explorer.ipynb)
Auto-detects the hexagonal pixel boundary from the XY scan and produces the
verification maps that anchor every downstream coordinate transform.

### 3. [`03_W4_Feature_Engineering_Hex.ipynb`](notebooks/03_W4_Feature_Engineering_Hex.ipynb)
Converts the raw current waveforms into the network inputs. All features are
**waveform-derived only** (no position leakage):
- 2-channel CNN tensor `(2, 512)` — raw current + dV/dt derivative.
- 323-d MLP feature vector — temporal moments, derivative features, and
  hierarchical-PCA frequency-domain components.
- Auxiliary targets: fundamental-domain (xf, yf), sextant label (0–5), u_sign
  (±1) and radius — all derived from the metrology, never used as model input.

### 4. [`04_W4_Model_Training_Hex.ipynb`](notebooks/04_W4_Model_Training_Hex.ipynb)
**HalfHexCNN** dual-branch network (~483 k parameters):
- 1-D CNN over the 2-channel waveform.
- MLP over the 323-d engineered features.
- Joint head outputs `(xf, yf)`, `u_sign` logits and `radius`.
- Composite loss with **fixed weights** `(fund=1.0, usign=0.2, rad=0.3,
  recon=0.5)`.
- Two-phase schedule: `OneCycleLR (200 ep) → ReduceLROnPlateau (early stop)`.
- Full evaluation: per-sextant error, mirror-pair KS tests, sextant confusion
  matrix, inside/outside-pixel error map, and a **feature-leakage audit**
  (top-10 input↔radius correlations).

---

## 🛠️ Geometry & Symmetry

The hex pixel is **flat-top** with circumradius **R\_PIXEL = 55 µm** (centre →
vertex), so the apothem is **≈ 47.6 µm** and the pitch ≈ 57 µm. The TPA-TCT
scan covers a circular region of radius **R\_DATA ≈ 65.8 µm** ( = 2 × the
geometry-file circumradius), so a small fraction of events lies **outside the
physical pixel** — a regime that is explicitly analysed in §10l/10m of the
training notebook.

The full symmetry pipeline is:

```
(x, y)  ──C₆ rotation──►  half-hex (90°→270°)  ──σ_h mirror──►  upper half  ──assign sextant──►  fundamental triangle (xf, yf)
```

Inversion at inference reverses the mirror with the predicted `u_sign` and the
rotation with the predicted sextant — both inferred from the regressed
position itself for the visualisations, so any sextant misclassification is
visible in the confusion matrix.

---

## 📊 Performance Summary

| Metric                                      | Value          |
|---------------------------------------------|----------------|
| Fundamental error — mean                    | **2.80 µm**    |
| Fundamental error — P50 / P90               | 1.97 / 6.16 µm |
| Fraction below 2 µm                         | ~50 %          |
| Sextant classification accuracy (from XY)   | **97.6 %**     |
| u_sign accuracy                             | **100 %**      |
| Phase-1 best test loss (ep 179 / 200)       | 0.5909         |
| Phase-2 best test loss (early stop ep 67)   | **0.5829**     |
| Trainable parameters                        | 482 852        |

(Numbers from the latest single-seed run committed to the notebook outputs.
Multi-seed validation and Bayesian HPO are the next steps, mirroring the
square-pixel pipeline.)

---

## 🧰 Repository Layout

```
.
├── README.md
├── LICENSE                               (MIT)
├── requirements.txt
├── .gitignore
└── notebooks/
    ├── 01_W4_2x1_SSD_Processing.ipynb
    ├── 02_W4_Geometry_Explorer.ipynb
    ├── 03_W4_Feature_Engineering_Hex.ipynb
    └── 04_W4_Model_Training_Hex.ipynb
```

Large binaries (raw waveform `.npz`, processed `model_input_w4/*.npy`, trained
weights) are **not** versioned here — they are produced by running the
notebooks in order, or distributed separately.

---

## 🔧 Reproduce locally

```bash
git clone https://github.com/igarciagomez/Hexagonal-3D-Pixel-Reconstruction-Half-Hex-CNN.git
cd  Hexagonal-3D-Pixel-Reconstruction-Half-Hex-CNN
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in numeric order. Notebook 4 sets `FORCE_CPU=True` by
default; flip to `False` to use CUDA.

---

## 📚 Related work

- Square-pixel C₂ᵥ predecessor (0.80 µm fundamental resolution):
  [Sub-Micron-Position-Reconstruction-...-Multi-Domain-CNN](https://github.com/igarciagomez/Sub-Micron-Position-Reconstruction-in-3D-Silicon-Detectors-via-Multi-Domain-CNN)
- TPA-TCT dataset (square-pixel version):
  [3D-Silicon-SubMicron-TPA on Kaggle](https://www.kaggle.com/datasets/igarciag/3d-silicon-submicron-tpa)

---

## ✍️ Author

**Ibón García Gómez** — Research Project, 2026.
Paper in preparation.

Released under the MIT License — see [`LICENSE`](LICENSE).
