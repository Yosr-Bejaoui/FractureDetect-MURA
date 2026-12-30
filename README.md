<div align="center">

# FractureDetect-MURA

**Interpretable Classical Computer Vision & Machine Learning Pipeline for Bone Fracture Detection on 40,005 Musculoskeletal Radiographs**

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Preprocessing-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-image](https://img.shields.io/badge/scikit--image-HOG%20Features-1B76B9?style=for-the-badge)](https://scikit-image.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Stanford%20MURA%20v1.1-8C1515?style=for-the-badge)](https://stanfordmlgroup.github.io/competitions/mura/)
[![Jupyter](https://img.shields.io/badge/Notebook-Reproducible-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](./bone_fracture_detection.ipynb)

*An end-to-end, reproducible baseline benchmarking 5 classical classifiers on 8,100-dimensional HOG descriptors—complete with ROC analysis, threshold optimization, decision-margin diagnostics, and visual error inspection.*

</div>

---

## Executive Summary

| Metric | Value | Context |
| :--- | :---: | :--- |
| **Total Radiographs Processed** | **40,005** | 36,808 train (13,457 studies) · 3,197 validation (1,199 studies) |
| **Feature Dimensionality** | **8,100** | HOG descriptor (`9` orientations, `8×8` cells, `2×2` blocks) |
| **Classifiers Benchmarked** | **5** | Logistic Regression, Linear SVM, Random Forest, KNN, Decision Tree |
| **Best F1-Score (Default 0.50)** | **0.5284** | Scaled Logistic Regression (selected & serialized to `best_model.joblib`) |
| **Best Overall Accuracy** | **61.31%** | K-Nearest Neighbors (`k=5`) |
| **Best Precision** | **68.61%** | Random Forest (100 trees) |
| **ROC-AUC (Best Model)** | **0.616** | Scaled Logistic Regression on held-out validation split |
| **Peak Tuned F1-Score** | **~0.635** | Achieved by lowering the decision threshold to `0.10` for higher recall |

> **Why this project stands out:** Before jumping to heavy black-box neural networks, strong ML engineering starts with a disciplined, reproducible baseline. This project demonstrates full-lifecycle ownership—from processing a large-scale clinical imaging dataset and designing classical feature pipelines to diagnosing decision boundaries, tuning thresholds for clinical trade-offs, and transparently analyzing failure modes.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset & Class Balance](#dataset--class-balance)
- [Pipeline & Methodology](#pipeline--methodology)
- [Model Benchmarking & Results](#model-benchmarking--results)
- [Model Diagnostics & Error Analysis](#model-diagnostics--error-analysis)
- [Key Insights & Limitations](#key-insights--limitations)
- [Future Improvements](#future-improvements)
- [Repository Structure](#repository-structure)
- [Quick Start & Reproducibility](#quick-start--reproducibility)
- [Tech Stack](#tech-stack)
- [Citation & Contact](#citation--contact)

---

## Project Overview

Musculoskeletal abnormalities and bone fractures are among the most common injuries evaluated in emergency radiology. **FractureDetect-MURA** investigates how far interpretable, classical computer vision (**Histogram of Oriented Gradients**) and tabular machine learning models can go on Stanford's **MURA v1.1** radiograph dataset without relying on deep learning.

**Core engineering objectives:**
- Build a clean, leak-free training and validation pipeline across the official MURA train/validation splits.
- Benchmark five distinct model families (`linear`, `margin-based`, `ensemble`, `instance-based`, and `tree-based`) under identical features and metrics.
- Go beyond headline accuracy by evaluating **ROC-AUC**, **confusion matrices**, **decision-threshold sweeps**, **signed decision margins**, and **qualitative error galleries**.
- Persist the best-performing `scikit-learn` pipeline (`StandardScaler` + `LogisticRegression`) via `joblib` for immediate reuse.

---

## Dataset & Class Balance

This project uses the official **[MURA (Musculoskeletal Radiographs) v1.1](https://stanfordmlgroup.github.io/competitions/mura/)** dataset released by the Stanford ML Group, covering **7 upper-extremity radiographic regions**: *Elbow, Finger, Forearm, Hand, Humerus, Shoulder,* and *Wrist*.

| Split | Studies | Normal (`0`) | Fracture / Abnormal (`1`) | Total Images |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 13,457 | 21,935 (59.59%) | 14,873 (40.41%) | **36,808** |
| **Validation** | 1,199 | 1,667 (52.14%) | 1,530 (47.86%) | **3,197** |
| **Combined** | **14,656** | **23,602 (59.00%)** | **16,403 (41.00%)** | **40,005** |

*Notice the moderate class shift between the training set (40.41% abnormal) and the validation set (47.86% abnormal), making F1-score, recall, and threshold analysis critical alongside accuracy.*

### Sample Radiographs (Fracture vs. Normal)

![MURA Dataset Samples showing Fracture and Normal X-ray radiographs](dataset_samples.png)

*Representative preprocessed radiographs across diverse views, anatomical regions, orientations, and imaging artifacts.*

---

## Pipeline & Methodology

```text
Raw MURA Radiographs (40,005 PNGs)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  Image Preprocessing (OpenCV)                            │
│  Grayscale → Resize (128×128) → Histogram Equalization   │
│  → Gaussian Blur (3×3) → Min-Max Normalization [0, 255]  │
└──────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  Feature Extraction (scikit-image)                       │
│  HOG: 9 orientations · 8×8 px/cell · 2×2 cells/block     │
│  Output: 15 × 15 × 36 = 8,100-dim feature vector / image │
└──────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  Model Training & Evaluation (scikit-learn)              │
│  • Linear SVM (StandardScaler + LinearSVC, C=1.0)        │
│  • Logistic Regression (StandardScaler + LogReg)         │
│  • Random Forest (100 estimators)                        │
│  • K-Nearest Neighbors (k=5)                             │
│  • Decision Tree (default baseline)                      │
└──────────────────────────────────────────────────────────┘
        │
        ▼
  Metrics · Confusion Matrices · ROC Curve · Threshold Sweep
  Decision Margin Analysis · Stratified 5-Fold CV · joblib Export
```

### Preprocessing Pipeline Visualization

![5-stage radiograph preprocessing pipeline: Original, Resized 128x128, Histogram Equalized, Gaussian Blur, and Normalized](preprocessing_steps.png)

| Stage | Operation | Purpose |
| :---: | :--- | :--- |
| **1** | Grayscale read | Standardizes radiographic intensity into a single channel |
| **2** | Resize to `128 × 128` | Ensures fixed spatial input dimensions for uniform HOG descriptors |
| **3** | Histogram Equalization (`cv2.equalizeHist`) | Enhances global bone-to-soft-tissue contrast |
| **4** | Gaussian Blur (`3 × 3` kernel) | Suppresses high-frequency sensor noise prior to gradient calculation |
| **5** | Min-Max Normalization (`[0, 255]`) | Harmonizes dynamic range across hospitals and X-ray machines |

### Feature Engineering: Histogram of Oriented Gradients (HOG)

Each preprocessed radiograph is converted into a structured edge/texture representation using:
- **Orientations:** `9` gradient angle bins
- **Cell size:** `8 × 8` pixels
- **Block normalization:** `2 × 2` cells per block
- **Resulting vector:** `(16 - 1) × (16 - 1) × 2 × 2 × 9 = 8,100` features per image

---

## Model Benchmarking & Results

All five classifiers were evaluated on the exact same held-out official MURA validation split (**N = 3,197** images: 1,667 Normal, 1,530 Fracture). Metrics below are computed directly from the evaluated validation confusion matrices.

| Model | Accuracy | Precision | Recall | F1-Score | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Scaled)** *(Best F1)* | 0.5868 | 0.5822 | **0.4837** | **0.5284** | 1,136 | 531 | 790 | 740 |
| **K-Nearest Neighbors (`k=5`)** | **0.6131** | 0.6348 | 0.4510 | 0.5273 | 1,270 | 397 | 840 | 690 |
| **Linear SVM (Scaled)** | 0.5852 | 0.5802 | 0.4824 | 0.5268 | 1,133 | 534 | 792 | 738 |
| **Decision Tree** | 0.5496 | 0.5330 | 0.4752 | 0.5024 | 1,030 | 637 | 803 | 727 |
| **Random Forest (100 trees)** | 0.6053 | **0.6861** | 0.3229 | 0.4391 | 1,441 | 226 | 1,036 | 494 |

*Selection criterion: **Logistic Regression (Scaled)** was selected as the final model (`best_model.joblib`) because it achieved the highest **F1-score (0.5284)** and highest **Recall (0.4837)** while producing well-calibrated probabilities suitable for clinical threshold tuning.*

### Performance Comparison

![Grouped bar chart comparing Accuracy, Precision, Recall, and F1 Score across all 5 models](metrics_comparison.png)

### Confusion Matrices (Validation Set, N = 3,197)

![Confusion matrices for Linear SVM, Random Forest, KNN, Decision Tree, and Logistic Regression on validation data](confusion_matrices.png)

- **Random Forest** is overly conservative (only 226 false positives, highest precision at **68.61%**, but misses **1,036** actual fractures).
- **Logistic Regression** and **Linear SVM** yield very similar linear decision boundaries over standardized HOG space, offering the most balanced fracture recall.
- **KNN** captures local radiographic similarity well enough to lead overall accuracy (**61.31%**), though at higher inference cost than linear models.

---

## Model Diagnostics & Error Analysis

### ROC Curve & Threshold Optimization

<table>
  <tr>
    <td width="50%" align="center">
      <img src="roc_curve.png" alt="ROC Curve for Logistic Regression showing AUC = 0.616" width="100%" />
      <br />
      <sub><b>ROC Curve (Validation)</b> — AUC = <b>0.616</b>, demonstrating measurable signal above random guessing from hand-crafted HOG features alone.</sub>
    </td>
    <td width="50%" align="center">
      <img src="threshold_sweep.png" alt="F1 Score vs Decision Threshold sweep from 0.1 to 0.9" width="100%" />
      <br />
      <sub><b>F1 vs. Decision Threshold (Validation)</b> — Sweeping from <code>0.10</code> to <code>0.90</code> raises F1 from <b>0.528</b> (at <code>0.50</code>) to <b>~0.635</b> (at <code>0.10</code>) by prioritizing fracture recall.</sub>
    </td>
  </tr>
</table>

### Decision Margin Distribution

![Decision Margin Histogram for Logistic Regression showing overlap between Normal and Fracture classes around 0](decision_margin_histogram.png)

Plotting the signed decision margins of the **Logistic Regression** classifier reveals substantial overlap centered near the decision boundary (`margin = 0`). High positive tails (`> +2.0`) reliably indicate abnormal studies, while strongly negative tails (`< -2.0`) tend to correspond to normal radiographs.

### High-Confidence vs. Ambiguous Predictions

![Clear Fracture, Clear Normal, and Ambiguous X-ray examples with true labels, predicted labels, and decision margins](clear_vs_ambiguous_examples.png)

*Inspecting extreme and borderline margins uncovers crucial domain insights:*
- **Top row — Clear Fractures (`M = +3.99 to +4.77`):** Often contain prominent orthopedic hardware (plates, screws, joint implants), which create intense sharp gradient edges that HOG strongly activates on.
- **Middle row — Clear Normals (`M = -6.55 to -4.74`):** Frequently exhibit distinct framing borders, clean cortical lines, and uniform background textures.
- **Bottom row — Ambiguous Cases (`M ≈ 0.00`):** Include subtle orientations, overlapping bones, low contrast, or heavy artifacts where global gradient histograms lack semantic context.

### Representative Predictions & Failure Modes

![Grid of True Positive Fracture examples, True Negative Normal examples, and False Positive / False Negative misclassifications](representative_examples.png)

*Top: Highest-confidence Fracture True Positives · Middle: Highest-confidence Normal True Negatives · Bottom: Misclassified False Positives (FP) and False Negatives (FN).*

### Validation Sample Predictions

![Sample validation predictions displaying True vs Predicted labels on 5 radiographs](sample_predictions.png)

---

## Key Insights & Limitations

1. **Interpretability vs. Representation Power:** Classical HOG descriptors capture coarse structural gradients and hardware edges but cannot reason about subtle hairline cortical breaks, anatomical context, or multi-view study consistency.
2. **Shortcut Learning Risk (Clinical Insight):** Visualizing high-margin predictions revealed that the model responds heavily to **surgical implants, rectangular crop borders, and background noise**—a textbook example of why visual error auditing is indispensable in medical AI.
3. **Why Accuracy Alone Misleads in Healthcare:** Random Forest outperforms Logistic Regression in accuracy (`60.53%` vs. `58.68%`), yet misses **67.7%** of abnormal scans (`Recall = 0.3229`). For triage/screening workflows, threshold tuning and recall-focused evaluation are essential.
4. **Cross-Region Mixing:** Training a single classifier across all 7 upper-extremity regions increases intra-class variance considerably compared to body-part-specific models.

---

## Future Improvements

- [ ] **CLAHE Preprocessing:** Replace global histogram equalization with adaptive local contrast enhancement to reduce background noise amplification.
- [ ] **Transfer Learning Benchmarks:** Compare this classical baseline against fine-tuned **DenseNet-169 / ResNet-50 / ConvNeXt** backbones using **Grad-CAM** explainability.
- [ ] **Study-Level Aggregation:** Aggregate multi-view predictions per clinical study (matching the official MURA evaluation protocol and Cohen's κ metric).
- [ ] **Region-Specific Models:** Train dedicated or conditioned models per anatomical region (e.g., Wrist, Shoulder, Finger).
- [ ] **Border/Artifact Robustness:** Apply tighter ROI cropping and background masking to eliminate shortcut cues from film borders and L/R markers.
- [ ] **Probability Calibration & Cost-Sensitive Thresholding:** Optimize operating points using Youden's J statistic or target sensitivity levels (e.g., ≥90% recall for triage).

---

## Repository Structure

```text
FractureDetect-MURA/
├── bone_fracture_detection.ipynb   # Full end-to-end reproducible workflow
├── best_model.joblib               # Serialized best model (StandardScaler + LogisticRegression)
├── requirements.txt                # Python dependencies
├── dataset_samples.png             # Raw class sample grid (Fracture vs. Normal)
├── preprocessing_steps.png         # 5-stage OpenCV preprocessing visualization
├── metrics_comparison.png          # Multi-metric comparison bar chart
├── confusion_matrices.png          # Confusion matrices for all 5 models
├── roc_curve.png                   # ROC curve & AUC (best model)
├── threshold_sweep.png             # F1 vs. decision threshold analysis
├── decision_margin_histogram.png   # Signed margin distribution by class
├── clear_vs_ambiguous_examples.png # Extreme vs. borderline confidence inspection
├── representative_examples.png     # TP, TN, and FP/FN error gallery
├── sample_predictions.png          # Validation inference spot-check
└── README.md                       # Project documentation
```

---

## Quick Start & Reproducibility

### Prerequisites
- Python **3.8+**
- Local copy of **[MURA-v1.1](https://stanfordmlgroup.github.io/competitions/mura/)** (~40 GB extracted; not tracked in git)

### 1. Clone & Install

```bash
git clone https://github.com/Yosr-Bejaoui/FractureDetect-MURA.git
cd FractureDetect-MURA

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .\.venv\Scripts\Activate.ps1   # Windows PowerShell

# Install dependencies
pip install -r requirements.txt
```

### 2. Download the Dataset
Download and extract **MURA-v1.1** into your project directory (`MURA-v1.1/`), ensuring `train/`, `valid/`, and the four CSV manifest files sit at its root. Update `BASE_PATH` in Cell 3 of `bone_fracture_detection.ipynb` to point to your extracted `MURA-v1.1` path.

### 3. Run the Notebook

```bash
jupyter notebook bone_fracture_detection.ipynb
```

Execute cells top-to-bottom to reproduce dataset loading, HOG extraction, model training, 5-fold stratified cross-validation, all 10 visualization PNGs, and `best_model.joblib`.

### 4. Load the Saved Model for Inference

```python
import cv2
import joblib
from skimage.feature import hog

# Load the saved StandardScaler + LogisticRegression pipeline
model = joblib.load("best_model.joblib")

def predict_radiograph(image_path: str, threshold: float = 0.50):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (128, 128))
    img = cv2.equalizeHist(img)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)

    features = hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=False,
    ).reshape(1, -1)

    prob = model.predict_proba(features)[0, 1]
    label = "Fracture / Abnormal" if prob >= threshold else "Normal"
    return label, float(prob)
```

---

## Tech Stack

- **Data Processing:** `numpy`, `pandas`, `tqdm`
- **Computer Vision:** `opencv-python`, `scikit-image`, `pywt`
- **Machine Learning & Serialization:** `scikit-learn`, `joblib`
- **Visualization & Reporting:** `matplotlib`, `seaborn`, `python-pptx`

---

## Citation & Contact

### Dataset Citation
```bibtex
@article{rajpurkar2017mura,
  title={MURA: Large Dataset for Abnormality Detection in Musculoskeletal Radiographs},
  author={Rajpurkar, Pranav and Irvin, Jeremy and Bagul, Aarti and Ding, Daisy and Duan, Tony and Mehta, Hershel and Yang, Brandon and Zhu, Kaylie and Laird, Dillon and Ball, Robyn L and Langlotz, Curtis and Shpanskaya, Katie and Lungren, Matthew P and Ng, Andrew Y},
  journal={arXiv preprint arXiv:1712.06957},
  year={2017}
}
```

### Author
**Yosr Bejaoui**  
GitHub: [@Yosr-Bejaoui](https://github.com/Yosr-Bejaoui) · Repository: [FractureDetect-MURA](https://github.com/Yosr-Bejaoui/FractureDetect-MURA)

---

<div align="center">
  <sub>If you found this medical imaging baseline or error-analysis workflow helpful, consider giving the repository a ⭐!</sub>
</div>
