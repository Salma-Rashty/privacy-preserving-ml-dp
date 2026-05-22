# Privacy-Preserving Machine Learning Using Differential Privacy

A university project that trains a neural network for heart disease prediction while preserving patient privacy using **Differential Privacy (DP-SGD)** and **Randomized Response**.

---

## Overview

This project compares a standard (non-private) neural network with differentially private versions of the same model on the UCI Heart Disease dataset. It demonstrates the fundamental **privacy-accuracy trade-off**: stronger privacy guarantees require more noise, which degrades model accuracy.

---

## Dataset

**Heart Disease UCI** — sourced via [Kaggle](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)

| Property | Value |
|---|---|
| Raw samples | 920 |
| Samples after cleaning | 299 |
| Features | 14 (6 numeric, 8 categorical) |
| Target | Binary (heart disease: yes/no) |
| Class balance | 160 negative / 139 positive |

---

## Methodology

### 1. Randomized Response
Applied to categorical features before training as a local differential privacy mechanism. Each value is randomly flipped with probability `1 - keep_probability` (default: 25% flip chance).

### 2. Preprocessing
- Numeric features: `StandardScaler`
- Categorical features: `OneHotEncoder`
- Train/test split: 80/20, stratified

### 3. Model Architecture
Simple feedforward neural network (`HeartDiseaseMLP`):

```
Input (27) → Linear → ReLU → Linear → Output (1)
             (hidden: 16)
```

Loss: `BCEWithLogitsLoss` | Optimizer: `SGD` (lr=0.05)

### 4. Differential Privacy via Opacus
The model is trained with **DP-SGD** using [Opacus](https://opacus.ai/). Gradient clipping (`max_grad_norm=1.0`) and Gaussian noise are applied per batch. Five noise multiplier levels are tested:

| Noise Multiplier | Epsilon (ε) | Test Accuracy |
|---|---|---|
| Baseline (no DP) | — | **85.00%** |
| 1.0 | 8.99 | 85.00% |
| 2.0 | 2.83 | 85.00% |
| 4.0 | 1.10 | 83.33% |
| 8.0 | 0.45 | 81.67% |
| 12.0 | 0.27 | **78.33%** |

> Smaller ε = stronger privacy guarantee. The weakest DP setting (noise=1.0, ε≈8.99) matches baseline accuracy, while the strongest setting (noise=12.0, ε≈0.27) reduces accuracy by ~6.7 percentage points.

---

## Key Finding

> Accuracy consistently decreased with higher noise, confirming the privacy-accuracy trade-off: stronger privacy (smaller epsilon) requires more noise, which degrades model accuracy.

---

## Requirements

```
torch>=2.6.0
opacus>=1.6.0
scikit-learn
pandas
numpy
matplotlib
kagglehub
```

Install all dependencies:

```bash
pip install torch opacus scikit-learn pandas numpy matplotlib kagglehub
```

---

## Usage

Open and run the notebook end-to-end in Google Colab or Jupyter:

```
Privacy_Preserving_ML_Using_DP_on_Heart_Disease.ipynb
```

The notebook downloads the dataset automatically via `kagglehub`. A Kaggle API token is required if running locally.

---

## Project Structure

```
privacy-preserving-ml-dp/
└── Privacy_Preserving_ML_Using_DP_on_Heart_Disease.ipynb
```

---

## Tech Stack

- **PyTorch** — neural network training
- **Opacus** — differential privacy (DP-SGD)
- **scikit-learn** — preprocessing and evaluation
- **pandas / NumPy** — data handling
- **matplotlib** — visualizations
- **kagglehub** — dataset download
