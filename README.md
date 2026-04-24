# Dimension Reduction with PCA
### IS 733 — Lab 10 | University of Maryland Baltimore County

---

## Overview

This project applies **Principal Component Analysis (PCA)** to the ADSA Data Science Life Cycle dataset to reduce dimensionality while retaining the maximum amount of variance. The lab covers both a manual matrix projection warm-up and a full sklearn PCA pipeline on real data.

---

## Repository Structure

```
lab10-pca/
│
├── README.md
├── lab10_notebook.ipynb       # Full pipeline — code + outputs
├── Lab_10.pdf                 # PDF of executed notebook
└── adsa_dataset.csv           # Dataset — 52 job roles × 11 competency scores
```

---

## Dataset

| Property | Value |
|---|---|
| File | `adsa_dataset.csv` |
| Rows | 52 (job roles/titles) |
| Columns | 13 total (1 text + 1 flag + 11 numeric) |

### Columns

| Column | Type | Description |
|---|---|---|
| `Job_Title` | Text | Data science job role name |
| `Flag` | Binary | Role classification flag |
| `L1_Business opportunity` | Integer (0–5) | Competency score |
| `L2_Find data sources` | Integer (0–5) | Competency score |
| `L3_Explore and visualize data` | Integer (0–5) | Competency score |
| `L4_Develop data (Clean Data)` | Integer (0–5) | Competency score |
| `L5_Develop data (Feature-engineer)` | Integer (0–5) | Competency score |
| `L6_Develop data (Collect additional data)` | Integer (0–5) | Competency score |
| `L7_Train models` | Integer (0–5) | Competency score |
| `L8_Deploy best model` | Integer (0–5) | Competency score |
| `L9_Monitor and manage model usage` | Integer (0–5) | Competency score |
| `L10_Measure success` | Integer (0–5) | Competency score |
| `L11_Retrain or retire model` | Integer (0–5) | Competency score |

---

## Pipeline

### Part 1 — Manual PCA Warm-Up
A 3×4 student score matrix is projected onto 2 principal components using a hand-crafted weight matrix W, demonstrating the core matrix operation behind PCA:

```
X (3×4)  @  W (4×2)  =  result (3×2)
```

| Student | PC1 | PC2 |
|---|---|---|
| Student 1 | 11.9 | 12.4 |
| Student 2 | 8.7 | 13.2 |
| Student 3 | 4.9 | 2.8 |

### Part 2 — Full PCA Pipeline on ADSA Dataset

```
Load CSV (52 × 13)
    ↓
Select numeric columns only → (52 × 12)
Drop rows with missing values → (52 × 12)
    ↓
Standardize with StandardScaler
  - Mean → 0 for all features
  - Std  → 1 for all features
    ↓
Fit PCA on all 12 components
  - Compute explained variance ratio per component
  - Plot Scree Plot + Cumulative Variance curve
    ↓
Decide number of components to retain
  - Threshold: 95% cumulative variance
  - Result: 7 components retained
    ↓
Transform dataset → (52 × 7)
    ↓
Scatter Plot of PC1 vs PC2
```

---

## Results

### Explained Variance per Component

| Component | Variance | Cumulative |
|---|---|---|
| PC1 | 45.46% | 45.46% |
| PC2 | 23.03% | 68.49% |
| PC3 | 9.16% | 77.65% |
| PC4 | 8.10% | 85.75% |
| PC5 | 5.02% | 90.78% |
| PC6 | 3.02% | 93.79% |
| **PC7** | **1.66%** | **95.45%**  |
| PC8 | 1.33% | 96.78% |
| PC9 | 1.19% | 97.97% |
| PC10 | 0.87% | 98.84% |
| PC11 | 0.69% | 99.54% |
| PC12 | 0.46% | 100.00% |

### Decision

**7 components retained** — they capture **95.45%** of total variance, reducing dimensionality from **12 → 7 features** while preserving the structure of the data.

### Transformed Dataset Shape

| | Shape |
|---|---|
| Original | (52, 12) |
| Transformed | (52, 7) |

### Scatter Plot Interpretation

- **PC1 (45.46% variance)** — captures the primary axis of variation. Job roles with high PC1 scores share stronger competency levels in model-centric tasks (training, deployment, monitoring), while those with low scores are more focused on early-stage tasks.
- **PC2 (23.03% variance)** — captures a secondary, independent axis. Together PC1 and PC2 explain **68.49%** of total variance, providing a meaningful 2D summary of the high-dimensional competency data.
- **Clusters** visible in the scatter plot reflect natural groupings of job roles that share similar competency profiles across the 11 lifecycle tasks.
- **Outliers** (points far from the main cluster) represent atypical job roles with unusual combinations of competency scores worth further investigation.

---

## Notebook Contents

| Step | Description |
|---|---|
| 1 | Manual PCA warm-up — matrix projection (3×4 × 4×2) |
| 2 | Load and inspect ADSA dataset |
| 3 | Explore data types, missing values, summary statistics |
| 4 | Standardize with StandardScaler (zero-mean, unit variance) |
| 5 | Fit full PCA and compute explained variance per component |
| 6 | Scree plot + cumulative variance curve |
| 7 | Decide number of components to retain (95% threshold → 7) |
| 8 | Transform dataset from 12 → 7 dimensions |
| 9 | Scatter plot of PC1 vs PC2 + interpretation |

---

## Installation & Usage

### Requirements

```bash
pip install numpy pandas matplotlib scikit-learn
```

### Run

```bash
git clone https://github.com/ahmedzelia/lab10-pca.git
cd lab10-pca
jupyter notebook lab10_notebook.ipynb
```

The dataset is included in the repository. No path changes needed if all files are in the same directory.

---

## Key Concepts

| Concept | Definition |
|---|---|
| **PCA** | Unsupervised linear technique that finds directions of maximum variance in high-dimensional data |
| **Principal Component** | A new axis that is a linear combination of original features, ordered by variance explained |
| **Standardization** | Required before PCA — ensures features with larger scales don't dominate the components |
| **Scree Plot** | Plots variance explained per component — the "elbow" indicates where additional components add diminishing value |
| **95% threshold** | Common rule for deciding how many components to retain — keeps enough components to explain 95% of total variance |
| **Dimensionality Reduction** | Reduces the number of features while retaining the most important structure in the data |

---

## Course Context

| Item | Details |
|---|---|
| Course | IS 733 — University of Maryland Baltimore County |
| Assignment | Lab 10 — Dimension Reduction with PCA |
| Dataset | `adsa_dataset.csv` (ADSA Data Science Life Cycle competency scores) |

---

## Author

**Zelaitu Ahmed** — IS 733, UMBC
