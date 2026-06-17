<div align="center">

# Fake News Detection — LIAR Dataset

**Supervised learning study on 12,765 PolitiFact political statements**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

*Introduction to Data Science — Course Project*

**Rehan Abid · Ahmad Azad · Annushay Fatima**

</div>

---

## Overview

We trained and compared **6 machine learning model families** (13 variants total) on the [LIAR dataset](https://arxiv.org/abs/1705.00648) — a benchmark corpus of 12,765 short political statements from PolitiFact.com, each rated across 6 truthfulness levels.

The project covers the full ML pipeline: data cleaning, feature engineering, hyperparameter tuning, and cross-model evaluation across both **6-class multiclass** and **binary** formulations.

**Key result:** Linear models (Logistic Regression, SVM) outperform a deep LSTM on this dataset — both in accuracy and inference speed.

| Formulation | Best Model | Test Accuracy | F1 |
|---|---|---|---|
| Binary (Fake vs Real) | Ordinal Ridge | **74.62%** | 0.769 |
| Binary (Fake vs Real) | Logistic Regression | 73.63% | 0.763 |
| 6-Class Multiclass | Linear SVM | **47.05%** | 0.46 |
| 6-Class Multiclass | Logistic Regression | 45.64% | 0.46 |

---

## Table of Contents

- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the Notebook](#running-the-notebook)
- [Pipeline](#pipeline)
- [Models](#models)
- [Results](#results)
- [Visualisations](#visualisations)
- [Team](#team)

---

## Dataset

The [LIAR dataset](https://arxiv.org/abs/1705.00648) was created by William Yang Wang (EMNLP 2017). It contains short political statements collected from PolitiFact.com between 2007 and 2016.

**Download:** The notebook auto-downloads from [UCSB's public repository](https://huggingface.co/datasets/liar). Alternatively, download manually and place the three TSV files in `data/raw/`.

| Split | Size |
|---|---|
| Train | 10,240 |
| Validation | 1,284 |
| Test | 1,267 |
| **Total** | **12,791** |

> We merge all three splits and re-split with stratification (70/15/15) for full control over class balance and reproducibility.

**Label schema:**

| Label | Meaning | Share |
|---|---|---|
| `pants-fire` | Outrageous, completely false | 8.2% |
| `false` | False | 19.5% |
| `barely-true` | Mostly misleading | 16.5% |
| `half-true` | Half accurate | 20.5% |
| `mostly-true` | Mostly accurate | 19.2% |
| `true` | Accurate | 16.1% |

---

## Project Structure

```
liar-fake-news-detection/
│
├── IDS_Project.ipynb          # Main notebook — full pipeline end-to-end
│
├── data/
│   ├── raw/                   # Original TSV files (train / valid / test)
│   │   ├── train.tsv
│   │   ├── valid.tsv
│   │   └── test.tsv
│   └── processed/             # Generated after running the notebook
│       ├── merged_data.csv
│       ├── cleaned_data.csv
│       └── feature_distributions/
│
├── outputs/
│   ├── viz_*.png              # EDA visualisations (18 charts)
│   └── comparison_*.png       # Model comparison charts (5 charts)
│
├── Report.md                  # Full project report
└── README.md
```

---

## Installation

**Requirements:** Python 3.10+, pip

```bash
# Clone the repo
git clone https://github.com/your-username/liar-fake-news-detection.git
cd liar-fake-news-detection

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow \
            textblob nltk wordcloud
```

**NLTK data** (runs automatically inside the notebook, or manually):

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')
```

**Tested environment:**

| Package | Version |
|---|---|
| Python | 3.10+ |
| pandas | 2.0+ |
| scikit-learn | 1.3+ |
| TensorFlow | 2.13+ |
| numpy | 1.24+ |
| textblob | 0.17+ |
| nltk | 3.8+ |
| wordcloud | 1.9+ |

---

## Running the Notebook

Open and run `IDS_Project.ipynb` top to bottom. The notebook is self-contained — it downloads the dataset automatically on first run.

```bash
jupyter notebook IDS_Project.ipynb
```

**For Google Colab:** Upload the notebook directly. All installs are handled in the first cell.

> **Note:** The LSTM grid search (18 configurations, 5–6 epochs each) takes ~20–30 minutes on CPU. GPU is recommended for that section.

The notebook is structured as sequential tasks — each section saves its outputs so you can re-run individual sections without rerunning everything from scratch.

---

## Pipeline

```
Raw Data (12,791)
    │
    ▼
Clean & Deduplicate  →  12,765 unique statements
    │  • Fill missing values (100% rows retained)
    │  • Remove 26 duplicate statements
    │  • Strip URLs and special characters
    │
    ▼
Feature Engineering  →  79 metadata features + text vectors
    │  • 9 text features (word count, sentiment, etc.)
    │  • 8 credit history features (engineered ratios)
    │  • 54 encoded categorical features
    │  • 2 speaker features
    │
    ▼
Train / Val / Test Split  (70 / 15 / 15, stratified)
    │  Train: 8,935 · Validation: 1,915 · Test: 1,915
    │
    ▼
Model Training & Hyperparameter Tuning
    │  6 model families · 13 total variants
    │  Grid search on each model
    │
    ▼
Evaluation
    │  Accuracy · F1 · MAE · Overfit gap · Inference time
    └─ Binary and 6-class formulations compared
```

---

## Models

All models are evaluated under two problem formulations: **6-class multiclass** and **binary** (False [0–2] vs. True [3–5]).

| Model | Feature Input | Tuned Hyperparameter |
|---|---|---|
| Naive Bayes | Count vectors (5,000) + metadata | `alpha` (Laplace smoothing) |
| Logistic Regression | TF-IDF (10,000) + scaled metadata | `C` (regularisation) |
| Random Forest | 79 metadata features only | `max_depth`, `n_estimators` |
| Ordinal Ridge | TF-IDF → SVD (300) + metadata | `alpha` (L2), binary threshold |
| Linear SVM | TF-IDF (10,000) + metadata | `C`, `penalty` |
| LSTM | Padded sequences (len=200) + metadata | `dropout`, `weight_decay`, `lr` |

<details>
<summary><strong>LSTM architecture</strong></summary>

```
text_input (200,)  →  Embedding(20000, 128)  →  LSTM(128)  →  Dropout(0.2)
                                                                      │
meta_input  (79,)  →  Dense(64, relu)         →  Dropout(0.2)        │
                                                       │              │
                                              Concatenate             │
                                                   │                  │
                                              Dense(64, relu)  →  Dropout  →  Output
```

Training: Adam optimiser · Early stopping (patience=2) · ~5–6 epochs to convergence

</details>

---

## Results

### Binary Classification

| Model | Train Acc | Val Acc | **Test Acc** | Overfit Gap | F1 | Pred Time |
|---|---|---|---|---|---|---|
| **Ordinal Ridge** | 76.56% | 73.05% | **74.62%** | 3.51% | **0.769** | 0.007s |
| Logistic Regression | 75.80% | 73.63% | 73.63% | 2.17% | 0.763 | 0.001s |
| SVM | 95.81% | 71.59% | 72.58% | 24.22% | 0.753 | 0.002s |
| Random Forest | 99.99% | 70.29% | 70.18% | 29.70% | 0.749 | 0.79s |
| LSTM | 69.59% | 68.41% | 69.03% | 1.18% | 0.686 | 7.43s |
| Naive Bayes | 71.98% | 64.44% | 66.11% | 7.54% | 0.645 | 0.002s |

### 6-Class Multiclass

| Model | Train Acc | Val Acc | **Test Acc** | Overfit Gap | MAE |
|---|---|---|---|---|---|
| **SVM** | 73.30% | 46.48% | **47.05%** | 26.82% | 1.04 |
| Logistic Regression | 72.79% | 45.85% | 45.64% | 26.94% | 1.06 |
| Random Forest | 99.99% | 42.04% | 40.57% | 57.95% | 1.14 |
| **Ordinal Ridge** | 35.64% | 34.88% | 36.03% | 0.76% | **0.97** |
| LSTM | 22.95% | 22.30% | 22.72% | 0.66% | 1.29 |
| Naive Bayes | 26.60% | 20.57% | 21.98% | 6.03% | 1.39 |

### Key Takeaways

**1. Linear models beat deep learning here.**
Logistic Regression and SVM outperform the LSTM — both in accuracy and by 3,000× on inference speed. On 9,000 short-text training samples, TF-IDF + linear classifiers generalise better than learned embeddings.

**2. Binary simplification is the biggest single lever.**
Collapsing 6 classes to binary (Fake vs Real) yields +25–46% accuracy gains across every model. The middle categories (*barely-true*, *half-true*, *mostly-true*) are inherently ambiguous, even for human annotators.

**3. Regularisation is essential.**
Random Forest memorises training data (99.99% train accuracy, 57.95% gap). Ordinal Ridge with strong L2 regularisation achieves the best binary test accuracy with only a 3.51% gap.

**4. Text dominates metadata.**
TF-IDF text features contribute 3–4× more predictive signal than metadata. The one exception: the engineered `credibility_score` (speaker's historical truthfulness ratio) is the single most useful metadata feature.

---

## Visualisations

All charts are generated and saved automatically when the notebook runs.

<details>
<summary><strong>EDA charts (18 images)</strong></summary>

| File | Description |
|---|---|
| `viz_label_distribution.png` | Class balance across 6 truthfulness levels |
| `viz_statement_length.png` | Distribution of statement character lengths |
| `viz_length_by_label.png` | Length distributions broken down by label |
| `viz_top_speakers.png` | Top 20 speakers by statement count |
| `viz_party_distribution.png` | Statements by political party |
| `viz_subject_distribution.png` | Top 20 statement subjects |
| `viz_credit_history.png` | Speaker credit history trends |
| `viz_credits_by_label.png` | Credit history grouped by label |
| `viz_correlation_heatmap.png` | Feature correlation matrix |
| `viz_false_vs_pants.png` | False vs pants-fire pattern comparison |
| `viz_length_vs_credibility.png` | Statement length vs credibility score |
| `viz_wordcloud_*.png` | Word clouds for each of the 6 label classes |

</details>

<details>
<summary><strong>Model comparison charts (5 images)</strong></summary>

| File | Description |
|---|---|
| `comparison_overall_dashboard.png` | Full model comparison across all metrics |
| `comparison_binary_vs_multiclass.png` | Accuracy gain from binary simplification |
| `comparison_confusion_matrices_top3.png` | Confusion matrices for the top 3 models |
| `comparison_per_class_performance.png` | Per-class F1 scores for best multiclass model |
| `comparison_efficiency_analysis.png` | Accuracy vs inference time scatter |

</details>

---

## Limitations

- **No external knowledge.** Models see only the statement text. They cannot verify numerical claims against real-world data.
- **Short statements.** Mean length of 107 characters leaves little context for the model.
- **Temporal scope.** The dataset covers 2007–2016 PolitiFact statements; language drift may affect generalisation to current political speech.
- **Label subjectivity.** Adjacent classes (*barely-true* / *half-true*) are inherently ambiguous even for human raters, which sets a hard ceiling on achievable accuracy.

---

## Team

| Name | Role |
|---|---|
| Rehan Abid | EDA, Feature Engineering, Model Training |
| Ahmad Azad | Data Preprocessing, Model Evaluation, Reporting |
| Annushay Fatima | LSTM Architecture, Hyperparameter Tuning, Visualisations |

*Introduction to Data Science — 2024*

---

## References

- Wang, W. Y. (2017). ["Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection](https://arxiv.org/abs/1705.00648). *ACL 2017*.
- [PolitiFact.com](https://www.politifact.com/) — source of all statements and ratings.

---

<div align="center">
<sub>Built with scikit-learn · TensorFlow · NLTK · pandas · matplotlib</sub>
</div>
