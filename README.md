# 🏥 Hospital Length-of-Stay Prediction

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-success.svg)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Summary:** Predicts how long a patient will stay in hospital using only admission-time data — no post-admission leakage. Best model (tuned LightGBM) gets 0.394 weighted F1 on an 11-class, heavily imbalanced target. See below for why that's a harder number to move than it looks.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Dataset Description](#dataset-description)
- [Technologies Used](#technologies-used)
- [Workflow](#workflow)
- [Results](#results)
- [Model Performance](#model-performance)
- [How to Run the Project](#how-to-run-the-project)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Project Overview

Hospitals routinely struggle to plan bed capacity, staffing, and discharge logistics because length-of-stay (LOS) is only known in hindsight. This project builds a model that predicts a patient's LOS bucket **at the moment of admission**, using only information a hospital would already have at intake — hospital/ward details, patient demographics, admission type and severity, and deposit amount.

The project covers the full pipeline: EDA, feature engineering, leakage-free preprocessing, training and tuning three model families, and a deployable inference path (CLI + Streamlit demo).

## Problem Statement

Given a patient's admission-time attributes, predict which of 11 length-of-stay buckets they'll fall into — ranging from `0-10 days` to `More than 100 Days`.

This is framed as **multi-class classification**, not regression, because the target in the source data is already binned into ranges rather than exact days.

**Why it's hard:**
- 11 ordinal classes with severe imbalance — the smallest class has ~550 records, the largest ~17,500.
- No post-admission signal is used (diagnosis progression, treatment response, complications) — by design, since those aren't available at the point the prediction actually needs to be made.
- A majority-class baseline would land around 27% accuracy; getting into the low-to-mid 40s across three independently tuned model families is in line with what's been reported elsewhere on this dataset.

## Dataset Description

**Source:** [HealthCare Analytics (Kaggle)](https://www.kaggle.com/datasets)
**Size:** 318,438 admission records, 18 raw features
**Target:** `Stay` — 11 ordinal length-of-stay buckets

| Feature group | Examples |
|---|---|
| Hospital attributes | `Hospital_code`, `Hospital_type_code`, `Hospital_region_code` |
| Ward/bed details | `Ward_Type`, `Ward_Facility_Code`, `Bed_Grade`, `Available_Extra_Rooms_in_Hospital` |
| Patient demographics | `Age`, `City_Code_Patient`, `Visitors_with_Patient` |
| Admission details | `Type_of_Admission`, `Severity_of_Illness`, `Department` |
| Financial | `Admission_Deposit` |

Missing values existed only in `Bed_Grade` and `City_Code_Patient` (mode-imputed). The raw CSV (~25MB) is included in `data/` for reproducibility.

## Technologies Used

- **Language:** Python 3.10+
- **Data handling:** pandas, NumPy
- **Modeling:** LightGBM, XGBoost, scikit-learn (Random Forest)
- **Tuning/evaluation:** `RandomizedSearchCV`, stratified k-fold cross-validation
- **Visualization:** matplotlib, seaborn
- **Artifact persistence:** joblib

## Workflow

1. **EDA** — distribution checks, IQR outlier analysis, correlation heatmap, categorical cardinality review.
2. **Preprocessing** — mode imputation, IQR-based outlier capping (fit on train split only — see [note below](#a-note-on-data-leakage)), log transform on the right-skewed `Admission_Deposit`, label encoding for categoricals.
3. **Feature engineering** — `Admission_Severity` (combined admission type + severity), `Hospital_Freq` (hospital-level admission volume as a size/throughput proxy), ordinal age-band mapping.
4. **Split** — stratified 80/20 train-test, preserving class balance on both sides.
5. **Modeling** — LightGBM, Random Forest, and XGBoost, each tuned via `RandomizedSearchCV` (5 candidates × 3-fold CV).
6. **Evaluation** — weighted precision/recall/F1 (the right metric given class imbalance) plus 5-fold stratified cross-validation.


## Results

| Model | Accuracy | Precision (weighted) | Recall (weighted) | F1 (weighted) |
|---|---|---|---|---|
| **LightGBM (tuned)** | **0.4277** | 0.4074 | 0.4277 | **0.3945** |
| Random Forest (tuned) | 0.4220 | 0.4196 | 0.4220 | 0.3848 |
| XGBoost (tuned) | 0.4250 | 0.4083 | 0.4250 | 0.3883 |

*All models tuned via `RandomizedSearchCV` (5 candidates, 3-fold CV) — see [Workflow](#workflow) for full methodology.*

![Model comparison](reports/figures/model_comparison.png)

Weighted F1 is the deciding metric here — the classes are imbalanced, and misclassifying rare long-stay cases is clinically costlier than misclassifying common ones. LightGBM wins on F1 despite Random Forest's slightly better weighted precision, largely because its leaf-wise growth and gradient-based sampling handle the imbalance and row count more efficiently.

## Model Performance

![Confusion matrix](reports/figures/confusion_matrix.png)

Strong on the two dominant classes (`11-20` and `21-30` days both exceed 65% recall), weaker on rare buckets like `61-70` and `91-100` days, where there's simply too little training signal.

![Feature importance](reports/figures/feature_importance.png)

`Admission_Deposit`, `Hospital_Freq`, and `Ward_Type` are the strongest predictors.

**What's capping performance further:**
- The target is ordinal, and none of these models know it — predicting `21-30` when the truth is `31-40` is penalized as heavily as predicting `More than 100 Days`.
- No post-admission features are used, by design (a real deployment constraint, not a data gap).
- Class imbalance in rare buckets limits recall there regardless of model choice.

## How to Run the Project

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (regenerates models/ and reports/)
python src/train.py --data data/HealthCareAnalytics.csv

# 3. Run inference on new records
python src/predict.py --csv path/to/new_patients.csv --out predictions.csv


```

### Repo structure

```
├── data/
│   └── HealthCareAnalytics.csv
├── notebooks/
│   └── Hospital_Stay_Prediction.ipynb
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
├── models/
├── reports/
│   ├── figures/
│   ├── metrics.json
│   └── classification_report.txt
├── app.py
├── requirements.txt
└── README.md
```

## Future Improvements

- **Ordinal-aware modeling** — try `mord` or regression on stay-length midpoints to exploit the class ordering the current models ignore.
- **Rare-class handling** — SMOTE or class weighting for the underrepresented long-stay buckets.
- **API deployment** — wrap `src/train.py` / `src/predict.py` behind a lightweight FastAPI service for a more production-realistic serving story (currently deployment is demonstrated via the Streamlit app only).
- **Lighter repo clone** — swap the 25MB CSV for a Kaggle download link if repo size becomes a concern.

## Author

**Sandhiya Jeganathan**
Open to Junior Data Scientist / AI-ML Engineer roles 
📍 Bengaluru, India

- LinkedIn: https://www.linkedin.com/in/sandhiyajegan
- Email: sandhiyajeganathan2002@gmail.com
- GitHub: https://github.com/sandhiyajeganathan2002-gif 
