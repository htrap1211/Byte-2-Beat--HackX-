# CardioSight
### Interpretable Ensemble ML for Cardiovascular Disease Risk Prediction

**Hack4Health — Byte 2 Beat 2026**

🌐 **Live Website:** [lucent-tartufo-3c7c9d.netlify.app](https://lucent-tartufo-3c7c9d.netlify.app)

---

## Overview

Cardiovascular Disease (CVD) is the #1 global cause of death, responsible for 17.9 million deaths annually. CardioSight is a machine learning system that predicts CVD risk from routine clinical biomarkers using a multi-model ensemble trained on the CDC NHANES 2017-2018 nationally representative dataset — with full SHAP-based interpretability so clinicians can understand *why* a patient is flagged as high risk.

---

## Results

| Model | AUROC | F1 (tuned) | Brier |
|---|---|---|---|
| **Soft Ensemble** | **0.8026** | **0.3934** | **0.099** |
| Random Forest | 0.7991 | 0.3460 | 0.100 |
| Gradient Boosting | 0.7967 | 0.3862 | 0.100 |
| Stacking Classifier | 0.7942 | 0.3923 | 0.109 |
| XGBoost (tuned) | 0.7938 | 0.3944 | 0.103 |
| LightGBM (tuned) | 0.7924 | 0.4031 | 0.107 |

**5-Fold CV AUROC (Stacking): 0.8153 ± 0.0095**

### Risk Stratification (validated on test set)
| Tier | Prob Range | N | Actual CVD Rate |
|---|---|---|---|
| Low | < 10% | 731 | 3.7% |
| Moderate | 10–20% | 136 | 16.9% |
| High | 20–40% | 136 | 30.1% |
| Very High | > 40% | 111 | 31.5% |

---

## Dataset

**NHANES 2017-2018** — CDC National Health and Nutrition Examination Survey
- 9,254 total participants → 5,569 adults (20+)
- 631 CVD cases (11.3% prevalence)
- 4 data modalities: interview, physical exam, laboratory, questionnaire
- Publicly available, de-identified, nationally representative

**Why NHANES over UCI Heart Disease?**
10x larger sample, multi-modal features, true population representativeness, enables Framingham Risk Score head-to-head comparison.

---

## Features (26 total)

| Domain | Features |
|---|---|
| Demographics | Age, Sex, Income-Poverty Ratio |
| Anthropometry | BMI, Waist Circumference, Obesity flag |
| Hemodynamics | SBP, DBP, Pulse Pressure, Hypertension, BP Stage (AHA 2017) |
| Lipid Panel | Total Chol, HDL, LDL, Triglycerides, Chol/HDL, Non-HDL, Trig/HDL |
| Metabolic | HbA1c, Diabetes status, Diabetes Load |
| Composite | Smoker, MetSyndrome flag & score, Age×PP interaction, Framingham Score |

---

## Methods

- **Imputation:** MICE (Multiple Imputation by Chained Equations, 10 iterations)
- **Class balance:** SMOTE (k=5 neighbors, balanced to 50/50)
- **Tuning:** Optuna — 150 trials (50 per tree model), 5-fold CV AUROC objective
- **Ensemble:** Soft-vote averaging + StackingClassifier with LR meta-learner
- **Threshold:** Calibrated on validation set (0.50 → 0.11, +0.19 F1)
- **Interpretability:** SHAP TreeExplainer — global importance + per-patient waterfall

---

## Repo Structure

```
├── notebooks/
│   └── cvd_risk_prediction.ipynb   # Reproducible Colab/Jupyter notebook
├── reports/
│   ├── CardioSight_Report.pdf      # 5-page submission report
│   └── CardioSight_Report.md       # Markdown source
├── website/
│   └── index.html                  # Live results site (+ embedded plots)
├── assets/                         # Generated plots & results CSV
├── run_pipeline.py                 # v1 pipeline (baseline)
├── improve_pipeline.py             # v2 pipeline (Optuna + Stacking + MICE)
├── generate_pdf.py                 # PDF report generator
└── requirements.txt
```

---

## Quickstart

```bash
# Clone and set up
git clone https://github.com/htrap1211/Byte-2-Beat--HackX-.git
cd Byte-2-Beat--HackX-
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run full pipeline (downloads NHANES data automatically)
python3 run_pipeline.py

# Run improved v2 pipeline (Optuna tuning, ~10 min)
python3 improve_pipeline.py

# Generate PDF report
python3 generate_pdf.py
```

Or open `notebooks/cvd_risk_prediction.ipynb` directly in **Google Colab** — data downloads automatically from the CDC.

---

## Key Visualizations

| Plot | Description |
|---|---|
| `assets/model_evaluation.png` | ROC curves, PR curves, confusion matrix |
| `assets/shap_summary.png` | SHAP dot plot — feature direction & magnitude |
| `assets/shap_waterfall.png` | Per-patient explanation (63% risk patient) |
| `assets/risk_stratification.png` | Framingham vs ML + tier distribution |
| `assets/calibration_curves.png` | Calibration — ensemble tracks diagonal closely |

---

## Submission

- **Website:** [lucent-tartufo-3c7c9d.netlify.app](https://lucent-tartufo-3c7c9d.netlify.app)
- **Report:** `reports/CardioSight_Report.pdf`
- **Notebook:** `notebooks/cvd_risk_prediction.ipynb`
- **Hackathon:** Hack4Health — Byte 2 Beat 2026

---

## References

1. NHANES 2017-2018, CDC NCHS
2. D'Agostino et al., "General CVD Risk Profile," *Circulation* 2008
3. Lundberg & Lee, "SHAP," *NeurIPS* 2017
4. Chen & Guestrin, "XGBoost," *KDD* 2016
5. Akiba et al., "Optuna," *KDD* 2019
6. Chawla et al., "SMOTE," *JAIR* 2002
