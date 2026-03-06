"""
CardioSight: CVD Risk Prediction Pipeline
Hack4Health - Byte 2 Beat 2026
"""

import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
import urllib.request
import pyreadstat

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    brier_score_loss, roc_curve, precision_recall_curve,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.calibration import calibration_curve
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb
import shap

np.random.seed(42)
PALETTE = ['#2E86AB', '#E84855', '#3BB273', '#F4A261', '#A23B72']
ASSETS  = 'assets'
os.makedirs(ASSETS, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────
# 1. DOWNLOAD NHANES 2017-2018 DATA
# ─────────────────────────────────────────────────────────────────────
DATA_DIR = 'nhanes_data'
os.makedirs(DATA_DIR, exist_ok=True)

BASE = 'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles'
nhanes_files = {
    'DEMO_J.xpt':  f'{BASE}/DEMO_J.xpt',
    'BPX_J.xpt':   f'{BASE}/BPX_J.xpt',
    'BMX_J.xpt':   f'{BASE}/BMX_J.xpt',
    'TCHOL_J.xpt': f'{BASE}/TCHOL_J.xpt',
    'HDL_J.xpt':   f'{BASE}/HDL_J.xpt',
    'TRIGLY_J.xpt':f'{BASE}/TRIGLY_J.xpt',
    'GHB_J.xpt':   f'{BASE}/GHB_J.xpt',
    'SMQ_J.xpt':   f'{BASE}/SMQ_J.xpt',
    'MCQ_J.xpt':   f'{BASE}/MCQ_J.xpt',
    'PAQ_J.xpt':   f'{BASE}/PAQ_J.xpt',
    'DIQ_J.xpt':   f'{BASE}/DIQ_J.xpt',
}

print("=== Downloading NHANES 2017-2018 ===")
for fname, url in nhanes_files.items():
    path = os.path.join(DATA_DIR, fname)
    if not os.path.exists(path):
        print(f"  Downloading {fname}...")
        urllib.request.urlretrieve(url, path)
    else:
        print(f"  {fname} cached.")
print()

# ─────────────────────────────────────────────────────────────────────
# 2. LOAD & MERGE
# ─────────────────────────────────────────────────────────────────────
print("=== Loading & Merging Modules ===")

def load_xpt(fname, cols):
    df, _ = pyreadstat.read_xport(os.path.join(DATA_DIR, fname))
    return df[cols]

demo  = load_xpt('DEMO_J.xpt',  ['SEQN','RIDAGEYR','RIAGENDR','RIDRETH3','INDFMPIR'])
bp    = load_xpt('BPX_J.xpt',   ['SEQN','BPXSY1','BPXDI1','BPXSY2','BPXDI2'])
bm    = load_xpt('BMX_J.xpt',   ['SEQN','BMXBMI','BMXWAIST','BMXWT','BMXHT'])
tchol = load_xpt('TCHOL_J.xpt', ['SEQN','LBXTC'])
hdl   = load_xpt('HDL_J.xpt',   ['SEQN','LBDHDD'])
trig  = load_xpt('TRIGLY_J.xpt',['SEQN','LBXTR','LBDLDL'])
ghb   = load_xpt('GHB_J.xpt',   ['SEQN','LBXGH'])
smq   = load_xpt('SMQ_J.xpt',   ['SEQN','SMQ020'])
mcq   = load_xpt('MCQ_J.xpt',   ['SEQN','MCQ160C','MCQ160D','MCQ160E','MCQ160F'])
paq   = load_xpt('PAQ_J.xpt',   ['SEQN','PAD660'])
diq   = load_xpt('DIQ_J.xpt',   ['SEQN','DIQ010'])

df = demo
for d in [bp, bm, tchol, hdl, trig, ghb, smq, mcq, paq, diq]:
    df = df.merge(d, on='SEQN', how='left')

print(f"Raw merged: {df.shape}")

# ─────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────
print("\n=== Feature Engineering ===")

df['SBP'] = df[['BPXSY1','BPXSY2']].mean(axis=1)
df['DBP'] = df[['BPXDI1','BPXDI2']].mean(axis=1)

df.rename(columns={
    'RIDAGEYR':'Age','RIAGENDR':'Sex','RIDRETH3':'Race','INDFMPIR':'IncomeRatio',
    'BMXBMI':'BMI','BMXWAIST':'WaistCirc','BMXWT':'Weight','BMXHT':'Height',
    'LBXTC':'TotalChol','LBDHDD':'HDL','LBXTR':'Triglycerides','LBDLDL':'LDL',
    'LBXGH':'HbA1c','SMQ020':'EverSmoked','PAD660':'ModActivityMin','DIQ010':'DiabetesDx',
}, inplace=True)

# Target
df['CVD'] = (
    (df['MCQ160C']==1)|(df['MCQ160D']==1)|(df['MCQ160E']==1)|(df['MCQ160F']==1)
).astype(int)

# Derived features
df['Chol_HDL_Ratio'] = df['TotalChol'] / df['HDL'].replace(0, np.nan)
df['PulsePressure']  = df['SBP'] - df['DBP']
df['HyperTension']   = ((df['SBP'] >= 140) | (df['DBP'] >= 90)).astype(int)
df['Obese']          = (df['BMI'] >= 30).astype(int)
df['Smoker']         = (df['EverSmoked'] == 1).astype(int)
df['Diabetic']       = (df['DiabetesDx'] == 1).astype(int)
df['Sex_Binary']     = (df['Sex'] == 1).astype(int)
df['Age_Group']      = pd.cut(df['Age'], bins=[0,40,55,65,120],
                               labels=['<40','40-55','55-65','65+'])

def framingham_pts(row):
    pts = 0
    age, sex = row['Age'], row['Sex_Binary']
    tc  = row['TotalChol']  if not pd.isna(row.get('TotalChol',  np.nan)) else 200
    hdl_v = row['HDL']      if not pd.isna(row.get('HDL',        np.nan)) else 50
    sbp = row['SBP']        if not pd.isna(row.get('SBP',        np.nan)) else 120
    smk = row.get('Smoker', 0)
    dia = row.get('Diabetic', 0)

    if sex == 1:
        age_pts = [-9,-4,0,3,6,8,10,11,12,13]
        breaks  = [35,40,45,50,55,60,65,70,75]
    else:
        age_pts = [-7,-3,0,3,6,8,10,12,14,16]
        breaks  = [35,40,45,50,55,60,65,70,75]
    idx = next((i for i,b in enumerate(breaks) if age < b), len(breaks))
    pts += age_pts[idx]

    pts += 0 if tc<160 else (4 if tc<200 else (7 if tc<240 else (9 if tc<280 else 11)))
    pts += -1 if hdl_v>=60 else (0 if hdl_v>=50 else (1 if hdl_v>=40 else 2))
    pts += 0 if sbp<120 else (0 if sbp<130 else (1 if sbp<140 else (1 if sbp<160 else 2)))
    pts += 4 if smk == 1 else 0
    pts += 3 if dia == 1 else 0
    return pts

df['Framingham_Score'] = df.apply(framingham_pts, axis=1)

adults = df[df['Age'] >= 20].dropna(subset=['CVD']).copy()
print(f"Adults 20+: {len(adults)} | CVD prevalence: {adults['CVD'].mean():.1%} ({adults['CVD'].sum()} cases)")

# ─────────────────────────────────────────────────────────────────────
# 4. EDA PLOTS
# ─────────────────────────────────────────────────────────────────────
print("\n=== EDA Plots ===")

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

cvd_by_age = adults.groupby('Age_Group', observed=True)['CVD'].mean() * 100
axes[0].bar(cvd_by_age.index.astype(str), cvd_by_age.values,
            color=PALETTE[:4], edgecolor='black', linewidth=0.5)
axes[0].set_title('CVD Prevalence by Age Group', fontweight='bold')
axes[0].set_ylabel('CVD Prevalence (%)')
axes[0].set_xlabel('Age Group')

cvd_by_sex = adults.groupby('Sex_Binary')['CVD'].mean() * 100
axes[1].bar(['Female','Male'], cvd_by_sex.values,
            color=[PALETTE[0], PALETTE[1]], edgecolor='black', linewidth=0.5)
axes[1].set_title('CVD Prevalence by Sex', fontweight='bold')
axes[1].set_ylabel('CVD Prevalence (%)')

axes[2].hist(adults[adults['CVD']==0]['Age'].dropna(), bins=30, alpha=0.6, label='No CVD', color=PALETTE[0])
axes[2].hist(adults[adults['CVD']==1]['Age'].dropna(), bins=30, alpha=0.8, label='CVD',    color=PALETTE[1])
axes[2].set_title('Age Distribution by CVD Status', fontweight='bold')
axes[2].set_xlabel('Age (years)')
axes[2].legend()

plt.tight_layout()
plt.savefig(f'{ASSETS}/eda_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved eda_overview.png")

# Correlation heatmap
num_features = ['Age','BMI','SBP','DBP','TotalChol','HDL','LDL',
                'Triglycerides','HbA1c','WaistCirc','Chol_HDL_Ratio',
                'PulsePressure','Framingham_Score','CVD']
corr = adults[num_features].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, vmin=-1, vmax=1, ax=ax, annot_kws={'size': 7})
ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{ASSETS}/correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved correlation_heatmap.png")

# Risk factor comparison
risk_factors = ['HyperTension','Obese','Smoker','Diabetic']
labels = ['Hypertension','Obesity','Smoking','Diabetes']
cvd_rf   = [adults[adults['CVD']==1][f].mean()*100 for f in risk_factors]
nocvd_rf = [adults[adults['CVD']==0][f].mean()*100 for f in risk_factors]
x = np.arange(len(labels)); w = 0.35
fig, ax = plt.subplots(figsize=(10,5))
ax.bar(x-w/2, nocvd_rf, w, label='No CVD', color=PALETTE[0], alpha=0.85, edgecolor='black')
ax.bar(x+w/2, cvd_rf,   w, label='CVD',    color=PALETTE[1], alpha=0.85, edgecolor='black')
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=11)
ax.set_ylabel('Prevalence (%)'); ax.set_title('Risk Factor Prevalence: CVD vs No-CVD', fontweight='bold')
ax.legend(fontsize=11)
for i,(a,b) in enumerate(zip(nocvd_rf,cvd_rf)):
    ax.text(i-w/2, a+0.5, f'{a:.1f}%', ha='center', va='bottom', fontsize=9)
    ax.text(i+w/2, b+0.5, f'{b:.1f}%', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig(f'{ASSETS}/risk_factor_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved risk_factor_comparison.png")

# ─────────────────────────────────────────────────────────────────────
# 5. PREPARE DATA
# ─────────────────────────────────────────────────────────────────────
print("\n=== Data Preparation ===")

FEATURES = [
    'Age','Sex_Binary','BMI','WaistCirc',
    'SBP','DBP','PulsePressure','HyperTension',
    'TotalChol','HDL','LDL','Triglycerides','Chol_HDL_Ratio',
    'HbA1c','Diabetic','Smoker','Obese',
    'IncomeRatio','Framingham_Score'
]
TARGET = 'CVD'

X = adults[FEATURES]
y = adults[TARGET].astype(int)

imputer = SimpleImputer(strategy='median')
X_imp = pd.DataFrame(imputer.fit_transform(X), columns=FEATURES)

X_train, X_test, y_train, y_test = train_test_split(
    X_imp, y, test_size=0.20, random_state=42, stratify=y
)

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_bal)
X_test_sc  = scaler.transform(X_test)

print(f"Train (balanced): {X_train_bal.shape} | CVD rate: {y_train_bal.mean():.1%}")
print(f"Test:             {X_test.shape}      | CVD rate: {y_test.mean():.1%}")

# ─────────────────────────────────────────────────────────────────────
# 6. TRAIN MODELS
# ─────────────────────────────────────────────────────────────────────
print("\n=== Training Models ===")

models = {
    'Logistic Regression': LogisticRegression(max_iter=2000, C=0.1, random_state=42),
    'Random Forest': RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5,
        class_weight='balanced', random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric='logloss', random_state=42),
    'LightGBM': lgb.LGBMClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        class_weight='balanced', random_state=42, verbose=-1),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, random_state=42),
}

results = {}
trained_models = {}

for name, model in models.items():
    X_tr = X_train_sc if name == 'Logistic Regression' else X_train_bal
    X_te = X_test_sc  if name == 'Logistic Regression' else X_test

    model.fit(X_tr, y_train_bal)
    y_prob = model.predict_proba(X_te)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    auroc = roc_auc_score(y_test, y_prob)
    auprc = average_precision_score(y_test, y_prob)
    f1    = f1_score(y_test, y_pred)
    brier = brier_score_loss(y_test, y_prob)

    results[name] = {'AUROC': auroc, 'AUPRC': auprc, 'F1': f1, 'Brier': brier,
                     'y_prob': y_prob, 'y_pred': y_pred}
    trained_models[name] = (model, X_te)
    print(f"  {name:25s}  AUROC={auroc:.4f}  AUPRC={auprc:.4f}  F1={f1:.4f}")

# Ensemble
ensemble_prob = np.mean([
    results['XGBoost']['y_prob'],
    results['LightGBM']['y_prob'],
    results['Random Forest']['y_prob'],
    results['Gradient Boosting']['y_prob'],
], axis=0)

ens_auroc = roc_auc_score(y_test, ensemble_prob)
ens_auprc = average_precision_score(y_test, ensemble_prob)
ens_f1    = f1_score(y_test, (ensemble_prob >= 0.5).astype(int))
ens_brier = brier_score_loss(y_test, ensemble_prob)
results['Ensemble'] = {'AUROC': ens_auroc, 'AUPRC': ens_auprc, 'F1': ens_f1,
                       'Brier': ens_brier,
                       'y_prob': ensemble_prob,
                       'y_pred': (ensemble_prob >= 0.5).astype(int)}
print(f"  {'Ensemble':25s}  AUROC={ens_auroc:.4f}  AUPRC={ens_auprc:.4f}  F1={ens_f1:.4f}")

# ─────────────────────────────────────────────────────────────────────
# 7. EVALUATION PLOTS
# ─────────────────────────────────────────────────────────────────────
print("\n=== Evaluation Plots ===")
colors = PALETTE + ['#000000']

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# ROC
ax = axes[0]
for i, (name, res) in enumerate(results.items()):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    lw = 2.5 if name == 'Ensemble' else 1.5
    ls = '-'  if name == 'Ensemble' else '--'
    ax.plot(fpr, tpr, lw=lw, ls=ls, color=colors[i % len(colors)],
            label=f"{name} ({res['AUROC']:.3f})")
ax.plot([0,1],[0,1],'k:',lw=1)
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves', fontweight='bold'); ax.legend(fontsize=7.5, loc='lower right')

# PRC
ax = axes[1]
for i, (name, res) in enumerate(results.items()):
    prec, rec, _ = precision_recall_curve(y_test, res['y_prob'])
    lw = 2.5 if name == 'Ensemble' else 1.5
    ax.plot(rec, prec, lw=lw, color=colors[i % len(colors)],
            label=f"{name} (AP={res['AUPRC']:.3f})")
ax.axhline(y_test.mean(), color='grey', linestyle=':', lw=1.5, label='Baseline')
ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
ax.set_title('Precision-Recall Curves', fontweight='bold'); ax.legend(fontsize=7.5)

# Confusion matrix
ax = axes[2]
cm = confusion_matrix(y_test, results['Ensemble']['y_pred'])
ConfusionMatrixDisplay(cm, display_labels=['No CVD','CVD']).plot(
    ax=ax, colorbar=False, cmap='Blues')
ax.set_title('Ensemble Confusion Matrix', fontweight='bold')

plt.tight_layout()
plt.savefig(f'{ASSETS}/model_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved model_evaluation.png")

# Calibration
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot([0,1],[0,1],'k--',lw=1.5,label='Perfect calibration')
for i, (name, res) in enumerate(results.items()):
    prob_true, prob_pred = calibration_curve(y_test, res['y_prob'], n_bins=10)
    ax.plot(prob_pred, prob_true, 's-', lw=2, color=colors[i % len(colors)], label=name)
ax.set_xlabel('Mean Predicted Probability'); ax.set_ylabel('Fraction of Positives')
ax.set_title('Calibration Curves', fontweight='bold'); ax.legend()
plt.tight_layout()
plt.savefig(f'{ASSETS}/calibration_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved calibration_curves.png")

# ─────────────────────────────────────────────────────────────────────
# 8. SHAP INTERPRETABILITY
# ─────────────────────────────────────────────────────────────────────
print("\n=== SHAP Interpretability ===")

xgb_model = trained_models['XGBoost'][0]
X_shap = X_test.copy()
X_shap.columns = FEATURES

explainer   = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_shap)

# Summary dot plot
plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, X_shap, feature_names=FEATURES,
                  plot_type='dot', max_display=15, show=False)
plt.title('SHAP Summary — XGBoost CVD Model', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{ASSETS}/shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved shap_summary.png")

# Bar importance
plt.figure(figsize=(9, 6))
shap.summary_plot(shap_values, X_shap, feature_names=FEATURES,
                  plot_type='bar', max_display=15, show=False)
plt.title('SHAP Feature Importance (Mean |SHAP|)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{ASSETS}/shap_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved shap_importance.png")

# Waterfall for a high-risk true positive
tp_indices = np.where((y_test.values == 1) & (results['XGBoost']['y_prob'] >= 0.6))[0]
if len(tp_indices) > 0:
    idx = tp_indices[0]
    plt.figure(figsize=(10, 6))
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[idx],
            base_values=explainer.expected_value,
            data=X_shap.iloc[idx],
            feature_names=FEATURES
        ), max_display=12, show=False
    )
    plt.title('High-Risk Patient Explanation (Waterfall)', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{ASSETS}/shap_waterfall.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved shap_waterfall.png  (patient risk: {results['XGBoost']['y_prob'][idx]:.1%})")

# ─────────────────────────────────────────────────────────────────────
# 9. RISK STRATIFICATION
# ─────────────────────────────────────────────────────────────────────
print("\n=== Risk Stratification ===")

def stratify_risk(prob):
    if prob < 0.10:   return 'Low'
    elif prob < 0.20: return 'Moderate'
    elif prob < 0.40: return 'High'
    else:             return 'Very High'

test_results = X_test.copy()
test_results['True_CVD']   = y_test.values
test_results['Risk_Prob']  = ensemble_prob
test_results['Risk_Tier']  = [stratify_risk(p) for p in ensemble_prob]
test_results['Fram_Score'] = adults.loc[y_test.index, 'Framingham_Score'].values

tier_stats = test_results.groupby('Risk_Tier').agg(
    Count=('True_CVD','count'),
    CVD_Rate=('True_CVD','mean'),
    Avg_Prob=('Risk_Prob','mean')
).reindex(['Low','Moderate','High','Very High']).round(3)

print(tier_stats.to_string())

# Stratification plots
colors_map = {'Low':'#3BB273','Moderate':'#F4A261','High':'#E84855','Very High':'#A23B72'}
tier_order = ['Low','Moderate','High','Very High']

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
for tier, grp in test_results.groupby('Risk_Tier'):
    ax.scatter(grp['Fram_Score'], grp['Risk_Prob'], alpha=0.4, s=15,
               color=colors_map[tier], label=tier)
ax.set_xlabel('Framingham Risk Score'); ax.set_ylabel('ML Ensemble Risk Probability')
ax.set_title('Framingham Score vs ML Model', fontweight='bold'); ax.legend(title='ML Risk Tier')

ax = axes[1]
tier_counts = test_results['Risk_Tier'].value_counts().reindex(tier_order)
bars = ax.bar(tier_order, tier_counts.values,
              color=[colors_map[t] for t in tier_order], edgecolor='black', linewidth=0.5)
ax.set_title('Risk Tier Distribution (Test Set)', fontweight='bold')
ax.set_ylabel('Number of Patients')
for bar, val in zip(bars, tier_counts.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+3,
            str(val), ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig(f'{ASSETS}/risk_stratification.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved risk_stratification.png")

# ─────────────────────────────────────────────────────────────────────
# 10. SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────
print("\n=== Final Results ===")
summary = {k: {m: v for m,v in r.items() if m not in ('y_prob','y_pred')}
           for k, r in results.items()}
summary_df = pd.DataFrame(summary).T.sort_values('AUROC', ascending=False)
print(summary_df.round(4).to_string())

summary_df.round(4).to_csv(f'{ASSETS}/results_summary.csv')

# ─────────────────────────────────────────────────────────────────────
# 11. INTERACTIVE RISK TOOL (DEMO)
# ─────────────────────────────────────────────────────────────────────
print("\n=== Patient Risk Assessment Demo ===")

def predict_cvd_risk(age, sex, bmi, sbp, dbp, total_chol, hdl, ldl,
                     triglycerides, hba1c, smoker, diabetic, waist_circ,
                     income_ratio=2.0):
    sex_bin = 1 if str(sex).lower() in ['m','male','1'] else 0
    chol_hdl = total_chol / max(hdl, 1)
    pulse_pressure = sbp - dbp
    hypertension = int(sbp >= 140 or dbp >= 90)
    obese = int(bmi >= 30)
    row = pd.Series({'Age':age,'Sex_Binary':sex_bin,'TotalChol':total_chol,
                     'HDL':hdl,'SBP':sbp,'Smoker':smoker,'Diabetic':diabetic})
    fram = framingham_pts(row)

    feat_df = pd.DataFrame([[age, sex_bin, bmi, waist_circ, sbp, dbp,
                              pulse_pressure, hypertension, total_chol, hdl,
                              ldl, triglycerides, chol_hdl, hba1c, diabetic,
                              smoker, obese, income_ratio, fram]], columns=FEATURES)

    probs = [trained_models[n][0].predict_proba(feat_df)[:,1][0]
             for n in ['XGBoost','LightGBM','Random Forest','Gradient Boosting']]
    prob = np.mean(probs)
    shap_vals = explainer.shap_values(feat_df)[0]
    top = sorted(zip(FEATURES, shap_vals), key=lambda x: abs(x[1]), reverse=True)[:5]
    tier = stratify_risk(prob)

    print(f"\n{'─'*52}")
    print(f"  CVD RISK ASSESSMENT")
    print(f"  Risk Probability : {prob:.1%}")
    print(f"  Risk Tier        : {tier}")
    print(f"  Framingham Score : {fram}")
    print(f"{'─'*52}")
    print(f"  Top Driving Factors:")
    for feat, val in top:
        direction = 'increases' if val > 0 else 'decreases'
        print(f"    {feat:22s}: {direction} risk  (SHAP={val:+.3f})")
    print(f"{'─'*52}\n")
    return prob, tier

# High-risk patient
predict_cvd_risk(65,'male',32,155,95,240,35,165,220,7.2,1,1,105,1.5)
# Low-risk patient
predict_cvd_risk(35,'female',22,115,72,175,62,95,90,5.3,0,0,78,4.0)

print("\n=== ALL DONE ===")
print(f"Assets saved to:  {os.path.abspath(ASSETS)}/")
print(f"Best Model:       Ensemble")
print(f"  AUROC  = {results['Ensemble']['AUROC']:.4f}")
print(f"  AUPRC  = {results['Ensemble']['AUPRC']:.4f}")
print(f"  F1     = {results['Ensemble']['F1']:.4f}")
print(f"  Brier  = {results['Ensemble']['Brier']:.4f}")
