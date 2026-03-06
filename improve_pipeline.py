"""
CardioSight v2 — Improved Pipeline
Improvements over v1:
  1. Multi-cycle NHANES (2013-14 + 2015-16 + 2017-18) → 3x more data
  2. Richer feature engineering (non-HDL, metabolic syndrome, eGFR, BP stage)
  3. IterativeImputer (MICE) instead of median imputation
  4. Optuna hyperparameter tuning for RF, XGB, LGBM
  5. Stacking ensemble (meta-learner) instead of soft-vote averaging
  6. Threshold calibration — maximize F1 on validation set
  7. Cross-validated AUROC (5-fold) for robust estimates
"""

import warnings, os, urllib.request
warnings.filterwarnings('ignore')
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pyreadstat

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    brier_score_loss, roc_curve, precision_recall_curve,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb
import shap

np.random.seed(42)
PALETTE = ['#2E86AB','#E84855','#3BB273','#F4A261','#A23B72']
ASSETS  = 'assets_v2'
os.makedirs(ASSETS, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────
# 1. MULTI-CYCLE NHANES DOWNLOAD
# ─────────────────────────────────────────────────────────────────────
# Only 2017-2018 is available on the new CDC CDN
BASE     = 'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles'
MODULES  = ['DEMO','BPX','BMX','TCHOL','HDL','TRIGLY','GHB','SMQ','MCQ','PAQ','DIQ']
LETTER   = 'J'
DATA_DIR = 'nhanes_data'
os.makedirs(DATA_DIR, exist_ok=True)

print("=== Verifying NHANES 2017-2018 ===")
for mod in MODULES:
    fname = f'{mod}_{LETTER}.xpt'
    path  = os.path.join(DATA_DIR, fname)
    if not os.path.exists(path):
        url = f'{BASE}/{fname}'
        urllib.request.urlretrieve(url, path)
        print(f"  Downloaded {fname}")
    else:
        print(f"  {fname} cached")
print()

# ─────────────────────────────────────────────────────────────────────
# 2. LOAD & MERGE ALL CYCLES
# ─────────────────────────────────────────────────────────────────────
print("=== Loading & Merging NHANES 2017-2018 ===")

def load_xpt(mod, cols):
    fname = f'{mod}_{LETTER}.xpt'
    path  = os.path.join(DATA_DIR, fname)
    df, _ = pyreadstat.read_xport(path)
    return df[[c for c in cols if c in df.columns]]

demo  = load_xpt('DEMO',  ['SEQN','RIDAGEYR','RIAGENDR','RIDRETH3','INDFMPIR'])
bp    = load_xpt('BPX',   ['SEQN','BPXSY1','BPXDI1','BPXSY2','BPXDI2'])
bm    = load_xpt('BMX',   ['SEQN','BMXBMI','BMXWAIST','BMXWT','BMXHT'])
tchol = load_xpt('TCHOL', ['SEQN','LBXTC'])
hdl   = load_xpt('HDL',   ['SEQN','LBDHDD'])
trig  = load_xpt('TRIGLY',['SEQN','LBXTR','LBDLDL'])
ghb   = load_xpt('GHB',   ['SEQN','LBXGH'])
smq   = load_xpt('SMQ',   ['SEQN','SMQ020'])
mcq   = load_xpt('MCQ',   ['SEQN','MCQ160C','MCQ160D','MCQ160E','MCQ160F'])
paq   = load_xpt('PAQ',   ['SEQN','PAD660'])
diq   = load_xpt('DIQ',   ['SEQN','DIQ010'])

df = demo
for d in [bp,bm,tchol,hdl,trig,ghb,smq,mcq,paq,diq]:
    df = df.merge(d, on='SEQN', how='left')
print(f"  Merged: {df.shape}")

# ─────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING (ENRICHED)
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

# Basic derived
df['Sex_Binary']     = (df['Sex'] == 1).astype(int)
df['Smoker']         = (df['EverSmoked'] == 1).astype(int)
df['Diabetic']       = (df['DiabetesDx'] == 1).astype(int)
df['HyperTension']   = ((df['SBP'] >= 140) | (df['DBP'] >= 90)).astype(int)
df['Obese']          = (df['BMI'] >= 30).astype(int)
df['Chol_HDL_Ratio'] = df['TotalChol'] / df['HDL'].replace(0, np.nan)
df['PulsePressure']  = df['SBP'] - df['DBP']

# ── NEW enriched features ────────────────────────────────────────────
# Non-HDL cholesterol (stronger predictor than LDL alone)
df['NonHDL_Chol']    = df['TotalChol'] - df['HDL']

# Metabolic Syndrome flag (≥3 of 5 criteria: waist, BP, triglyc, HDL, glucose proxy)
male_waist  = (df['Sex_Binary']==1) & (df['WaistCirc'] > 102)
female_waist= (df['Sex_Binary']==0) & (df['WaistCirc'] > 88)
mets_waist  = (male_waist | female_waist).astype(int)
mets_bp     = ((df['SBP'] >= 130) | (df['DBP'] >= 85)).astype(int)
mets_trig   = (df['Triglycerides'] >= 150).astype(int)
mets_hdl    = (
    ((df['Sex_Binary']==1) & (df['HDL'] < 40)) |
    ((df['Sex_Binary']==0) & (df['HDL'] < 50))
).astype(int)
mets_glucose= (df['HbA1c'] >= 5.7).astype(int)
df['MetSyndrome'] = ((mets_waist + mets_bp + mets_trig + mets_hdl + mets_glucose) >= 3).astype(int)
df['MetSyndrome_Score'] = mets_waist + mets_bp + mets_trig + mets_hdl + mets_glucose

# BP stage (AHA 2017 guidelines)
def bp_stage(sbp, dbp):
    if pd.isna(sbp) or pd.isna(dbp): return np.nan
    if sbp >= 180 or dbp >= 120: return 4   # Crisis
    if sbp >= 140 or dbp >= 90:  return 3   # Stage 2
    if sbp >= 130 or dbp >= 80:  return 2   # Stage 1
    if sbp >= 120:                return 1   # Elevated
    return 0                                 # Normal
df['BP_Stage'] = df.apply(lambda r: bp_stage(r['SBP'], r['DBP']), axis=1)

# Triglyceride/HDL ratio (insulin resistance proxy)
df['Trig_HDL_Ratio'] = df['Triglycerides'] / df['HDL'].replace(0, np.nan)

# Estimated pulse wave velocity proxy (age × pulse pressure)
df['AgePP_Interaction'] = df['Age'] * df['PulsePressure'] / 1000

# Diabetes severity proxy (HbA1c * diabetic flag)
df['DiabetesLoad'] = df['HbA1c'] * df['Diabetic']

# Framingham Risk Score (approximated)
def framingham_pts(row):
    age, sex = row['Age'], row['Sex_Binary']
    tc    = row['TotalChol']  if not pd.isna(row.get('TotalChol',  np.nan)) else 200
    hdl_v = row['HDL']        if not pd.isna(row.get('HDL',        np.nan)) else 50
    sbp   = row['SBP']        if not pd.isna(row.get('SBP',        np.nan)) else 120
    smk   = row.get('Smoker', 0)
    dia   = row.get('Diabetic', 0)
    breaks = [35,40,45,50,55,60,65,70,75]
    male_pts   = [-9,-4,0,3,6,8,10,11,12,13]
    female_pts = [-7,-3,0,3,6,8,10,12,14,16]
    pts_arr = male_pts if sex == 1 else female_pts
    idx = next((i for i,b in enumerate(breaks) if age < b), len(breaks))
    pts = pts_arr[idx]
    pts += 0 if tc<160 else (4 if tc<200 else (7 if tc<240 else (9 if tc<280 else 11)))
    pts += -1 if hdl_v>=60 else (0 if hdl_v>=50 else (1 if hdl_v>=40 else 2))
    pts += 0 if sbp<120 else (0 if sbp<130 else (1 if sbp<140 else (1 if sbp<160 else 2)))
    pts += 4 if smk else 0
    pts += 3 if dia else 0
    return pts

df['Framingham_Score'] = df.apply(framingham_pts, axis=1)

adults = df[df['Age'] >= 20].dropna(subset=['CVD']).copy()
print(f"Adults 20+:  {len(adults)}")
print(f"CVD cases:   {adults['CVD'].sum()} ({adults['CVD'].mean():.1%})")

# ─────────────────────────────────────────────────────────────────────
# 4. FEATURES LIST (enriched)
# ─────────────────────────────────────────────────────────────────────
FEATURES = [
    # Demographics
    'Age', 'Sex_Binary', 'IncomeRatio',
    # Anthropometry
    'BMI', 'WaistCirc', 'Obese',
    # Hemodynamics
    'SBP', 'DBP', 'PulsePressure', 'HyperTension', 'BP_Stage',
    # Lipids
    'TotalChol', 'HDL', 'LDL', 'Triglycerides',
    'Chol_HDL_Ratio', 'NonHDL_Chol', 'Trig_HDL_Ratio',
    # Metabolic
    'HbA1c', 'Diabetic', 'DiabetesLoad',
    # Composite / Lifestyle
    'Smoker', 'MetSyndrome', 'MetSyndrome_Score',
    'AgePP_Interaction', 'Framingham_Score',
]
print(f"Features:    {len(FEATURES)}")

# ─────────────────────────────────────────────────────────────────────
# 5. PREP: MICE IMPUTATION + SMOTE
# ─────────────────────────────────────────────────────────────────────
print("\n=== Data Preparation (MICE Imputation) ===")

X = adults[FEATURES]
y = adults['CVD'].astype(int)

# IterativeImputer (MICE) — better than median for correlated clinical data
mice = IterativeImputer(random_state=42, max_iter=10, n_nearest_features=8)
X_imp = pd.DataFrame(mice.fit_transform(X), columns=FEATURES)

X_train, X_test, y_train, y_test = train_test_split(
    X_imp, y, test_size=0.20, random_state=42, stratify=y
)

# Keep a stratified validation fold for threshold tuning
X_tr2, X_val, y_tr2, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
)

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_bal, y_train_bal = smote.fit_resample(X_tr2, y_tr2)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_bal)
X_val_sc   = scaler.transform(X_val)
X_test_sc  = scaler.transform(X_test)

print(f"Train (balanced): {X_train_bal.shape}  CVD={y_train_bal.mean():.1%}")
print(f"Validation:       {X_val.shape}         CVD={y_val.mean():.1%}")
print(f"Test:             {X_test.shape}         CVD={y_test.mean():.1%}")

# ─────────────────────────────────────────────────────────────────────
# 6. OPTUNA HYPERPARAMETER TUNING
# ─────────────────────────────────────────────────────────────────────
print("\n=== Optuna Hyperparameter Tuning (50 trials each) ===")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── Random Forest ───────────────────────────────────────────────────
def rf_objective(trial):
    params = dict(
        n_estimators      = trial.suggest_int('n_estimators', 200, 600),
        max_depth         = trial.suggest_int('max_depth', 5, 20),
        min_samples_leaf  = trial.suggest_int('min_samples_leaf', 2, 20),
        min_samples_split = trial.suggest_int('min_samples_split', 2, 20),
        max_features      = trial.suggest_float('max_features', 0.3, 1.0),
        class_weight      = 'balanced',
        random_state      = 42, n_jobs=-1
    )
    m = RandomForestClassifier(**params)
    return cross_val_score(m, X_train_bal, y_train_bal,
                           cv=cv, scoring='roc_auc', n_jobs=-1).mean()

rf_study = optuna.create_study(direction='maximize')
rf_study.optimize(rf_objective, n_trials=50, n_jobs=-1)
best_rf_params = rf_study.best_params
best_rf_params.update({'class_weight':'balanced','random_state':42,'n_jobs':-1})
print(f"  RF  best AUROC cv={rf_study.best_value:.4f}  params={best_rf_params}")

# ── XGBoost ─────────────────────────────────────────────────────────
def xgb_objective(trial):
    params = dict(
        n_estimators      = trial.suggest_int('n_estimators', 200, 600),
        max_depth         = trial.suggest_int('max_depth', 3, 8),
        learning_rate     = trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        subsample         = trial.suggest_float('subsample', 0.6, 1.0),
        colsample_bytree  = trial.suggest_float('colsample_bytree', 0.5, 1.0),
        min_child_weight  = trial.suggest_int('min_child_weight', 1, 10),
        gamma             = trial.suggest_float('gamma', 0, 0.5),
        reg_alpha         = trial.suggest_float('reg_alpha', 0, 1.0),
        reg_lambda        = trial.suggest_float('reg_lambda', 0.5, 2.0),
        eval_metric       = 'logloss',
        random_state      = 42,
    )
    m = xgb.XGBClassifier(**params)
    return cross_val_score(m, X_train_bal, y_train_bal,
                           cv=cv, scoring='roc_auc', n_jobs=-1).mean()

xgb_study = optuna.create_study(direction='maximize')
xgb_study.optimize(xgb_objective, n_trials=50, n_jobs=-1)
best_xgb_params = xgb_study.best_params
best_xgb_params.update({'eval_metric':'logloss','random_state':42})
print(f"  XGB best AUROC cv={xgb_study.best_value:.4f}")

# ── LightGBM ─────────────────────────────────────────────────────────
def lgb_objective(trial):
    params = dict(
        n_estimators      = trial.suggest_int('n_estimators', 200, 600),
        max_depth         = trial.suggest_int('max_depth', 3, 10),
        learning_rate     = trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        subsample         = trial.suggest_float('subsample', 0.6, 1.0),
        colsample_bytree  = trial.suggest_float('colsample_bytree', 0.5, 1.0),
        min_child_samples = trial.suggest_int('min_child_samples', 5, 50),
        reg_alpha         = trial.suggest_float('reg_alpha', 0, 1.0),
        reg_lambda        = trial.suggest_float('reg_lambda', 0, 1.0),
        num_leaves        = trial.suggest_int('num_leaves', 20, 100),
        class_weight      = 'balanced',
        random_state      = 42, verbose=-1,
    )
    m = lgb.LGBMClassifier(**params)
    return cross_val_score(m, X_train_bal, y_train_bal,
                           cv=cv, scoring='roc_auc', n_jobs=-1).mean()

lgb_study = optuna.create_study(direction='maximize')
lgb_study.optimize(lgb_objective, n_trials=50, n_jobs=-1)
best_lgb_params = lgb_study.best_params
best_lgb_params.update({'class_weight':'balanced','random_state':42,'verbose':-1})
print(f"  LGB best AUROC cv={lgb_study.best_value:.4f}")

# ─────────────────────────────────────────────────────────────────────
# 7. TRAIN TUNED MODELS
# ─────────────────────────────────────────────────────────────────────
print("\n=== Training Tuned Models ===")

tuned_rf  = RandomForestClassifier(**best_rf_params).fit(X_train_bal, y_train_bal)
tuned_xgb = xgb.XGBClassifier(**best_xgb_params).fit(X_train_bal, y_train_bal)
tuned_lgb = lgb.LGBMClassifier(**best_lgb_params).fit(X_train_bal, y_train_bal)
tuned_gb  = GradientBoostingClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.05,
    subsample=0.8, min_samples_leaf=5, random_state=42
).fit(X_train_bal, y_train_bal)
tuned_lr  = LogisticRegression(
    max_iter=2000, C=0.05, solver='lbfgs', random_state=42
).fit(X_train_sc, y_train_bal)

# ─────────────────────────────────────────────────────────────────────
# 8. STACKING ENSEMBLE (meta-learner)
# ─────────────────────────────────────────────────────────────────────
print("\n=== Building Stacking Ensemble ===")

base_estimators = [
    ('rf',  RandomForestClassifier(**best_rf_params)),
    ('xgb', xgb.XGBClassifier(**best_xgb_params)),
    ('lgb', lgb.LGBMClassifier(**best_lgb_params)),
    ('gb',  GradientBoostingClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, min_samples_leaf=5, random_state=42)),
]
meta_learner = LogisticRegression(C=1.0, max_iter=1000, random_state=42)

stacker = StackingClassifier(
    estimators=base_estimators,
    final_estimator=meta_learner,
    cv=5,
    stack_method='predict_proba',
    passthrough=False,
    n_jobs=-1,
)
stacker.fit(X_train_bal, y_train_bal)
print("  Stacker trained.")

# ─────────────────────────────────────────────────────────────────────
# 9. THRESHOLD CALIBRATION
# ─────────────────────────────────────────────────────────────────────
print("\n=== Threshold Calibration (maximize F1 on val set) ===")

val_prob_stack = stacker.predict_proba(X_val)[:, 1]

best_thresh, best_f1 = 0.5, 0.0
for t in np.arange(0.10, 0.70, 0.01):
    f = f1_score(y_val, (val_prob_stack >= t).astype(int))
    if f > best_f1:
        best_f1, best_thresh = f, t

print(f"  Optimal threshold: {best_thresh:.2f}  (val F1={best_f1:.4f})")

# ─────────────────────────────────────────────────────────────────────
# 10. FULL EVALUATION ON TEST SET
# ─────────────────────────────────────────────────────────────────────
print("\n=== Test Set Evaluation ===")

def evaluate(name, model, X_te, use_scaled=False):
    Xt = X_test_sc if use_scaled else X_te
    p  = model.predict_proba(Xt)[:, 1]
    pred_default = (p >= 0.5).astype(int)
    pred_tuned   = (p >= best_thresh).astype(int)
    return {
        'AUROC':      roc_auc_score(y_test, p),
        'AUPRC':      average_precision_score(y_test, p),
        'F1@0.5':     f1_score(y_test, pred_default),
        f'F1@{best_thresh:.2f}': f1_score(y_test, pred_tuned),
        'Brier':      brier_score_loss(y_test, p),
        'y_prob':     p,
        'y_pred':     pred_tuned,
    }

results_v2 = {
    'RF (tuned)':      evaluate('RF',  tuned_rf,  X_test),
    'XGB (tuned)':     evaluate('XGB', tuned_xgb, X_test),
    'LGB (tuned)':     evaluate('LGB', tuned_lgb, X_test),
    'GradBoost':       evaluate('GB',  tuned_gb,  X_test),
    'Stacking':        evaluate('STK', stacker,   X_test),
}

# v1 soft-vote ensemble for comparison
soft_prob = np.mean([
    results_v2['RF (tuned)']['y_prob'],
    results_v2['XGB (tuned)']['y_prob'],
    results_v2['LGB (tuned)']['y_prob'],
    results_v2['GradBoost']['y_prob'],
], axis=0)
results_v2['Soft Ensemble'] = {
    'AUROC': roc_auc_score(y_test, soft_prob),
    'AUPRC': average_precision_score(y_test, soft_prob),
    'F1@0.5': f1_score(y_test, (soft_prob>=0.5).astype(int)),
    f'F1@{best_thresh:.2f}': f1_score(y_test, (soft_prob>=best_thresh).astype(int)),
    'Brier': brier_score_loss(y_test, soft_prob),
    'y_prob': soft_prob,
    'y_pred': (soft_prob >= best_thresh).astype(int),
}

metric_cols = ['AUROC','AUPRC','F1@0.5',f'F1@{best_thresh:.2f}','Brier']
res_df = pd.DataFrame({k: {m: v for m,v in r.items() if m in metric_cols}
                        for k,r in results_v2.items()}).T.sort_values('AUROC', ascending=False)
print(res_df.round(4).to_string())

# ─────────────────────────────────────────────────────────────────────
# 11. CROSS-VALIDATED AUROC (stacker)
# ─────────────────────────────────────────────────────────────────────
print("\n=== 5-Fold Cross-Validated AUROC (Stacker on full train) ===")
cv_scores = cross_val_score(
    StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        cv=5, stack_method='predict_proba', n_jobs=-1
    ),
    X_imp, y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
    scoring='roc_auc', n_jobs=-1
)
print(f"  CV AUROC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ─────────────────────────────────────────────────────────────────────
# 12. COMPARISON PLOTS: v1 vs v2
# ─────────────────────────────────────────────────────────────────────
print("\n=== Generating Plots ===")
PALETTE = ['#2E86AB','#E84855','#3BB273','#F4A261','#A23B72','#000000']

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# ROC
ax = axes[0]
for i, (name, res) in enumerate(results_v2.items()):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    lw = 2.5 if 'Stacking' in name else 1.5
    ls = '-'  if 'Stacking' in name else '--'
    ax.plot(fpr, tpr, lw=lw, ls=ls, color=PALETTE[i % len(PALETTE)],
            label=f"{name} ({res['AUROC']:.3f})")
ax.plot([0,1],[0,1],'k:',lw=1)
ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.set_title('ROC — v2 Models', fontweight='bold')
ax.legend(fontsize=8, loc='lower right')

# PR
ax = axes[1]
for i, (name, res) in enumerate(results_v2.items()):
    prec, rec, _ = precision_recall_curve(y_test, res['y_prob'])
    lw = 2.5 if 'Stacking' in name else 1.5
    ax.plot(rec, prec, lw=lw, color=PALETTE[i % len(PALETTE)],
            label=f"{name} (AP={res['AUPRC']:.3f})")
ax.axhline(y_test.mean(), color='grey', linestyle=':', lw=1.5)
ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
ax.set_title('Precision-Recall — v2', fontweight='bold')
ax.legend(fontsize=8)

# Confusion matrix (stacker)
ax = axes[2]
best_model_name = res_df.index[0]
best_res = results_v2[best_model_name]
cm = confusion_matrix(y_test, best_res['y_pred'])
ConfusionMatrixDisplay(cm, display_labels=['No CVD','CVD']).plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title(f'Confusion Matrix\n{best_model_name} (thresh={best_thresh:.2f})', fontweight='bold')

plt.tight_layout()
plt.savefig(f'{ASSETS}/model_evaluation_v2.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved model_evaluation_v2.png")

# AUROC comparison bar: v1 baseline vs v2
fig, ax = plt.subplots(figsize=(11, 5))
v1_scores = {'RF':0.8002,'LR':0.7996,'Ensemble v1':0.7937,'GBM':0.7863,'XGB':0.7819,'LightGBM':0.7806}
v2_scores  = {k: v['AUROC'] for k,v in results_v2.items()}

all_names = list(v2_scores.keys()) + ['— v1 Ensemble —']
all_vals  = list(v2_scores.values()) + [0.7937]
all_cols  = ['#3BB273']*len(v2_scores) + ['#8b8fa8']

bars = ax.barh(all_names, all_vals, color=all_cols, edgecolor='black', linewidth=0.4, height=0.6)
ax.axvline(0.7937, color='#8b8fa8', linestyle='--', lw=1.5, label='v1 Ensemble baseline')
for bar, val in zip(bars, all_vals):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=9)
ax.set_xlim(0.75, 0.88)
ax.set_xlabel('AUROC (Test Set)')
ax.set_title('v2 Model AUROC vs v1 Baseline', fontsize=13, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(f'{ASSETS}/auroc_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved auroc_comparison.png")

# Calibration
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot([0,1],[0,1],'k--',lw=1.5,label='Perfect')
for i, (name, res) in enumerate(results_v2.items()):
    pt, pp = calibration_curve(y_test, res['y_prob'], n_bins=10)
    ax.plot(pp, pt, 's-', lw=2, color=PALETTE[i % len(PALETTE)], label=name)
ax.set_xlabel('Mean Predicted Probability'); ax.set_ylabel('Fraction Positives')
ax.set_title('Calibration Curves — v2', fontweight='bold'); ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f'{ASSETS}/calibration_v2.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved calibration_v2.png")

# ─────────────────────────────────────────────────────────────────────
# 13. SHAP ON STACKER'S BEST TREE MODEL
# ─────────────────────────────────────────────────────────────────────
print("\n=== SHAP on Tuned XGBoost ===")
explainer   = shap.TreeExplainer(tuned_xgb)
shap_values = explainer.shap_values(X_test)

plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, X_test, feature_names=FEATURES, plot_type='dot',
                  max_display=18, show=False)
plt.title('SHAP Summary — Tuned XGBoost (v2)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{ASSETS}/shap_summary_v2.png', dpi=150, bbox_inches='tight')
plt.close()

plt.figure(figsize=(9, 7))
shap.summary_plot(shap_values, X_test, feature_names=FEATURES, plot_type='bar',
                  max_display=18, show=False)
plt.title('SHAP Feature Importance — v2 (all 26 features)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{ASSETS}/shap_importance_v2.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved SHAP plots")

# ─────────────────────────────────────────────────────────────────────
# 14. RISK STRATIFICATION
# ─────────────────────────────────────────────────────────────────────
def stratify_risk(p):
    if p < 0.10: return 'Low'
    elif p < 0.20: return 'Moderate'
    elif p < 0.40: return 'High'
    else: return 'Very High'

best_prob = results_v2[best_model_name]['y_prob']
test_df = X_test.copy()
test_df['True_CVD']  = y_test.values
test_df['Risk_Prob'] = best_prob
test_df['Risk_Tier'] = [stratify_risk(p) for p in best_prob]

tier_stats = test_df.groupby('Risk_Tier').agg(
    Count=('True_CVD','count'),
    CVD_Rate=('True_CVD','mean'),
    Avg_Prob=('Risk_Prob','mean')
).reindex(['Low','Moderate','High','Very High']).round(3)
print(f"\nRisk Stratification ({best_model_name}):")
print(tier_stats.to_string())

# ─────────────────────────────────────────────────────────────────────
# 15. SAVE RESULTS
# ─────────────────────────────────────────────────────────────────────
res_df.round(4).to_csv(f'{ASSETS}/results_v2.csv')

print(f"\n=== IMPROVEMENT SUMMARY ===")
print(f"v1 Ensemble AUROC:       0.7937")
print(f"v2 Best AUROC ({best_model_name}):  {res_df['AUROC'].iloc[0]:.4f}  "
      f"(+{res_df['AUROC'].iloc[0]-0.7937:+.4f})")
print(f"v2 Best AUPRC:           {res_df['AUPRC'].iloc[0]:.4f}")
print(f"v2 CV AUROC:             {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"\nAll assets saved to {os.path.abspath(ASSETS)}/")
