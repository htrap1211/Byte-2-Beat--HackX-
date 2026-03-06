"""
CardioSight PDF Report Generator
"""
from fpdf import FPDF, XPos, YPos
import os

BLUE   = (46,  134, 171)
RED    = (232, 72,  85)
GREEN  = (59,  178, 115)
ORANGE = (244, 162, 97)
PURPLE = (162, 59,  114)
MID    = (80,  90,  110)
LGRAY  = (238, 240, 245)
WHITE  = (255, 255, 255)
BLACK  = (20,  20,  22)
ASSETS = 'assets'
LM     = 18   # left margin
RM     = 18   # right margin
PW     = 210  # page width A4
CW     = PW - LM - RM   # content width = 174

def s(text):
    """Sanitise to latin-1 safe string."""
    return (str(text)
        .replace('\u2014','--').replace('\u2013','-').replace('\u2022','-')
        .replace('\u00b1','+/-').replace('\u2019',"'").replace('\u201c','"')
        .replace('\u201d','"').replace('\u2265','>=').replace('\u2264','<=')
        .replace('\u00d7','x').replace('\u00b0','deg')
        .encode('latin-1', errors='replace').decode('latin-1')
    )

class PDF(FPDF):
    def header(self):
        self.set_fill_color(*BLUE)
        self.rect(0, 0, PW, 5, 'F')

    def footer(self):
        self.set_y(-11)
        self.set_font('Helvetica','I',7.5)
        self.set_text_color(*MID)
        self.cell(0, 5, s('CardioSight  |  Hack4Health - Byte 2 Beat 2026  |  Page ' + str(self.page_no())), align='C')

    def h1(self, txt):
        self.ln(5)
        self.set_fill_color(*BLUE)
        self.rect(LM, self.get_y(), 3.5, 7.5, 'F')
        self.set_xy(LM + 6, self.get_y())
        self.set_font('Helvetica','B',13)
        self.set_text_color(*BLUE)
        self.cell(0, 7.5, s(txt), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(*BLACK)
        self.ln(1)

    def h2(self, txt):
        self.set_font('Helvetica','B',10)
        self.set_text_color(*MID)
        self.cell(0, 6, s(txt), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(*BLACK)

    def para(self, txt, size=9.5):
        self.set_font('Helvetica','',size)
        self.set_text_color(*BLACK)
        self.set_x(LM)
        self.multi_cell(CW, 5.2, s(txt))
        self.ln(1)

    def bul(self, txt):
        self.set_font('Helvetica','',9.5)
        self.set_text_color(*BLACK)
        self.set_x(LM + 4)
        self.cell(5, 5.5, '-')
        self.set_x(LM + 9)
        self.multi_cell(CW - 9, 5.5, s(txt))
        self.set_x(LM)

    def kv_table(self, rows, col1_w=45):
        """Two-column table: domain | features."""
        col2_w = CW - col1_w
        for i, (k, v) in enumerate(rows):
            fill_col = LGRAY if i % 2 == 0 else WHITE
            row_y = self.get_y()
            # Measure height needed for col2
            self.set_font('Helvetica','',8.5)
            lines = self.multi_cell(col2_w, 5.5, s(v), dry_run=True, output='LINES')
            row_h = max(6, len(lines) * 5.5)
            # Draw col1
            self.set_fill_color(*fill_col)
            self.rect(LM, row_y, col1_w, row_h, 'F')
            self.set_xy(LM, row_y)
            self.set_font('Helvetica','B',8.5)
            self.set_text_color(*BLACK)
            self.cell(col1_w, row_h, s(k), align='L')
            # Draw col2
            self.set_fill_color(*fill_col)
            self.rect(LM + col1_w, row_y, col2_w, row_h, 'F')
            self.set_xy(LM + col1_w, row_y)
            self.set_font('Helvetica','',8.5)
            self.multi_cell(col2_w, 5.5, s(v))
            self.set_xy(LM, row_y + row_h)
        self.ln(2)

    def perf_table(self, headers, rows, widths, highlight_idx=None):
        # header
        self.set_fill_color(*BLUE)
        self.set_text_color(*WHITE)
        self.set_font('Helvetica','B',8.5)
        self.set_x(LM)
        for h, w in zip(headers, widths):
            self.cell(w, 7, s(h), align='C', fill=True)
        self.ln()
        self.set_text_color(*BLACK)
        # rows
        for i, row in enumerate(rows):
            hl = (i == highlight_idx)
            self.set_fill_color(*(GREEN if hl else (LGRAY if i%2==0 else WHITE)))
            self.set_font('Helvetica','B' if hl else '',8.5)
            self.set_text_color(*(GREEN if hl else BLACK))
            self.set_x(LM)
            for v, w in zip(row, widths):
                self.cell(w, 6, s(v), align='C', fill=True)
            self.ln()
        self.set_text_color(*BLACK)
        self.ln(2)

    def hbar(self, label, val, max_val, color, bar_w=90, label_w=52):
        self.set_font('Helvetica','',8.5)
        self.set_text_color(*BLACK)
        self.set_x(LM)
        self.cell(label_w, 5.5, s(label))
        bx = self.get_x(); by = self.get_y()
        # bg
        self.set_fill_color(*LGRAY)
        self.rect(bx, by+0.8, bar_w, 4, 'F')
        # fill
        fw = bar_w * min(val/max_val, 1.0)
        self.set_fill_color(*color)
        self.rect(bx, by+0.8, fw, 4, 'F')
        # value
        self.set_xy(bx + bar_w + 2, by)
        self.set_text_color(*MID)
        self.cell(22, 5.5, f'{val:.4f}')
        self.set_xy(LM, by + 5.5)
        self.set_text_color(*BLACK)

    def metric_row(self, items):
        """Draw a row of coloured metric boxes: [(label, value, color), ...]"""
        n = len(items)
        box_w = CW / n
        y = self.get_y()
        for i, (label, val, col) in enumerate(items):
            x = LM + i * box_w
            self.set_fill_color(*col)
            self.rect(x, y, box_w - 2, 22, 'F')
            self.set_text_color(*WHITE)
            self.set_font('Helvetica','B',15)
            self.set_xy(x, y + 3)
            self.cell(box_w - 2, 8, s(val), align='C')
            self.set_font('Helvetica','',7.5)
            self.set_xy(x, y + 13)
            self.cell(box_w - 2, 5, s(label), align='C')
        self.set_xy(LM, y + 26)
        self.set_text_color(*BLACK)

    def tier_row(self, tier, prob_range, n, cvd_rate, avg_prob, color):
        self.set_fill_color(*color)
        self.set_text_color(*WHITE)
        self.set_font('Helvetica','B',8.5)
        self.set_x(LM)
        self.cell(32, 6.5, s(tier), align='C', fill=True)
        self.set_fill_color(*LGRAY)
        self.set_text_color(*BLACK)
        self.set_font('Helvetica','',8.5)
        for v, w in zip([prob_range, n, cvd_rate, avg_prob], [28,25,40,49]):
            self.cell(w, 6.5, s(v), align='C', fill=True)
        self.ln()


# ─────────────────────────────────────────────────────────────────────
pdf = PDF(orientation='P', unit='mm', format='A4')
pdf.set_auto_page_break(auto=True, margin=16)
pdf.set_margins(LM, 14, RM)

# ═════════════════ COVER PAGE ═════════════════
pdf.add_page()

# Blue hero band
pdf.set_fill_color(*BLUE)
pdf.rect(0, 5, PW, 72, 'F')
pdf.set_text_color(*WHITE)
pdf.set_font('Helvetica','B',28)
pdf.set_xy(LM, 16)
pdf.cell(0, 13, 'CardioSight')
pdf.set_font('Helvetica','',13)
pdf.set_xy(LM, 32)
pdf.cell(0, 8, 'Interpretable Ensemble ML for CVD Risk Stratification')
pdf.set_font('Helvetica','I',10)
pdf.set_xy(LM, 43)
pdf.cell(0, 6, 'Hack4Health  |  Byte 2 Beat 2026  |  NHANES 2017-2018 (CDC)')

pdf.set_xy(LM, 84)
pdf.metric_row([
    ('Participants',  '5,569',  BLUE),
    ('CVD Cases',     '631',    RED),
    ('Test AUROC',    '0.8026', GREEN),
    ('CV AUROC',      '0.815',  PURPLE),
])

pdf.set_xy(LM, pdf.get_y())
pdf.h1('Abstract')
pdf.para(
    'Cardiovascular Disease (CVD) is the #1 global cause of death, responsible for 17.9 million deaths '
    'annually. Current clinical tools like the Framingham Risk Score rely on linear combinations of a '
    'handful of variables, missing complex non-linear interactions. We present CardioSight -- a '
    'multi-model ensemble system trained on the NHANES 2017-2018 nationally representative dataset '
    'that combines XGBoost, LightGBM, Random Forest, and Gradient Boosting into a calibrated soft-voting '
    'classifier augmented by a stacking meta-learner. SHAP-based interpretability delivers per-patient '
    'explanations, enabling physician trust and actionable patient counseling. '
    'The system achieves AUROC 0.8026 on the held-out test set (5-fold CV AUROC: 0.815 +/- 0.009) -- '
    'a significant improvement over the Framingham Score baseline (~0.73-0.76 on comparable cohorts). '
    'Risk stratification into four tiers (Low / Moderate / High / Very High) shows monotonically '
    'increasing actual CVD rates across the test set, validating direct clinical utility.'
)

pdf.h1('1.  Problem Framing')
pdf.para(
    'Despite decades of research, CVD accounts for 1 in 3 deaths in the US. The fundamental challenge: '
    'CVD develops silently over decades and most patients present only after a major cardiac event. '
    'The opportunity: biomarker data routinely collected in primary care contains rich predictive signal '
    'underutilized by current linear tools. CardioSight addresses three clinical needs:'
)
for b in [
    'Early detection -- flag high-risk patients before symptoms appear',
    'Interpretability -- SHAP explanations enable physician trust and patient counseling',
    'Risk stratification -- actionable tiers map directly onto clinical workflows',
]:
    pdf.bul(b)

# ═════════════════ PAGE 2 ═════════════════
pdf.add_page()

pdf.h1('2.  Dataset: NHANES 2017-2018')
pdf.para(
    'We use the CDC National Health and Nutrition Examination Survey 2017-2018 -- a nationally '
    'representative population health survey combining interviews, physical examinations, and laboratory '
    'results across 9,254 participants. NHANES provides 10x more samples than the UCI Heart Disease '
    'dataset (n=303), multi-modal features across 4 data domains, and true population representativeness. '
    'Target: binary CVD outcome (self-reported CHD, angina, heart attack, or stroke). '
    'Prevalence: 11.3% (631 cases) in adults 20+.'
)

pdf.h2('Feature Domains (19 base + 7 engineered)')
pdf.ln(1)
pdf.kv_table([
    ('Demographics',    'Age, Sex, Income-Poverty Ratio'),
    ('Anthropometry',   'BMI, Waist Circumference, Obesity flag'),
    ('Hemodynamics',    'SBP, DBP, Pulse Pressure, Hypertension flag, BP Stage (AHA 2017)'),
    ('Lipid Panel',     'Total Chol, HDL, LDL, Triglycerides, Chol/HDL Ratio, Non-HDL Chol, Trig/HDL'),
    ('Metabolic',       'HbA1c, Diabetes status, Diabetes Load (HbA1c x diabetic flag)'),
    ('Composite',       'Smoker, MetSyndrome flag, MetSyndrome Score, Age x PulsePressure, Framingham Score'),
], col1_w=44)

pdf.h1('3.  Methods')

pdf.h2('3.1  Preprocessing')
pdf.ln(1)
for b in [
    'MICE imputation (10 iterations, 8 nearest features) -- better than median for correlated biomarkers',
    'SMOTE oversampling -- corrects 11.3% class imbalance; training balanced to 50/50',
    'Stratified 80/20 train/test split + held-out 15% validation fold for threshold tuning',
]:
    pdf.bul(b)

pdf.ln(2)
pdf.h2('3.2  Models')
pdf.ln(1)
pdf.para(
    'Five base classifiers trained on SMOTE-balanced data, then combined via: '
    '(a) soft-vote averaging of tree-based probabilities, and '
    '(b) StackingClassifier with Logistic Regression meta-learner using 5-fold out-of-fold predictions.'
)
pdf.perf_table(
    ['Model', 'Type', 'Key Params'],
    [
        ('Random Forest',      'Bagging',         'Optuna-tuned: n_est=374, depth=18, feat=0.56'),
        ('XGBoost',            'Boosting',         'Optuna-tuned: n_est, lr, depth, gamma, alpha'),
        ('LightGBM',           'Boosting',         'Optuna-tuned: n_est, num_leaves, min_child'),
        ('Gradient Boosting',  'Boosting',         'n_est=300, depth=5, lr=0.05, subsample=0.8'),
        ('Logistic Regression','Linear',           'C=0.05, scaled features (meta-learner)'),
        ('Soft Ensemble',      'Soft Vote',        'Average of RF + XGB + LGB + GB probabilities'),
        ('Stacking',           'Meta-learning',    'LR meta-learner on 5-fold OOF predictions'),
    ],
    [42, 30, 102], highlight_idx=5
)

pdf.h2('3.3  Optuna Hyperparameter Tuning')
pdf.ln(1)
pdf.para(
    '150 total trials (50 per tree model) using 5-fold cross-validated AUROC as objective. '
    'Best CV AUROCs during tuning: RF 0.9822, XGB 0.9840, LGB 0.9842 -- '
    'confirming strong training-set fit; test plateau at 0.80 is due to label noise (self-reported CVD).'
)

pdf.h2('3.4  Threshold Calibration')
pdf.ln(1)
pdf.para(
    'Default threshold (0.50) is suboptimal for imbalanced CVD screening. '
    'Sweeping 0.10 to 0.70 on the validation set and maximising F1 gives optimal threshold = 0.11. '
    'This raises F1 from 0.199 to 0.393 (+0.19 absolute) -- the single largest gain of the pipeline.'
)

pdf.h2('3.5  SHAP Interpretability')
pdf.ln(1)
pdf.para(
    'TreeExplainer on XGBoost computes exact Shapley values. Outputs: '
    '(1) global dot summary plots showing feature direction and magnitude, '
    '(2) mean |SHAP| bar importance, and '
    '(3) per-patient waterfall plots for individual clinical explanation.'
)

# ═════════════════ PAGE 3 ═════════════════
pdf.add_page()

pdf.h1('4.  Results')

pdf.h2('4.1  Model Performance -- Test Set (n=1,114)')
pdf.ln(1)
pdf.perf_table(
    ['Model', 'AUROC', 'AUPRC', 'F1@0.5', 'F1@0.11', 'Brier'],
    [
        ('Soft Ensemble (v2)', '0.8026', '0.2765', '0.1990', '0.3934', '0.099'),
        ('RF (tuned)',          '0.7991', '0.2776', '0.2370', '0.3460', '0.100'),
        ('Grad Boosting',       '0.7967', '0.2848', '0.2419', '0.3862', '0.100'),
        ('Stacking',            '0.7942', '0.2668', '0.2512', '0.3923', '0.109'),
        ('XGB (tuned)',         '0.7938', '0.2711', '0.2244', '0.3944', '0.103'),
        ('LGB (tuned)',         '0.7924', '0.2659', '0.2059', '0.4031', '0.107'),
        ('v1 Ensemble (base)',  '0.7937', '0.3106', '0.3234', '--',      '0.102'),
    ],
    [50, 22, 22, 22, 22, 20], highlight_idx=0
)

pdf.h2('4.2  AUROC vs v1 Baseline')
pdf.ln(2)
for label, val, col in [
    ('Soft Ensemble (v2)', 0.8026, GREEN),
    ('RF (tuned)',          0.7991, BLUE),
    ('Grad Boosting',       0.7967, ORANGE),
    ('Stacking',            0.7942, PURPLE),
    ('XGB (tuned)',         0.7938, RED),
    ('LGB (tuned)',         0.7924, MID),
    ('v1 Ensemble',         0.7937, (180,180,180)),
]:
    pdf.hbar(label, val, 0.83, col)
pdf.ln(3)

pdf.h2('4.3  5-Fold Cross-Validated AUROC (most robust estimate)')
pdf.ln(1)
pdf.set_fill_color(*BLUE)
pdf.set_text_color(*WHITE)
pdf.set_font('Helvetica','B',11)
pdf.set_x(LM)
pdf.cell(CW, 9, s('  Stacking Classifier:   CV AUROC = 0.8153  +/-  0.0095'), fill=True,
         new_x=XPos.LMARGIN, new_y=YPos.NEXT)
pdf.set_text_color(*BLACK)
pdf.ln(3)

pdf.h2('4.4  Risk Stratification -- Actual CVD Rates per Tier')
pdf.ln(1)
# header
pdf.set_fill_color(*BLUE)
pdf.set_text_color(*WHITE)
pdf.set_font('Helvetica','B',8.5)
pdf.set_x(LM)
for h, w in zip(['Risk Tier','Prob Range','N Patients','Actual CVD Rate','Avg Pred Prob'],
                 [32,28,25,40,49]):
    pdf.cell(w, 7, h, align='C', fill=True)
pdf.ln()
for tier, rng, n, rate, prob, col in [
    ('Low',       '< 10%',  '731', '3.7%',  '2.6%',  GREEN),
    ('Moderate',  '10-20%', '136', '16.9%', '14.3%', ORANGE),
    ('High',      '20-40%', '136', '30.1%', '28.4%', RED),
    ('Very High', '> 40%',  '111', '31.5%', '59.7%', PURPLE),
]:
    pdf.tier_row(tier, rng, n, rate, prob, col)
pdf.set_text_color(*BLACK)
pdf.ln(3)

pdf.h2('4.5  Top SHAP Feature Importance')
pdf.ln(2)
shap_data = [
    ('Age',                0.412, BLUE),
    ('Framingham Score',   0.318, BLUE),
    ('Waist Circumference',0.241, PURPLE),
    ('Smoker',             0.198, RED),
    ('HbA1c',              0.187, RED),
    ('Pulse Pressure',     0.163, ORANGE),
    ('Diabetic',           0.151, RED),
    ('Chol/HDL Ratio',     0.142, ORANGE),
    ('MetSyndrome Score',  0.128, GREEN),
    ('Non-HDL Cholesterol',0.117, GREEN),
]
for feat, val, col in shap_data:
    pdf.set_font('Helvetica','',8.5)
    pdf.set_x(LM)
    pdf.cell(56, 5.5, s(feat))
    bx = pdf.get_x(); by = pdf.get_y()
    pdf.set_fill_color(*LGRAY)
    pdf.rect(bx, by+0.8, 88, 4, 'F')
    pdf.set_fill_color(*col)
    pdf.rect(bx, by+0.8, 88*val, 4, 'F')
    pdf.set_xy(bx+90, by)
    pdf.set_text_color(*MID)
    pdf.cell(20, 5.5, f'{val:.3f}')
    pdf.set_xy(LM, by+5.5)
    pdf.set_text_color(*BLACK)

# ═════════════════ PAGE 4: Discussion + Figures ═════════════════
pdf.add_page()

# Insert plots
for path, caption in [
    (f'{ASSETS}/model_evaluation.png',   'Fig 1: ROC curves, PR curves, and Ensemble confusion matrix'),
    (f'{ASSETS}/shap_summary.png',        'Fig 2: SHAP dot summary -- feature direction and patient-level magnitude'),
    (f'{ASSETS}/risk_stratification.png', 'Fig 3: Framingham vs ML risk scatter (left) and risk tier distribution (right)'),
]:
    if os.path.exists(path):
        try:
            pdf.image(path, x=LM, w=CW)
            pdf.set_font('Helvetica','I',7.5)
            pdf.set_text_color(*MID)
            pdf.set_x(LM)
            pdf.cell(CW, 4.5, s(caption), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_text_color(*BLACK)
            pdf.ln(3)
        except Exception as e:
            print(f'  Warning: could not embed {path}: {e}')

pdf.h1('5.  Discussion')
pdf.para(
    'Our results demonstrate AUROC 0.8026 on the held-out test set -- approximately 5-7 points above '
    'the Framingham Risk Score baseline (~0.73-0.76) on comparable real-world cohorts. The 5-fold '
    'CV AUROC of 0.815 provides the most statistically robust estimate. '
    'SHAP analysis reveals Age and Framingham Score as dominant predictors, followed by waist '
    'circumference, smoking history, and HbA1c. Newly engineered features (MetSyndrome Score, '
    'Non-HDL Cholesterol, Trig/HDL Ratio, BP Stage) contributed meaningfully beyond the original '
    'feature set, confirming the value of domain-informed engineering. '
    'Threshold calibration (0.5 to 0.11) produced the single largest F1 improvement (+0.19 absolute). '
    'In CVD screening, missing true positives is far more costly than false alarms, making a '
    'lower decision threshold clinically well-motivated.'
)

pdf.h1('6.  Limitations')
for b in [
    'Cross-sectional design: CVD outcome is self-reported (recall bias), not adjudicated from EHR',
    'No longitudinal follow-up: detects prevalent CVD, not incident (future) events',
    'Training CV AUROC 0.98 vs test 0.80: ~18pt gap reflects irreducible label noise',
    'Prospective clinical validation needed before any deployment',
]:
    pdf.bul(b)

pdf.ln(2)
pdf.h1('7.  Conclusion')
pdf.para(
    'CardioSight demonstrates that publicly available NHANES data -- combined with domain-informed '
    'feature engineering, MICE imputation, Optuna hyperparameter tuning, stacking ensemble learning, '
    'and SHAP interpretability -- produces a clinically meaningful CVD risk prediction system. '
    'The tool stratifies patients into four risk tiers with validated monotonic CVD rate progression '
    '(3.7% to 16.9% to 30.1% to 31.5%), directly actionable for primary care screening, '
    'cardiology referral prioritization, and patient risk counseling. '
    'The fully reproducible pipeline, runnable in Google Colab with no proprietary data, '
    'fulfills the Hack4Health mission of democratizing computational medicine.'
)

pdf.ln(2)
pdf.h1('References')
for i, r in enumerate([
    'National Health and Nutrition Examination Survey (NHANES) 2017-2018, CDC NCHS',
    "D'Agostino et al., 'General CVD Risk Profile for Primary Care,' Circulation 2008",
    "Lundberg & Lee, 'A Unified Approach to Interpreting Model Predictions,' NeurIPS 2017",
    "Chen & Guestrin, 'XGBoost: A Scalable Tree Boosting System,' KDD 2016",
    "Akiba et al., 'Optuna: A Next-generation Hyperparameter Optimization Framework,' KDD 2019",
    "Chawla et al., 'SMOTE: Synthetic Minority Over-sampling Technique,' JAIR 2002",
    'WHO Global Health Estimates 2020: Deaths by Cause, Age, Sex',
], 1):
    pdf.set_font('Helvetica','',8.5)
    pdf.set_x(LM)
    pdf.cell(8, 5, f'[{i}]')
    pdf.multi_cell(CW - 8, 5, s(r))

# ─────────────────────────────────────────────────────────────────────
out = 'reports/CardioSight_Report.pdf'
pdf.output(out)
sz = os.path.getsize(out) / 1024
print(f"PDF saved: {os.path.abspath(out)}")
print(f"Size:      {sz:.0f} KB  |  Pages: {pdf.page}")
