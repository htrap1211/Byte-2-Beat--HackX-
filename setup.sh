#!/bin/bash
# CardioSight - Local Setup Script
# Run: bash setup.sh

echo "Setting up CardioSight CVD Risk Prediction..."

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -q --upgrade pip
pip install -q \
  numpy pandas matplotlib seaborn plotly \
  scikit-learn xgboost lightgbm shap \
  imbalanced-learn pyreadstat jupyterlab

echo ""
echo "Setup complete. Run:"
echo "  source .venv/bin/activate"
echo "  jupyter lab notebooks/cvd_risk_prediction.ipynb"
