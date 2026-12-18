# HR Metrics & Predictive Analytics: Employee Attrition Modeling

**Author:** HR Data Analytics Intern  
**Organization:** HR Data Analytics Internship

## Project Overview

This repository contains the complete data preprocessing, exploratory data analysis, supervised machine learning pipeline, evaluation diagnostics, and executive Word report for predicting **Employee Attrition** from key HR metrics (1,470 employee records, 22.3% baseline attrition rate).

## Model Performance Summary (Threshold = 0.50)

| Model | Holdout ROC-AUC | 5-Fold CV AUC | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (L2) | 0.787 | 0.838 ± 0.042 | 73.1% | 43.6% | 66.7% | 0.527 |
| CART Decision Tree | 0.655 | 0.732 ± 0.053 | 64.6% | 34.2% | 62.1% | 0.441 |
| Random Forest Ensemble | 0.736 | 0.803 ± 0.052 | 74.1% | 43.4% | 50.0% | 0.465 |

**Best Model:** Logistic Regression (L2) (ROC-AUC: `0.787`, Recall: `66.7%`, F1-Score: `0.527`).

## Repository Contents

```text
.
├── hr_attrition_dataset.csv              # 1,470-row HRIS dataset
├── hr_attrition_predictive_model.py      # Standalone Python scikit-learn pipeline
├── HR_Attrition_Predictive_Analytics.ipynb # Interactive Jupyter Notebook
├── HR_Predictive_Analytics_Report.docx   # Comprehensive executive Word report
├── requirements.txt                      # Python dependencies
└── README.md                             # Project documentation
```

## Quick Start

```bash
pip install -r requirements.txt
python hr_attrition_predictive_model.py
```

Running the script generates `roc_and_pr_curves.png`, `confusion_matrix.png`, `feature_importance.png`, and serializes the winning classifier to `best_hr_attrition_model.joblib`.
