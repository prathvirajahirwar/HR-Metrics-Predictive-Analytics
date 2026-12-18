import { evaluateAtThreshold } from '../ml/mlEngine';
import { EdaSummary, PipelineResult, SubmissionMetadata } from '../types/hr';

function fmt(n: number, d = 3): string {
  return n.toFixed(d);
}

function pct(n: number): string {
  return `${(n * 100).toFixed(1)}%`;
}

export function generatePythonScript(
  pipeline: PipelineResult,
  threshold: number
): string {
  const cfg = pipeline.config;
  return `"""
Week 4 Task: HR Metrics & Predictive Analytics — Employee Attrition Modeling
=============================================================================
End-to-end scikit-learn pipeline covering:
  1. Data loading, schema validation, and exploratory summary
  2. Feature engineering (SatisfactionIndex) & leakage-free preprocessing
  3. Stratified train/test split & 5-fold stratified cross-validation
  4. Multi-model training & tuning:
       - L2-Regularized Logistic Regression
       - CART Decision Tree Classifier
       - Random Forest Ensemble
  5. Evaluation visualizations: ROC Curves, Precision-Recall, Confusion Matrices,
     and Feature Importance charts
  6. Best model serialization (.joblib)

Usage:
  pip install -r requirements.txt
  python hr_attrition_predictive_model.py
"""

import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------------
# 1. Configuration (aligned with interactive workbench settings)
# ---------------------------------------------------------------------------
DATASET_PATH = "hr_attrition_dataset.csv"
TEST_SIZE = ${cfg.testSplitRatio}
RANDOM_SEED = ${cfg.randomSeed}
DECISION_THRESHOLD = ${threshold.toFixed(2)}
CLASS_WEIGHT = ${cfg.balancedClassWeights ? '"balanced"' : 'None'}


def load_and_engineer_features(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Missing values: {int(df.isna().sum().sum())}")

    # Target encoding
    df["AttritionFlag"] = (df["Attrition"].str.strip().str.lower() == "yes").astype(int)
    df["OverTimeFlag"] = (df["OverTime"].str.strip().str.lower() == "yes").astype(int)

    # Engineered composite sentiment index
    df["SatisfactionIndex"] = (
        df["JobSatisfaction"] + df["WorkLifeBalance"] + df["EnvironmentSatisfaction"]
    ) / 3.0

    print(f"Baseline Attrition Rate: {df['AttritionFlag'].mean() * 100:.2f}%\\n")
    return df


def build_models(numeric_cols: list[str], categorical_cols: list[str]) -> dict[str, Pipeline]:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols),
        ]
    )

    models = {
        "Logistic Regression (L2)": Pipeline(
            steps=[
                ("prep", preprocessor),
                (
                    "clf",
                    LogisticRegression(
                        C=${(1 / Math.max(0.001, cfg.lrL2Penalty * 10)).toFixed(2)},
                        class_weight=CLASS_WEIGHT,
                        max_iter=${cfg.lrIterations},
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "CART Decision Tree": Pipeline(
            steps=[
                ("prep", preprocessor),
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=${cfg.dtMaxDepth},
                        min_samples_split=${cfg.dtMinSamplesSplit},
                        class_weight=CLASS_WEIGHT,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "Random Forest Ensemble": Pipeline(
            steps=[
                ("prep", preprocessor),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=${Math.max(100, cfg.rfNumTrees * 3)},
                        max_depth=${cfg.rfMaxDepth},
                        min_samples_split=${Math.max(8, Math.floor(cfg.dtMinSamplesSplit * 0.65))},
                        class_weight=CLASS_WEIGHT,
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    return models


def main() -> None:
    df = load_and_engineer_features(DATASET_PATH)

    numeric_cols = [
        "Age",
        "MonthlyIncome",
        "OverTimeFlag",
        "JobSatisfaction",
        "WorkLifeBalance",
        "EnvironmentSatisfaction",
        "YearsAtCompany",
        "YearsSinceLastPromotion",
        "DistanceFromHome",
        "NumCompaniesWorked",
        "TrainingTimesLastYear",
        "StockOptionLevel",
        "SatisfactionIndex",
    ]
    categorical_cols = ["Department"]

    X = df[numeric_cols + categorical_cols]
    y = df["AttritionFlag"]

    # Stratified split to preserve attrition ratio in train & test folds
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )

    models = build_models(numeric_cols, categorical_cols)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    results = []
    roc_curves = {}
    pr_curves = {}
    best_name = None
    best_auc = -1.0
    best_pipeline = None

    for name, pipe in models.items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= DECISION_THRESHOLD).astype(int)

        auc = roc_auc_score(y_test, probs)
        pr_auc = average_precision_score(y_test, probs)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)

        results.append(
            {
                "Model": name,
                "Holdout ROC-AUC": round(auc, 4),
                "5-Fold CV AUC": f"{cv_scores.mean():.4f} +/- {cv_scores.std():.4f}",
                "PR-AUC": round(pr_auc, 4),
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1-Score": round(f1, 4),
            }
        )

        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_curves[name] = (fpr, tpr, auc)

        p_curve, r_curve, _ = precision_recall_curve(y_test, probs)
        pr_curves[name] = (r_curve, p_curve, pr_auc)

        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_pipeline = pipe

    summary_df = pd.DataFrame(results)
    print("=== MODEL EVALUATION SUMMARY ===")
    print(summary_df.to_string(index=False))
    print(f"\\nBest Model: {best_name} (Holdout ROC-AUC = {best_auc:.4f})")

    # Save best model artifact
    joblib.dump(best_pipeline, "best_hr_attrition_model.joblib")
    print("Saved trained model to best_hr_attrition_model.joblib")

    # -----------------------------------------------------------------------
    # Visualization 1: ROC & Precision-Recall Curves
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, (fpr, tpr, auc) in roc_curves.items():
        axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    axes[0].set_title("ROC Curve Comparison — Employee Attrition")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.25)

    for name, (rec_c, prec_c, pr_a) in pr_curves.items():
        axes[1].plot(rec_c, prec_c, lw=2, label=f"{name} (AP = {pr_a:.3f})")
    axes[1].set_title("Precision-Recall Curve Comparison")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig("roc_and_pr_curves.png", dpi=180)
    plt.close()

    # -----------------------------------------------------------------------
    # Visualization 2: Confusion Matrix (Best Model)
    # -----------------------------------------------------------------------
    best_probs = best_pipeline.predict_proba(X_test)[:, 1]
    best_preds = (best_probs >= DECISION_THRESHOLD).astype(int)
    cm = confusion_matrix(y_test, best_preds)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Retained (0)", "Attrition (1)"],
        yticklabels=["Retained (0)", "Attrition (1)"],
    )
    plt.title(f"Confusion Matrix — {best_name} (Threshold = {DECISION_THRESHOLD})")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=180)
    plt.close()

    print("\\nDetailed Classification Report (Best Model):")
    print(classification_report(y_test, best_preds, target_names=["Retained", "Attrition"]))

    # -----------------------------------------------------------------------
    # Visualization 3: Feature Importance
    # -----------------------------------------------------------------------
    feature_names = best_pipeline.named_steps["prep"].get_feature_names_out()
    clf = best_pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    else:
        importances = np.abs(clf.coef_[0])

    imp_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=True)
        .tail(10)
    )

    plt.figure(figsize=(8, 5))
    plt.barh(imp_df["Feature"], imp_df["Importance"], color="#2563EB")
    plt.title(f"Top 10 Attrition Drivers — {best_name}")
    plt.xlabel("Relative Importance / |Standardized Coefficient|")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=180)
    plt.close()
    print("Saved visualizations: roc_and_pr_curves.png, confusion_matrix.png, feature_importance.png")


if __name__ == "__main__":
    main()
`;
}

export function generateJupyterNotebook(
  pipeline: PipelineResult,
  eda: EdaSummary,
  threshold: number,
  meta: SubmissionMetadata
): string {
  const bestModel = pipeline.models[pipeline.bestModelKey];
  const bestMetrics = evaluateAtThreshold(
    pipeline.yTest,
    bestModel.testProbabilities,
    threshold,
    bestModel.rocAuc,
    bestModel.prAuc
  );
  const cfg = pipeline.config;

  const mdCell = (lines: string[]) => ({
    cell_type: 'markdown',
    metadata: {},
    source: lines.map((l, i) => (i === lines.length - 1 ? l : `${l}\n`)),
  });

  const codeCell = (lines: string[]) => ({
    cell_type: 'code',
    execution_count: null,
    metadata: {},
    outputs: [],
    source: lines.map((l, i) => (i === lines.length - 1 ? l : `${l}\n`)),
  });

  const notebook = {
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      kernelspec: {
        display_name: 'Python 3',
        language: 'python',
        name: 'python3',
      },
      language_info: {
        name: 'python',
        version: '3.10.0',
      },
    },
    cells: [
      mdCell([
        `# ${meta.reportTitle || 'HR Metrics & Predictive Analytics: Employee Attrition Modeling'}`,
        '',
        `**Author:** ${meta.studentName || 'HR Data Analytics Intern'}  `,
        `**Dataset:** \`hr_attrition_dataset.csv\` (${eda.totalEmployees.toLocaleString()} records, ${pct(eda.attritionRate)} baseline attrition)  `,
        `**Winning Model:** ${bestModel.name} (Holdout ROC-AUC = ${fmt(bestModel.rocAuc)}, F1 = ${fmt(bestMetrics.f1Score)} at threshold ${threshold.toFixed(2)})`,
      ]),
      mdCell([
        '## 1. Environment Setup & Data Loading',
        'Import scientific Python libraries and inspect schema quality, missing values, and class balance.',
      ]),
      codeCell([
        'import pandas as pd',
        'import numpy as np',
        'import matplotlib.pyplot as plt',
        'import seaborn as sns',
        'import joblib',
        '',
        'from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score',
        'from sklearn.preprocessing import StandardScaler, OneHotEncoder',
        'from sklearn.compose import ColumnTransformer',
        'from sklearn.pipeline import Pipeline',
        'from sklearn.linear_model import LogisticRegression',
        'from sklearn.tree import DecisionTreeClassifier',
        'from sklearn.ensemble import RandomForestClassifier',
        'from sklearn.metrics import (',
        '    roc_auc_score, roc_curve, precision_recall_curve, average_precision_score,',
        '    confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score',
        ')',
        '',
        'sns.set_theme(style="whitegrid")',
        'df = pd.read_csv("hr_attrition_dataset.csv")',
        'print(f"Shape: {df.shape}")',
        'df.head()',
      ]),
      mdCell([
        '## 2. Exploratory Data Analysis (EDA)',
        'Inspect attrition rate across departments, overtime status, compensation brackets, and job satisfaction.',
      ]),
      codeCell([
        'df["AttritionFlag"] = (df["Attrition"] == "Yes").astype(int)',
        'df["OverTimeFlag"] = (df["OverTime"] == "Yes").astype(int)',
        'df["SatisfactionIndex"] = (df["JobSatisfaction"] + df["WorkLifeBalance"] + df["EnvironmentSatisfaction"]) / 3.0',
        '',
        'print("Overall Attrition Rate:", f"{df[\'AttritionFlag\'].mean()*100:.2f}%")',
        'display(df.groupby("Department")["AttritionFlag"].agg(["count", "mean"]))',
        'display(df.groupby("OverTime")["AttritionFlag"].agg(["count", "mean"]))',
      ]),
      mdCell([
        '## 3. Leakage-Free Preprocessing & Stratified Train/Test Split',
        `Split data into ${Math.round((1 - cfg.testSplitRatio) * 100)}% training and ${Math.round(cfg.testSplitRatio * 100)}% holdout test partitions using stratified sampling to preserve class proportions.`,
      ]),
      codeCell([
        'numeric_cols = [',
        '    "Age", "MonthlyIncome", "OverTimeFlag", "JobSatisfaction",',
        '    "WorkLifeBalance", "EnvironmentSatisfaction", "YearsAtCompany",',
        '    "YearsSinceLastPromotion", "DistanceFromHome", "NumCompaniesWorked",',
        '    "TrainingTimesLastYear", "StockOptionLevel", "SatisfactionIndex"',
        ']',
        'categorical_cols = ["Department"]',
        '',
        'X = df[numeric_cols + categorical_cols]',
        'y = df["AttritionFlag"]',
        '',
        `X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=${cfg.testSplitRatio}, stratify=y, random_state=${cfg.randomSeed})`,
        'print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")',
      ]),
      mdCell([
        '## 4. Model Training & 5-Fold Stratified Cross-Validation',
        'Benchmark L2 Logistic Regression, CART Decision Tree, and Random Forest Ensemble using identical preprocessing pipelines.',
      ]),
      codeCell([
        'preprocessor = ColumnTransformer([',
        '    ("num", StandardScaler(), numeric_cols),',
        '    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols),',
        '])',
        '',
        `class_weight = ${cfg.balancedClassWeights ? '"balanced"' : 'None'}`,
        'models = {',
        `    "Logistic Regression (L2)": Pipeline([("prep", preprocessor), ("clf", LogisticRegression(C=${(1 / Math.max(0.001, cfg.lrL2Penalty * 10)).toFixed(2)}, class_weight=class_weight, max_iter=${cfg.lrIterations}, random_state=${cfg.randomSeed}))]),`,
        `    "CART Decision Tree": Pipeline([("prep", preprocessor), ("clf", DecisionTreeClassifier(max_depth=${cfg.dtMaxDepth}, min_samples_split=${cfg.dtMinSamplesSplit}, class_weight=class_weight, random_state=${cfg.randomSeed}))]),`,
        `    "Random Forest Ensemble": Pipeline([("prep", preprocessor), ("clf", RandomForestClassifier(n_estimators=${Math.max(100, cfg.rfNumTrees * 3)}, max_depth=${cfg.rfMaxDepth}, class_weight=class_weight, random_state=${cfg.randomSeed}))]),`,
        '}',
        '',
        `cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=${cfg.randomSeed})`,
        `THRESHOLD = ${threshold.toFixed(2)}`,
        'rows = []',
        'fitted = {}',
        '',
        'for name, pipe in models.items():',
        '    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")',
        '    pipe.fit(X_train, y_train)',
        '    fitted[name] = pipe',
        '    probs = pipe.predict_proba(X_test)[:, 1]',
        '    preds = (probs >= THRESHOLD).astype(int)',
        '    rows.append({',
        '        "Model": name,',
        '        "ROC-AUC": round(roc_auc_score(y_test, probs), 4),',
        '        "5-Fold CV AUC": f"{cv_auc.mean():.4f} +/- {cv_auc.std():.4f}",',
        '        "Accuracy": round(accuracy_score(y_test, preds), 4),',
        '        "Precision": round(precision_score(y_test, preds, zero_division=0), 4),',
        '        "Recall": round(recall_score(y_test, preds, zero_division=0), 4),',
        '        "F1-Score": round(f1_score(y_test, preds, zero_division=0), 4),',
        '    })',
        '',
        'pd.DataFrame(rows)',
      ]),
      mdCell([
        '## 5. ROC Curves & Confusion Matrix Visualization',
        'Compare discrimination power across all thresholds via ROC curves and inspect false-negative vs. false-positive trade-offs.',
      ]),
      codeCell([
        'fig, axes = plt.subplots(1, 2, figsize=(13, 5))',
        'best_name, best_auc = None, -1',
        'for name, pipe in fitted.items():',
        '    probs = pipe.predict_proba(X_test)[:, 1]',
        '    fpr, tpr, _ = roc_curve(y_test, probs)',
        '    auc = roc_auc_score(y_test, probs)',
        '    axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.3f})")',
        '    if auc > best_auc:',
        '        best_auc, best_name = auc, name',
        '',
        'axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)',
        'axes[0].set_title("ROC Curves")',
        'axes[0].set_xlabel("False Positive Rate")',
        'axes[0].set_ylabel("True Positive Rate")',
        'axes[0].legend()',
        '',
        'best_probs = fitted[best_name].predict_proba(X_test)[:, 1]',
        'cm = confusion_matrix(y_test, (best_probs >= THRESHOLD).astype(int))',
        'sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1], xticklabels=["Retained", "Attrition"], yticklabels=["Retained", "Attrition"])',
        'axes[1].set_title(f"Confusion Matrix — {best_name}")',
        'plt.tight_layout()',
        'plt.show()',
        '',
        'joblib.dump(fitted[best_name], "best_hr_attrition_model.joblib")',
        'print("Exported:", best_name)',
      ]),
    ],
  };

  return JSON.stringify(notebook, null, 2);
}

export function generateGithubReadme(
  pipeline: PipelineResult,
  eda: EdaSummary,
  threshold: number,
  meta: SubmissionMetadata
): string {
  const bestModel = pipeline.models[pipeline.bestModelKey];
  const bestMetrics = evaluateAtThreshold(
    pipeline.yTest,
    bestModel.testProbabilities,
    threshold,
    bestModel.rocAuc,
    bestModel.prAuc
  );

  const lrMetrics = evaluateAtThreshold(
    pipeline.yTest,
    pipeline.models.logistic_regression.testProbabilities,
    threshold,
    pipeline.models.logistic_regression.rocAuc,
    pipeline.models.logistic_regression.prAuc
  );
  const dtMetrics = evaluateAtThreshold(
    pipeline.yTest,
    pipeline.models.decision_tree.testProbabilities,
    threshold,
    pipeline.models.decision_tree.rocAuc,
    pipeline.models.decision_tree.prAuc
  );
  const rfMetrics = evaluateAtThreshold(
    pipeline.yTest,
    pipeline.models.random_forest.testProbabilities,
    threshold,
    pipeline.models.random_forest.rocAuc,
    pipeline.models.random_forest.prAuc
  );

  return `# ${meta.reportTitle || 'HR Metrics & Predictive Analytics — Employee Attrition Modeling'}

**Author:** ${meta.studentName || 'HR Data Analytics Intern'}  
**Organization:** ${meta.organization || 'HR Data Analytics Internship — Week 4 Task'}

## Project Overview

This repository contains the complete data preprocessing, exploratory data analysis, supervised machine learning pipeline, evaluation diagnostics, and executive Word report for predicting **Employee Attrition** from key HR metrics (${eda.totalEmployees.toLocaleString()} employee records, ${pct(eda.attritionRate)} baseline attrition rate).

## Model Performance Summary (Threshold = ${threshold.toFixed(2)})

| Model | Holdout ROC-AUC | 5-Fold CV AUC | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (L2) | ${fmt(pipeline.models.logistic_regression.rocAuc)} | ${fmt(pipeline.models.logistic_regression.cv.meanAuc)} ± ${fmt(pipeline.models.logistic_regression.cv.stdAuc)} | ${pct(lrMetrics.accuracy)} | ${pct(lrMetrics.precision)} | ${pct(lrMetrics.recall)} | ${fmt(lrMetrics.f1Score)} |
| CART Decision Tree | ${fmt(pipeline.models.decision_tree.rocAuc)} | ${fmt(pipeline.models.decision_tree.cv.meanAuc)} ± ${fmt(pipeline.models.decision_tree.cv.stdAuc)} | ${pct(dtMetrics.accuracy)} | ${pct(dtMetrics.precision)} | ${pct(dtMetrics.recall)} | ${fmt(dtMetrics.f1Score)} |
| Random Forest Ensemble | ${fmt(pipeline.models.random_forest.rocAuc)} | ${fmt(pipeline.models.random_forest.cv.meanAuc)} ± ${fmt(pipeline.models.random_forest.cv.stdAuc)} | ${pct(rfMetrics.accuracy)} | ${pct(rfMetrics.precision)} | ${pct(rfMetrics.recall)} | ${fmt(rfMetrics.f1Score)} |

**Best Model:** ${bestModel.name} (ROC-AUC: \`${fmt(bestModel.rocAuc)}\`, Recall: \`${pct(bestMetrics.recall)}\`, F1-Score: \`${fmt(bestMetrics.f1Score)}\`).

## Repository Contents

\`\`\`text
.
├── hr_attrition_dataset.csv              # 1,470-row HRIS dataset
├── hr_attrition_predictive_model.py      # Standalone Python scikit-learn pipeline
├── HR_Attrition_Predictive_Analytics.ipynb # Interactive Jupyter Notebook
├── HR_Predictive_Analytics_Report.docx   # Comprehensive executive Word report
├── requirements.txt                      # Python dependencies
└── README.md                             # Project documentation
\`\`\`

## Quick Start

\`\`\`bash
pip install -r requirements.txt
python hr_attrition_predictive_model.py
\`\`\`

Running the script generates \`roc_and_pr_curves.png\`, \`confusion_matrix.png\`, \`feature_importance.png\`, and serializes the winning classifier to \`best_hr_attrition_model.joblib\`.
`;
}

export function generateRequirementsTxt(): string {
  return `pandas>=2.1.0
numpy>=1.26.0
scikit-learn>=1.4.0
matplotlib>=3.8.0
seaborn>=0.13.0
joblib>=1.3.0
jupyter>=1.0.0
`;
}

export function generateSubmissionDescription(
  pipeline: PipelineResult,
  eda: EdaSummary,
  threshold: number,
  meta: SubmissionMetadata
): string {
  const bestModel = pipeline.models[pipeline.bestModelKey];
  const bestMetrics = evaluateAtThreshold(
    pipeline.yTest,
    bestModel.testProbabilities,
    threshold,
    bestModel.rocAuc,
    bestModel.prAuc
  );
  const top3 = bestModel.featureImportances
    .slice(0, 3)
    .map((f) => f.feature)
    .join(', ');

  const otYes = eda.byOverTime.find((o) => o.status.includes('Yes'));
  const otNo = eda.byOverTime.find((o) => o.status.includes('No'));

  return `This Week 4 HR Metrics & Predictive Analytics project develops and validates an end-to-end supervised machine learning pipeline to predict voluntary employee attrition across a structured corporate workforce dataset of ${eda.totalEmployees.toLocaleString()} employees spanning Research & Development, Sales, and Human Resources. The baseline attrition rate is ${pct(eda.attritionRate)} (${eda.attritionCount} departures versus ${eda.retainedCount} retained employees), presenting a realistic class-imbalanced classification challenge common to enterprise HR analytics.

Exploratory data analysis established clear behavioral and structural patterns prior to modeling: employees working regular overtime exhibited a ${pct(otYes?.rate ?? 0)} attrition rate compared to ${pct(otNo?.rate ?? 0)} for non-overtime staff, while lower compensation brackets, early tenure, and low satisfaction scores strongly correlated with voluntary exits. During data preparation, raw HR metrics were audited for completeness, enriched with an engineered composite SatisfactionIndex feature combining job satisfaction, work-life balance, and environment satisfaction, and encoded using binary and one-hot transformations. To prevent data leakage, Z-score standardization was fitted strictly on the stratified training partition (${Math.round((1 - pipeline.config.testSplitRatio) * 100)}% train / ${Math.round(pipeline.config.testSplitRatio * 100)}% test) alongside inverse-frequency class weighting to prioritize minority-class recall.

Three complementary machine learning models—L2-Regularized Logistic Regression, a pruned CART Decision Tree, and a Random Forest Ensemble—were trained, tuned, and validated via 5-fold stratified cross-validation. The top-performing model, ${bestModel.name}, achieved a holdout ROC-AUC of ${fmt(bestModel.rocAuc)} (5-fold CV AUC of ${fmt(bestModel.cv.meanAuc)} ± ${fmt(bestModel.cv.stdAuc)}), F1-score of ${fmt(bestMetrics.f1Score)}, Recall of ${pct(bestMetrics.recall)}, and Accuracy of ${pct(bestMetrics.accuracy)} at a calibrated decision threshold of ${threshold.toFixed(2)}. Feature importance diagnostics identified ${top3} as the leading drivers of attrition risk. The accompanying Word report (.docx), standalone Python script, Jupyter Notebook, and dataset provide complete ROC curves, confusion matrix analyses, hyperparameter justifications, and concrete HR retention recommendations for ${meta.organization || 'enterprise HR leadership'}.`;
}

export function triggerFileDownload(content: string | Blob, filename: string, mimeType?: string): void {
  const blob =
    content instanceof Blob
      ? content
      : new Blob([content], { type: mimeType || 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
