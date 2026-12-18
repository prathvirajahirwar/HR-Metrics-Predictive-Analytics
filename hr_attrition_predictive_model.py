"""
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
TEST_SIZE = 0.2
RANDOM_SEED = 42
DECISION_THRESHOLD = 0.50
CLASS_WEIGHT = "balanced"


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

    print(f"Baseline Attrition Rate: {df['AttritionFlag'].mean() * 100:.2f}%\n")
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
                        C=6.67,
                        class_weight=CLASS_WEIGHT,
                        max_iter=350,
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
                        max_depth=4,
                        min_samples_split=18,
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
                        n_estimators=100,
                        max_depth=5,
                        min_samples_split=11,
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
    print(f"\nBest Model: {best_name} (Holdout ROC-AUC = {best_auc:.4f})")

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

    print("\nDetailed Classification Report (Best Model):")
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
