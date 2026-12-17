#!/usr/bin/env python3
"""
MLNN 2026A diabetes classification assignment
Reproducible Random Forest and XGBoost workflow.

Run:
    pip install pandas numpy matplotlib seaborn scikit-learn xgboost openpyxl
    python ml_nn_assignment.py --data MLNN_assignment_data_2026A.xlsx

Outputs are written to ./assignment_outputs/
"""
import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split, RandomizedSearchCV, StratifiedKFold
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, balanced_accuracy_score, confusion_matrix,
    classification_report, RocCurveDisplay
)
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
RANDOM_STATE = 42
TARGET = "Outcome"
FEATURES = [
    "Pregnancies", "glucose_level (mg/dL)", "Blood Pressure",
    "SKIN_THICKNESS", "Insulin (mu U/ml)", "BMI",
    "Diabetes_Pedigree_Func", "Age"
]


def numeric_value(value):
    """Convert mixed numeric strings, decimal commas and units to floats."""
    if pd.isna(value):
        return np.nan
    value = str(value).strip().lower().replace('"', "").replace("'", "")
    if value in {"", "nan", "none", "?", "missing", "zero", "null", "na", "n/a"}:
        return np.nan
    value = value.replace(",", ".")
    value = re.sub(r"(?i)\s*(mg/dl|mmhg|kg/m2|mu\s*u/ml)\s*", "", value)
    value = re.sub(r"[^0-9eE+\-.]", "", value)
    try:
        return float(value)
    except ValueError:
        return np.nan


def target_value(value):
    """Map all supplied target encodings to binary labels."""
    if pd.isna(value):
        return np.nan
    value = str(value).strip().lower().replace('"', "")
    if value in {"1", "1.0", "yes", "true", "positive", "pos"}:
        return 1
    if value in {"0", "0.0", "no", "false", "negative", "neg"}:
        return 0
    return np.nan


def load_and_clean(path):
    # The supplied workbook has a blank first row and the true header on row 2.
    raw = pd.read_excel(path, header=None)
    header_row = 1 if raw.iloc[1].notna().sum() >= 8 else 0
    headers = [str(v).strip() for v in raw.iloc[header_row].tolist()]
    frame = raw.iloc[header_row + 1:].copy()
    frame.columns = headers
    frame = frame.dropna(how="all").reset_index(drop=True)

    target_col = next(c for c in frame.columns if "Outcome" in c)
    target = frame[target_col].map(target_value)
    features = frame.drop(columns=[target_col]).copy()
    features.columns = [c.strip() for c in features.columns]
    features = features.apply(lambda col: col.map(numeric_value))

    # Retain rows; convert known impossible/sentinel values to missing.
    # Zero is valid for pregnancies, but generally not for these measured
    # physiological variables in this dataset.
    for col in [
        "glucose_level (mg/dL)", "Blood Pressure", "SKIN_THICKNESS",
        "Insulin (mu U/ml)", "BMI"
    ]:
        if col in features:
            features.loc[features[col] == 0, col] = np.nan

    limits = {
        "Pregnancies": (0, 20),
        "glucose_level (mg/dL)": (20, 300),
        "Blood Pressure": (20, 200),
        "SKIN_THICKNESS": (0, 100),
        "Insulin (mu U/ml)": (0, 1000),
        "BMI": (10, 100),
        "Diabetes_Pedigree_Func": (0, 3),
        "Age": (18, 120),
    }
    for col, (low, high) in limits.items():
        if col in features:
            features.loc[(features[col] < low) | (features[col] > high), col] = np.nan

    # Unknown labels cannot be used for supervised learning; report their count.
    valid = target.notna()
    dropped_unknown_target = int((~valid).sum())
    features = features.loc[valid].reset_index(drop=True)
    target = target.loc[valid].astype(int).reset_index(drop=True)
    features = features[FEATURES]
    return features, target, dropped_unknown_target


def make_models(y_train):
    positive = max(int((y_train == 1).sum()), 1)
    negative = int((y_train == 0).sum())
    scale_pos = negative / positive

    rf = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", RandomForestClassifier(
            random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1
        ))
    ])
    rf_params = {
        "model__n_estimators": [200, 400, 600],
        "model__max_depth": [None, 5, 10, 15],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.7]
    }

    xgb = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", XGBClassifier(
            random_state=RANDOM_STATE, eval_metric="logloss",
            tree_method="hist", n_jobs=2, scale_pos_weight=scale_pos
        ))
    ])
    xgb_params = {
        "model__n_estimators": [150, 250, 400],
        "model__max_depth": [2, 3, 4, 5],
        "model__learning_rate": [0.02, 0.05, 0.1],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
        "model__min_child_weight": [1, 3, 5],
        "model__reg_lambda": [1, 3, 5]
    }
    return {
        "Random Forest": (rf, rf_params),
        "XGBoost": (xgb, xgb_params)
    }


def save_eda(X, y, out):
    sns.set_theme(style="whitegrid")
    # 1. Target class balance
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = y.map({0: "Negative", 1: "Positive"}).value_counts()
    ax.bar(counts.index.astype(str), counts.values)
    ax.set(title="Diabetes outcome distribution", xlabel="Outcome", ylabel="Records")
    fig.tight_layout()
    fig.savefig(out / "eda_01_target_distribution.png", dpi=300)
    plt.close(fig)

    # 2. Feature distributions
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, col in zip(axes.flat, X.columns):
        ax.hist(X[col].dropna(), bins=25, edgecolor="black")
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
    fig.suptitle("Input feature distributions", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "eda_02_feature_distributions.png", dpi=300)
    plt.close(fig)

    # 3. Correlation matrix (pairwise complete observations)
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = pd.concat([X, y.rename("Outcome")], axis=1).corr(numeric_only=True)
    im = ax.imshow(corr.values, aspect="auto", vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Feature and target correlation matrix")
    fig.tight_layout()
    fig.savefig(out / "eda_03_correlation_heatmap.png", dpi=300)
    plt.close(fig)

    # 4. Missingness
    missing = X.isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(missing.index.astype(str), missing.values)
    ax.set(title="Missing values after data validation",
           xlabel="Missing observations", ylabel="Feature")
    fig.tight_layout()
    fig.savefig(out / "eda_04_missing_values.png", dpi=300)
    plt.close(fig)


def evaluate_split(X, y, test_size, out):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    results, fitted = [], {}
    for name, (pipeline, params) in make_models(y_train).items():
        search = RandomizedSearchCV(
            pipeline, params, n_iter=6, scoring="roc_auc",
            cv=cv, n_jobs=2, random_state=RANDOM_STATE, refit=True
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        metrics = {
            "split": f"{int((1-test_size)*100)}:{int(test_size*100)}",
            "model": name,
            "cv_roc_auc": search.best_score_,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, prob),
            "balanced_accuracy": balanced_accuracy_score(y_test, pred),
            "best_parameters": json.dumps(search.best_params_)
        }
        results.append(metrics)
        fitted[name] = (model, pred, prob, y_test)
        prefix = f"{int((1-test_size)*100)}_{name.lower().replace(' ', '_')}"

        # Tree-count / boosting-round convergence diagnostic. The validation
        # subset is drawn only from the training partition; the held-out test
        # set is not used to choose the number of trees.
        X_sub, X_val, y_sub, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=RANDOM_STATE,
            stratify=y_train
        )
        tree_counts = [100, 300, 600]
        train_auc, val_auc = [], []
        for n_trees in tree_counts:
            curve_model = clone(model)
            curve_model.set_params(model__n_estimators=n_trees)
            curve_model.fit(X_sub, y_sub)
            train_auc.append(roc_auc_score(y_sub, curve_model.predict_proba(X_sub)[:, 1]))
            val_auc.append(roc_auc_score(y_val, curve_model.predict_proba(X_val)[:, 1]))
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(tree_counts, train_auc, marker="o", label="Training ROC-AUC")
        ax.plot(tree_counts, val_auc, marker="o", label="Validation ROC-AUC")
        ax.set(title=f"{name}: ROC-AUC versus number of trees / boosting rounds",
               xlabel="Number of trees / boosting rounds", ylabel="ROC-AUC")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"{prefix}_roc_auc_vs_trees.png", dpi=300)
        plt.close(fig)

        # Confusion matrix
        fig, ax = plt.subplots(figsize=(5, 4))
        cm = confusion_matrix(y_test, pred)
        im = ax.imshow(cm, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        ax.set_xticks([0, 1], ["Negative", "Positive"])
        ax.set_yticks([0, 1], ["Negative", "Positive"])
        fig.colorbar(im, ax=ax)
        ax.set(title=f"{name}: confusion matrix ({metrics['split']})",
               xlabel="Predicted label", ylabel="Actual label",
               xticklabels=["Negative", "Positive"],
               yticklabels=["Negative", "Positive"])
        fig.tight_layout()
        fig.savefig(out / f"{prefix}_confusion_matrix.png", dpi=300)
        plt.close(fig)

        # ROC curve
        fig, ax = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_predictions(y_test, prob, ax=ax, name=name)
        ax.set_title(f"{name}: ROC curve ({metrics['split']})")
        fig.tight_layout()
        fig.savefig(out / f"{prefix}_roc_curve.png", dpi=300)
        plt.close(fig)

        # Classification report
        with open(out / f"{prefix}_classification_report.txt", "w") as f:
            f.write(classification_report(
                y_test, pred, target_names=["Negative", "Positive"], zero_division=0
            ))

    return results, fitted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to supplied .xlsx file")
    parser.add_argument("--output", default="assignment_outputs")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    X, y, unknown_targets = load_and_clean(args.data)
    audit = {
        "records_used": int(len(X)),
        "features": list(X.columns),
        "class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "unknown_target_rows_excluded": unknown_targets,
        "missing_values_after_validation": {
            k: int(v) for k, v in X.isna().sum().items()
        },
        "duplicates_retained": int(X.assign(Outcome=y).duplicated().sum())
    }
    (out / "data_audit.json").write_text(json.dumps(audit, indent=2))
    pd.concat([X, y], axis=1).to_csv(out / "cleaned_dataset.csv", index=False)
    save_eda(X, y, out)

    all_results = []
    all_fitted = {}
    for test_size in (0.20, 0.30):
        results, fitted = evaluate_split(X, y, test_size, out)
        all_results.extend(results)
        all_fitted[str(test_size)] = fitted

    result_df = pd.DataFrame(all_results)
    result_df.to_csv(out / "model_comparison_metrics.csv", index=False)
    print("\nDATA AUDIT")
    print(json.dumps(audit, indent=2))
    print("\nMODEL RESULTS")
    print(result_df.drop(columns="best_parameters").round(4).to_string(index=False))
    print(f"\nAll outputs saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
