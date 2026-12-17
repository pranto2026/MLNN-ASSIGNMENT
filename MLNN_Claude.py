"""
MLNN Assignment 2026A - Diabetes prediction with Random Forest and XGBoost
Code version: Claude (Anthropic)

Run:   pip install -r requirements.txt
       python diabetes_claude.py
All figures are written to ./figures and tables/metrics to ./outputs.
(The whole script runs in a few minutes on a laptop CPU.)

Pipeline
  1. Load + repair the messy Excel file (units, decimal commas, quotes, text labels)
  2. Exploratory data analysis (class balance, distributions, correlations, ...)
  3. Train Random Forest and XGBoost on several train/test split fractions
  4. Hyper-parameter tuning (randomised search, stratified 5-fold CV)
  5. Evaluation: F1 / recall / ROC-AUC, confusion matrices, ROC curves,
     training curves (metric vs boosting round / number of trees), feature importance
"""
import json
import re
import sys
import time
import warnings

import joblib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed -> script runs anywhere
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             log_loss, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
ROOT = Path(__file__).parent
DATA_FILE = ROOT / "data" / "MLNN_assignment_data_2026A.xlsx"
FIG_DIR, OUT_DIR = ROOT / "figures", ROOT / "outputs"
CACHE_DIR = OUT_DIR / "cache"       # finished (split, seed) jobs -> script can be resumed
CACHE_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

SEED = 42
TEST_SIZES = [0.10, 0.20, 0.30, 0.40]   # train-test split fractions explored
MAX_SECONDS = float(__import__("os").environ.get("MAX_SECONDS", "inf"))               # set e.g. 240 to run in time-limited chunks
MAIN_TEST_SIZE = 0.20                    # split used for the detailed evaluation
N_ITER_SEARCH = 20                       # random-search candidates per model
N_SPLIT_SEEDS = 3                        # repeated random splits per fraction
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigree", "Age"]
# Columns where 0 is physiologically impossible -> 0 means "not measured"
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# Plausible physiological / demographic ranges. Anything outside is a data-entry error or a
# sentinel code (e.g. -999) -> treated as missing (the ROW is kept, the cell is imputed).
VALID_RANGE = {"Pregnancies": (0, 20), "Glucose": (40, 300), "BloodPressure": (30, 150),
               "SkinThickness": (1, 100), "Insulin": (1, 900), "BMI": (10, 70),
               "DiabetesPedigree": (0, 3), "Age": (18, 100)}

POS_LABELS = {"1", "positive", "pos", "yes", "true"}
NEG_LABELS = {"0", "negative", "neg", "no", "false"}
MISSING_TOKENS = {"", "?", "missing", "nan", "na", "n/a", "none", "null"}


# ----------------------------------------------------------------------------
# 1. Data loading and cleaning
# ----------------------------------------------------------------------------
def parse_number(value):
    """Convert messy cell content to float.
    Handles: '116 mg/dL', '28.1 kg/m2', '43,1' (decimal comma), '"0.627"' (quotes),
    'zero' (text for 0) and '?', 'missing' (genuinely unrecoverable -> NaN)."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    s = str(value).strip().strip("\"'").strip().lower()
    if s in MISSING_TOKENS:
        return np.nan
    if s == "zero":
        return 0.0
    s = s.replace(",", ".")
    match = re.search(r"-?\d+(\.\d+)?", s)
    return float(match.group()) if match else np.nan


def parse_label(value):
    """Map every spelling of the target (Positive/Pos/Yes/true/1 ...) to 0/1."""
    s = str(value).strip().strip("\"'").strip().lower()
    if s in POS_LABELS:
        return 1
    if s in NEG_LABELS:
        return 0
    return np.nan


def load_and_clean(path):
    # the header sits on the 2nd row of the sheet (1st row is blank)
    raw = pd.read_excel(path, header=1)
    raw.columns = FEATURES + ["Outcome"]
    report = {"raw_rows": len(raw)}

    df = raw.copy()
    for col in FEATURES:
        df[col] = df[col].map(parse_number)
    df["Outcome"] = raw["Outcome"].map(parse_label)

    # rows without a usable label cannot be used for supervised learning
    report["rows_without_label"] = int(df["Outcome"].isna().sum())
    df = df.dropna(subset=["Outcome"]).astype({"Outcome": int})

    # exact duplicates only become visible AFTER formats have been harmonised
    report["duplicates_removed"] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # unrecoverable text ('?', 'missing') + impossible zeros -> NaN (imputed later)
    report["unparseable_or_missing_cells"] = int(df[FEATURES].isna().sum().sum())
    report["impossible_zeros_set_to_nan"] = int((df[ZERO_IS_MISSING] == 0).sum().sum())
    df[ZERO_IS_MISSING] = df[ZERO_IS_MISSING].replace(0, np.nan)
    # (range check below)
    out_of_range = {}
    for col, (lo, hi) in VALID_RANGE.items():
        bad = df[col].notna() & ~df[col].between(lo, hi)
        out_of_range[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    report["out_of_range_set_to_nan"] = {k: v for k, v in out_of_range.items() if v}
    report["clean_rows"] = len(df)
    report["missing_per_column"] = df[FEATURES].isna().sum().to_dict()
    return df, report


# ----------------------------------------------------------------------------
# 2. Exploratory data analysis
# ----------------------------------------------------------------------------
def run_eda(df):
    # (a) class balance
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    counts = df["Outcome"].map({0: "Negative", 1: "Positive"}).value_counts()
    counts = counts.reindex(["Negative", "Positive"])
    sns.barplot(x=counts.index, y=counts.values, palette=["#4C78A8", "#E45756"], ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, f"{v} ({v / len(df):.1%})", ha="center")
    ax.set(title="Class balance of the target", ylabel="Number of patients", xlabel="")
    ax.set_ylim(0, counts.max() * 1.15)
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_class_balance.png", dpi=200); plt.close(fig)

    # (b) feature distributions split by class
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.2))
    for ax, col in zip(axes.ravel(), FEATURES):
        sns.histplot(data=df.assign(Class=df["Outcome"].map({0: "Negative", 1: "Positive"})),
                     x=col, hue="Class", hue_order=["Negative", "Positive"], bins=25, kde=True,
                     stat="density", common_norm=False, ax=ax,
                     palette={"Negative": "#4C78A8", "Positive": "#E45756"},
                     legend=(col == FEATURES[0]))
        ax.set_title(col)
    fig.suptitle("Feature distributions by outcome (after cleaning, before imputation)", y=1.0)
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_distributions.png", dpi=200); plt.close(fig)

    # (c) correlation matrix
    fig, ax = plt.subplots(figsize=(7, 5.6))
    corr = df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                mask=np.triu(np.ones_like(corr, dtype=bool), k=1), ax=ax, cbar_kws={"shrink": .8})
    ax.set_title("Correlation matrix (Pearson)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_correlation.png", dpi=200); plt.close(fig)

    # (d) box plots to show outliers and class separation
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.2))
    for ax, col in zip(axes.ravel(), FEATURES):
        sns.boxplot(data=df, x="Outcome", y=col, palette=["#4C78A8", "#E45756"], ax=ax)
        ax.set_xticklabels(["Negative", "Positive"]); ax.set_xlabel("")
        ax.set_title(col)
    fig.suptitle("Feature spread and outliers per class", y=1.0)
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_boxplots.png", dpi=200); plt.close(fig)

    # (e) missing values that had to be repaired / imputed
    miss = df[FEATURES].isna().mean().mul(100).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    sns.barplot(x=miss.values, y=miss.index, color="#F58518", ax=ax)
    ax.set(xlabel="% of rows missing / invalid", title="Missing values per feature", ylabel="")
    for i, v in enumerate(miss.values):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center")
    ax.set_xlim(0, miss.max() * 1.15)
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_missing.png", dpi=200); plt.close(fig)


# ----------------------------------------------------------------------------
# 3-4. Models and hyper-parameter tuning
# ----------------------------------------------------------------------------
def make_pipeline(name):
    """Median imputation lives INSIDE the pipeline so it is fitted on training data only
    (no information leaks from the test set / CV validation folds)."""
    imputer = SimpleImputer(strategy="median")
    if name == "Random Forest":
        model = RandomForestClassifier(random_state=SEED, n_jobs=-1)
    else:
        model = XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=-1,
                              tree_method="hist", verbosity=0)
    return Pipeline([("imputer", imputer), ("model", model)])


def search_space(name):
    if name == "Random Forest":
        return {"model__n_estimators": randint(100, 500),
                "model__max_depth": [3, 4, 5, 6, 8, 10, None],
                "model__min_samples_leaf": randint(1, 12),
                "model__min_samples_split": randint(2, 15),
                "model__max_features": ["sqrt", "log2", 0.5, 0.8],
                "model__class_weight": [None, "balanced", "balanced_subsample"]}
    return {"model__n_estimators": randint(100, 500),
            "model__max_depth": randint(2, 7),
            "model__learning_rate": loguniform(0.01, 0.3),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.6, 0.4),
            "model__min_child_weight": randint(1, 10),
            "model__gamma": uniform(0, 3),
            "model__reg_lambda": loguniform(0.5, 10),
            "model__scale_pos_weight": [1.0, 1.5, 1.87]}  # 1.87 ~ neg/pos ratio


def tune(name, X_train, y_train, seed):
    """Randomised search; F1 of the positive class is optimised (see report for why)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(make_pipeline(name), search_space(name), n_iter=N_ITER_SEARCH,
                                scoring="f1", cv=cv, random_state=seed, n_jobs=1, refit=True)
    search.fit(X_train, y_train)
    return search


def metrics(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba), "log_loss": log_loss(y, proba)}


# ----------------------------------------------------------------------------
# 5. Plots for evaluation
# ----------------------------------------------------------------------------
def plot_confusion(results, X_test, y_test):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, (name, res) in zip(axes, results.items()):
        ConfusionMatrixDisplay.from_estimator(res["model"], X_test, y_test, ax=ax, cmap="Blues",
                                              display_labels=["Negative", "Positive"], colorbar=False)
        ax.set_title(f"{name}\n(tuned, {int(MAIN_TEST_SIZE*100)}% test set)")
        ax.grid(False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "eval_confusion_matrices.png", dpi=200); plt.close(fig)


def plot_roc(results, X_test, y_test):
    fig, ax = plt.subplots(figsize=(4.8, 4))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["model"].predict_proba(X_test)[:, 1])
        ax.plot(fpr, tpr, label=f"{name} (AUC={res['test']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    ax.legend(loc="lower right"); fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_roc.png", dpi=200); plt.close(fig)


def plot_training_curves(results, X_train, y_train, X_test, y_test):
    """Metric as a function of 'epoch': boosting rounds for XGBoost, number of trees for RF.
    Uses the tuned hyper-parameters. Validation = the held-out test fraction, shown only to
    demonstrate convergence / over-fitting (it is NOT used to choose any parameter)."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    # XGBoost: log-loss and classification error per boosting round
    xgb_pipe = results["XGBoost"]["model"]
    imp = xgb_pipe.named_steps["imputer"]
    xgb = XGBClassifier(**{**xgb_pipe.named_steps["model"].get_params(),
                           "eval_metric": ["logloss", "error"]})
    xgb.fit(imp.transform(X_train), y_train, verbose=False,
            eval_set=[(imp.transform(X_train), y_train), (imp.transform(X_test), y_test)])
    hist = xgb.evals_result()
    for ax, key, title in zip(axes[:2], ["logloss", "error"], ["Log-loss", "Classification error"]):
        ax.plot(hist["validation_0"][key], label="train")
        ax.plot(hist["validation_1"][key], label="validation")
        best = int(np.argmin(hist["validation_1"][key]))
        ax.axvline(best, color="grey", ls=":", lw=1)
        ax.set(xlabel="Boosting round (epoch)", ylabel=title, title=f"XGBoost {title.lower()}")
        ax.legend()

    # Random Forest: OOB error and validation error as trees are added
    rf_pipe = results["Random Forest"]["model"]
    rf_params = rf_pipe.named_steps["model"].get_params()
    n_final = rf_params["n_estimators"]
    rf_params.update(warm_start=True, oob_score=True, bootstrap=True)
    rf = RandomForestClassifier(**rf_params)
    imp = rf_pipe.named_steps["imputer"]
    Xtr, Xte = imp.transform(X_train), imp.transform(X_test)
    grid = list(range(10, n_final + 1, 10))
    oob, val = [], []
    for n in grid:
        rf.set_params(n_estimators=n)
        rf.fit(Xtr, y_train)
        oob.append(1 - rf.oob_score_)
        val.append(1 - accuracy_score(y_test, rf.predict(Xte)))
    axes[2].plot(grid, oob, label="out-of-bag (train)")
    axes[2].plot(grid, val, label="validation")
    axes[2].set(xlabel="Number of trees", ylabel="Classification error", title="Random Forest error")
    axes[2].legend(loc="center right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "eval_training_curves.png", dpi=200); plt.close(fig)


def plot_importance(results, X_test, y_test):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=False)
    for ax, (name, res) in zip(axes, results.items()):
        pi = permutation_importance(res["model"], X_test, y_test, scoring="roc_auc",
                                    n_repeats=30, random_state=SEED)
        order = np.argsort(pi.importances_mean)
        ax.barh(np.array(FEATURES)[order], pi.importances_mean[order],
                xerr=pi.importances_std[order], color="#4C78A8")
        ax.set(title=f"{name}", xlabel="Drop in test ROC-AUC when feature is shuffled")
        res["importance"] = dict(zip(FEATURES, pi.importances_mean.round(4)))
    fig.suptitle("Permutation feature importance")
    fig.tight_layout(); fig.savefig(FIG_DIR / "eval_feature_importance.png", dpi=200); plt.close(fig)


def plot_split_study(split_df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, metric in zip(axes, ["f1", "roc_auc"]):
        for name, g in split_df.groupby("model"):
            m = g.groupby("train_fraction")[metric].agg(["mean", "std"])
            ax.errorbar(m.index * 100, m["mean"], yerr=m["std"], marker="o", capsize=3, label=name)
        ax.set(xlabel="Training fraction (%)", ylabel=metric.upper().replace("_", "-"),
               title=f"Test {metric.upper().replace('_', '-')} vs. train/test split")
        ax.legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / "eval_split_fractions.png", dpi=200); plt.close(fig)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    np.random.seed(SEED)
    # ---- 1. data
    df, report = load_and_clean(DATA_FILE)
    df.to_csv(OUT_DIR / "cleaned_dataset.csv", index=False)
    print("Cleaning report:", json.dumps(report, indent=2))

    # ---- 2. EDA
    run_eda(df)
    X, y = df[FEATURES], df["Outcome"]

    # ---- 3/4. several split fractions, tuning inside each training set
    rows, main_results, main_split = [], None, None
    t0 = time.time()
    for test_size in TEST_SIZES:
        for s in range(N_SPLIT_SEEDS):
            seed = SEED + s
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size,
                                                      stratify=y, random_state=seed)
            cache_file = CACHE_DIR / f"job_{test_size:.2f}_{seed}.joblib"
            if cache_file.exists():                       # resume support
                fold_results = joblib.load(cache_file)
            else:
                if time.time() - t0 > MAX_SECONDS:         # optional time budget (see top)
                    print("Time budget reached - re-run the script to continue."); sys.exit(0)
                fold_results = {}
                for name in ["Random Forest", "XGBoost"]:
                    search = tune(name, X_tr, y_tr, seed)
                    fold_results[name] = {
                        "model": search.best_estimator_,
                        "test": metrics(search.best_estimator_, X_te, y_te),
                        "train": metrics(search.best_estimator_, X_tr, y_tr),
                        "best_params": {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                                        for k, v in search.best_params_.items()},
                        "cv_f1": search.best_score_}
                joblib.dump(fold_results, cache_file)
            for name, r in fold_results.items():
                rows.append({"model": name, "train_fraction": round(1 - test_size, 2),
                             "seed": seed, "cv_f1": r["cv_f1"], **r["test"]})
                print(f"test={test_size:.2f} seed={seed} {name:14s} "
                      f"CV-F1={r['cv_f1']:.3f}  test-F1={r['test']['f1']:.3f}  AUC={r['test']['roc_auc']:.3f}")
            if test_size == MAIN_TEST_SIZE and seed == SEED:
                main_results, main_split = fold_results, (X_tr, X_te, y_tr, y_te)

    split_df = pd.DataFrame(rows)
    split_df.to_csv(OUT_DIR / "split_fraction_results.csv", index=False)
    summary = (split_df.groupby(["model", "train_fraction"])[["accuracy", "precision", "recall", "f1", "roc_auc"]]
               .agg(["mean", "std"]).round(3))
    summary.to_csv(OUT_DIR / "split_fraction_summary.csv")
    print(summary)
    plot_split_study(split_df)

    # ---- 5. detailed evaluation on the main split
    X_tr, X_te, y_tr, y_te = main_split
    plot_confusion(main_results, X_te, y_te)
    plot_roc(main_results, X_te, y_te)
    plot_training_curves(main_results, X_tr, y_tr, X_te, y_te)
    plot_importance(main_results, X_te, y_te)

    final = {n: {"best_params": r["best_params"], "cv_f1": r["cv_f1"], "train": r["train"],
                 "test": r["test"], "importance": r["importance"]} for n, r in main_results.items()}
    final["cleaning_report"] = report
    with open(OUT_DIR / "final_results.json", "w") as f:
        json.dump(final, f, indent=2, default=float)
    print(json.dumps({k: v for k, v in final.items() if k != "cleaning_report"}, indent=2, default=float))


if __name__ == "__main__":
    main()
