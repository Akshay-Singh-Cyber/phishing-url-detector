"""Train and compare classifiers, then save the best one.

Usage (from the project root):
    python -m phishdetect.train --data data/PhiUSIIL_Phishing_URL_Dataset.csv
    python -m phishdetect.train --data data/PhiUSIIL_Phishing_URL_Dataset.csv --sample 50000
    python -m phishdetect.train --data my.csv --url-col link --label-col y --phishing-value 1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save figures without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import load_dataset
from .features import FEATURE_NAMES, build_matrix


def get_models(seed: int) -> dict:
    return {
        # Scaling matters for Logistic Regression because features have very different ranges
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
    }


def evaluate(model, X_test, y_test) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def feature_importance(model) -> pd.Series:
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:  # pipeline ending in LogisticRegression: use absolute coefficients
        values = np.abs(model[-1].coef_[0])
    return pd.Series(values, index=FEATURE_NAMES).sort_values(ascending=False)


def save_plots(model, X_test, y_test, importance: pd.Series, reports_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=["legitimate", "phishing"], cmap="Blues", ax=ax
    )
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    top = importance.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values, color="#3b6ea8")
    ax.set_title("Top 15 features")
    ax.set_xlabel("importance")
    fig.tight_layout()
    fig.savefig(reports_dir / "feature_importance.png", dpi=150)
    plt.close(fig)


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Train phishing URL classifiers.")
    parser.add_argument("--data", required=True, help="Path to the CSV dataset")
    parser.add_argument("--url-col", help="URL column (only for unknown formats)")
    parser.add_argument("--label-col", help="Label column (only for unknown formats)")
    parser.add_argument("--phishing-value", help="Label value that means phishing")
    parser.add_argument("--sample", type=int, help="Use only N rows (faster on a laptop)")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-out", default="models/model.joblib")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args(argv)

    t0 = time.time()
    df = load_dataset(args.data, args.url_col, args.label_col, args.phishing_value,
                      sample=args.sample, seed=args.seed)
    counts = df["is_phishing"].value_counts().to_dict()
    print(f"Loaded {len(df):,} unique URLs  (phishing={counts.get(1, 0):,}, "
          f"legitimate={counts.get(0, 0):,})")

    print("Extracting features...")
    X = np.array(build_matrix(df["url"]), dtype=float)
    y = df["is_phishing"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )
    print(f"Train: {len(y_train):,}  Test: {len(y_test):,}\n")

    results, fitted = {}, {}
    for name, model in get_models(args.seed).items():
        start = time.time()
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        metrics["train_seconds"] = round(time.time() - start, 2)
        results[name], fitted[name] = metrics, model
        print(f"{name:20s} acc={metrics['accuracy']:.4f}  prec={metrics['precision']:.4f}  "
              f"recall={metrics['recall']:.4f}  f1={metrics['f1']:.4f}  auc={metrics['roc_auc']:.4f}")

    best_name = max(results, key=lambda n: results[n]["f1"])
    best = fitted[best_name]
    print(f"\nBest model by F1: {best_name}\n")
    print(classification_report(y_test, best.predict(X_test),
                                target_names=["legitimate", "phishing"], digits=4))

    importance = feature_importance(best)
    print("Top features:")
    for feat, val in importance.head(8).items():
        print(f"  {feat:28s} {val:.4f}")

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    save_plots(best, X_test, y_test, importance, reports_dir)

    summary = {
        "dataset": str(args.data),
        "n_urls": int(len(df)),
        "class_counts": {"phishing": int(counts.get(1, 0)), "legitimate": int(counts.get(0, 0))},
        "test_size": args.test_size,
        "best_model": best_name,
        "models": results,
        "top_features": importance.head(10).round(4).to_dict(),
    }
    (reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2))

    model_out = Path(args.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": best,
        "model_name": best_name,
        "feature_names": FEATURE_NAMES,
        "threshold": 0.5,
        "metrics": results[best_name],
    }, model_out)

    print(f"\nSaved model   -> {model_out}")
    print(f"Saved reports -> {reports_dir}/ (metrics.json, confusion_matrix.png, feature_importance.png)")
    print(f"Done in {time.time() - t0:.1f}s")
    return summary


if __name__ == "__main__":
    main()
