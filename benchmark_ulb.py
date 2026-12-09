"""Optional out-of-time benchmark on OpenML's public ULB credit-card dataset.

The dataset is downloaded to the local scikit-learn cache and is never committed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    print("Fetching OpenML dataset 1597 (ULB credit-card fraud); first download can be large.")
    dataset = fetch_openml(data_id=1597, as_frame=True, parser="auto")
    features = dataset.data.copy()
    target = pd.to_numeric(dataset.target, errors="raise").astype(int)
    if "Time" not in features:
        raise ValueError("OpenML dataset 1597 is expected to include the Time field.")
    order = np.argsort(pd.to_numeric(features["Time"]).to_numpy())
    time = pd.to_numeric(features["Time"]).to_numpy()[order]
    features = features.drop(columns=["Time"]).iloc[order].reset_index(drop=True)
    target = target.iloc[order].reset_index(drop=True)

    cut1, cut2 = int(len(features) * 0.60), int(len(features) * 0.80)
    x_train, x_valid, x_test = features.iloc[:cut1], features.iloc[cut1:cut2], features.iloc[cut2:]
    y_train, y_valid, y_test = target.iloc[:cut1], target.iloc[cut1:cut2], target.iloc[cut2:]
    models = {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1_500, class_weight="balanced", random_state=2026),
        ),
        "hist_gradient_boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(
                max_iter=100,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                class_weight="balanced",
                random_state=2026,
            ),
        ),
    }
    validation_ap = {}
    fitted = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        validation_ap[name] = float(
            average_precision_score(y_valid, model.predict_proba(x_valid)[:, 1])
        )
        fitted[name] = model
    selected_name = max(validation_ap, key=validation_ap.get)
    scores = fitted[selected_name].predict_proba(x_test)[:, 1]
    capacity = 0.01
    count = max(1, math.ceil(len(y_test) * capacity))
    selected = np.argsort(scores)[-count:]
    report = {
        "source": "OpenML dataset 1597; ULB / Worldline anonymized credit-card fraud benchmark",
        "source_url": "https://www.openml.org/search?id=1597",
        "rows": int(len(features)),
        "fraud_cases": int(target.sum()),
        "fraud_prevalence": float(target.mean()),
        "time_range_seconds": [float(time.min()), float(time.max())],
        "split": {"train": len(x_train), "validation": len(x_valid), "test": len(x_test)},
        "selection_metric": "validation average precision",
        "validation_average_precision": validation_ap,
        "selected_model": selected_name,
        "test": {
            "average_precision": float(average_precision_score(y_test, scores)),
            "roc_auc": float(roc_auc_score(y_test, scores)),
            "review_capacity": capacity,
            "precision_at_capacity": float(y_test.iloc[selected].mean()),
            "fraud_capture_at_capacity": float(y_test.iloc[selected].sum() / max(1, y_test.sum())),
        },
        "limitation": (
            "Two-day, anonymized benchmark with PCA-transformed features. "
            "Useful for a secondary out-of-time ranking check, not concept-drift or rule-explanation validation."
        ),
    }
    output = Path("artifacts/ulb_benchmark.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
