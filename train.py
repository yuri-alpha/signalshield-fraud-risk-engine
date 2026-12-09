"""Train and evaluate SignalShield using a chronological synthetic-data split."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from signalshield.data import FEATURES, make_dataset
from signalshield.engine import rule_reasons

DEFAULT_REVIEW_CAPACITY = 0.02


def review_mask(frame, scores, threshold):
    model_review = scores >= threshold
    rule_review = np.array([bool(rule_reasons(row)) for row in frame[FEATURES].to_dict("records")])
    return model_review | rule_review


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--review-capacity", type=float, default=DEFAULT_REVIEW_CAPACITY)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    if not 0 < args.review_capacity < 0.25:
        parser.error("--review-capacity must be between 0 and 0.25.")

    frame = make_dataset(args.rows, args.seed)
    cut1, cut2 = int(len(frame) * 0.65), int(len(frame) * 0.80)
    train, valid, test = frame.iloc[:cut1], frame.iloc[cut1:cut2], frame.iloc[cut2:]
    x_train, x_valid, x_test = train[FEATURES], valid[FEATURES], test[FEATURES]
    y_train, y_valid, y_test = train["fraud_label"], valid["fraud_label"], test["fraud_label"]

    models = {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1_500, class_weight="balanced", random_state=args.seed),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=220,
                max_depth=12,
                min_samples_leaf=8,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=args.seed,
            ),
        ),
    }
    validation = {}
    fitted = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        scores = model.predict_proba(x_valid)[:, 1]
        validation[name] = float(average_precision_score(y_valid, scores))
        fitted[name] = model
    model_name = max(validation, key=validation.get)
    model = fitted[model_name]

    valid_scores = model.predict_proba(x_valid)[:, 1]
    review_count = max(1, math.ceil(len(valid) * args.review_capacity))
    threshold = float(np.sort(valid_scores)[-review_count])
    test_scores = model.predict_proba(x_test)[:, 1]
    review = review_mask(test, test_scores, threshold)
    selected = np.argsort(test_scores)[-max(1, math.ceil(len(test) * args.review_capacity)):]
    precision_at_capacity = float(y_test.iloc[selected].mean())
    fraud_capture = float(y_test.iloc[selected].sum() / max(1, y_test.sum()))

    actual_review_rate = float(review.mean())
    capacity_overrun_ratio = actual_review_rate / args.review_capacity
    reviewed = test.loc[review]
    captured_fraud_amount = float(
        (reviewed["amount"] * reviewed["fraud_label"]).sum()
    )
    assumed_review_effectiveness = 0.70
    assumed_review_cost = 1.50
    estimated_avoided_exposure = captured_fraud_amount * assumed_review_effectiveness
    estimated_review_cost = len(reviewed) * assumed_review_cost

    report = {
        "data_notice": "Entirely synthetic; no real customers, cards, merchants or transactions.",
        "seed": args.seed,
        "rows": len(frame),
        "fraud_prevalence": float(frame["fraud_label"].mean()),
        "split": {
            "train": len(train),
            "validation": len(valid),
            "test": len(test),
            "method": "Chronological 65% / 15% / 20% split",
        },
        "model_selection_validation_average_precision": validation,
        "selected_model": model_name,
        "test": {
            "average_precision": float(average_precision_score(y_test, test_scores)),
            "roc_auc": float(roc_auc_score(y_test, test_scores)),
            "precision_at_review_capacity": precision_at_capacity,
            "fraud_capture_at_review_capacity": fraud_capture,
            "target_review_capacity": args.review_capacity,
            "actual_policy_review_rate_including_rules": actual_review_rate,
            "review_capacity_overrun_ratio": capacity_overrun_ratio,
            "review_capacity_status": "OVER_CAPACITY" if capacity_overrun_ratio > 1 else "WITHIN_CAPACITY",
            "test_fraud_prevalence": float(y_test.mean()),
        },
        "illustrative_unit_economics": {
            "review_effectiveness_assumption": assumed_review_effectiveness,
            "review_cost_per_case_assumption": assumed_review_cost,
            "estimated_avoided_fraud_exposure": estimated_avoided_exposure,
            "estimated_review_cost": estimated_review_cost,
            "estimated_net_exposure_reduction": estimated_avoided_exposure - estimated_review_cost,
            "notice": "Scenario estimate on synthetic labels; not observed savings or a production forecast.",
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / "model.joblib")
    policy = {
        "policy_version": "demo-1.0",
        "model_name": model_name,
        "review_threshold": threshold,
        "review_capacity_target": args.review_capacity,
        "action_policy": "APPROVE or REVIEW only; model scores never automatically decline a payment.",
        "data_notice": report["data_notice"],
    }
    (args.output_dir / "policy.json").write_text(
        json.dumps(policy, indent=2), encoding="utf-8"
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
