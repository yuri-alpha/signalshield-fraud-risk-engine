"""Explainable, review-first transaction decision policy."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .data import FEATURES

RULES = (
    ("confirmed_compromise", "known_compromised_device", 1, "Known compromised device"),
    ("new_device_cross_border", ("is_new_device", "is_international"), (1, 1), "New device + cross-border"),
    ("rapid_velocity", "transactions_1h", 6, "High transaction velocity"),
    ("recent_chargeback", "chargebacks_90d", 1, "Recent chargeback history"),
    ("large_new_account", ("amount", "account_age_days"), (1_500, 7), "Large payment from a new account"),
)


def rule_reasons(transaction: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    for rule_id, key, condition, label in RULES:
        if isinstance(key, tuple):
            left, right = key
            left_limit, right_limit = condition
            if rule_id == "large_new_account":
                triggered = (
                    float(transaction.get(left, 0)) >= left_limit
                    and float(transaction.get(right, 0)) <= right_limit
                )
            else:
                triggered = (
                    float(transaction.get(left, 0)) >= left_limit
                    and float(transaction.get(right, 0)) >= right_limit
                )
        elif key == "known_compromised_device":
            triggered = int(transaction.get(key, 0)) == condition
        else:
            triggered = float(transaction.get(key, 0)) >= condition
        if triggered:
            reasons.append(label)
    return reasons


def score_transaction(model: Any, policy: dict[str, Any], transaction: dict[str, Any]) -> dict[str, Any]:
    """Score one transaction; the model can request review but never auto-declines."""
    missing = [name for name in FEATURES if name not in transaction]
    if missing:
        raise ValueError("Missing required fields: " + ", ".join(missing))
    values = {name: float(transaction[name]) for name in FEATURES}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("All transaction features must be finite.")
    if values["amount"] <= 0:
        raise ValueError("amount must be greater than zero.")
    for name in ("account_age_days", "transactions_1h", "distance_from_last_km", "chargebacks_90d"):
        if values[name] < 0:
            raise ValueError(f"{name} must be nonnegative.")
    if values["devices_30d"] < 1:
        raise ValueError("devices_30d must be at least one.")
    if not 0 <= values["merchant_risk"] <= 1:
        raise ValueError("merchant_risk must be between zero and one.")
    for name in ("is_international", "is_new_device", "known_compromised_device"):
        if values[name] not in (0, 1):
            raise ValueError(f"{name} must be zero or one.")
    if not 0 <= values["event_hour"] <= 23:
        raise ValueError("event_hour must be between zero and 23.")

    probability = float(model.predict_proba(pd.DataFrame([values], columns=FEATURES))[0, 1])
    threshold = float(policy["review_threshold"])
    reasons = rule_reasons(values)
    review = probability >= threshold or bool(reasons)
    return {
        "risk_score": round(probability, 6),
        "decision": "REVIEW" if review else "APPROVE",
        "reason_codes": reasons + (["Model score above review threshold"] if probability >= threshold else []),
        "review_threshold": threshold,
        "model": policy["model_name"],
        "policy_version": policy["policy_version"],
        "human_review_required_for_declines": True,
    }


def load_engine(artifact_dir: str | Path = "artifacts") -> tuple[Any, dict[str, Any]]:
    artifact_dir = Path(artifact_dir)
    model = joblib.load(artifact_dir / "model.joblib")
    policy = json.loads((artifact_dir / "policy.json").read_text(encoding="utf-8"))
    return model, policy
