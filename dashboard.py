"""Analyst-facing demo for model performance and review decisions."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from signalshield.data import FEATURES, make_dataset
from signalshield.engine import load_engine, rule_reasons, score_transaction

st.set_page_config(page_title="SignalShield", page_icon="🛡️", layout="wide")
st.title("🛡️ SignalShield")
st.caption("Payment fraud decisioning lab · synthetic transactions only")

report_path = Path("artifacts/metrics.json")
if not report_path.exists():
    st.warning("Train the demo first: run python train.py")
    st.stop()

report = json.loads(report_path.read_text(encoding="utf-8"))
metrics = report["test"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Test PR-AUC", f"{metrics['average_precision']:.3f}")
capacity_label = f"{metrics['target_review_capacity']:.0%}"
k2.metric(f"Fraud captured in top {capacity_label}", f"{metrics['fraud_capture_at_review_capacity']:.1%}")
k3.metric(f"Precision in top {capacity_label}", f"{metrics['precision_at_review_capacity']:.1%}")
k4.metric("Policy review rate", f"{metrics['actual_policy_review_rate_including_rules']:.1%}")
st.info(
    f"Model selected on validation only: **{report['selected_model']}**. "
    "All performance values come from a chronological holdout on synthetic data."
)
capacity = metrics["target_review_capacity"]
actual_review_rate = metrics["actual_policy_review_rate_including_rules"]
if metrics["review_capacity_status"] == "OVER_CAPACITY":
    st.warning(
        f"Review capacity alert: policy rules and model route {actual_review_rate:.1%} "
        f"to review against a {capacity:.1%} target ({metrics['review_capacity_overrun_ratio']:.1f}×). "
        "Tune rule precision, add priority tiers, or plan additional analyst capacity."
    )
else:
    st.success(f"Review queue is within the {capacity:.1%} target capacity.")

left, right = st.columns(2)
with left:
    st.subheader("Model selection")
    model_scores = pd.DataFrame(
        report["model_selection_validation_average_precision"].items(),
        columns=["Model", "Validation average precision"],
    )
    st.bar_chart(model_scores.set_index("Model"))
with right:
    st.subheader("Illustrative review economics")
    econ = report["illustrative_unit_economics"]
    st.metric("Estimated net exposure reduction", f"${econ['estimated_net_exposure_reduction']:,.0f}")
    st.caption(
        f"Assumes {econ['review_effectiveness_assumption']:.0%} review effectiveness and "
        f"${econ['review_cost_per_case_assumption']:.2f} per review. "
        "This is a scenario on synthetic labels, not observed savings."
    )

st.subheader("Review policy")
st.write(
    "Hard rules or a validation-selected model threshold can send a payment to REVIEW. "
    "The model never automatically declines a payment; a human owns adverse action."
)
model, policy = load_engine()
st.json(
    {
        "selected_model": report["selected_model"],
        "validation_review_threshold": policy["review_threshold"],
        "target_review_capacity": report["test"]["target_review_capacity"],
        "actual_holdout_review_rate": metrics["actual_policy_review_rate_including_rules"],
    }
)

st.subheader("Synthetic review queue")
queue_sample = make_dataset(rows=3_000, seed=314)
queue_scores = model.predict_proba(queue_sample[FEATURES])[:, 1]
queue_sample["risk_score"] = queue_scores
queue_reasons = []
for row, score in zip(queue_sample[FEATURES].to_dict("records"), queue_scores):
    reasons = rule_reasons(row)
    if score >= policy["review_threshold"]:
        reasons.append("Model score above review threshold")
    queue_reasons.append("; ".join(reasons))
queue_sample["reason_codes"] = queue_reasons
queue_sample["risk_score_pct"] = queue_scores * 100
queue = queue_sample[
    (queue_sample["risk_score"] >= policy["review_threshold"])
    | queue_sample["reason_codes"].str.contains("Known|New device|High transaction|chargeback|Large payment|Model score", case=False, regex=True)
].sort_values("risk_score", ascending=False).head(12)
st.caption("Deterministic synthetic sample · highest-scored review candidates · no real cardholder data")
st.dataframe(
    queue[["event_time", "amount", "risk_score_pct", "reason_codes"]]
    .rename(columns={
        "event_time": "Event time (UTC)",
        "amount": "Amount (synthetic USD)",
        "risk_score_pct": "Model score (%)",
        "reason_codes": "Review reason",
    }),
    hide_index=True,
    use_container_width=True,
    column_config={"Model score (%)": st.column_config.ProgressColumn(
        "Model score (%)", min_value=0, max_value=100, format="%.1f%%"
    )},
)

st.subheader("Try a transaction")
with st.form("transaction"):
    a, b, c = st.columns(3)
    amount = a.number_input("Amount (USD)", min_value=1.0, value=680.0, step=25.0)
    account_age = b.number_input("Account age (days)", min_value=0.0, value=5.0)
    velocity = c.number_input("Transactions in last hour", min_value=0, value=4)
    devices = a.number_input("Devices in last 30 days", min_value=1, value=2)
    merchant = b.slider("Merchant risk", 0.0, 1.0, 0.75)
    international = c.selectbox("Cross-border", [0, 1], format_func=lambda x: "Yes" if x else "No")
    new_device = a.selectbox("New device", [0, 1], format_func=lambda x: "Yes" if x else "No")
    distance = b.number_input("Distance from last transaction (km)", min_value=0.0, value=750.0)
    chargebacks = c.number_input("Chargebacks in last 90 days", min_value=0, value=0)
    compromised = a.selectbox("Known compromised device", [0, 1], format_func=lambda x: "Yes" if x else "No")
    hour = b.slider("Hour UTC", 0, 23, 2)
    submitted = st.form_submit_button("Score transaction")
if submitted:
    transaction = dict(zip(FEATURES, [
        amount, account_age, velocity, devices, merchant, international, new_device,
        distance, chargebacks, compromised, hour,
    ]))
    result = score_transaction(model, policy, transaction)
    color = "🟠" if result["decision"] == "REVIEW" else "🟢"
    st.subheader(f"{color} {result['decision']} · risk score {result['risk_score']:.1%}")
    st.write("Reason codes:", result["reason_codes"] or ["No review trigger"])
