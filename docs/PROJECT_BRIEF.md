# SignalShield — recruiter project brief

## 30-second summary

SignalShield is an end-to-end payment fraud decisioning lab. It generates a fully synthetic transaction stream, compares an interpretable linear baseline with a tree ensemble, selects by validation average precision, evaluates on a later chronological holdout, and routes high-risk or rule-triggered payments to a human review queue under a capacity target.

The project focuses on a real operating trade-off: catch more fraud without sending every legitimate customer to review. It makes that trade-off visible with precision and fraud capture at a fixed review capacity, explicit reason codes, and a clearly labeled cost scenario.

## Why the design is useful

- **Temporal realism:** train, validation and test periods are ordered to avoid future-to-past leakage.
- **Rare-event measurement:** average precision, review-band precision and fraud capture communicate usefulness better than accuracy on an imbalanced target.
- **Operational policy:** deterministic rules complement the model and provide reason codes for analysts.
- **Human oversight:** model output can approve or request review; it never automatically declines a payment.
- **Cost awareness:** review capacity and illustrative unit economics connect a score to an operational decision.
- **Runnable product surface:** a FastAPI endpoint and Streamlit analyst simulator share the same policy engine.

## 5-minute interview walkthrough

1. Explain the synthetic generator and deliberate temporal shift.
2. Show why the project uses a chronological split and keeps the test set out of model selection.
3. Compare models by validation average precision, then discuss precision and fraud capture at the review budget.
4. Trigger a rule and a model review in the dashboard; inspect reason codes.
5. Discuss why model-only auto-decline was avoided, and what governance would be needed before production.
6. Close with limitations: synthetic data, uncalibrated scores, assumed review economics, and missing real-world fraud feedback loops.

## Resume-ready bullets

**English**

> Built SignalShield, an end-to-end payment fraud triage prototype with synthetic-data generation, chronological model selection, rare-event evaluation, rule-based reason codes, review-capacity controls, a FastAPI scoring endpoint, and a Streamlit analyst simulator.

> Designed a human-in-the-loop policy that routes model or rule alerts to review rather than automatically declining payments; quantified holdout fraud capture and review precision under an explicit review-capacity budget.

**中文**

> 独立构建支付反欺诈分流原型 SignalShield，完成合成交易数据生成、按时间切分的模型比较、PR-AUC/复核命中率评估、规则原因码、人工审核容量控制，并提供 FastAPI 评分接口和 Streamlit 分析台。

> 设计模型与规则协同的人工复核策略，在明确审核容量约束下评估欺诈捕获率与复核精确率；模型只给出放行/复核建议，不自动拒绝交易。

## How to present results honestly

Run python train.py and use the metrics generated for that run. Label every number as a **synthetic holdout result**. Do not describe scenario-estimated exposure reduction as realized savings, and do not claim production detection performance.
