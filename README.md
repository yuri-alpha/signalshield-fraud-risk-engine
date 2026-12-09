# 🛡️ SignalShield

**Payment fraud decisioning lab · From transaction signals to an explainable human-review decision**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Data](https://img.shields.io/badge/Data-100%25%20synthetic-5B8C5A)](data/README.md)
[![Policy](https://img.shields.io/badge/Policy-human--in--the--loop-6B4EFF)](docs/MODEL_CARD.md)

SignalShield is a runnable portfolio project for payment risk teams. It generates a time-ordered synthetic transaction stream, selects between a logistic baseline and random forest, measures rare-event performance on a later holdout, and routes suspicious payments to a review queue with human-readable reason codes.

> **Important:** Every transaction and label is synthetic. Reported metrics and savings scenarios are demonstrations of method, not real-world performance.

**面向招聘者：** 这是一个完整的支付反欺诈分流项目，覆盖数据生成、时间外验证、模型与规则协同、人工审核容量、在线评分 API 和分析员操作台。所有数据均为合成数据，不包含真实用户信息。

## The operating problem

A payment team has finite analyst capacity. A model that catches more fraud by sending every transaction to review is not operationally useful. SignalShield evaluates the precision and fraud capture of a 2% model-review budget, then adds deterministic policy reasons that analysts can explain and inspect.

The model may recommend **APPROVE** or **REVIEW**. It never automatically declines a payment.

## What you can explore

- **Chronological evaluation:** 65% train, 15% validation and 20% final holdout, ordered by event time.
- **Model selection:** logistic regression versus random forest, selected on validation average precision.
- **Rare-event metrics:** average precision, ROC-AUC, precision in the top review-capacity band, fraud capture, and actual policy review rate.
- **Risk operations:** rule-triggered review, model threshold, reason codes, FastAPI score endpoint, and a Streamlit analyst simulator.
- **Cost lens:** review cost and avoided exposure are shown as an assumption-driven scenario, never as observed savings.
- **Concept drift:** the synthetic fraud mechanism changes later in the timeline; final evaluation is out of time.

## Quick start

Python 3.11 or newer.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python train.py --rows 40000 --seed 2026
streamlit run dashboard.py
```

Open the local Streamlit URL printed in the terminal. The first training run creates ignored files in artifacts/: model.joblib, policy.json and metrics.json.

### Score a transaction through the API

In another terminal, after training:

```powershell
uvicorn api:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) and call POST /score. Example body:

```json
{
  "amount": 680,
  "account_age_days": 5,
  "transactions_1h": 4,
  "devices_30d": 2,
  "merchant_risk": 0.75,
  "is_international": 1,
  "is_new_device": 1,
  "distance_from_last_km": 750,
  "chargebacks_90d": 0,
  "known_compromised_device": 0,
  "event_hour": 2
}
```

### Rebuild a CSV (optional)

```powershell
python -m signalshield.data --rows 40000 --seed 2026
```

Generated CSVs and model artifacts are excluded from version control.

### Run in Docker

```powershell
docker build -t signalshield .
docker run --rm -p 8000:8000 signalshield
```

The image trains a smaller reproducible model during build and starts the scoring API.

## Decision flow

```mermaid
flowchart LR
    A[Synthetic transaction] --> B[Feature validation]
    B --> C[Rules and reason codes]
    B --> D[Selected risk model]
    C --> E{Review trigger?}
    D --> E
    E -->|Yes| F[Human review queue]
    E -->|No| G[Recommend approve]
    F --> H[Analyst decision]
```

Rules complement the model; they do not silently override it. A rule or a validation-selected model threshold creates a review recommendation. Payment execution and any adverse action remain outside this demo.

## How the evaluation works

1. Generate 40,000 synthetic transactions with a fixed seed and sort them by timestamp.
2. Fit both candidate models on the first 65%.
3. Select the estimator and choose its score threshold on the next 15%, targeting the configured review capacity.
4. Evaluate once on the latest 20%, with rules included in the measured operating review rate.
5. Compare average precision and ROC-AUC, then report the precision and fraud capture in the top-capacity score band.

Average precision is the primary ranking metric for the imbalanced target. Accuracy is intentionally omitted. The risk score is not claimed to be calibrated. The validation-selected threshold is a demo policy and needs recalibration for any real population.

## Reproduced default run

Command: python train.py --rows 40000 --seed 2026

| Synthetic holdout metric | Result |
|---|---:|
| Test fraud prevalence | 3.40% |
| Average precision (PR-AUC) | 0.142 |
| ROC-AUC | 0.723 |
| Precision in top 2% model scores | 23.75% |
| Fraud capture in top 2% model scores | 13.97% |
| Actual policy review rate after rules | 6.58% |

This run selected logistic regression by validation average precision. The 2% figure is the model-score review target; rules increase the actual policy queue to 6.58%, or about 3.3× the target. The dashboard surfaces this as a capacity alert. This is a useful operating trade-off to discuss, and all numbers above are **synthetic holdout results**, not production performance.

## Optional public-data benchmark

The core demo is fully synthetic so it is reproducible and can demonstrate behavioral rules and a deliberate time shift without redistributing payment records. For an external rare-event ranking check, run:

```powershell
python benchmark_ulb.py
```

The script downloads OpenML dataset 1597 into the local scikit-learn cache and does not commit the data. OpenML describes 284,807 card transactions over two days with 492 fraud labels. Because its time span is short and its features are anonymized PCA components, this benchmark cannot establish drift resilience or rule explainability. See the [dataset research note](docs/DATASET_RESEARCH.md); check the source terms before any redistribution.

## Illustrative economics

The report estimates exposure in reviewed synthetic fraud cases under a stated review-effectiveness assumption, then subtracts an assumed cost per review. Change the assumptions in train.py before using this scenario in an interview. Do not call it realized savings: it is a counterfactual calculation over synthetic labels.

## Repository map

- `src/signalshield/data.py` — reproducible data generator and feature contract
- `src/signalshield/engine.py` — input validation, rules, scoring and decision response
- `train.py` — chronological model selection, holdout metrics and artifact creation
- `api.py` — FastAPI /health and /score
- `dashboard.py` — Streamlit performance and transaction simulator
- `docs/MODEL_CARD.md` — intended use, data, evaluation and limitations
- `docs/DATASET_RESEARCH.md` — public dataset research and benchmark scope
- `docs/PROJECT_BRIEF.md` — recruiter walkthrough and bilingual resume bullets
- `data/README.md` — synthetic-data provenance

## Portfolio and interview notes

Read the [recruiter project brief](docs/PROJECT_BRIEF.md) and [model card](docs/MODEL_CARD.md) before presenting results. A strong interview story is the trade-off between fraud capture and review capacity, why the split is chronological, and why the model only requests human review.

### Resume-ready summary

> Built SignalShield, an end-to-end payment fraud triage prototype with synthetic-data generation, chronological model selection, rare-event evaluation, rule-based reason codes, review-capacity controls, a FastAPI scoring endpoint, and a Streamlit analyst simulator.

### 中文简历描述

> 独立构建支付反欺诈分流原型 SignalShield，完成合成交易数据生成、按时间切分的模型比较、PR-AUC 与复核命中率评估、规则原因码、人工审核容量控制，并提供 FastAPI 评分接口和 Streamlit 分析台。

## Production boundary

Before any real-world use, replace synthetic data with a lawful, provenance-documented dataset; define point-in-time features; assess calibration and segment performance; review fairness, privacy and adverse-action obligations; validate queue staffing and feedback delay; monitor drift; and complete security and operational review. This repository is a portfolio prototype, not a production risk policy.
