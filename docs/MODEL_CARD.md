# SignalShield model card

## Intended use

A learning and portfolio demonstration of payment fraud triage. It illustrates chronological evaluation, rare-event metrics, a review-capacity constraint, deterministic rules, and an analyst-facing decision. It is not designed or approved for production payment authorization.

## Data

Generated locally by signalshield.data.make_dataset with NumPy seed 2026. All events, amounts, account attributes, merchants, and labels are synthetic. No real person or payment data are included. A deliberate post-day-120 shift tests sensitivity to changing fraud patterns.

## Target and features

The binary target is the generator's simulated fraud label. Inputs are transaction amount (synthetic USD), account tenure, recent transaction velocity, device count, merchant risk, cross-border indicator, new-device indicator, distance from the preceding transaction, recent chargebacks, a synthetic compromised-device flag, and hour of day. Transaction ID, event timestamp, and target are excluded from model features.

## Training and evaluation

The default run uses 40,000 rows, sorted by event time and split 65% / 15% / 20% into train, validation, and final test. Logistic regression and random forest are compared by validation average precision. The selected estimator and review threshold are fixed before the final test evaluation. The target model-score review capacity is 2%; explicit rule reviews may increase the observed policy review rate. The reproduced default run records a 6.58% total review rate and a 3.29x capacity overrun, which is flagged in the dashboard.

Report average precision (primary rare-event ranking metric), ROC-AUC, precision in the top-capacity score band, fraud capture in that band, and total policy review rate. No random row split is used.

## Decision policy

Rules provide human-readable reason codes. A model score above a validation-selected threshold or any active rule routes the transaction to REVIEW. The model does not automatically decline payments. The API returns a recommendation only and does not connect to a payment processor.

## Limitations

- Synthetic labels encode the generator's assumptions; measured performance does not establish real-world fraud detection ability.
- Scores are rankings, not calibrated probabilities.
- The unit-economics panel assumes review effectiveness and per-case cost; these are scenario inputs, not observed results.
- This demo does not model chargeback reporting delay, investigation capacity across shifts, customer friction, adversarial adaptation, fairness, privacy, regulatory obligations, or production latency.
- Real deployment needs a lawful, governed dataset; point-in-time feature definitions; calibration and threshold governance; drift and feedback monitoring; human-review QA; security review; and controlled rollout.
