# Synthetic transaction data

The project generates its dataset at runtime with python -m signalshield.data after installing the package.

- Every event, transaction identifier, amount, account attribute and label is synthetic.
- The default seed is 2026; there is no downloaded or customer dataset.
- A post-day-120 change in the generated fraud mechanism is deliberate, so the later holdout reflects temporal drift.
- Do not interpret demo results as actual payment-fraud performance or savings.

Generated CSVs are ignored by Git to keep the repository small and avoid confusing generated values with observed data.
