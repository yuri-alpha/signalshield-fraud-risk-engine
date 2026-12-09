# Dataset research and choice

## Primary demo data: generated locally

The default demo uses a seeded, fully synthetic transaction stream with amounts expressed in synthetic USD. The generator exposes behavioral fields needed to demonstrate review rules and adds a controlled change in fraud mechanism over time. It keeps the project runnable without accounts, network access, redistribution questions, or personal data.

Synthetic performance is not evidence of real-world model quality. The generator is an engineering fixture for showing a reproducible workflow and policy surface.

## Optional external benchmark: ULB / Worldline

For a second ranking benchmark, run benchmark_ulb.py. It fetches OpenML dataset 1597 at runtime using scikit-learn; the downloaded data stays in the local cache and is not committed. The OpenML record describes 284,807 card transactions over two days in September 2013, with 492 frauds (about 0.172%). Source: [OpenML dataset 1597](https://www.openml.org/search?id=1597).

The optional script sorts on the dataset's Time field, uses 60% / 20% / 20% chronological train/validation/test periods, selects a model by validation average precision, then reports holdout average precision, ROC-AUC, precision at a 1% review capacity, and fraud capture at that capacity.

## Why it is optional

The benchmark has only two days of observations and anonymized PCA features. It is useful for testing rare-event ranking on a public dataset, but it cannot substantiate temporal drift resilience, operational rule value, customer-level behavior, or modern production performance. The default synthetic track is better for demonstrating those system mechanics; the ULB track adds a clearly bounded external benchmark.

Check the dataset page and applicable terms before downloading or redistributing any copy. This repository does not bundle the dataset.
