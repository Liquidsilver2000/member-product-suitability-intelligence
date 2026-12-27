# Technical documentation

## Pipeline

1. Seed NumPy and synthesize member attributes, three product offers, consent, and a probabilistic synthetic interest label.
2. Split member/offer rows with a stratified 75/25 holdout.
3. Fit numeric standardization and product one-hot encoding only on training rows; compare logistic regression to a prior-probability baseline.
4. Report holdout ROC-AUC, Brier score, precision/recall at 0.5, and baseline Brier score.
5. Refit on the generated dataset for illustrative scenario scoring and apply hard gates in a fixed order.

## Leakage and safeguards

The generated target, consent, opt-out, and eligibility-rule columns are excluded from model features. Gating occurs after scoring; no model result can override a disallowed contact or affordability rule. The generated target is synthetic and is not a proxy for observed acceptance.

## Local execution and tests

Install `requirements-dev.txt`, run `pytest -q`, and launch `streamlit run app.py`. The app performs no network calls or external data access.
