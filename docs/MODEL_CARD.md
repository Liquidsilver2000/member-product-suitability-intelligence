# Model card — synthetic product-interest classifier

## Intended use

Demonstrate a synthetic supervised workflow and show how independent consent, opt-out, eligibility, and affordability safeguards constrain a human-review queue.

## Inappropriate use

Do not use for real product recommendations, approval, pricing, eligibility, customer segmentation, or outreach.

## Training data

Deterministic fictional member/product rows generated in `src/model.py`. The binary target is sampled from a synthetic probability function. It is not historical customer behavior.

## Model and evaluation

Scaled numeric features and one-hot product category feed logistic regression. A stratified 75/25 holdout reports ROC-AUC, Brier score, precision/recall at 0.5, and prior-baseline Brier score. The final scenario-scoring model is refit on all generated rows, distinct from holdout evaluation.

## Limitations and ethical considerations

Synthetic labels cannot establish external validity, calibration, fairness, or consumer benefit. Consent and opt-out are hard gates outside the model, but synthetic rules are not legal or policy advice. A score is not a suitability determination. Human review and independent validation are mandatory before any real-world use.
