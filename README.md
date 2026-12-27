# Member Product Suitability & Consent Intelligence

A local synthetic decision-support workbench for comparing product-interest likelihood with consent, opt-out, eligibility, and affordability safeguards. It surfaces only permitted cases for human review; it does not automate approval, pricing, or outreach.

## Business problem and objectives

Product affinity alone is not permission or proof of suitability. This project demonstrates how a supervised signal can be kept separate from mandatory contact and affordability controls.

- Generate deterministic fictional member/product examples.
- Compare a logistic-regression pipeline with a prior-probability baseline.
- Apply explicit consent, opt-out, eligibility, affordability, and threshold gates.
- Preserve reason codes and downloadable scenario results.

## Technical methodology and evaluation

Numeric member features are standardized and product type is one-hot encoded within a scikit-learn pipeline. A stratified 75/25 holdout reports ROC-AUC, Brier score, precision/recall at 0.5, and baseline Brier score. The app then fits a final model to all generated rows for scenario scoring; its holdout metrics are kept separate. Results are calculated at runtime, not hardcoded.

## Architecture and technology

See [architecture.mmd](assets/diagrams/architecture.mmd). The Streamlit app uses Python, pandas, NumPy, scikit-learn, and Plotly.

## Application screenshot

![Application screenshot](assets/screenshots/application.png)

*Overview: synthetic product-suitability controls, outcome metrics, and representative offer comparisons.*

![Data exploration](assets/screenshots/02_analytical_workflow.png)

*Data exploration: reviews simulated product outcomes and the human-review queue.*

## Repository structure

`app.py` contains the interactive UI; `src/model.py` generates, evaluates, scores, and gates offers; `tests/` covers reproducibility, safeguards, and metrics; `docs/` contains the data dictionary, technical guide, model card, and user guide.

## Installation and local execution

Use Python 3.11–3.13 in a virtual environment, then install dependencies and launch:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
streamlit run app.py
```

## Synthetic data, limitations, and responsible use

Member finances, consent, offers, and interest outcomes are fictional. Synthetic interest is not observed uptake. A propensity score cannot establish suitability; hard gates remain separate from the model. No sensitive demographic attributes are modeled. Do not use this demo for real eligibility, credit decisions, pricing, or customer contact.

## Testing and quality checks

Run `pytest -q`, `ruff check .`, and `uv audit --locked`.

## Future enhancements

Add independent calibration analysis, policy-reviewed product rules, temporal evaluation on observed outcomes, and a monitored consent audit trail.

Author: Sital Nayee
