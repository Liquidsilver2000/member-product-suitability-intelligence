# Data dictionary

All rows are generated deterministically at runtime and are fictional.

| Field | Meaning |
|---|---|
| `member_id` | Synthetic record key; not a real identifier |
| `product_type` | One of three fictional offer categories |
| `monthly_income`, `monthly_surplus` | Synthetic monthly cash-flow values |
| `savings_balance`, `debt_to_income` | Synthetic liquidity and affordability inputs |
| `tenure_months`, `digital_sessions` | Synthetic relationship/activity features |
| `consent_granted`, `contact_opt_out` | Independent hard-gate flags; never model features |
| `min_income`, `min_surplus`, `max_dti`, `min_savings` | Fictional offer-level eligibility rules |
| `synthetic_interest` | Simulated binary label; not observed customer behavior |
| `suitability_probability` | Model score, not calibrated suitability |
| `eligible`, `review_status` | Rule outcome and consent-gated human-review status |

The output CSVs contain no real customer or production information.
