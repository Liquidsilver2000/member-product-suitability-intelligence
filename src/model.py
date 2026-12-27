"""Synthetic offer-suitability modeling with explicit contact safeguards."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "monthly_income",
    "monthly_surplus",
    "savings_balance",
    "debt_to_income",
    "tenure_months",
    "digital_sessions",
]
CATEGORICAL_FEATURES = ["product_type"]
TARGET = "synthetic_interest"

PRODUCT_RULES = {
    "Emergency savings": {"min_income": 900, "min_surplus": 50, "max_dti": 0.70, "min_savings": 0},
    "Flexible installment": {
        "min_income": 1800,
        "min_surplus": 225,
        "max_dti": 0.42,
        "min_savings": 0,
    },
    "Fixed-term savings": {
        "min_income": 1200,
        "min_surplus": 75,
        "max_dti": 0.65,
        "min_savings": 300,
    },
}


def generate_offer_data(n_members: int = 500, random_state: int = 42) -> pd.DataFrame:
    """Create reproducible fictional member/product examples and synthetic outcomes."""
    if n_members < 100:
        raise ValueError("n_members must be at least 100.")

    rng = np.random.default_rng(random_state)
    income = np.clip(rng.normal(4_200, 1_350, n_members), 900, 9_000)
    surplus = rng.normal(390, 320, n_members)
    savings = rng.gamma(2.0, 1_100, n_members)
    dti = rng.beta(2.0, 5.0, n_members) * 0.9
    tenure = rng.integers(1, 121, n_members)
    sessions = rng.poisson(5, n_members)
    consent = rng.random(n_members) < 0.72
    opted_out = rng.random(n_members) < 0.10

    member_rows = pd.DataFrame(
        {
            "member_id": [f"SYN-{index:05d}" for index in range(1, n_members + 1)],
            "monthly_income": income.round(2),
            "monthly_surplus": surplus.round(2),
            "savings_balance": savings.round(2),
            "debt_to_income": dti.round(4),
            "tenure_months": tenure,
            "digital_sessions": sessions,
            "consent_granted": consent,
            "contact_opt_out": opted_out,
        }
    )
    offers = pd.DataFrame(
        [
            {"product_type": name, **rules}
            for name, rules in PRODUCT_RULES.items()
        ]
    )
    data = member_rows.merge(offers, how="cross")
    effects = {
        "Emergency savings": -0.15,
        "Flexible installment": 0.05,
        "Fixed-term savings": 0.12,
    }
    linear_score = (
        -1.25
        + data["monthly_surplus"].to_numpy() / 950
        + data["savings_balance"].to_numpy() / 7_000
        - 2.2 * data["debt_to_income"].to_numpy()
        + data["tenure_months"].to_numpy() / 90
        + np.log1p(data["digital_sessions"].to_numpy()) / 5
        + data["product_type"].map(effects).to_numpy()
    )
    probabilities = 1 / (1 + np.exp(-np.clip(linear_score, -10, 10)))
    data[TARGET] = rng.binomial(1, probabilities)
    return data


def _pipeline() -> Pipeline:
    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "product",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return make_pipeline(preprocessing, LogisticRegression(max_iter=500, random_state=42))


def train_suitability_model(
    data: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate on a stratified holdout, then fit a final model for scenario scoring."""
    if data[TARGET].nunique() != 2:
        raise ValueError("The generated target must contain both outcome classes.")

    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    train_x, test_x, train_y, test_y = train_test_split(
        data[features],
        data[TARGET],
        test_size=0.25,
        random_state=random_state,
        stratify=data[TARGET],
    )
    evaluation_model = _pipeline()
    evaluation_model.fit(train_x, train_y)
    holdout_probability = evaluation_model.predict_proba(test_x)[:, 1]
    baseline = DummyClassifier(strategy="prior")
    baseline.fit(train_x, train_y)
    baseline_probability = baseline.predict_proba(test_x)[:, 1]

    metrics = {
        "roc_auc": float(roc_auc_score(test_y, holdout_probability)),
        "brier": float(brier_score_loss(test_y, holdout_probability)),
        "precision_at_0_5": float(
            precision_score(test_y, holdout_probability >= 0.5, zero_division=0)
        ),
        "recall_at_0_5": float(
            recall_score(test_y, holdout_probability >= 0.5, zero_division=0)
        ),
        "baseline_brier": float(brier_score_loss(test_y, baseline_probability)),
    }

    final_model = _pipeline()
    final_model.fit(data[features], data[TARGET])
    scored = data.copy()
    scored["suitability_probability"] = final_model.predict_proba(data[features])[:, 1]
    return scored, metrics


def apply_contact_safeguards(
    scored: pd.DataFrame, probability_threshold: float = 0.55
) -> pd.DataFrame:
    """Apply consent, opt-out, eligibility, affordability, and score gates in order."""
    if not 0.0 <= probability_threshold <= 1.0:
        raise ValueError("probability_threshold must be between 0 and 1.")

    result = scored.copy()
    eligible = (
        (result["monthly_income"] >= result["min_income"])
        & (result["monthly_surplus"] >= result["min_surplus"])
        & (result["debt_to_income"] <= result["max_dti"])
        & (result["savings_balance"] >= result["min_savings"])
    )
    result["eligible"] = eligible
    result["review_status"] = np.select(
        [
            ~result["consent_granted"],
            result["contact_opt_out"],
            ~eligible,
            result["suitability_probability"] < probability_threshold,
        ],
        [
            "Suppressed: no consent",
            "Suppressed: opted out",
            "Not eligible / affordability",
            "Below review threshold",
        ],
        default="Permitted human review",
    )
    return result
