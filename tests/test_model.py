from src.model import (
    apply_contact_safeguards,
    generate_offer_data,
    train_suitability_model,
)


def test_offer_data_is_reproducible_and_synthetic_targets_are_binary():
    first = generate_offer_data(120, random_state=8)
    second = generate_offer_data(120, random_state=8)
    assert first.equals(second)
    assert set(first["synthetic_interest"].unique()) == {0, 1}
    assert first.groupby("member_id").size().eq(3).all()


def test_contact_safeguards_suppress_disallowed_and_unaffordable_offers():
    data = generate_offer_data(120, random_state=4)
    data["suitability_probability"] = 0.99
    data.loc[data.index[0], "consent_granted"] = False
    data.loc[data.index[1], "contact_opt_out"] = True
    data.loc[data.index[2], "monthly_income"] = 0
    result = apply_contact_safeguards(data, probability_threshold=0.5)
    assert result.loc[data.index[0], "review_status"] == "Suppressed: no consent"
    assert result.loc[data.index[1], "review_status"] == "Suppressed: opted out"
    assert result.loc[data.index[2], "review_status"] == "Not eligible / affordability"


def test_holdout_metrics_are_finite_and_final_model_scores_every_offer():
    data = generate_offer_data(200, random_state=12)
    scored, metrics = train_suitability_model(data, random_state=12)
    assert len(scored) == len(data)
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= metrics["brier"] <= 1
    assert scored["suitability_probability"].between(0, 1).all()
