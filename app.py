"""Interactive consent-aware product-suitability workbench."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.model import (
    apply_contact_safeguards,
    generate_offer_data,
    train_suitability_model,
)

st.set_page_config(
    page_title="Member Product Suitability Intelligence",
    page_icon="P",
    layout="wide",
)
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #07111f; color: #eef5ff; }
    [data-testid="stSidebar"] { background: #0d1b2a; }
    .lab-banner { border: 1px solid #20cddd; border-radius: 16px; padding: 1.1rem 1.4rem;
        background: linear-gradient(115deg, #102235, #0b1524); margin-bottom: 1.2rem; }
    .lab-kicker { color: #20cddd; letter-spacing: .16em; font-size: .72rem; font-weight: 700; }
    div[data-testid="stMetric"] { background: #102235; border: 1px solid #1a5663;
        border-radius: 12px; padding: .8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="lab-banner">
      <div class="lab-kicker">THE PREDICTIVE INTELLIGENCE LAB / PROJECT 04</div>
      <h1>Member Product Suitability &amp; Consent Intelligence</h1>
      <p>Surface a permitted next conversation only after explicit consent
         and suitability gates.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.warning(
    "Synthetic decision-support demonstration. Scores do not recommend, approve, or price "
    "financial products and must not override consent, eligibility, affordability, or human review."
)

with st.sidebar:
    st.header("Scenario controls")
    member_count = st.slider("Synthetic members", 250, 1_200, 500, step=50)
    seed = st.number_input("Random seed", min_value=0, max_value=99_999, value=42)
    threshold = st.slider("Suitability review threshold", 0.20, 0.85, 0.55, step=0.01)

data = generate_offer_data(n_members=member_count, random_state=int(seed))
scored, metrics = train_suitability_model(data, random_state=int(seed))
review = apply_contact_safeguards(scored, probability_threshold=float(threshold))
permitted = review[review["review_status"] == "Permitted human review"]

kpis = st.columns(4)
kpis[0].metric("Holdout ROC-AUC", f"{metrics['roc_auc']:.3f}")
kpis[1].metric("Holdout Brier score", f"{metrics['brier']:.3f}")
kpis[2].metric("Permitted conversations", f"{len(permitted):,}")
kpis[3].metric(
    "Consent coverage",
    f"{data.groupby('member_id')['consent_granted'].first().mean():.1%}",
)

review_tab, explore_tab, workflow_tab = st.tabs(
    ["Offer review", "Data exploration", "Technical workflow"]
)
with review_tab:
    left, right = st.columns(2)
    with left:
        status_counts = (
            review["review_status"]
            .value_counts()
            .rename_axis("status")
            .reset_index(name="offers")
        )
        fig = px.bar(
            status_counts,
            x="status",
            y="offers",
            color="status",
            title="Offer outcomes after consent and suitability gates",
            color_discrete_sequence=["#20cddd", "#f5a742", "#ff8b72", "#8c9bad", "#61d9a5"],
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.histogram(
            review,
            x="suitability_probability",
            color="product_type",
            nbins=24,
            title="Synthetic model score distribution",
            color_discrete_sequence=["#20cddd", "#61d9a5", "#f5a742"],
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    st.subheader("Human-review queue")
    st.dataframe(
        permitted.sort_values("suitability_probability", ascending=False).head(50),
        width="stretch",
        hide_index=True,
    )

with explore_tab:
    st.subheader("Synthetic offer outcomes by product")
    product_summary = data.groupby("product_type", as_index=False).agg(
        offer_examples=("member_id", "size"),
        synthetic_interest_rate=("synthetic_interest", "mean"),
        consent_rate=("consent_granted", "mean"),
    )
    st.dataframe(product_summary, width="stretch", hide_index=True)
    st.dataframe(data.head(50), width="stretch", hide_index=True)

with workflow_tab:
    st.subheader("Model and safeguard sequence")
    st.markdown(
        """
        1. Generate fictional member/product examples and synthetic interest outcomes.
        2. Hold out a stratified test set; fit a scaled logistic-regression model on training rows.
        3. Compare ROC-AUC and Brier score with a prior-probability baseline.
        4. Refit the model for scenario scoring, then apply consent, opt-out, eligibility,
           affordability, and review-threshold gates in that order.
        5. Present only permitted candidates for human review; preserve every suppression reason.
        """
    )
    st.info(
        f"Holdout baseline Brier score: {metrics['baseline_brier']:.3f}. Consent and opt-out "
        "fields are never model features. The acceptance target is simulated, not observed."
    )

st.subheader("Download synthetic analysis")
left, right = st.columns(2)
left.download_button(
    "Download synthetic offer data",
    data=data.to_csv(index=False).encode("utf-8"),
    file_name="synthetic_member_offer_data.csv",
    mime="text/csv",
)
right.download_button(
    "Download gated review results",
    data=review.to_csv(index=False).encode("utf-8"),
    file_name="consent_gated_offer_review.csv",
    mime="text/csv",
)
st.caption("All members, offers, consent flags, eligibility rules, and outcomes are synthetic.")
