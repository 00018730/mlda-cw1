import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import labels
from src.app_utils import get_model, get_raw, get_results, page_header
from src.preprocessing import FEATURES, PROTECTED_COLS, engineer

page_header("🔮 Predict", "Score a new mortgage application with the final model")
raw, model, res = get_raw(), get_model(), get_results()
THRESH = res["thresholds"][res["final_model"]]

COUNTIES = {33001: "Belknap", 33003: "Carroll", 33005: "Cheshire", 33007: "Coos", 33009: "Grafton",
            33011: "Hillsborough", 33013: "Merrimack", 33015: "Rockingham", 33017: "Strafford", 33019: "Sullivan"}


def dti_to_hmda(v: int) -> str:
    """Convert a DTI percentage into HMDA's reporting format."""
    if v < 20: return "<20%"
    if v < 30: return "20%-<30%"
    if v < 36: return "30%-<36%"
    if v < 50: return str(v)
    if v <= 60: return "50%-60%"
    return ">60%"


def build_row(a: dict) -> pd.DataFrame:
    """Turn form inputs into a raw HMDA-style record, then apply the same feature engineering as training."""
    tract = raw[raw["county_code"] == a["county"]][[
        "tract_to_msa_income_percentage", "tract_median_age_of_housing_units",
        "tract_population", "ffiec_msa_md_median_family_income"]].median()
    rec = {
        "loan_amount": a["loan_amount"], "income": a["income"] / 1000, "property_value": a["property_value"],
        "loan_to_value_ratio": 100 * a["loan_amount"] / a["property_value"],
        "debt_to_income_ratio": dti_to_hmda(a["dti"]), "loan_term": a["term"] * 12,
        "co-applicant_age": "35-44" if a["coapp"] else "9999",
        "preapproval": 1 if a["preapproval"] else 2,
        "open-end_line_of_credit": 1 if a["open_end"] else 2,
        "business_or_commercial_purpose": 2, "conforming_loan_limit": "C", "construction_method": 1,
        "aus-1": a["aus"], "loan_type": a["loan_type"], "loan_purpose": a["purpose"],
        "lien_status": a["lien"], "occupancy_type": a["occupancy"], "submission_of_application": 1,
        "county_code": a["county"], "denied": 0, **tract.to_dict(),
        **{c: np.nan for c in PROTECTED_COLS},
    }
    return engineer(pd.DataFrame([rec]))[FEATURES]


inv = lambda d: {v: k for k, v in d.items()}
with st.form("app"):
    st.subheader("Application details")
    c1, c2, c3 = st.columns(3)
    loan_amount = c1.number_input("Loan amount ($)", 5_000, 3_000_000, 300_000, 5_000)
    property_value = c1.number_input("Property value ($)", 10_000, 5_000_000, 450_000, 5_000)
    income = c1.number_input("Annual income ($)", 5_000, 2_000_000, 110_000, 1_000)
    dti = c2.slider("Debt-to-income ratio (%)", 5, 80, 38)
    term = c2.select_slider("Loan term (years)", [5, 10, 15, 20, 25, 30, 40], value=30)
    county = c2.selectbox("County", list(COUNTIES), index=5, format_func=COUNTIES.get)
    purpose = c3.selectbox("Loan purpose", list(labels.LOAN_PURPOSE.values()))
    loan_type = c3.selectbox("Loan type", list(labels.LOAN_TYPE.values()))
    lien = c3.selectbox("Lien", list(labels.LIEN_STATUS.values()))
    c4, c5 = st.columns(2)
    occupancy = c4.selectbox("Occupancy", list(labels.OCCUPANCY.values()))
    aus = c4.selectbox("Automated underwriting system",
                       [labels.AUS[k] for k in [1, 2, 3, 6, 7, 5]])
    coapp = c5.checkbox("Has a co-applicant", True)
    preapproval = c5.checkbox("Preapproval requested")
    open_end = c5.checkbox("Open-end line of credit (HELOC)")
    submitted = st.form_submit_button("Score application", type="primary")

inputs = dict(loan_amount=loan_amount, property_value=property_value, income=income, dti=dti, term=term,
              county=county, purpose=inv(labels.LOAN_PURPOSE)[purpose], loan_type=inv(labels.LOAN_TYPE)[loan_type],
              lien=inv(labels.LIEN_STATUS)[lien], occupancy=inv(labels.OCCUPANCY)[occupancy],
              aus=inv(labels.AUS)[aus], coapp=coapp, preapproval=preapproval, open_end=open_end)

if submitted or "scored" in st.session_state:
    st.session_state.scored = True
    X = build_row(inputs)
    p = float(model.predict_proba(X)[:, 1][0])
    flag = p >= THRESH

    l, r = st.columns([1, 1.3])
    with l:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, number={"suffix": "%"},
            title={"text": "Probability of denial"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#C44E52" if flag else "#4C72B0"},
                   "threshold": {"line": {"color": "black", "width": 3}, "value": THRESH * 100}}))
        gauge.update_layout(height=280, margin=dict(t=60, b=0))
        st.plotly_chart(gauge, use_container_width=True)
        if flag:
            st.error(f"**High risk of denial**: above the {THRESH:.0%} decision threshold. "
                     "Recommend early underwriter review.")
        else:
            st.success(f"**Likely to be approved**: below the {THRESH:.0%} decision threshold.")
        st.caption(f"LTV {100 * loan_amount / property_value:.0f}% · loan-to-income {loan_amount / income:.1f}×")

    with r:
        st.markdown("**What-if: how does debt-to-income change the risk?**")
        grid = list(range(10, 81, 2))
        probs = [float(model.predict_proba(build_row({**inputs, "dti": d}))[:, 1][0]) for d in grid]
        fig = go.Figure(go.Scatter(x=grid, y=probs, mode="lines", line=dict(color="#C44E52", width=3)))
        fig.add_hline(THRESH, line_dash="dash", annotation_text="threshold")
        fig.add_vline(dti, line_dash="dot", annotation_text="this application")
        fig.update_layout(xaxis_title="Debt-to-income (%)", yaxis_title="P(denied)", yaxis_tickformat=".0%",
                          height=320, margin=dict(t=20))
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Model input features (after engineering)"):
        st.dataframe(X.T.rename(columns={0: "value"}).astype(str), use_container_width=True)
    st.caption("Decision support only: the model is a triage tool and must not replace a human credit decision. "
               "Protected characteristics are not used as inputs.")
