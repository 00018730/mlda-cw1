import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src import labels
from src.app_utils import NEG, POS, get_raw, page_header

page_header("📊 Explore Data", "Interactive exploratory data analysis of the raw HMDA records")
raw = get_raw()

# ---------------- Filters ----------------
with st.sidebar:
    st.header("Filters")
    purposes = st.multiselect("Loan purpose", list(labels.LOAN_PURPOSE.values()),
                              default=list(labels.LOAN_PURPOSE.values()))
    types = st.multiselect("Loan type", list(labels.LOAN_TYPE.values()),
                           default=list(labels.LOAN_TYPE.values()))
    lien = st.radio("Lien", ["All", "First lien", "Subordinate lien"], horizontal=True)

df = raw[raw["loan_purpose"].map(labels.LOAN_PURPOSE).isin(purposes)
         & raw["loan_type"].map(labels.LOAN_TYPE).isin(types)]
if lien != "All":
    df = df[df["lien_status"].map(labels.LIEN_STATUS) == lien]

if df.empty:
    st.warning("No rows match the filters.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Applications", f"{len(df):,}")
k2.metric("Denial rate", f"{df['denied'].mean():.1%}",
          delta=f"{(df['denied'].mean() - raw['denied'].mean()) * 100:+.1f} pp vs all", delta_color="inverse")
k3.metric("Median loan", f"${df['loan_amount'].median():,.0f}")
k4.metric("Median income", f"${df['income'].median() * 1000:,.0f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Overview", "Distributions", "Denial rate by category", "Correlations", "Missing values"])

with tab1:
    st.subheader("Dataset shape and types")
    st.write(f"**{df.shape[0]:,} rows × {df.shape[1]} columns**")
    st.dataframe(df.head(50), use_container_width=True, height=300)
    num = ["loan_amount", "income", "property_value", "loan_to_value_ratio", "loan_term",
           "tract_to_msa_income_percentage", "tract_median_age_of_housing_units"]
    st.subheader("Summary statistics")
    st.dataframe(df[num].agg(["count", "mean", "median", "std", "var", "min", "max", "skew"]).T
                 .style.format("{:,.2f}"), use_container_width=True)

with tab2:
    col = st.selectbox("Variable", ["loan_amount", "income", "property_value", "loan_to_value_ratio",
                                    "loan_term", "tract_to_msa_income_percentage"])
    log = st.toggle("Log scale (log1p)", value=col in ["loan_amount", "income", "property_value"])
    v = df[[col, "denied"]].dropna()
    v = v[v[col] > 0] if log else v
    v = v.assign(value=np.log1p(v[col]) if log else v[col],
                 outcome=v["denied"].map({0: "Originated", 1: "Denied"}))
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.histogram(v, x="value", color="outcome", nbins=60, barmode="overlay",
                                 histnorm="probability density", opacity=.6,
                                 color_discrete_map={"Originated": NEG, "Denied": POS},
                                 title=f"Distribution of {'log ' if log else ''}{col}"),
                    use_container_width=True)
    c2.plotly_chart(px.box(v, x="outcome", y="value", color="outcome", points=False,
                           color_discrete_map={"Originated": NEG, "Denied": POS},
                           title="By outcome"), use_container_width=True)

with tab3:
    def dti_bucket(x):
        if pd.isna(x): return "Missing"
        return x if x in labels.DTI_ORDER else "36-49%"
    cats = {
        "Loan purpose": df["loan_purpose"].map(labels.LOAN_PURPOSE),
        "Loan type": df["loan_type"].map(labels.LOAN_TYPE),
        "Debt-to-income": df["debt_to_income_ratio"].map(dti_bucket),
        "Automated underwriting": df["aus-1"].map(labels.AUS),
        "Occupancy": df["occupancy_type"].map(labels.OCCUPANCY),
        "Lien": df["lien_status"].map(labels.LIEN_STATUS),
    }
    choice = st.selectbox("Category", list(cats))
    g = (pd.DataFrame({"cat": cats[choice], "denied": df["denied"]})
         .groupby("cat")["denied"].agg(rate="mean", n="size").reset_index())
    if choice == "Debt-to-income":
        g["cat"] = pd.Categorical(g["cat"], labels.DTI_ORDER + ["Missing"], ordered=True)
        g = g.sort_values("cat")
    else:
        g = g.sort_values("rate")
    fig = px.bar(g, x="rate", y="cat", orientation="h", text=g["rate"].map("{:.0%}".format),
                 hover_data={"n": ":,"}, color_discrete_sequence=[POS],
                 title=f"Denial rate by {choice.lower()}")
    fig.add_vline(df["denied"].mean(), line_dash="dash", annotation_text="overall")
    fig.update_layout(xaxis_tickformat=".0%", yaxis_title="", xaxis_title="Denial rate")
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    dti_mid = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}
    corr_df = pd.DataFrame({
        "denied": df["denied"],
        "log_loan_amount": np.log1p(df["loan_amount"]),
        "log_income": np.log1p(df["income"].clip(lower=0)),
        "log_property_value": np.log1p(df["property_value"]),
        "ltv": df["loan_to_value_ratio"].clip(upper=150),
        "dti": pd.to_numeric(df["debt_to_income_ratio"].replace(dti_mid), errors="coerce"),
        "loan_term": df["loan_term"],
        "tract_income_pct": df["tract_to_msa_income_percentage"],
        "tract_housing_age": df["tract_median_age_of_housing_units"],
    })
    method = st.radio("Method", ["spearman", "pearson"], horizontal=True,
                      help="Spearman (rank) is robust to the skew in these variables")
    corr = corr_df.corr(method=method)
    st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                              aspect="auto", title=f"{method.title()} correlation matrix"),
                    use_container_width=True)

with tab5:
    miss = df.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0].head(30).reset_index()
    miss.columns = ["column", "share missing"]
    fig = px.bar(miss, x="share missing", y="column", orientation="h", color_discrete_sequence=["#8172B2"],
                 title="Top 30 columns by missing share")
    fig.update_layout(yaxis={"autorange": "reversed"}, xaxis_tickformat=".0%", height=700)
    st.plotly_chart(fig, use_container_width=True)
    st.info("Pricing fields (interest rate, rate spread, loan costs) are missing for **100%** of denied "
            "applications: they are recorded after the decision, so they are excluded from the model "
            "to prevent data leakage.")
