import io
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from src import preprocessing as prep
from src.app_utils import get_features, get_raw, get_splits, page_header

page_header("🧹 Preprocessing", "How the raw data become model-ready features, and the effect of alternative choices")
raw, feats = get_raw(), get_features()
train, val, test = get_splits()

st.subheader("1 · Columns removed before modelling")
c1, c2, c3 = st.columns(3)
c1.markdown("**Leakage (post-decision)**\n\n" + "\n".join(f"- `{c}`" for c in prep.LEAKAGE_COLS))
c2.markdown("**Protected (audit only)**\n\n" + "\n".join(f"- `{c}`" for c in prep.PROTECTED_COLS))
c3.markdown("**Proxy for race**\n\n" + "\n".join(f"- `{c}`" for c in prep.PROXY_COLS)
            + "\n\n**Lender ID** `lei`: excluded so the model learns applicant risk, not lender behaviour.")

st.subheader("2 · Cleaning log")
buf = io.StringIO()
with redirect_stdout(buf):
    prep.clean(raw.drop(columns="denied"))
st.code(buf.getvalue())
err = pd.DataFrame({
    "Correction": ["Income ≤ 0 → missing", "LTV > 150% → missing", "Loan term < 12 months → missing",
                   "Zero census-tract values → missing", "Age code 8888 → missing"],
    "Rows affected": [int((raw["income"] <= 0).sum()), int((raw["loan_to_value_ratio"] > 150).sum()),
                      int((raw["loan_term"] < 12).sum()), int((raw["tract_population"] == 0).sum()),
                      int((raw["applicant_age"] == "8888").sum())],
})
st.dataframe(err, hide_index=True)

st.subheader("3 · Engineered features")
st.dataframe(feats[prep.FEATURES].head(20), use_container_width=True, height=280)
st.caption(f"{len(prep.FEATURES)} features: {len(prep.NUMERIC_FEATURES)} numeric, "
           f"{len(prep.BINARY_FEATURES)} binary, {len(prep.CATEGORICAL_FEATURES)} categorical")

st.subheader("4 · Try alternative imputation and scaling")
st.write("The pipeline is fitted on the **training split only**. Compare how each choice transforms a feature.")
a, b, c = st.columns(3)
feat = a.selectbox("Numeric feature", prep.NUMERIC_FEATURES, index=1)
imp = b.selectbox("Imputation", ["median", "mean", "most_frequent"])
scl = c.selectbox("Scaler", ["standard", "robust", "minmax", "none"])

x_tr = train[[feat]]
imputer = SimpleImputer(strategy=imp).fit(x_tr)
x_imp = imputer.transform(x_tr)
scaler = {"standard": StandardScaler(), "robust": RobustScaler(), "minmax": MinMaxScaler()}.get(scl)
x_out = scaler.fit_transform(x_imp) if scaler is not None else x_imp

m1, m2, m3 = st.columns(3)
m1.metric("Missing in train", f"{x_tr[feat].isna().sum():,}")
m2.metric(f"Fill value ({imp})", f"{imputer.statistics_[0]:.3f}")
m3.metric("Output mean / sd", f"{x_out.mean():.2f} / {x_out.std():.2f}")
cmp = pd.DataFrame({"before": x_tr[feat].values, "after": x_out.ravel()})
l, r = st.columns(2)
l.plotly_chart(px.histogram(cmp, x="before", nbins=60, title="Before (raw engineered values)"),
               use_container_width=True)
r.plotly_chart(px.histogram(cmp, x="after", nbins=60, title=f"After {imp} imputation + {scl} scaling",
                            color_discrete_sequence=["#55A868"]), use_container_width=True)
st.info("**Why median + standard scaling by default:** the median is robust to the right skew seen in EDA; "
        "standardisation puts all numeric features on one scale so Logistic Regression's penalty treats "
        "them equally. Tree models are scale-invariant, so scaling does not hurt them. "
        "Mean imputation creates a spike that is pulled by outliers; robust scaling (median/IQR) is a valid "
        "alternative when outliers remain.")

st.subheader("5 · Stratified train / validation / test split")
sp = pd.DataFrame({"rows": [len(train), len(val), len(test)],
                   "denial rate": [train.denied.mean(), val.denied.mean(), test.denied.mean()]},
                  index=["train (70%)", "validation (15%)", "test (15%)"])
st.dataframe(sp.style.format({"rows": "{:,}", "denial rate": "{:.2%}"}))
