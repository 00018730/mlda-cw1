"""Streamlit entry point: `streamlit run Home.py`."""
import streamlit as st

from src.app_utils import get_features, get_raw, get_results, page_header

page_header("🏠 Mortgage Denial Prediction",
            "HMDA Loan Application Register · New Hampshire · 2024 · Machine Learning & Data Analytics CW1")

raw, feats, res = get_raw(), get_features(), get_results()
test = res["test"][res["final_model"]]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Applications (raw)", f"{len(raw):,}")
c2.metric("After cleaning", f"{len(feats):,}")
c3.metric("Denial rate", f"{feats['denied'].mean():.1%}")
c4.metric(f"Final model ROC-AUC (test)", f"{test['ROC-AUC']:.3f}")

st.markdown(f"""
### Business question
Can a lender predict, **at the moment an application is submitted**, whether it is likely to be **denied**?
An early-warning score lets a bank triage applications, request missing documents sooner and route
borderline cases to senior underwriters.

### How to use this app
| Page | What you can do |
|---|---|
| **📊 Explore Data** | Filter the dataset and explore distributions, denial rates and correlations |
| **🧹 Preprocessing** | See how leakage, errors and missing values are handled, and compare transformation choices |
| **🤖 Train Models** | Choose an algorithm, its hyperparameters and preprocessing options, train it live and compare with the tuned models |
| **🔮 Predict** | Enter an application and get the final model's denial probability, with a what-if analysis |
| **📈 Evaluation Dashboard** | Test-set metrics, ROC/PR curves, an interactive decision threshold, feature importance and a fairness audit |

### Final model
**{res['final_model']}**, tuned with randomised search and 3-fold stratified cross-validation, decision threshold
**{res['thresholds'][res['final_model']]:.2f}** (chosen on the validation set to maximise F1).

*Data: FFIEC Home Mortgage Disclosure Act public data (modified by the CFPB to protect applicant privacy).
Protected attributes (race, ethnicity, sex, age) are **not** used as model inputs.*
""")
