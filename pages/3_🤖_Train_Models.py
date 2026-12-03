import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_curve

from src.config import RANDOM_STATE
from src.evaluation import best_f1_threshold, metrics_at
from src.models import MODEL_NAMES, make_pipeline
from src.preprocessing import FEATURES, TARGET
from src.app_utils import get_results, get_splits, page_header

page_header("🤖 Train Models", "Train a model live with your own hyperparameters and preprocessing choices")
train, val, _ = get_splits()
res = get_results()

with st.sidebar:
    st.header("1 · Algorithm")
    name = st.selectbox("Model", MODEL_NAMES, index=2)
    st.header("2 · Hyperparameters")
    tuned = res["best_params"][name]
    if name == "Logistic Regression":
        params = {"C": st.select_slider("C (inverse regularisation)", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
                                        value=10.0),
                  "penalty": st.radio("Penalty", ["l2", "l1"], horizontal=True)}
    elif name == "Random Forest":
        params = {"n_estimators": st.slider("n_estimators", 50, 400, 150, 50),
                  "max_depth": st.select_slider("max_depth", [4, 8, 12, 16, 20, None], value=16),
                  "min_samples_leaf": st.slider("min_samples_leaf", 1, 50, 6),
                  "max_features": st.select_slider("max_features", ["sqrt", 0.3, 0.5], value=0.3)}
    else:
        params = {"learning_rate": st.select_slider("learning_rate", [0.01, 0.02, 0.05, 0.1, 0.2, 0.3], value=0.05),
                  "max_iter": st.slider("max_iter (trees)", 50, 600, 250, 50),
                  "max_leaf_nodes": st.slider("max_leaf_nodes", 7, 63, 31),
                  "min_samples_leaf": st.slider("min_samples_leaf", 5, 100, 20),
                  "l2_regularization": st.slider("l2_regularization", 0.0, 2.0, 0.4, 0.1)}
    st.caption(f"Tuned values from the notebook: `{tuned}`")
    st.header("3 · Preprocessing")
    prep_opts = {"num_impute": st.selectbox("Numeric imputation", ["median", "mean"]),
                 "scaler": st.selectbox("Scaler", ["standard", "robust", "minmax", "none"]),
                 "add_indicator": st.checkbox("Add missing-value indicators", True)}
    st.header("4 · Data")
    n_rows = st.slider("Training rows (sample)", 2000, len(train), min(15000, len(train)), 1000,
                       help="Smaller samples train faster on the hosted app")
    go_btn = st.button("🚀 Train model", type="primary", use_container_width=True)

if "runs" not in st.session_state:
    st.session_state.runs = []

if go_btn:
    tr = train.sample(n_rows, random_state=RANDOM_STATE) if n_rows < len(train) else train
    with st.spinner(f"Training {name} on {len(tr):,} rows…"):
        t0 = time.time()
        model = make_pipeline(name, prep_opts, **params).fit(tr[FEATURES], tr[TARGET])
        secs = time.time() - t0
    p = model.predict_proba(val[FEATURES])[:, 1]
    thr = best_f1_threshold(val[TARGET], p)
    m = metrics_at(val[TARGET], p, thr)
    st.session_state.runs.append({"Model": name, "Rows": len(tr), "Train time (s)": round(secs, 1),
                                  "Preprocessing": f"{prep_opts['num_impute']}/{prep_opts['scaler']}",
                                  "Params": str(params), **m})
    st.session_state.last = (name, p, thr, m)

if "last" in st.session_state:
    name_l, p, thr, m = st.session_state.last
    st.subheader(f"Validation results – {name_l}")
    cols = st.columns(6)
    for c, k in zip(cols, ["ROC-AUC", "PR-AUC", "Recall (TPR)", "Precision", "F1", "Specificity (TNR)"]):
        c.metric(k, f"{m[k]:.3f}")
    ref = res["validation"][name_l]
    st.caption(f"Tuned {name_l} from the notebook (full training set): ROC-AUC {ref['ROC-AUC']:.3f}, "
               f"PR-AUC {ref['PR-AUC']:.3f}, F1 {ref['F1']:.3f}. Threshold for your model: {thr:.2f} (best F1 on validation).")

    l, r = st.columns(2)
    fpr, tpr, _ = roc_curve(val[TARGET], p)
    fig = go.Figure([go.Scatter(x=fpr, y=tpr, name="ROC", line=dict(color="#C44E52")),
                     go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(dash="dash", color="grey"))])
    fig.update_layout(title=f"ROC curve (AUC = {m['ROC-AUC']:.3f})", xaxis_title="False positive rate",
                      yaxis_title="True positive rate")
    l.plotly_chart(fig, use_container_width=True)
    cm = confusion_matrix(val[TARGET], (p >= thr).astype(int))
    r.plotly_chart(px.imshow(cm, text_auto=",", x=["Pred. originated", "Pred. denied"],
                             y=["Originated", "Denied"], color_continuous_scale="Blues",
                             title=f"Confusion matrix (threshold {thr:.2f})"), use_container_width=True)

if st.session_state.runs:
    st.subheader("Your runs this session")
    runs = pd.DataFrame(st.session_state.runs)
    st.dataframe(runs[["Model", "Rows", "Train time (s)", "Preprocessing", "ROC-AUC", "PR-AUC", "F1",
                       "Recall (TPR)", "Precision", "Params"]].style.format(
        {c: "{:.3f}" for c in ["ROC-AUC", "PR-AUC", "F1", "Recall (TPR)", "Precision"]}),
        use_container_width=True)
    if st.button("Clear runs"):
        st.session_state.runs = []
        st.session_state.pop("last", None)
        st.rerun()
else:
    st.info("Choose settings in the sidebar and press **Train model**. Results are measured on the validation set; "
            "the test set is reserved for the final evaluation dashboard.")
