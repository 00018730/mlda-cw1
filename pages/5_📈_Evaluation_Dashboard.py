import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from src.app_utils import NEG, POS, get_results, get_splits, get_test_predictions, page_header
from src.evaluation import metrics_at

page_header("📈 Evaluation Dashboard", "Held-out test set: never used for training, tuning or model selection")
res, preds = get_results(), get_test_predictions()
_, _, test = get_splits()
final = res["final_model"]
models = [m for m in res["test"] if not m.startswith("Baseline")]
y = preds["y_true"].values

# ---------------- KPI row ----------------
t = res["test"][final]
st.subheader(f"Final model: {final}")
k = st.columns(6)
for c, key in zip(k, ["ROC-AUC", "PR-AUC", "Recall (TPR)", "Specificity (TNR)", "Precision", "F1"]):
    c.metric(key, f"{t[key]:.3f}")

tab1, tab2, tab3, tab4 = st.tabs(["Model comparison", "Threshold explorer", "Feature importance", "Fairness audit"])

with tab1:
    tbl = pd.DataFrame(res["test"]).T
    st.dataframe(tbl.style.format("{:.3f}").highlight_max(axis=0, color="#d4edda",
                                                          subset=[c for c in tbl.columns if c != "Threshold"]),
                 use_container_width=True)
    l, r = st.columns(2)
    roc, pr = go.Figure(), go.Figure()
    for m in models:
        fpr, tpr, _ = roc_curve(y, preds[m]); roc.add_scatter(x=fpr, y=tpr, name=f"{m} ({res['test'][m]['ROC-AUC']:.3f})")
        p, rc, _ = precision_recall_curve(y, preds[m]); pr.add_scatter(x=rc, y=p, name=f"{m} ({res['test'][m]['PR-AUC']:.3f})")
    roc.add_scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(dash="dash", color="grey"))
    pr.add_hline(y.mean(), line_dash="dash", annotation_text="random")
    roc.update_layout(title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate",
                      legend=dict(x=.45, y=.05))
    pr.update_layout(title="Precision-Recall curves", xaxis_title="Recall", yaxis_title="Precision",
                     legend=dict(x=.02, y=.05))
    l.plotly_chart(roc, use_container_width=True); r.plotly_chart(pr, use_container_width=True)
    cv = pd.Series(res["cv_best_roc_auc"], name="Best CV ROC-AUC (train)").to_frame()
    cv["Validation ROC-AUC"] = [res["validation"][m]["ROC-AUC"] for m in cv.index]
    cv["Test ROC-AUC"] = [res["test"][m]["ROC-AUC"] for m in cv.index]
    st.markdown("**Generalisation check**: similar CV, validation and test scores mean no overfitting")
    st.dataframe(cv.style.format("{:.3f}"))

with tab2:
    st.write("Move the threshold to see the trade-off between catching denials (recall) and "
             "wrongly flagging good applicants (false positives).")
    m = st.selectbox("Model", models, index=models.index(final))
    thr = st.slider("Decision threshold", 0.05, 0.95, float(res["thresholds"][m]), 0.01)
    mt = metrics_at(y, preds[m].values, thr)
    c = st.columns(5)
    for col, key in zip(c, ["Recall (TPR)", "Precision", "Specificity (TNR)", "F1", "Balanced accuracy"]):
        col.metric(key, f"{mt[key]:.3f}")
    pred = (preds[m].values >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    l, r = st.columns(2)
    l.plotly_chart(px.imshow([[tn, fp], [fn, tp]], text_auto=",", x=["Pred. originated", "Pred. denied"],
                             y=["Originated", "Denied"], color_continuous_scale="Blues",
                             title="Confusion matrix"), use_container_width=True)
    grid = np.linspace(.05, .95, 91)
    curves = pd.DataFrame([{"threshold": g, **{k: v for k, v in metrics_at(y, preds[m].values, g).items()
                                                if k in ["Recall (TPR)", "Precision", "F1"]}} for g in grid])
    fig = px.line(curves, x="threshold", y=["Recall (TPR)", "Precision", "F1"], title="Metrics vs threshold")
    fig.add_vline(thr, line_dash="dash")
    r.plotly_chart(fig, use_container_width=True)
    st.info(f"At this threshold the model flags **{tp + fp:,}** of {len(y):,} test applications for early review, "
            f"catching **{tp:,}** of {tp + fn:,} eventual denials, with **{fp:,}** creditworthy applicants flagged "
            "unnecessarily (cost = an extra review, not a rejection).")

with tab3:
    imp = pd.Series(res["permutation_importance"]).sort_values()
    fig = px.bar(imp, orientation="h", color_discrete_sequence=["#55A868"],
                 title=f"Permutation importance – {final} (drop in PR-AUC when shuffled)")
    fig.update_layout(showlegend=False, height=650, xaxis_title="Importance", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Debt-to-income dominates, followed by loan purpose, automated underwriting system and LTV, "
               "consistent with standard underwriting practice.")

with tab4:
    m = final
    thr = res["thresholds"][m]
    audit = test[["derived_race", "derived_sex"]].reset_index(drop=True).assign(
        y=y, pred=(preds[m].values >= thr).astype(int))
    attr = st.radio("Attribute", ["derived_race", "derived_sex"], horizontal=True,
                    format_func=lambda s: s.replace("derived_", "").title())
    rows = []
    for g, d in audit.groupby(attr):
        if len(d) < 50: continue
        rows.append({"Group": g, "n": len(d), "Actual denial rate": d.y.mean(), "Predicted denial rate": d.pred.mean(),
                     "False positive rate": d[d.y == 0].pred.mean(), "False negative rate": 1 - d[d.y == 1].pred.mean()})
    ft = pd.DataFrame(rows)
    st.dataframe(ft.style.format({"n": "{:,}", **{c: "{:.1%}" for c in ft.columns[2:]}}), hide_index=True,
                 use_container_width=True)
    long = ft.melt(id_vars="Group", value_vars=["Actual denial rate", "Predicted denial rate", "False positive rate"])
    fig = px.bar(long, x="Group", y="value", color="variable", barmode="group",
                 color_discrete_sequence=[NEG, POS, "#8172B2"], title="Outcomes and errors by group")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="", legend_title="")
    st.plotly_chart(fig, use_container_width=True)
    st.warning("Protected attributes were **not** model inputs; they are used only for this audit. Groups with "
               "fewer than 50 test applications are hidden. HMDA lacks credit scores, so differences cannot be "
               "attributed to bias or creditworthiness without further data.")
