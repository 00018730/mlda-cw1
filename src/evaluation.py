"""Evaluation metrics shared by the notebook and the app."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)


def metrics_at(y_true, proba, threshold=0.5) -> dict:
    """All metrics for the positive class (1 = denied) at a given probability threshold."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "Recall (TPR)": recall_score(y_true, pred, zero_division=0),
        "Specificity (TNR)": tn / (tn + fp) if (tn + fp) else np.nan,
        "Precision": precision_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "Balanced accuracy": balanced_accuracy_score(y_true, pred),
        "Accuracy": accuracy_score(y_true, pred),
        "Threshold": threshold,
    }


def best_f1_threshold(y_true, proba) -> float:
    """Threshold that maximises F1 – chosen on the validation set, never on test."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])
