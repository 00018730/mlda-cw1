"""Model definitions and hyperparameter search spaces."""
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.preprocessing import build_preprocessor

MODEL_NAMES = ["Logistic Regression", "Random Forest", "Gradient Boosting"]


def make_estimator(name: str, **params):
    """Return an untrained classifier. class_weight='balanced' offsets the 24/76 imbalance."""
    if name == "Baseline (majority)":
        return DummyClassifier(strategy="most_frequent")
    if name == "Logistic Regression":
        return LogisticRegression(class_weight="balanced", solver="saga", max_iter=3000,
                                  random_state=RANDOM_STATE, **params)
    if name == "Random Forest":
        return RandomForestClassifier(class_weight="balanced", n_jobs=-1,
                                      random_state=RANDOM_STATE, **params)
    if name == "Gradient Boosting":
        return HistGradientBoostingClassifier(class_weight="balanced",
                                              random_state=RANDOM_STATE, **params)
    raise ValueError(name)


def make_pipeline(name: str, prep_options: dict | None = None, **params) -> Pipeline:
    """Preprocessing + model in one object, so CV never leaks statistics across folds."""
    return Pipeline([("prep", build_preprocessor(**(prep_options or {}))),
                     ("model", make_estimator(name, **params))])


# Search spaces (keys use the pipeline step prefix "model__")
SEARCH_SPACES = {
    "Logistic Regression": {
        "model__C": loguniform(1e-3, 1e2),          # inverse regularisation strength
        "model__penalty": ["l1", "l2"],             # lasso (sparse) vs ridge (shrinkage)
    },
    "Random Forest": {
        "model__n_estimators": randint(150, 450),
        "model__max_depth": [8, 12, 16, 20, None],
        "model__min_samples_leaf": randint(1, 30),
        "model__max_features": ["sqrt", 0.3, 0.5],
    },
    "Gradient Boosting": {
        "model__learning_rate": loguniform(0.02, 0.3),
        "model__max_iter": randint(150, 600),
        "model__max_leaf_nodes": randint(15, 63),
        "model__min_samples_leaf": randint(10, 100),
        "model__l2_regularization": uniform(0, 2),
    },
}
