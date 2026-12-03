"""Cleaning, feature engineering and the scikit-learn preprocessing pipeline.

The same functions are used by the notebook and the Streamlit app, so both
always apply identical transformations.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

from src.config import RANDOM_STATE

# --------------------------------------------------------------------------
# Column groups
# --------------------------------------------------------------------------
# Recorded only AFTER the credit decision -> would leak the answer.
LEAKAGE_COLS = [
    "interest_rate", "rate_spread", "total_loan_costs", "origination_charges",
    "discount_points", "lender_credits", "total_points_and_fees", "intro_rate_period",
    "prepayment_penalty_term", "purchaser_type", "hoepa_status",
    "denial_reason-1", "denial_reason-2", "denial_reason-3", "denial_reason-4",
    "action_taken",
]
# Protected characteristics: never used as model inputs (fair-lending law),
# kept aside only for the fairness audit.
PROTECTED_COLS = ["derived_race", "derived_ethnicity", "derived_sex", "applicant_age"]
# Tract minority share is a geographic proxy for race (redlining risk).
PROXY_COLS = ["tract_minority_population_percent"]

DTI_MIDPOINTS = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}
EXEMPT_CODE = 1111

NUMERIC_FEATURES = [
    "log_loan_amount", "log_income", "log_property_value", "loan_to_value_ratio",
    "dti", "log_loan_to_income", "income_to_area_median", "loan_term",
    "tract_to_msa_income_percentage", "tract_median_age_of_housing_units",
    "tract_population",
]
BINARY_FEATURES = [
    "dti_missing", "has_coapplicant", "preapproval_requested", "open_end_credit",
    "business_purpose", "non_conforming", "manufactured_home", "aus_used",
]
CATEGORICAL_FEATURES = [
    "loan_type", "loan_purpose", "lien_status", "occupancy_type", "aus",
    "submission_of_application", "county",
]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
TARGET = "denied"


# --------------------------------------------------------------------------
# Step 1 – cleaning
# --------------------------------------------------------------------------
def clean(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Remove duplicates, out-of-scope rows and impossible values."""
    log = {}
    out = df.copy()
    log["start"] = len(out)

    out = out.drop_duplicates()
    log["after removing duplicates"] = len(out)

    # Instance selection: keep consumer 1-4 unit housing (multifamily loans are commercial
    # products with different underwriting) and drop reverse mortgages.
    out = out[out["total_units"].isin(["1", "2", "3", "4"])]
    out = out[out["reverse_mortgage"] != 1]
    log["after instance selection (1-4 units, no reverse mortgages)"] = len(out)

    # Target
    out[TARGET] = (out["action_taken"] == 3).astype(int)

    # Impossible / placeholder values -> missing (imputed later inside the pipeline)
    out.loc[out["income"] <= 0, "income"] = np.nan
    out.loc[out["loan_to_value_ratio"] > 150, "loan_to_value_ratio"] = np.nan
    out.loc[out["loan_term"] < 12, "loan_term"] = np.nan
    for c in ["tract_population", "ffiec_msa_md_median_family_income",
              "tract_to_msa_income_percentage", "tract_median_age_of_housing_units"]:
        out.loc[out[c] == 0, c] = np.nan
    out["applicant_age"] = out["applicant_age"].replace("8888", np.nan)

    if verbose:
        for k, v in log.items():
            print(f"{k:60s} {v:>7,}")
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# Step 2 – feature engineering
# --------------------------------------------------------------------------
def _dti_to_number(v):
    if pd.isna(v):
        return np.nan
    if v in DTI_MIDPOINTS:
        return DTI_MIDPOINTS[v]
    try:
        return float(v)  # exact values 36..49 are reported individually
    except ValueError:
        return np.nan


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Create model features from cleaned HMDA columns."""
    out = pd.DataFrame(index=df.index)

    # Skewed monetary amounts -> log scale
    out["log_loan_amount"] = np.log1p(df["loan_amount"])
    out["log_income"] = np.log1p(df["income"])                # income is in $000s
    out["log_property_value"] = np.log1p(df["property_value"])
    out["loan_to_value_ratio"] = df["loan_to_value_ratio"]

    # Debt-to-income: text buckets -> ordinal number + missing flag
    out["dti"] = df["debt_to_income_ratio"].map(_dti_to_number)
    out["dti_missing"] = out["dti"].isna().astype(int)

    # Affordability ratios
    out["log_loan_to_income"] = np.log1p(df["loan_amount"] / (df["income"] * 1000))
    # Winsorised at 10x the area median: a handful of very high earners would otherwise dominate the scale
    out["income_to_area_median"] = ((df["income"] * 1000) / df["ffiec_msa_md_median_family_income"]).clip(upper=10)

    out["loan_term"] = df["loan_term"]
    for c in ["tract_to_msa_income_percentage", "tract_median_age_of_housing_units", "tract_population"]:
        out[c] = df[c]

    # Binary flags (HMDA uses 1 = yes, 2 = no)
    out["has_coapplicant"] = (df["co-applicant_age"] != "9999").astype(int)
    out["preapproval_requested"] = (df["preapproval"] == 1).astype(int)
    out["open_end_credit"] = (df["open-end_line_of_credit"] == 1).astype(int)
    out["business_purpose"] = (df["business_or_commercial_purpose"] == 1).astype(int)
    out["non_conforming"] = (df["conforming_loan_limit"] == "NC").astype(int)
    out["manufactured_home"] = (df["construction_method"] == 2).astype(int)
    out["aus_used"] = (~df["aus-1"].isin([6, EXEMPT_CODE])).astype(int)

    # Categorical codes, kept as strings so they are one-hot encoded
    out["loan_type"] = df["loan_type"].astype(str)
    out["loan_purpose"] = df["loan_purpose"].astype(str)
    out["lien_status"] = df["lien_status"].astype(str)
    out["occupancy_type"] = df["occupancy_type"].astype(str)
    out["aus"] = df["aus-1"].astype(str)
    out["submission_of_application"] = df["submission_of_application"].astype(str)
    out["county"] = df["county_code"].astype("Int64").astype(str).replace("<NA>", np.nan)

    out[TARGET] = df[TARGET].values
    for c in PROTECTED_COLS:  # carried along for the fairness audit only
        out[c] = df[c].values
    return out


# --------------------------------------------------------------------------
# Step 3 – split and preprocessing pipeline
# --------------------------------------------------------------------------
def split(data: pd.DataFrame, test_size=0.15, val_size=0.15):
    """Stratified train / validation / test split (70 / 15 / 15)."""
    train_val, test = train_test_split(
        data, test_size=test_size, stratify=data[TARGET], random_state=RANDOM_STATE)
    rel_val = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=rel_val, stratify=train_val[TARGET], random_state=RANDOM_STATE)
    return train, val, test


def build_preprocessor(num_impute: str = "median", scaler: str = "standard",
                       add_indicator: bool = True, min_frequency: int = 30) -> ColumnTransformer:
    """Imputation, scaling and encoding. Fitted on training data only.

    The options exist so the Streamlit app can demonstrate alternative preprocessing choices;
    the defaults are the ones justified in the notebook.
    """
    scalers = {"standard": StandardScaler(), "robust": RobustScaler(),
               "minmax": MinMaxScaler(), "none": "passthrough"}
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy=num_impute, add_indicator=add_indicator)),
        ("scale", scalers[scaler]),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_frequency, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("bin", "passthrough", BINARY_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ], verbose_feature_names_out=False)


def load_features(path=None) -> pd.DataFrame:
    """Read the saved feature file, keeping categorical codes as strings (as in training)."""
    from src.config import DATA_PROCESSED
    path = path or DATA_PROCESSED / "hmda_nh_2024_features.csv"
    return pd.read_csv(path, dtype={c: str for c in CATEGORICAL_FEATURES},
                       float_precision="round_trip", low_memory=False)


def prepare(df_raw: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Full cleaning + feature engineering in one call."""
    return engineer(clean(df_raw, verbose=verbose))
