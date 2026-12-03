"""Cached loaders and small helpers shared by the Streamlit pages."""
import json

import joblib
import pandas as pd
import streamlit as st

from src.config import MODELS_DIR, ROOT
from src.data_loader import load_raw
from src.preprocessing import clean, engineer, load_features, split

POS, NEG = "#C44E52", "#4C72B0"  # denied / originated colours used throughout


@st.cache_data(show_spinner="Loading raw HMDA data…")
def get_raw() -> pd.DataFrame:
    df = load_raw()
    df["denied"] = (df["action_taken"] == 3).astype(int)
    return df


@st.cache_data(show_spinner="Loading prepared features…")
def get_features() -> pd.DataFrame:
    return load_features()


@st.cache_data
def get_splits():
    return split(get_features())


@st.cache_resource(show_spinner="Loading final model…")
def get_model():
    return joblib.load(MODELS_DIR / "final_model.joblib")


@st.cache_data
def get_results() -> dict:
    return json.loads((ROOT / "reports" / "results.json").read_text())


@st.cache_data
def get_test_predictions() -> pd.DataFrame:
    return pd.read_csv(ROOT / "reports" / "test_predictions.csv")


def page_header(title: str, subtitle: str = ""):
    st.set_page_config(page_title=f"{title} · Mortgage Denial ML", page_icon="🏠", layout="wide")
    st.title(title)
    if subtitle:
        st.caption(subtitle)
