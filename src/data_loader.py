"""Load the raw HMDA file into a pandas DataFrame."""
import pandas as pd

from src.config import RAW_FILE

# HMDA uses text codes such as "Exempt" or "NA" inside numeric columns;
# we keep them as missing values and deal with them during preparation.
NA_VALUES = ["NA", "Exempt", "", " "]


def load_raw(path=RAW_FILE) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.download_data` first."
        )
    return pd.read_csv(path, na_values=NA_VALUES, low_memory=False)


if __name__ == "__main__":
    df = load_raw()
    print(df.shape)
    print(df["action_taken"].value_counts())
