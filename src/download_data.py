"""Download the HMDA Loan Application Register subset used in this project.

Source: FFIEC HMDA Data Browser API (public, U.S. government data).
Docs:   https://ffiec.cfpb.gov/documentation/api/data-browser/

Run from the project root:
    python -m src.download_data
"""
import sys

import requests

from src.config import ACTIONS, DATA_RAW, RAW_FILE, STATE, YEAR

API_URL = "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv"


def download(force: bool = False) -> None:
    if RAW_FILE.exists() and not force:
        print(f"Already present: {RAW_FILE}  (use --force to re-download)")
        return

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    params = {
        "states": STATE,
        "years": YEAR,
        "actions_taken": ",".join(str(a) for a in ACTIONS),
    }
    print(f"Requesting HMDA {STATE} {YEAR}, actions {params['actions_taken']} ...")
    with requests.get(API_URL, params=params, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(RAW_FILE, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)

    size_mb = RAW_FILE.stat().st_size / 1e6
    print(f"Saved {RAW_FILE} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    download(force="--force" in sys.argv)
