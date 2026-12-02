# Mortgage Approval Prediction – HMDA (New Hampshire, 2024)

Machine Learning and Data Analytics (6COSC017C) – Coursework 1.

End-to-end ML project predicting whether a mortgage application is **approved (originated)** or **denied**, using public Home Mortgage Disclosure Act (HMDA) data.

## Dataset
- **Source:** FFIEC HMDA Data Browser – https://ffiec.cfpb.gov/data-browser/
- **Subset:** New Hampshire, 2024, action taken = 1 (originated) or 3 (denied)
- **Licence:** U.S. government public data, modified by the CFPB to protect applicant privacy.

## Project structure
```
data/raw/          raw downloaded CSV
data/processed/    cleaned, feature-engineered dataset
notebooks/         main analysis notebook (mlda_cw1.ipynb)
reports/figures/   figures exported by the notebook
src/               reusable Python modules
```

## Setup (Windows, PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.download_data
jupyter notebook notebooks/mlda_cw1.ipynb
```

## Status
- [x] Phase 1 – project setup and data acquisition
- [x] Phase 2 – exploratory data analysis
- [x] Phase 3 – data preparation
- [ ] Phase 4 – model training and evaluation
- [ ] Phase 5 – Streamlit app
- [ ] Phase 6 – reproducibility and deployment
