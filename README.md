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
models/            trained final model (Gradient Boosting pipeline)
reports/           results.json, test predictions, figures
src/               reusable Python modules (shared by notebook and app)
Home.py, pages/    multi-page Streamlit app
```

## Live app
**Streamlit Community Cloud:** https://mlda-cw1-00018730.streamlit.app/

## Reproducing the project
All dependency versions are pinned in `requirements.txt` and locked (including transitive dependencies, for Windows, macOS and Linux) in `uv.lock`. Python 3.10–3.13 is supported.

### Option 1 – uv (recommended, uses the lock file)
```bash
pip install uv
uv sync --frozen                         # creates .venv with the exact locked versions
uv run python -m src.download_data       # optional: the dataset is already in data/raw
uv run jupyter notebook notebooks/mlda_cw1.ipynb
uv run streamlit run Home.py             # http://localhost:8501
```

### Option 2 – pip and venv (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook notebooks/mlda_cw1.ipynb
streamlit run Home.py
```

### Option 3 – Docker
```bash
docker build -t mlda-cw1 .
docker run -p 8501:8501 mlda-cw1         # http://localhost:8501
```

Running the notebook top to bottom regenerates the processed dataset, the figures, `models/final_model.joblib` and `reports/results.json` (about 7 minutes on a 2-core machine). All randomness is fixed with `random_state = 42`.

## Streamlit app pages
| Page | Content |
|---|---|
| Home | Business question, key figures, navigation |
| 📊 Explore Data | Filters, summary statistics, distributions, denial rates, correlation matrix, missing values |
| 🧹 Preprocessing | Leakage/protected columns, cleaning log, interactive imputation & scaling comparison, split |
| 🤖 Train Models | Train LR / RF / Gradient Boosting live with chosen hyperparameters and preprocessing |
| 🔮 Predict | Score a new application, with a debt-to-income what-if curve |
| 📈 Evaluation Dashboard | Test-set comparison, ROC/PR curves, threshold explorer, feature importance, fairness audit |

## Results (held-out test set)
| Model | ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| Baseline (majority) | 0.500 | 0.239 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.821 | 0.684 | 0.588 | 0.622 | 0.605 |
| Random Forest | 0.877 | 0.789 | 0.614 | 0.809 | 0.698 |
| **Gradient Boosting (final)** | 0.875 | 0.785 | 0.625 | 0.786 | 0.696 |

## Licence
- **Code:** MIT – see `LICENSE`.
- **Data:** HMDA data are published by the FFIEC/CFPB as U.S. federal government works and are not subject to copyright (17 U.S.C. § 105). Applicant-level fields are modified by the regulator to protect privacy.

## Status
- [x] Phase 1 – project setup and data acquisition
- [x] Phase 2 – exploratory data analysis
- [x] Phase 3 – data preparation
- [x] Phase 4 – model training and evaluation
- [x] Phase 5 – Streamlit app
- [x] Phase 6 – reproducibility (uv.lock, Dockerfile)
