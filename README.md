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

## Setup (Windows, PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.download_data
jupyter notebook notebooks/mlda_cw1.ipynb   # run the analysis
streamlit run Home.py                        # launch the app at http://localhost:8501
```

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

## Status
- [x] Phase 1 – project setup and data acquisition
- [x] Phase 2 – exploratory data analysis
- [x] Phase 3 – data preparation
- [x] Phase 4 – model training and evaluation
- [x] Phase 5 – Streamlit app
- [ ] Phase 6 – reproducibility and deployment
