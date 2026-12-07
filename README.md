# TradeGuard — Customs Anomaly Detection

**Repository:** [ibadabsar/TradeGuard-Customs-Anomaly-Detection](https://github.com/ibadabsar/TradeGuard-Customs-Anomaly-Detection)

An academic anomaly detection prototype for synthetic import declarations. It flags unusual behaviour for review **before customs assessment**, not confirmed fraud. The existing V5 fine-tuned pre-assessment models are retained; the dashboard now has exactly three analytical Trade Patterns charts.

## Problem and objectives
Customs officers have limited investigation capacity. TradeGuard ranks unusual declarations using declared prices, quantities, tax rates, trading relationships and historical behaviour. The objectives are to build a reproducible data-to-dashboard pipeline, compare Isolation Forest and Local Outlier Factor (LOF), and provide understandable diagnostic indicators.

## Dataset and preparation
The supplied synthetic dataset contains 100,000 base import records with a configured 70:30 normal/anomaly ratio, 41 source fields and eight injected anomaly categories: price, HS, quantity, route, description, importer, agent and tax. The cleaned cohort contains 99,103 rows. The synthetic labels are stored separately in `data/raw/ground_truth.csv`; no real customs records are used. See `data/data_dictionary.csv` and `data/reference/`. Identifiers are preserved as strings, duplicates and conflicts are excluded, dates are parsed, and arithmetic and schema checks are applied. The inherited source-data cleaning also checks assessment arithmetic; this is a cohort-selection limitation of the supplied V5 benchmark, not a live scoring requirement. Source assessment fields are retained only for dataset provenance and integrity checks, not model features or trade-pattern charts. New Excel uploads require declared fields only.

## Methodology and process
1. Generate synthetic data and labels (`01_Generation.ipynb`).
2. Clean and validate records (`02_Cleaning.ipynb`).
3. Explore training distributions, missingness, Pearson/Spearman correlation, IQR, Z-scores, categorical profiles, PCA and mutual information (`03_EDA.ipynb`).
4. Split chronologically by date, approximately 70% training, 15% validation and 15% test. Engineer log price/quantity/value, tax rate, HS-relative robust deviations, route frequency, entity history and 7/30/90-day filing counts. Historical counts exclude the current day; static benchmarks are fitted on training data (`04_Features.ipynb`).
5. Train Isolation Forest (random isolation trees) and LOF (local density comparison with novelty scoring). Impute missing values and robust-scale features using training data. Compare baseline configurations (`05_Models.ipynb`).
6. Study training class imbalance with a fixed test population (`06_Experiments.ipynb`).
7. Fine-tune using training-label-assisted decision-tree feature ranking, full/15/8-feature subsets, mixed and normal-only training, and validation threshold selection. Prefer configurations meeting 70% precision and recall on validation, otherwise maximize F1. The tree is a selector, not the deployed detector. This is label-assisted model selection, not a fully label-free experiment (`fine_tune.py`, `07_Tuning_Results.ipynb`).
8. Save tuned models, thresholds and held-out predictions. Dashboard uses these artifacts, not the baseline notebook models. Diagnostic features compare scaled deviations with training medians; they are not SHAP or causal explanations.

## Results (supplied tuned models)
<!-- RESULTS_START -->
| Model | Precision | Recall | F1 | Average precision | ROC-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 69.50% | 70.72% | 70.11% | 81.58% | 84.56% | 9106 | 1375 | 1297 | 3133 |
| LOF | 72.86% | 70.90% | 71.87% | 80.84% | 85.41% | 9311 | 1170 | 1289 | 3141 |

Current evaluation cohort: 4,430 injected anomalies / 14,911 declarations (29.71%).
<!-- RESULTS_END -->
Precision is correct alerts / all alerts; recall is recovered injected anomalies / all injected anomalies. F1 is their harmonic mean. Average precision summarizes precision-recall ranking; ROC-AUC measures ranking across classes. The supplied test cohort has 4,430 injected anomalies among 14,911 declarations (29.71%). This is not comparable to the earlier 2% scenario without a controlled experiment. The 70:30 ratio is a synthetic experiment setting, not an estimate of customs fraud prevalence. LOF has higher F1 and fewer false positives on this cohort; Isolation Forest has higher average precision. Scores and percentiles are not fraud probabilities.

## Dashboard
- Overview: held-out declaration counts, review rate and monthly trends.
- Investigate declarations: ranked alerts, diagnostic indicators and Excel export.
- Trade patterns: exactly three interactive Plotly charts. PCT price vs quantity with comparable currency/UOM and training median/IQR; trader value over time with training median/IQR and hover details for quantity, value deviation and new ports; collectorate flag rates in earlier vs recent held-out periods, with counts and minimum 30 records per period. The collectorate chart describes model flags, not collectorate misconduct. Training benchmark bands are descriptive, not decision thresholds.
- Model performance: tuned pre-assessment precision, recall, F1, average precision, ROC-AUC and confusion counts.
- Upload & score: declared-data Excel template, validation, scoring and export. USD and KG/PCS only; unique IDs and dates later than the saved history. `anomaly_test.xlsx` contains a sample and synthetic expected labels.

## Run in Windows PowerShell
```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run dashboard/app.py
```
Saved models are included. To regenerate data, notebooks and models, run `python main.py` first. Rebuilding overwrites results and can change the selected configuration because the random sampling sequence now contains only pre-assessment trials. Executed notebook outputs are saved separately. Only load trusted joblib/pickle files.

## Team contributions

| Member | Roll number | Responsibility |
|---|---|---|
| Mashal | 26K-8010 | Synthetic data generation, cleaning, preprocessing and EDA |
| Ibad Absar (lead) | 26K-8013 | Isolation Forest, tuning, evaluation, integration and repository documentation |
| Laiba | 26K-8006 | Local Outlier Factor, tuning, evaluation and dashboard |

## Repository and submission
`data/` contains source, labels, reference and processed data; `notebooks/` contains the analytical workflow; `src/` and `dashboard/` contain Python modules; `results/` contains tuned models, trials and predictions; `tests/` contains automated checks. This README is the project report. Each team member must submit a separate contribution document named by their roll number, describing their actual contribution, learning, challenges and the final GitHub link. Individual documents are submitted separately; verify personal claims before submission.

The team lead maintains the repository linked above. See [UPLOAD_TO_GITHUB.md](UPLOAD_TO_GITHUB.md) for publishing instructions. Individual contribution documents are submitted separately and are not part of this repository package. Only synthetic data is included.

## Limitations and future work
Synthetic injection rules may create easy shortcuts; the 30% anomaly prevalence inflates precision relative to rare-anomaly settings. Validate on a separate low-prevalence test set, check leakage and cohort selection, and seek authorized real-world outcomes before operational use. Collectorate assignment is synthetic and is not evidence about real collectorates. The dashboard chart functions and upload scoring were smoke-tested, but Streamlit browser runtime and a complete notebook rebuild were not verified in the V6 environment.

## References
- Liu, Ting & Zhou (2008), Isolation Forest: https://doi.org/10.1109/ICDM.2008.17
- Breunig et al. (2000), LOF: https://doi.org/10.1145/342009.335388
- Pedregosa et al. (2011), Scikit-learn: https://jmlr.org/papers/v12/pedregosa11a.html
- https://scikit-learn.org/stable/ — model and evaluation documentation
- https://pandas.pydata.org/docs/ — data processing
- https://docs.streamlit.io/ — dashboard
- https://plotly.com/python/ — visualization
- Dataset source: original synthetic generator included in this repository; no external transaction dataset used.
