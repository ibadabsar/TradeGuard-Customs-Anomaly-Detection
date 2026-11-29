# TradeGuard V2 — Explainable Customs Risk Intelligence

Research prototype for pre-assessment screening of synthetic import declarations. The final detector is Isolation Forest; auxiliary L1 (lasso), L2 (ridge) logistic regression and a shallow decision tree support feature selection only. A flag is not proof of fraud.

## Run on Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --rows 100000
python -m pytest -q
streamlit run dashboard/app.py
```
Run from the project root. `--rows 10000` is a faster smoke experiment and overwrites outputs. Use Python 3.11 or 3.12 for broad dependency compatibility. Full historical computation may take several minutes.

## Methodology
1. `src/generate.py`: simulate 1,500 potential importer profiles, 500 synthetic commodity codes, 200 potential agents, 1,000 potential suppliers, 730 days, correlated prices, quantities, currencies and tax. Actual observed entity counts depend on sampling. Inject exactly 2% labels across 15 types, with varied severity. Ground truth is separate. Some normal changes are legitimate. Codes and tax rates are fictional, not official tariff data.
2. `src/features.py`: sort chronologically; score all GDs on a day before updating histories. Compute robust median/MAD deviations, smoothed relationship rarity, novelty, Shannon entropy, rolling filing counts, Jensen-Shannon divergence and graph degree proxies. Historical median uses last 180 observations, not 180 days. Minimum five comparable records; missing benchmark features default to zero, with support retained for audit. All input prices are USD; PKR value uses simulated FX.
3. `main.py`: chronological 70/10/20 day split; fit L1/L2 logistic regression, shallow decision tree and mutual information on training only. Rank by combined percentile ranks. Remove constants and Spearman correlation above .95. Compare cumulative feature groups and top-ranked subsets with Isolation Forest. Select by validation average precision; tune threshold by validation F1. Final test labels never used for selection. This is label-assisted model selection, not a completely label-free research workflow.
4. Evaluate precision, recall, F1, average precision, ROC-AUC, confusion matrix, precision at review capacity, category/severity detection. PCA is visualization only.
5. TreeSHAP explains isolation path length: negative contributions shorten paths and indicate more unusual behavior. This is not additive attribution of the nonlinear anomaly score. Generate numerical historical evidence for flagged GDs. Global SHAP plot summarizes flagged GDs only.
6. Streamlit dashboard: overview, analytics, importer/commodity intelligence, relationships, GD investigation, research and upload scoring. New upload dates must be later than stored history; uploads are not persisted.

## Outputs
- `data/declarations.csv.gz`: pre-assessment synthetic dataset; one row per GD.
- `data/ground_truth.csv`: injected labels, type and severity, for evaluation only.
- `results/feature_selection.csv`: each candidate, variance, MI, L1/L2 coefficients, tree importance and retained/dropped decision.
- `results/experiments.csv`: validation ablations and parameter trials.
- `results/predictions.csv.gz`: test GDs with 0/1 predictions, score, percentile and explanation.
- `results/shap.csv.gz`: local signed path-length contributions.
- `results/metrics.json`: measured test metrics; `category_recall.csv` and `severity_recall.csv` (normal row is false positive rate).
- `models/isolation_forest.joblib`: model, feature order, threshold and validation reference scores.

## Limitations
Synthetic data does not establish real-world performance. Some injected changes overlap legitimate behavior. Burst and dormancy injections modify background transactions and may introduce unlabeled unusual records. Historical profiles update with all earlier observations, including anomalous ones. The implementation uses a reduced pre-assessment schema rather than the earlier 41-column post-assessment schema. Network degree and relationship frequency are graph proxies; full graph centrality and counterfactual explanations are not implemented. No multi-seed sensitivity study, official tariff mapping or production deployment. Dashboard runtime requires Streamlit, which was unavailable in the build environment. Upload scoring currently provides scores and binary flags, not SHAP explanations. Review actual metrics rather than assuming high performance.

## References
- Liu, Ting & Zhou (2008), Isolation Forest, DOI: 10.1109/ICDM.2008.17.
- Lundberg & Lee (2017), A Unified Approach to Interpreting Model Predictions, https://arxiv.org/abs/1705.07874.
- Tibshirani (1996), Regression Shrinkage and Selection via the Lasso, DOI: 10.1111/j.2517-6161.1996.tb02080.x.
- Scikit-learn IsolationForest: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html

## GitHub
Create an empty repository on GitHub, then run `git init`, `git add .`, `git commit -m "TradeGuard V2 research prototype"`, `git branch -M main`, `git remote add origin YOUR_REPOSITORY_URL`, `git push -u origin main`. No repository has been published on your behalf.

## Executed 100,000-row experiment

- rows: 100000
- train: 69948
- validation: 10245
- test: 19807
- flagged: 137
- actual_anomalies: 484
- precision: 0.41605839416058393
- recall: 0.11776859504132231
- f1: 0.18357487922705315
- AP: 0.15999327438156027
- ROC_AUC: 0.6505823360419627
- confusion_matrix: [[19243, 80], [427, 57]]
- experiment: statistical
- threshold: 0.6173838366380197
- validation_review_fraction: 0.005
- precision_at_50: 0.74
- precision_at_100: 0.54
- precision_at_200: 0.345
- precision_at_500: 0.19

Selected features: log_value, log_quantity, log_price, tax_rate, HS_price_deviation, HS_quantity_deviation, HS_tax_deviation, Importer_HS_value_deviation, Importer_HS_quantity_deviation, Importer_HS_price_deviation, HS_weight_z, Importer_value_z.

The selected statistical subset beat the broader behavioral subsets on validation AP. However, the detector missed every injected port switch and underpricing case in the final test. This is a critical research limitation, not a successful operational detector. Further feature design and threshold experiments are necessary before claiming coverage of these cases.
