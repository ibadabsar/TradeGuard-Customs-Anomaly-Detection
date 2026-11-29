# TradeGuard V2 research report

## Research question
Do historical statistical and behavioral features improve Isolation Forest screening?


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

## Interpretation
The statistical subset improved validation AP over raw numeric inputs, but adding behavioral groups reduced AP. Rare categories, cold-start histories and feature dilution may contribute. Test results are held out; future tuning should use a fresh holdout. See README for methodology and limitations.
