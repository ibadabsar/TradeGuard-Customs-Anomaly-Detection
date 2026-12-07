from pathlib import Path
import pandas as pd

def run():
    p=Path('README.md');s=p.read_text();d=pd.read_csv('results/tuning/test_results.csv');rows=['| Model | Precision | Recall | F1 | Average precision | ROC-AUC | TN | FP | FN | TP |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in d.itertuples():
        rows.append(f'| {r.model} | {r.precision:.2%} | {r.recall:.2%} | {r.f1:.2%} | {r.average_precision:.2%} | {r.roc_auc:.2%} | {r.tn} | {r.fp} | {r.fn} | {r.tp} |')
    r=d.iloc[0];n=int(r.tn+r.fp+r.fn+r.tp);k=int(r.fn+r.tp);rows.append(f'\nCurrent evaluation cohort: {k:,} injected anomalies / {n:,} declarations ({k/n:.2%}).')
    a='<!-- RESULTS_START -->';b='<!-- RESULTS_END -->';p.write_text(s.split(a)[0]+a+'\n'+'\n'.join(rows)+'\n'+b+s.split(b)[1])
if __name__=='__main__':run()
