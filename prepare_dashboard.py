from pathlib import Path
import joblib, pandas as pd
from dashboard.explain import explain_rows

def run():
    d=pd.read_pickle('data/processed/clean.pkl'); f,post,vec=joblib.load('data/processed/features.joblib')
    train=d.gd_date<d.gd_date.iloc[int(len(d)*.7)]; test=d.gd_date>=d.gd_date.iloc[int(len(d)*.85)]
    rows=[]
    for mode in ['pre-assessment']:
        for name in ['Isolation Forest','LOF']:
            p=joblib.load(f'results/tuning/{mode}_{name.replace(" ","_")}.joblib'); cols=p['columns']; x=p['preprocessor'].transform(f.loc[test,cols]); scores=-p['model'].score_samples(x)
            rows.append(pd.DataFrame(dict(tracking_id=d.loc[test,'tracking_id'].to_numpy(),mode=mode,model_name=name,anomaly_score=scores,review_flag=scores>=p['threshold'],top_diagnostic_features=explain_rows(f.loc[test,cols],f.loc[train,cols],x,cols))))
    pd.concat(rows).to_csv('results/ranked_anomalies.csv.gz',index=False)
    Path('results/v5_complete.txt').write_text('Fine-tuned models and dashboard reference ready')
if __name__=='__main__': run()
