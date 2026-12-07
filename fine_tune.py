"""Validation-only model selection; run from the V4 project root."""
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support, confusion_matrix, average_precision_score, roc_auc_score


def run(root=Path('.')):
    d=pd.read_pickle(root/'data/processed/clean.pkl')
    f,post,vec=joblib.load(root/'data/processed/features.joblib')
    truth=pd.read_csv(root/'data/raw/ground_truth.csv').set_index('tracking_id')
    y=d.tracking_id.map(truth.is_injected_anomaly).astype(int).to_numpy()
    dates=d.gd_date
    a,b=dates.iloc[int(len(d)*.7)],dates.iloc[int(len(d)*.85)]
    tr=dates<a; va=(dates>=a)&(dates<b); te=dates>=b
    ytr,yv,yt=y[tr],y[va],y[te]
    rng=np.random.default_rng(42)
    results=[]; trials=[]; winners={}
    for mode in ['pre-assessment']:
        cols=[c for c in f if c not in post]
        # Tree is a training-label-assisted selector, not a deployed detector.
        imp=SimpleImputer(strategy='median',keep_empty_features=True)
        tree=DecisionTreeClassifier(max_depth=5,min_samples_leaf=100,random_state=42)
        tree.fit(imp.fit_transform(f.loc[tr,cols]),ytr)
        ordered=np.array(cols)[np.argsort(-tree.feature_importances_)]
        for subset in [cols,list(ordered[:15]),list(ordered[:8])]:
            prep=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),RobustScaler())
            X=prep.fit_transform(f.loc[tr,subset]); V=prep.transform(f.loc[va,subset])
            for regime in ['mixed','normal_only']:
                pool=np.arange(len(X)) if regime=='mixed' else np.flatnonzero(ytr==0)
                sample=rng.choice(pool,min(4000,len(pool)),replace=False)
                for name,model in [('Isolation Forest',IsolationForest(n_estimators=100,max_samples=512,random_state=42,n_jobs=2)),('LOF',LocalOutlierFactor(n_neighbors=35,novelty=True,n_jobs=2))]:
                    model.fit(X[pool] if name=='Isolation Forest' else X[sample]); s=-model.score_samples(V)
                    p,r,t=precision_recall_curve(yv,s); p,r=p[:-1],r[:-1]; ff=2*p*r/np.maximum(p+r,1e-12)
                    # Prefer meeting both minimum targets; otherwise maximize F1.
                    ok=(p>=.7)&(r>=.7); j=np.argmax(np.where(ok,2+ff,ff)); quality=float(np.where(ok,2+ff,ff)[j]); cut=float(t[j])
                    row=dict(mode=mode,model=name,features=len(subset),regime=regime,validation_precision=p[j],validation_recall=r[j],validation_f1=ff[j],threshold=cut)
                    trials.append(row); key=(mode,name)
                    if key not in winners or quality>winners[key][0]: winners[key]=(quality,model,prep,subset,cut,row)
                    print(row,flush=True)
    out=root/'results/tuning'; out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(trials).to_csv(out/'validation_trials.csv',index=False)
    for (mode,name),(_,model,prep,cols,cut,row) in winners.items():
        s=-model.score_samples(prep.transform(f.loc[te,cols])); pred=s>=cut
        p,r,ff,_=precision_recall_fscore_support(yt,pred,average='binary',zero_division=0)
        results.append(dict(**row,precision=p,recall=r,f1=ff,average_precision=average_precision_score(yt,s),roc_auc=roc_auc_score(yt,s),**dict(zip(['tn','fp','fn','tp'],confusion_matrix(yt,pred,labels=[0,1]).ravel()))))
        joblib.dump(dict(model=model,preprocessor=prep,columns=cols,threshold=cut),out/f'{mode}_{name.replace(" ","_")}.joblib')
    pd.DataFrame(results).to_csv(out/'test_results.csv',index=False)
    print(pd.DataFrame(results).to_string(index=False))

if __name__=='__main__': run()
