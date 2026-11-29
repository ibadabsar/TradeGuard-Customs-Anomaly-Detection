"""Run the reproducible experiment from the project root."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd,joblib
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import *
from sklearn.decomposition import PCA
from src.generate import generate
from src.features import features

def run(n,seed):
 d,y=generate(n,seed);d.to_csv('data/declarations.csv.gz',index=False);y.to_csv('data/ground_truth.csv',index=False)
 f=features(d);d=d.merge(f,on='GD_NO_Complete').merge(y,on='GD_NO_Complete').sort_values(['GD_Date','GD_NO_Complete']).reset_index(drop=True)
 cols=[c for c in f if c!='GD_NO_Complete' and not c.endswith(('_benchmark','_support','_historical_share'))];X=d[cols].fillna(0);Y=d.Injected_Anomaly;dates=d.GD_Date.unique();t=d.GD_Date<dates[int(len(dates)*.7)];v=(~t)&(d.GD_Date<dates[int(len(dates)*.8)]);e=~(t|v)
 # Supervised auxiliary diagnostics are restricted to training data.
 Z=StandardScaler().fit_transform(X[t]);l=LogisticRegression(penalty='l1',solver='liblinear',C=.1,class_weight='balanced').fit(Z,Y[t]);r=LogisticRegression(C=1,class_weight='balanced',max_iter=500).fit(Z,Y[t]);tree=DecisionTreeClassifier(max_depth=5,min_samples_leaf=30,class_weight='balanced',random_state=seed).fit(Z,Y[t]);sample=np.random.default_rng(seed).choice(len(Z),min(15000,len(Z)),replace=False);mi=mutual_info_classif(Z[sample],Y[t].iloc[sample],random_state=seed)
 diag=pd.DataFrame(dict(feature=cols,variance=X[t].var().values,MI=mi,Lasso=l.coef_[0],Ridge=r.coef_[0],Tree=tree.feature_importances_));diag['rank']=sum(diag[c].abs().rank(pct=True) for c in ['MI','Lasso','Ridge','Tree']);corr=X[t].corr(method='spearman').abs();keep=[];reasons={}
 for c in diag.sort_values('rank',ascending=False).feature:
  if X.loc[t,c].var()<1e-10:reasons[c]='constant'
  elif any(corr.loc[c,k]>.95 for k in keep):reasons[c]='redundant with '+next(k for k in keep if corr.loc[c,k]>.95)
  else:keep.append(c);reasons[c]='not selected by validation'
 basic=[c for c in keep if c.startswith('log_') or c=='tax_rate'];stat=[c for c in keep if c.endswith(('_z','_deviation'))];beh=[c for c in keep if c.endswith(('_rarity','_new'))];temp=[c for c in keep if c.startswith('GD_count') or c in ['filing_growth','days_since_last']];net=[c for c in keep if c.endswith('_degree')];groups=[('basic',basic),('statistical',basic+stat),('behavior',basic+stat+beh),('temporal',basic+stat+beh+temp),('network',basic+stat+beh+temp+net),('all',keep),('top20',keep[:20]),('top35',keep[:35])];trials=[];best=None
 for name,cs in groups:
  if not cs:continue
  for trees,samples in ([(100,256),(200,512)] if name in ['all','top35'] else [(100,256)]):
   model=IsolationForest(n_estimators=trees,max_samples=min(samples,int(t.sum())),random_state=seed,n_jobs=-1).fit(X.loc[t,cs]);score=-model.score_samples(X.loc[v,cs]);ap=average_precision_score(Y[v],score);trials.append(dict(experiment=name,features=len(cs),trees=trees,max_samples=samples,validation_AP=ap))
   if best is None or ap>best[0]:best=(ap,model,cs,score,name)
 ap,model,cs,vs,name=best;_,threshold,rate=max((f1_score(Y[v],vs>=np.quantile(vs,1-rate)),float(np.quantile(vs,1-rate)),rate) for rate in [.005,.01,.02,.03,.05,.08]);score=-model.score_samples(X.loc[e,cs]);pred=(score>=threshold).astype(int);actual=Y[e];out=d.loc[e,[c for c in d if c not in ['Injected_Anomaly','Anomaly_Type','Severity']]].copy();out['Is_Anomaly']=pred;out['Anomaly_Score']=score;out['Anomaly_Status']=np.where(pred,'Anomalous','Normal');out['Risk_Percentile']=np.searchsorted(np.sort(vs),score,side='right')/len(vs)*100
 # TreeSHAP explains isolation path length; negative contributions shorten the path.
 import shap
 flagged=np.flatnonzero(pred);explainer=shap.TreeExplainer(model);con=np.asarray(explainer.shap_values(X.loc[e,cs].iloc[flagged],check_additivity=False)) if len(flagged) else np.empty((0,len(cs)));out['Anomaly_Explanation']='';evidence=[]
 for j,pos in enumerate(flagged):
  row=out.iloc[pos];texts=[]
  for k in np.argsort(con[j])[:3]:
   if con[j,k]>=0:continue
   c=cs[k];prefix=c.rsplit('_',1)[0];text=f'{c}: {row[c]:.3g}'
   if prefix+'_benchmark' in row and pd.notna(row[prefix+'_benchmark']):text+=f' (historical median {row[prefix+"_benchmark"]:.3g}; deviation {row[prefix+"_deviation"]*100:.1f}%)'
   if prefix+'_historical_share' in row and pd.notna(row[prefix+'_historical_share']):text+=f' (historical share {row[prefix+"_historical_share"]:.1%})'
   texts.append(text)
  out.loc[out.index[pos],'Anomaly_Explanation']='; '.join(texts)
  evidence.extend((row.GD_NO_Complete,c,float(con[j,k])) for k,c in enumerate(cs))
 out.to_csv('results/predictions.csv.gz',index=False);pd.DataFrame(evidence,columns=['GD_NO_Complete','feature','path_length_SHAP']).to_csv('results/shap.csv.gz',index=False);diag['decision']=diag.feature.map(lambda c:'retained' if c in cs else reasons[c]);diag.to_csv('results/feature_selection.csv',index=False);pd.DataFrame(trials).to_csv('results/experiments.csv',index=False)
 metrics=dict(rows=n,train=int(t.sum()),validation=int(v.sum()),test=int(e.sum()),flagged=int(pred.sum()),actual_anomalies=int(actual.sum()),precision=precision_score(actual,pred,zero_division=0),recall=recall_score(actual,pred),f1=f1_score(actual,pred),AP=average_precision_score(actual,score),ROC_AUC=roc_auc_score(actual,score),confusion_matrix=confusion_matrix(actual,pred).tolist(),selected_features=cs,experiment=name,threshold=threshold,validation_review_fraction=rate)
 for k in [50,100,200,500]:metrics[f'precision_at_{k}']=float(actual.iloc[np.argsort(-score)[:k]].mean())
 Path('results/metrics.json').write_text(json.dumps(metrics,indent=2));ev=d.loc[e,['Anomaly_Type','Severity']].copy();ev['prediction']=pred;ev.groupby('Anomaly_Type').prediction.agg(['count','sum','mean']).to_csv('results/category_recall.csv');ev.groupby('Severity').prediction.agg(['count','sum','mean']).to_csv('results/severity_recall.csv');joblib.dump(dict(model=model,columns=cs,threshold=threshold,reference_scores=np.sort(vs)),'models/isolation_forest.joblib')
 X[t].describe().T.to_csv('results/descriptive_statistics.csv');X[t].corr().to_csv('results/pearson.csv');X[t].corr(method='spearman').to_csv('results/spearman.csv')
 def save(name):plt.tight_layout();plt.savefig('results/figures/'+name+'.png',dpi=150);plt.close()
 plt.imshow(X[t][cs].corr(method='spearman'),vmin=-1,vmax=1,cmap='coolwarm');plt.colorbar();save('correlation');p,r,_=precision_recall_curve(actual,score);plt.plot(r,p);plt.xlabel('Recall');plt.ylabel('Precision');save('precision_recall');a,b,_=roc_curve(actual,score);plt.plot(a,b);plt.plot([0,1],[0,1],'--');save('roc');sc=StandardScaler().fit(X.loc[t,cs]);pc=PCA(2).fit(sc.transform(X.loc[t,cs]));xy=pc.transform(sc.transform(X.loc[e,cs]));plt.scatter(xy[:,0],xy[:,1],c=pred,s=3,alpha=.4);save('pca');plt.barh([str(i)+': '+x['experiment'] for i,x in enumerate(trials)],[x['validation_AP'] for x in trials]);save('ablation');
 if len(flagged):pd.Series(np.abs(con).mean(0),index=cs).nlargest(15).sort_values().plot.barh();save('shap_importance')
 print(json.dumps(metrics,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rows',type=int,default=100000);p.add_argument('--seed',type=int,default=42);a=p.parse_args();run(a.rows,a.seed)
