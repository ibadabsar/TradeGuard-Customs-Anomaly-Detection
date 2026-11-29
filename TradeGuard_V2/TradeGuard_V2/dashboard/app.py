"""Interactive research dashboard: streamlit run dashboard/app.py."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd, numpy as np, streamlit as st, plotly.express as px, joblib
from src.features import features
st.set_page_config(page_title='TradeGuard | Risk Intelligence',layout='wide')
st.title('TradeGuard | Customs Risk Intelligence');st.caption('Synthetic research demonstration • Pre-assessment screening • Not proof of fraud')
@st.cache_data
def load():return pd.read_csv(ROOT/'results/predictions.csv.gz'),pd.read_csv(ROOT/'data/declarations.csv.gz',dtype={'Declared_Ref_HS_Code':str}),pd.read_csv(ROOT/'results/shap.csv.gz')
p,d,s=load();m=json.loads((ROOT/'results/metrics.json').read_text());page=st.sidebar.radio('Navigation',['Overview','Advanced analytics','Importer intelligence','Commodity intelligence','Trade relationships','GD investigation','Model research','New predictions'])
if page=='Overview':
 for c,(label,value) in zip(st.columns(4),[('Test GDs',len(p)),('Normal',int((p.Is_Anomaly==0).sum())),('Flagged',int(p.Is_Anomaly.sum())),('Flag rate',f'{p.Is_Anomaly.mean():.2%}')]):c.metric(label,value)
 st.plotly_chart(px.histogram(p,x='Port_of_Clearance',color='Anomaly_Status',barmode='group'));st.plotly_chart(px.line(p.assign(month=p.GD_Date.str[:7]).groupby('month').Is_Anomaly.mean().reset_index(),x='month',y='Is_Anomaly'));st.dataframe(p.sort_values('Anomaly_Score',ascending=False)[['GD_NO_Complete','ImporterNTN','Is_Anomaly','Anomaly_Score','Anomaly_Explanation']]);st.download_button('Download predictions',p.to_csv(index=False),'predictions.csv')
elif page=='Advanced analytics':
 st.plotly_chart(px.histogram(d,x='Declared_Unit_Price',log_y=True));st.plotly_chart(px.box(d,x='Port_of_Clearance',y='Declared_Value',log_y=True));st.image(str(ROOT/'results/figures/correlation.png'));st.image(str(ROOT/'results/figures/pca.png'))
elif page=='Importer intelligence':
 i=st.selectbox('NTN',sorted(d.ImporterNTN.unique()));q=d[d.ImporterNTN==i];st.metric('Historical GDs',len(q));st.plotly_chart(px.histogram(q,x='Port_of_Clearance'));st.plotly_chart(px.line(q.sort_values('GD_Date'),x='GD_Date',y='Declared_Value'));st.dataframe(q)
elif page=='Commodity intelligence':
 h=st.selectbox('HS code',sorted(d.Declared_Ref_HS_Code.unique()));q=d[d.Declared_Ref_HS_Code==h].sort_values('GD_Date');st.plotly_chart(px.scatter(q,x='GD_Date',y='Declared_Unit_Price',color='Product_Grade'));st.dataframe(q)
elif page=='Trade relationships':
 i=st.selectbox('NTN',sorted(d.ImporterNTN.unique()));q=d[d.ImporterNTN==i];st.plotly_chart(px.parallel_categories(q,dimensions=['Port_of_Clearance','Declared_Country_Name','TransportNature']));st.dataframe(q.groupby(['AgentNTN','Exporter_ID']).size().rename('GD count').reset_index())
elif page=='GD investigation':
 gd=st.selectbox('Flagged GD',p.loc[p.Is_Anomaly==1,'GD_NO_Complete']);q=p[p.GD_NO_Complete==gd].iloc[0];st.metric('Anomaly score',f'{q.Anomaly_Score:.4f}');st.write(q.Anomaly_Explanation);st.plotly_chart(px.bar(s[s.GD_NO_Complete==gd].sort_values('path_length_SHAP'),x='path_length_SHAP',y='feature',orientation='h'));st.dataframe(q.to_frame('Value'))
elif page=='Model research':
 st.json({k:v for k,v in m.items() if k!='selected_features'});st.dataframe(pd.read_csv(ROOT/'results/feature_selection.csv'));st.dataframe(pd.read_csv(ROOT/'results/experiments.csv'));st.dataframe(pd.read_csv(ROOT/'results/category_recall.csv'));st.image(str(ROOT/'results/figures/precision_recall.png'));st.image(str(ROOT/'results/figures/roc.png'))
else:
 st.info('Upload declarations with the same schema and dates strictly after the stored history. Rebuilding historical features can take several minutes.');st.download_button('Download schema example',d.head(0).to_csv(index=False),'schema.csv');u=st.file_uploader('New GD CSV',type='csv')
 if u and st.button('Score new declarations'):
  q=pd.read_csv(u,dtype={'Declared_Ref_HS_Code':str});missing=set(d)-set(q)
  if missing:st.error(f'Missing columns: {sorted(missing)}')
  elif q.GD_NO_Complete.duplicated().any() or q.GD_NO_Complete.isin(d.GD_NO_Complete).any() or pd.to_datetime(q.GD_Date).min()<=pd.to_datetime(d.GD_Date).max():st.error('Use unique new IDs and dates after the historical dataset.')
  else:
   b=joblib.load(ROOT/'models/isolation_forest.joblib');f=features(pd.concat([d,q],ignore_index=True));o=q.merge(f,on='GD_NO_Complete');x=o[b['columns']].fillna(0);o['Anomaly_Score']=-b['model'].score_samples(x);o['Is_Anomaly']=(o.Anomaly_Score>=b['threshold']).astype(int);st.dataframe(o);st.download_button('Download scored GDs',o.to_csv(index=False),'new_predictions.csv')
