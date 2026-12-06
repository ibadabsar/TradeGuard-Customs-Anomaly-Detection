from pathlib import Path
from io import BytesIO
from hashlib import sha256
import pandas as pd
import plotly.express as px
import streamlit as st
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dashboard.scoring import score_upload
ROOT=Path(__file__).resolve().parents[1]
st.set_page_config(page_title='TradeGuard V5 | Risk intelligence',page_icon='🛡️',layout='wide')
st.markdown('''<style>.block-container{padding-top:2rem;max-width:1500px} [data-testid="stMetric"]{background:#12243c;color:white;border:1px solid #284564;border-radius:15px;padding:18px} [data-testid="stMetric"] label{color:#b9d9f5} </style>''',unsafe_allow_html=True)
st.title('🛡️ TradeGuard V5 | Risk intelligence')
st.caption('Synthetic import analytics • Decision support, not confirmed fraud')
@st.cache_data
def load():
    return pd.read_pickle(ROOT/'data/processed/clean.pkl'),pd.read_csv(ROOT/'results/ranked_anomalies.csv.gz'),pd.read_csv(ROOT/'results/tuning/test_results.csv')
if not (ROOT/'results/v5_complete.txt').exists():
    st.error('Run python prepare_dashboard.py before opening this dashboard.')
    st.stop()
d,r,m=load()
page=st.sidebar.radio('Navigation',['Overview','Investigate declarations','Trade patterns','Model performance','Upload & score'])
mode=st.sidebar.selectbox('Assessment stage',['pre-assessment','retrospective'])
model=st.sidebar.selectbox('Detection model',['LOF','Isolation Forest'])
a=d.merge(r[(r['mode']==mode)&(r.model_name==model)],on='tracking_id');a['risk_score']=a.anomaly_score.rank(pct=True)*100
colors=['#19b8a6','#5279ed','#ffb454','#ed6685','#9c83ed']
def chart(fig):
    fig.update_layout(margin=dict(l=10,r=10,t=45,b=10),legend_title_text='',font=dict(size=13));st.plotly_chart(fig,use_container_width=True)
def excel(frame):
    buf=BytesIO();frame.to_excel(buf,index=False,engine='openpyxl');return buf.getvalue()
def summary(a):
    c=st.columns(4);c[0].metric('Scored declarations',f'{len(a):,}');c[1].metric('Review recommended',f'{a.review_flag.sum():,}');c[2].metric('Review rate',f'{a.review_flag.mean():.1%}' if len(a) else '—');c[3].metric('Declared value',f'${a.declared_value.sum():,.0f}')
    x,y=st.columns(2)
    with x:
        counts=a.review_flag.map({True:'Review',False:'Not flagged'}).value_counts().rename_axis('Status').reset_index(name='Count');chart(px.pie(counts,names='Status',values='Count',hole=.68,title='Review distribution',color='Status',color_discrete_map={'Review':'#ed6685','Not flagged':'#19b8a6'}))
    with y:
        counts=a[a.review_flag].groupby('declared_country_name').size().nlargest(10).reset_index(name='Alerts');chart(px.bar(counts,x='Alerts',y='declared_country_name',orientation='h',color='Alerts',color_continuous_scale='Sunset',title='Alerts by declared origin',labels={'declared_country_name':'Origin'}))
    monthly=a.assign(Month=a.gd_date.dt.strftime('%Y-%m')).groupby('Month').review_flag.agg(['size','sum']).reset_index();monthly['Review rate (%)']=100*monthly['sum']/monthly['size'];chart(px.line(monthly,x='Month',y='Review rate (%)',markers=True,title='Monthly review rate',color_discrete_sequence=colors))
def investigate(a):
    a=a.sort_values('anomaly_score',ascending=False); only=st.checkbox('Show flagged declarations only',value=True);a=a[a.review_flag] if only else a
    cols=['tracking_id','gd_no_complete','declared_ref_hs_code','declared_country_name','declared_value','risk_score','review_flag','top_diagnostic_features'];st.dataframe(a[cols],use_container_width=True,hide_index=True);st.download_button('Export investigation Excel',excel(a[cols]),'tradeguard_results.xlsx')
    if len(a):
        key=st.selectbox('Inspect tracking ID',a.tracking_id);row=a[a.tracking_id==key].iloc[0];st.metric('Reference percentile',f'{row.risk_score:.1f}/100');st.write('Diagnostic features (not causal explanations):',row.top_diagnostic_features);st.write('Declared unit price:',row.declared_unit_price,'USD | Quantity:',row.declared_quantity,row.declared_uom)
if page=='Overview':
    st.subheader('Executive overview');st.caption('Held-out synthetic test transactions only.');summary(a)
elif page=='Investigate declarations':
    st.subheader('Investigation queue');investigate(a)
elif page=='Trade patterns':
    st.subheader('Trade patterns | cleaned synthetic history');x,y=st.columns(2)
    with x: chart(px.histogram(d,x='declared_unit_price',log_x=True,nbins=70,title='Declared unit price distribution',color_discrete_sequence=colors))
    with y: chart(px.bar(d.groupby('declared_country_name').declared_value.sum().nlargest(10).reset_index(),x='declared_country_name',y='declared_value',color='declared_country_name',title='Declared value by origin',color_discrete_sequence=colors))
    chart(px.scatter(d.sample(min(3000,len(d)),random_state=42),x='declared_unit_price',y='final_unit_price',log_x=True,log_y=True,color='declared_uom',title='Declared vs assessed unit prices',color_discrete_sequence=colors))
elif page=='Model performance':
    st.subheader('Model evaluation | synthetic test labels');m=m[m['mode']==mode];chart(px.bar(m,x='model',y=['precision','recall','f1','average_precision'],barmode='group',title='Detection performance',color_discrete_sequence=colors));st.dataframe(m[['model','precision','recall','f1','roc_auc','average_precision','tn','fp','fn','tp']],hide_index=True,use_container_width=True);st.caption('Precision = correct alerts / all alerts. Recall = detected injected anomalies / all injected anomalies.')
else:
    st.subheader('Upload new customs declarations');st.info('Use the 41-column template, new tracking IDs and dates after '+str(d.gd_date.max().date())+'. Synthetic model: USD and KG/PCS only. Maximum 10,000 rows. Pre-assessment is recommended before assessment.')
    from sys import path
    path.insert(0,str(ROOT))
    from src.config import COLUMNS
    template=d.tail(3).copy();template['tracking_id']=[900001,900002,900003];template['gd_no_complete']=['NEW-1','NEW-2','NEW-3'];template['gd_date']=d.gd_date.max()+pd.Timedelta(days=1);template.columns=COLUMNS
    st.download_button('Download Excel example template',excel(template),'tradeguard_template.xlsx')
    upload=st.file_uploader('Upload Excel (.xlsx)',type=['xlsx'])
    if upload and st.button('Analyse transactions',type='primary'):
        try:
            with st.spinner('Validating and scoring against saved reference…'):
                st.session_state['upload_result']=score_upload(pd.read_excel(upload,dtype=object),mode,model);st.session_state['upload_config']=(mode,model,sha256(upload.getvalue()).hexdigest())
        except Exception as e:
            st.session_state.pop('upload_result',None);st.error(str(e))
    if 'upload_result' in st.session_state and upload and st.session_state.get('upload_config')==(mode,model,sha256(upload.getvalue()).hexdigest()):
        result,rejected=st.session_state['upload_result'];st.download_button("Download all scored rows",excel(result),"all_scored.xlsx");st.caption('Scores are percentiles against the saved synthetic test reference, not fraud probabilities.');st.write(f'{len(rejected):,} rejected rows');summary(result);investigate(result)
        if len(rejected):st.download_button('Download rejected rows',excel(rejected),'rejected.xlsx')
