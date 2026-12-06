from pathlib import Path
import joblib
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

def features(d,train):
    f=pd.DataFrame(index=d.index); post=[]
    def add(k,v,after=False):
        f[k]=v
        if after:post.append(k)
    p=d.declared_unit_price; q=d.declared_quantity; v=d.declared_value; t=d.declared_tax/v
    for k,x in [('price',p),('quantity',q),('value',v)]:add('log_'+k,np.log1p(x))
    add('declared_tax_rate',t); add('price_ratio', (d.final_unit_price/p).where(d.declared_uom==d.assessed_uom),True); add('quantity_ratio',(d.final_quantity/q).where(d.declared_uom==d.assessed_uom),True); add('value_uplift_ratio',d.additional_value/v,True); add('tax_uplift_ratio',d.additional_tax/d.declared_tax,True); add('effective_tax_rate',d.total_tax/d.total_value,True)
    for k,a,b in [('hs_changed','declared_ref_hs_code','assessed_ref_hs_code'),('country_mismatch','declared_country_name','assessed_country_name'),('uom_mismatch','declared_uom','assessed_uom')]:add(k,(d[a]!=d[b]).astype(int),True)
    add('hs_chapter_changed',(d.declared_ref_hs_code.str[:2]!=d.assessed_ref_hs_code.str[:2]).astype(int),True); add('port_country_inconsistency',(~(d.declared_country_name+' Port').eq(d.port_of_shipment)).astype(int))
    for k,cols in [('hs',['declared_ref_hs_code','declared_uom']),('route',['declared_country_name','port_of_shipment']),('commodity_country',['declared_ref_hs_code','declared_country_name'])]:
        key=d[cols].astype(str).agg('|'.join,axis=1); add(k+'_frequency',np.log1p(key.map(key[train].value_counts()).fillna(0)))
    key=d.declared_ref_hs_code+'|'+d.declared_uom
    for k,x in [('price',np.log(p)),('quantity',np.log(q)),('tax_rate',t)]:
        med=x[train].groupby(key[train]).median(); mad=(x[train]-key[train].map(med)).abs().groupby(key[train]).median(); add('hs_'+k+'_robust_zscore',(x-key.map(med).fillna(x[train].median()))/(1.4826*key.map(mad).fillna(x[train].mad() if hasattr(x[train],'mad') else (x[train]-x[train].median()).abs().median()).clip(lower=.05)))
    # Daily batches: all records on the same day see only earlier days.
    for entity in ['importerntn','agentntn']:
        daily=d.assign(val=np.log1p(v)).groupby([entity,'gd_date']).agg(n=('tracking_id','size'),s=('val','sum')).reset_index(); g=daily.groupby(entity); daily['count']=g.n.cumsum()-daily.n; daily['mean']=(g.s.cumsum()-daily.s)/daily['count'].replace(0,np.nan); daily['gap']=g.gd_date.diff().dt.days; hist=d[[entity,'gd_date']].merge(daily,on=[entity,'gd_date'],how='left'); add(entity+'_historical_count',np.log1p(hist['count'])); add(entity+'_value_deviation',np.log1p(v)-hist['mean']); add(entity+'_days_since',hist.gap)
    for k,cols in [('trading_pair',['importerntn','exportername']),('importer_hs',['importerntn','declared_ref_hs_code']),('challan',['agentntn','agent_challan_no'])]:
        daily=d.groupby(cols+['gd_date']).size().rename('n').reset_index(); daily['prior']=daily.groupby(cols).n.cumsum()-daily.n; hist=d[cols+['gd_date']].merge(daily,on=cols+['gd_date'],how='left'); add(k+'_prior_count',np.log1p(hist.prior))
    add('filing_ntn_mismatch',(d.importerntn!=d.user_master_info_ntn).astype(int)); text=d.declared_description.fillna(''); add('description_length',text.str.len()); add('missing_description',text.eq('').astype(int)); add('generic_description',text.str.contains('general|miscellaneous|unknown').astype(int)); vec=TfidfVectorizer().fit(text[train]); a=vec.transform(text); b=vec.transform(d.final_description.fillna('')); add('description_similarity',np.asarray(a.multiply(b).sum(axis=1)).ravel(),True)
    add('month',d.gd_date.dt.month); add('weekday',d.gd_date.dt.dayofweek); add('month_end',d.gd_date.dt.is_month_end.astype(int)); 
    for entity in ['importerntn','agentntn']:
        daily=d.groupby([entity,'gd_date']).size().rename('count').reset_index()
        for days in [7,30,90]:
            rolled=daily.groupby(entity).rolling(f'{days}D',on='gd_date',closed='left')['count'].sum().reset_index()
            f[f'{entity}_count_{days}d']=d[[entity,'gd_date']].merge(rolled,on=[entity,'gd_date'],how='left')['count'].fillna(0)
    return f.replace([np.inf,-np.inf],np.nan),post,vec

ROOT = Path(__file__).resolve().parents[1]

def score_upload(raw, mode, model_name):
    """Score a new batch against the saved synthetic training reference."""
    history = pd.read_pickle(ROOT / 'data/processed/clean.pkl')
    d = raw.copy()
    d.columns = [re.sub(r'[^a-z0-9]+', '_', str(c).lower()).strip('_') for c in d.columns]
    missing = sorted(set(history.columns) - set(d.columns))
    if missing: raise ValueError('Missing columns: ' + ', '.join(missing))
    if d.columns.duplicated().any(): raise ValueError('Duplicate column names.')
    d = d[history.columns].copy()
    if not 0 < len(d) <= 10000: raise ValueError('Upload 1–10,000 rows.')
    for c in history.select_dtypes(include='number'):
        d[c] = pd.to_numeric(d[c], errors='coerce')
    for c in history.select_dtypes(include='object'):
        d[c] = d[c].fillna('').astype(str).str.strip()
    for c in ['importerntn','agentntn','user_master_info_ntn']:
        d[c] = d[c].str.replace(r'\.0$', '', regex=True).str.zfill(7).where(d[c].ne(''), '')
    for c in ['declared_ref_hs_code','assessed_ref_hs_code']:
        d[c] = d[c].str.replace(r'\.0$', '', regex=True).str.zfill(6).where(d[c].ne(''), '')
    d['gd_date'] = pd.to_datetime(d.gd_date, errors='coerce').dt.normalize()
    valid = d.gd_date.notna() & (d.gd_date > history.gd_date.max()) & d.tracking_id.notna() & ~d.tracking_id.duplicated(keep=False) & ~d.tracking_id.isin(history.tracking_id)
    valid &= d.gd_type.str.lower().eq('import')
    valid &= d.importerntn.str.fullmatch(r'\d{7}') & d.declared_ref_hs_code.str.fullmatch(r'\d{6}') & d.declared_currency_abbreviation.eq('USD') & d.declared_uom.isin(['KG','PCS']) & (d.declared_unit_price>0) & (d.declared_quantity>0) & np.isclose(d.declared_value,d.declared_unit_price*d.declared_quantity,atol=.011,rtol=0)
    if mode=='retrospective':
        valid &= d.assessed_currency_abbreviation.eq('USD') & d.assessed_uom.isin(['KG','PCS']) & (d.final_unit_price>0) & (d.final_quantity>0) & np.isclose(d.total_value,d.declared_value+d.additional_value,atol=.011,rtol=0) & np.isclose(d.total_tax,d.declared_tax+d.additional_tax,atol=.011,rtol=0)
    rejected=d.loc[~valid].copy(); d=d.loc[valid].sort_values(['gd_date','tracking_id']).reset_index(drop=True)
    if d.empty: raise ValueError('No valid rows. Use unique new IDs, dates after '+str(history.gd_date.max().date())+', USD, KG/PCS and consistent values.')
    combined=pd.concat([history,d],ignore_index=True); train=combined.gd_date < history.gd_date.iloc[int(len(history)*.7)]
    f,post,vec=features(combined,train)
    pack=joblib.load(ROOT/f'results/tuning/{mode}_{model_name.replace(" ","_")}.joblib')
    cols=pack['columns']; x=pack['preprocessor'].transform(f.iloc[len(history):][cols]); scores=-pack['model'].score_samples(x)
    threshold=pack['threshold']
    reference=pd.read_csv(ROOT/'results/ranked_anomalies.csv.gz'); ref=np.sort(reference.loc[(reference['mode']==mode)&(reference.model_name==model_name),'anomaly_score'])
    d['anomaly_score']=scores; d['review_flag']=scores>=threshold; d['risk_score']=100*np.searchsorted(ref,scores,side='right')/len(ref)
    from dashboard.explain import explain_rows
    d['top_diagnostic_features']=explain_rows(f.iloc[len(history):][cols],f.loc[train,cols],x,cols)
    return d.sort_values('anomaly_score',ascending=False), rejected
