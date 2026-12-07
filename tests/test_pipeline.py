import numpy as np
from src.generate_data import generate,corrupt
from src.preprocessing import clean
from src.config import COLUMNS
from src.feature_engineering import features

def test_schema():
 d,t,_=generate(1000);assert list(d)==COLUMNS;assert t.is_injected_anomaly.sum()==20;assert d.tracking_id.is_unique;assert np.allclose(d.Total_Value,d.Declared_Value+d.Additional_Value)
def test_features():
 d,_=clean(corrupt(generate(1000)[0])[0]);train=d.gd_date<d.gd_date.quantile(.7);f,post,_=features(d,train);assert len(f)==len(d);assert 'tracking_id' not in f;assert 'price_ratio' not in f and not post;assert (f.loc[d.gd_date==d.gd_date.min(),'importerntn_historical_count']==0).all()

def test_trade_patterns():
    import pandas as pd
    from dashboard.trade_patterns import pct_chart,trader_chart,collectorate_chart
    d=pd.read_pickle('data/processed/clean.pkl');r=pd.read_csv('results/ranked_anomalies.csv.gz');assert set(r['mode'])=={'pre-assessment'}
    a=d.merge(r[r.model_name=='LOF'],on='tracking_id');h=d[d.gd_date<d.gd_date.iloc[int(len(d)*.7)]];row=a.iloc[0]
    assert pct_chart(a,h,row.declared_ref_hs_code,row.declared_uom,row.declared_currency_abbreviation)[0].to_json()
    assert trader_chart(a,h,row.importerntn)[0].to_json()
    assert collectorate_chart(a)[0].to_json()
