from src.generate import generate
from src.features import features
import pandas as pd

def test_generator():
 d,y=generate(1000);assert len(d)==1000;assert d.GD_NO_Complete.is_unique;assert y.Injected_Anomaly.sum()==20

def test_future_does_not_change_past():
 d,_=generate(400);a=features(d);cut=d.GD_Date.quantile(.5);b=features(d[d.GD_Date<=cut]);pd.testing.assert_frame_equal(a[a.GD_NO_Complete.isin(b.GD_NO_Complete)].reset_index(drop=True),b)
