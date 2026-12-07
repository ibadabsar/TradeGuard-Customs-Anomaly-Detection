import pandas as pd
import numpy as np
import re
from .config import COLUMNS

def clean(raw):
    d=raw.copy(); d.columns=[re.sub(r'[^a-z0-9]+','_',c.lower()).strip('_') for c in d.columns]; counts={}; counts['raw']=len(d); d=d.drop_duplicates(); counts['after_exact_duplicates']=len(d); d=d.loc[~d.tracking_id.duplicated(keep=False)].copy(); counts['after_conflicts']=len(d)
    s=d.gd_date.astype(str); d['gd_date']=pd.to_datetime(s,format='%Y-%m-%d',errors='coerce').fillna(pd.to_datetime(s,format='%d/%m/%Y',errors='coerce'))
    valid=d.gd_date.notna() & d.importerntn.astype(str).str.fullmatch(r'\d{7}') & d.declared_ref_hs_code.astype(str).str.fullmatch(r'\d{6}') & d.declared_currency_abbreviation.eq('USD') & d.declared_uom.isin(['KG','PCS']) & (d.declared_unit_price>0) & (d.declared_quantity>0) & np.isclose(d.declared_value,d.declared_unit_price*d.declared_quantity,atol=.011,rtol=0) & np.isclose(d.total_value,d.declared_value+d.additional_value,atol=.011,rtol=0) & np.isclose(d.total_tax,d.declared_tax+d.additional_tax,atol=.011,rtol=0)
    counts['invalid_excluded']=int((~valid).sum()); d=d.loc[valid].sort_values(['gd_date','tracking_id']).reset_index(drop=True); counts['clean']=len(d); return d,counts
