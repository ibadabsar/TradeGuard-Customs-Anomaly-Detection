"""Point-in-time feature store: score a full day before updating history."""
from collections import defaultdict,Counter,deque
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

REL=['Port_of_Clearance','Collectorate_Name','Terminal_Name','Declared_Ref_HS_Code','Declared_Country_Name','AgentNTN','Exporter_ID','TransportNature','Port_of_Loading']
def features(df):
    df=df.sort_values(['GD_Date','GD_NO_Complete']).reset_index(drop=True).copy(); df['GD_Date']=pd.to_datetime(df.GD_Date)
    hist=defaultdict(list); counts=defaultdict(Counter); times=defaultdict(deque); recent=defaultdict(deque); output=[]
    def stats(key,x):
        h=hist[key]; n=len(h)
        if n<5:return (0.,0.,n,np.nan)
        v=np.asarray(h[-180:]); med=np.median(v); mad=np.median(abs(v-med)); return (float(np.clip((x-med)/max(abs(med)*.03,mad*1.4826,1e-8),-50,50)),float(np.clip((x-med)/max(abs(med),1e-8),-10,20)),n,float(med))
    for date,block in df.groupby('GD_Date',sort=True):
        day=int(date.value//86400000000000); pending=[]
        for r in block.to_dict('records'):
            i=r['ImporterNTN']; hs=r['Declared_Ref_HS_Code']; key=(hs,r['Product_Grade'],r['Declared_UOM'],r['Product_Condition']); price=r['Declared_Unit_Price']; qty=r['Declared_quantity']; val=r['Declared_Value']; tax=r['Declared_Tax']/max(val,1); weight=r['Net_Weight_KG']/max(qty,1)
            f={'GD_NO_Complete':r['GD_NO_Complete']}; updates=[]
            for name,k,x in [('HS_price',('p',key),price),('Importer_HS_price',('ip',i,key),price),('HS_quantity',('q',key),qty),('Importer_HS_quantity',('iq',i,key),qty),('Importer_value',('v',i),val),('Importer_HS_value',('iv',i,key),val),('HS_tax',('t',hs,r['Tax_Regime']),tax),('HS_weight',('w',key),weight)]:
                z,d,n,med=stats(k,x); f[name+'_z']=z; f[name+'_deviation']=d; f[name+'_benchmark']=med; f[name+'_support']=n; updates.append((k,x))
            for col in REL:
                k=(i,col); ctr=counts[k]; n=sum(ctr.values()); v=r[col]; f[col+'_rarity']=-np.log((ctr[v]+1)/(n+max(2,len(ctr)+1))) if n>=5 else 0.; f[col+'_new']=int(n>=5 and ctr[v]==0); f[col+'_entropy']=-sum((a/n)*np.log2(a/n) for a in ctr.values()) if n else 0.; f[col+'_historical_share']=ctr[v]/n if n else np.nan
            for col in ['Declared_Country_Name','TransportNature','Port_of_Loading','AgentNTN','Exporter_ID']:
                ctr=counts[(hs,col)]; n=sum(ctr.values()); f['HS_'+col+'_rarity']=-np.log((ctr[r[col]]+1)/(n+max(2,len(ctr)+1))) if n>=5 else 0.
            t=times[i]; gap=day-t[-1] if t else 0
            while t and t[0]<day-365:t.popleft()
            ar=np.asarray(t); n7=int((ar>=day-7).sum()); n30=int((ar>=day-30).sum()); n90=int((ar>=day-90).sum()); n180=int((ar>=day-180).sum()); f.update(GD_count_7d=n7,GD_count_30d=n30,GD_count_90d=n90,GD_count_180d=n180,filing_growth=(n7+1)/(max(0,n90-n7)*7/83+1),days_since_last=gap,history_support=len(t))
            for col in ['Port_of_Clearance','Declared_Country_Name','Declared_Ref_HS_Code']:
                q=recent[(i,col)];
                while q and q[0][0]<day-180:q.popleft()
                old=Counter(v for d,v in q if d<day-30); new=Counter(v for d,v in q if d>=day-30); keys=set(old)|set(new); f[col+'_drift']=float(np.nan_to_num(jensenshannon([old[k]+.1 for k in keys],[new[k]+.1 for k in keys])**2)) if sum(old.values())>=5 and sum(new.values())>=3 else 0.
            f['agent_degree']=len(counts[('agent',r['AgentNTN'])]); f['supplier_degree']=len(counts[('supplier',r['Exporter_ID'])]); f['log_price']=np.log1p(price); f['log_quantity']=np.log1p(qty); f['log_value']=np.log1p(val); f['tax_rate']=tax
            output.append(f); pending.append((r,updates))
        for r,updates in pending:
            i=r['ImporterNTN']; hs=r['Declared_Ref_HS_Code']; times[i].append(day)
            for k,x in updates:hist[k].append(x)
            for col in REL:
                counts[(i,col)][r[col]]+=1; counts[(hs,col)][r[col]]+=1
                if col in ['Port_of_Clearance','Declared_Country_Name','Declared_Ref_HS_Code']:recent[(i,col)].append((day,r[col]))
            counts[('agent',r['AgentNTN'])][i]+=1; counts[('supplier',r['Exporter_ID'])][i]+=1
    return pd.DataFrame(output)
