import numpy as np
import pandas as pd
from .config import COLUMNS

def generate(n=100000, seed=42, rate=.02):
    r=np.random.default_rng(seed)
    hs=np.array([f'{1+i//25:02d}{1+i%25:02d}00' for i in range(500)])
    goods=np.array(['grain','textile','machine','chemical','metal','plastic','fruit','paper','tools','ceramic'])
    desc=np.array([f'{goods[i%10]} grade {i//10+1}' for i in range(500)])
    price=r.lognormal(3,1.2,500); tax=r.uniform(.05,.35,500); uom=np.where(np.arange(500)%3==0,'PCS','KG')
    countries=np.array(['China','UAE','Germany','Japan','Turkey','USA','Malaysia','Indonesia'])
    imp=r.choice(1500,n,p=(lambda x:x/x.sum())(1/(np.arange(1500)+20)**.65)); exp=(imp*7+r.integers(0,5,n))%1000; agent=imp%200
    h=(imp*3+r.integers(0,12,n))%500; c=(exp+r.choice([0,1,2,3],n,p=[.8,.1,.07,.03]))%8
    day=r.choice(730,n,p=(lambda x:x/x.sum())(1+.25*np.sin(np.arange(730)*2*np.pi/365)))
    p=price[h]*r.lognormal(0,.45,n); q=r.lognormal(5+(h%5)/3,.8,n); fp=p*r.choice([1,1.05,1.15],n,p=[.8,.15,.05]); fq=q.copy(); dh=h.copy(); dc=c.copy(); dt=tax[h].copy(); text=desc[h].copy().astype(object); chall=np.array([f'C{i:08d}' for i in range(n)]); filing=imp.copy()
    labels=np.full(n,'normal',object); severity=np.full(n,'none',object)
    ix=r.choice(n,int(n*rate),replace=False); types=np.array(['price','hs','quantity','route','description','importer','agent','tax']); r.shuffle(ix)
    for j,idx in enumerate(np.array_split(ix,8)):
        labels[idx]=types[j]; sev=r.integers(0,3,len(idx)); severity[idx]=np.array(['subtle','moderate','severe'])[sev]; f=np.array([1.3,2.5,6])[sev]
        if j==0:p[idx]/=f
        elif j==1:dh[idx]=(h[idx]+25*(sev+1))%500; dt[idx]=tax[dh[idx]]
        elif j==2:q[idx]/=f
        elif j==3:dc[idx]=(c[idx]+sev+1)%8
        elif j==4:text[idx]=np.array(['general goods','miscellaneous items','unknown cargo'])[sev]
        elif j==5:p[idx]*=f; fp[idx]*=f; exp[idx]=(exp[idx]+111)%1000
        elif j==6:chall[idx]=chall[np.maximum(0,idx-1)]; filing[idx]=(imp[idx]+1)%1500
        else:dt[idx]/=f
    p=p.round(4); q=q.round(4); fp=fp.round(4); fq=fq.round(4); dv=(p*q).round(2); tv=(fp*fq).round(2); dtx=(dv*dt).round(2); ttx=(tv*tax[h]).round(2)
    ntn=lambda a: np.array([f'{i:07d}' for i in a]); names=lambda a,s:np.array([f'Synthetic {s} {i:04d}' for i in a]); ports=np.array([f'{x} Port' for x in countries]); term=imp%20
    vals=[np.arange(n),names(np.arange(n),'GD'),ntn(imp),np.where(imp%5==0,'Export','Import'),ports[c],ports[c],(pd.Timestamp('2024-01-01')+pd.to_timedelta(day,unit='D')).strftime('%Y-%m-%d'),names(term%10,'Collectorate'),np.where(term%5==0,'Air','Sea'),names(term,'Terminal'),names(imp,'Importer'),names(imp,'Address I'),names(exp,'Exporter'),names(exp,'Address E'),ntn(filing),ntn(agent),chall,names(agent,'Agent'),countries[c],countries[dc],np.repeat('USD',n),np.repeat('USD',n),hs[h],hs[dh],uom[h],uom[dh],desc[h],hs[dh],hs[h],p,fp,q,fq,text,desc[h],tv,dv,(tv-dv).round(2),ttx,dtx,(ttx-dtx).round(2)]
    df=pd.DataFrame(dict(zip(COLUMNS,vals))); truth=pd.DataFrame({'tracking_id':np.arange(n),'is_injected_anomaly':labels!='normal','anomaly_type':labels,'anomaly_severity':severity})
    refs=pd.DataFrame({'hs_code':hs,'description':desc,'unit':uom,'illustrative_tax_rate':tax})
    return df,truth,refs

def corrupt(df,seed=42):
    r=np.random.default_rng(seed+1); d=df.copy(); log=[]
    for col,value in [('GD_Date','invalid'),('Declared_Unit_Price',-1),('Declared_quantity',0),('Declared_Currency_Abbreviation','XXX'),('Declared Description',None),('Declared_Value',-10),('Declared_UOM','invalid'),('ImporterNTN','bad'),('Declared_Ref_HS_Code','bad')]:
        ix=r.choice(len(d),max(1,len(d)//1000),replace=False); d.loc[ix,col]=value; log.append((col,len(ix)))
    ix=r.choice(len(d),max(1,len(d)//1000),replace=False); d.loc[ix,'GD_Date']=pd.to_datetime(d.loc[ix,'GD_Date'],errors='coerce').dt.strftime('%d/%m/%Y'); log.append(('mixed dates',len(ix)))
    dup=d.sample(frac=.001,random_state=seed); conflict=d.sample(frac=.001,random_state=seed+1).copy(); conflict['Declared_Value']+=100
    return pd.concat([d,dup,conflict],ignore_index=True),pd.DataFrame(log+[('exact duplicates',len(dup)),('conflicting duplicates',len(conflict))],columns=['defect','injected'])
