"""Profile-based simulation. All entities, tariffs and prices are fictional."""
import numpy as np
import pandas as pd

CATEGORIES=['port_switch','underpricing','overpricing','commodity_switch','country_switch','quantity','value','filing_spike','agent_switch','dormant_reactivation','tax_rate','supplier_switch','transport_switch','route_switch','compound']
PORTS=['Port Qasim','Karachi Port','Gwadar']
COUNTRIES=['China','UAE','Japan','Germany','Malaysia','Brazil','Thailand','USA']
def generate(n=100000,seed=42):
    rng=np.random.default_rng(seed); m=1500
    # Heavy-tailed trader activity and coherent sector-specific commodity baskets.
    weights=rng.lognormal(0,1.1,m); weights/=weights.sum()
    ids=rng.choice(m,n,p=weights); day=np.sort(rng.integers(0,730,n)); sector=rng.integers(0,20,m)
    port=rng.choice(3,m,p=[.49,.48,.03]); country=rng.integers(0,8,m); agent=rng.integers(0,200,m); supplier=rng.integers(0,1000,m)
    hs=sector[ids]*25+rng.integers(0,5,n); p=port[ids].copy(); c=country[ids].copy(); a=agent[ids].copy(); s=supplier[ids].copy()
    # Legitimate diversification: unusual relationships are not automatically positive labels.
    for arr,k,rate in [(p,3,.035),(c,8,.08),(a,200,.035),(s,1000,.08)]:
        mask=rng.random(n)<rate; arr[mask]=rng.integers(0,k,mask.sum())
    grade=rng.integers(0,2,n); base=rng.lognormal(4.6,1,500); typical_qty=rng.lognormal(6,1,500); tariff=rng.uniform(.05,.25,500)
    mode=np.where(rng.random(n)<.95,'Sea','Air'); route=c*3+rng.integers(0,2,n); regime=rng.choice(['Standard','Concession'],n,p=[.92,.08]); price_mult=rng.lognormal(0,.16,n); qty_mult=rng.lognormal(0,.45,n); tax_mult=np.ones(n)
    truth=np.full(n,'normal',object); severity=np.full(n,'none',object)
    eligible=np.flatnonzero(day>=120); chosen=rng.choice(eligible,int(n*.02),replace=False)
    for j,i in enumerate(chosen):
        typ=CATEGORIES[j%len(CATEGORIES)]; truth[i]=typ; level=rng.choice([.35,.65,.9]); severity[i]={.35:'subtle',.65:'moderate',.9:'severe'}[level]
        if typ in ['port_switch','compound']: p[i]=(port[ids[i]]+1)%3
        if typ in ['underpricing','compound']: price_mult[i]*=1-level
        if typ=='overpricing': price_mult[i]*=1/(1-level)
        if typ=='commodity_switch': hs[i]=(hs[i]+rng.integers(25,475))%500
        if typ=='country_switch': c[i]=(country[ids[i]]+rng.integers(1,8))%8; route[i]=c[i]*3
        if typ=='quantity': qty_mult[i]*=1/(1-level)**2
        if typ=='value': qty_mult[i]*=1/(1-level); price_mult[i]*=1/(1-level)
        if typ=='agent_switch': a[i]=(agent[ids[i]]+73)%200
        if typ=='supplier_switch': s[i]=(supplier[ids[i]]+333)%1000
        if typ=='transport_switch': mode[i]='Air'
        if typ=='route_switch': route[i]=c[i]*3+2
        if typ=='tax_rate': tax_mult[i]=1-level
        if typ=='filing_spike':
            # Reassign a burst of earlier transactions to this trader, preserving dates.
            candidates=np.flatnonzero((day>=day[i]-6)&(day<day[i])&(truth=='normal'))
            take=rng.choice(candidates,min(12,len(candidates)),replace=False); ids[take]=ids[i]; hs[take]=sector[ids[i]]*25+rng.integers(0,5,len(take)); p[take]=port[ids[i]]; c[take]=country[ids[i]]; a[take]=agent[ids[i]]; s[take]=supplier[ids[i]]; route[take]=c[take]*3
        if typ=='dormant_reactivation':
            # Shift this trader's intervening normal filings to a peer with matching sector.
            peer=np.flatnonzero((sector==sector[ids[i]])&(np.arange(m)!=ids[i])); mask=(ids==ids[i])&(day>=day[i]-150)&(day<day[i])&(truth=='normal'); ids[mask]=rng.choice(peer,mask.sum()); qty_mult[i]*=3
    price=base[hs]*(1+.25*grade)*(1+.08*np.sin(day/58)+day*.0002)*price_mult
    qty=np.maximum(1,np.round(typical_qty[hs]*qty_mult)); fx=275+day*.035+3*np.sin(day/45); value=price*qty*fx; rate=tariff[hs]*np.where(regime=='Concession',.45,1)*tax_mult
    df=pd.DataFrame({'GD_NO_Complete':[f'SYN-GD-{i:07}' for i in range(n)],'GD_Date':pd.Timestamp('2024-01-01')+pd.to_timedelta(day,unit='D'),'ImporterNTN':ids+1000000,'Declared_Ref_HS_Code':[f'{(h//25+1):02}{h%25:04}' for h in hs],'Port_of_Clearance':np.array(PORTS)[p],'Collectorate_Name':np.array(PORTS)[p],'Terminal_Name':np.array(['QICT','KICT','Gwadar Terminal'])[p],'Declared_Country_Name':np.array(COUNTRIES)[c],'AgentNTN':a+2000000,'Exporter_ID':s+3000000,'TransportNature':mode,'Port_of_Loading':['ROUTE-'+str(x) for x in route],'Product_Grade':grade,'Product_Condition':'New','Declared_UOM':np.where(hs//25<10,'KG','PCS'),'Declared_Currency_Abbreviation':'USD','Exchange_Rate':fx,'Declared_Unit_Price':price.round(4),'Declared_quantity':qty,'Declared_Value':value.round(2),'Declared_Tax':(value*rate).round(2),'Tax_Regime':regime,'Net_Weight_KG':(qty*np.where(hs//25<10,1,2+hs%5)*rng.lognormal(0,.05,n)).round(2),'Container_Count':np.maximum(1,np.ceil(qty/20000)).astype(int)})
    return df,pd.DataFrame({'GD_NO_Complete':df.GD_NO_Complete,'Injected_Anomaly':(truth!='normal').astype(int),'Anomaly_Type':truth,'Severity':severity})
