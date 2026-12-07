"""Three analytical charts using declared data and held-out predictions."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE={'Flagged':'#E45756','Not flagged':'#149E9A'}

def pct_chart(a, history, pct, uom, currency):
    keys=['declared_ref_hs_code','declared_uom','declared_currency_abbreviation']
    def subset(d):
        return d[(d[keys[0]]==pct)&(d[keys[1]]==uom)&(d[keys[2]]==currency)]
    x=subset(a).copy(); h=subset(history)
    x['Status']=x.review_flag.map({True:'Flagged',False:'Not flagged'})
    fig=px.scatter(x,x='declared_quantity',y='declared_unit_price',color='Status',color_discrete_map=PALETTE,log_x=True,log_y=True,hover_data=['tracking_id','importerntn','port_of_shipment'],labels={'declared_quantity':f'Quantity ({uom})','declared_unit_price':f'Unit price ({currency})'},title=f'PCT {pct} | price and quantity deviations')
    if len(h)>=5:
        q=h.declared_unit_price.quantile([.25,.5,.75]);fig.add_hrect(y0=q.loc[.25],y1=q.loc[.75],fillcolor='#149E9A',opacity=.12,line_width=0,annotation_text='Training IQR');fig.add_hline(y=q.loc[.5],line_dash='dash',line_color='#147D78',annotation_text='Training median')
    return fig,len(h)

def trader_chart(a,history,ntn):
    x=a[a.importerntn==ntn].sort_values('gd_date').copy();h=history[history.importerntn==ntn];med=h.declared_value.median()
    x['Status']=x.review_flag.map({True:'Flagged',False:'Not flagged'})
    x['Deviation (%)']=100*(x.declared_value/med-1) if med>0 else float('nan')
    x['New port vs training']=~x.port_of_shipment.isin(h.port_of_shipment) if len(h) else 'Unknown'
    fig=px.scatter(x,x='gd_date',y='declared_value',color='Status',color_discrete_map=PALETTE,hover_data=['tracking_id','declared_ref_hs_code','declared_quantity','declared_uom','port_of_shipment','New port vs training','Deviation (%)'],title=f'Trader {ntn} | declared value against historical behaviour',labels={'gd_date':'Declaration date','declared_value':'Declared value (USD)'})
    if len(h)>=5:
        fig.add_hrect(y0=h.declared_value.quantile(.25),y1=h.declared_value.quantile(.75),fillcolor='#149E9A',opacity=.12,line_width=0,annotation_text='Training IQR');fig.add_hline(y=med,line_dash='dash',line_color='#147D78',annotation_text='Training median')
    return fig,len(h)

def collectorate_chart(a):
    x=a.copy();days=sorted(x.gd_date.unique());split=days[len(days)//2];x['Period']=x.gd_date.ge(split).map({True:'Recent test period',False:'Earlier test period'})
    g=x.groupby(['collectorate_name','Period']).review_flag.agg(Declarations='size',Alerts='sum').reset_index();g['Flag rate (%)']=100*g.Alerts/g.Declarations
    g=g[g.Declarations>=30];eligible=g.groupby('collectorate_name').Period.nunique();g=g[g.collectorate_name.isin(eligible[eligible==2].index)]
    fig=px.bar(g,x='collectorate_name',y='Flag rate (%)',color='Period',barmode='group',color_discrete_map={'Earlier test period':'#5279ED','Recent test period':'#E45756'},hover_data=['Declarations','Alerts'],title='Collectorate | change in model-flagged rate',labels={'collectorate_name':'Collectorate'});fig.update_xaxes(tickangle=-25)
    return fig,pd.Timestamp(split),g

def render(st,a,d,chart):
    st.subheader('Trade patterns | pre-assessment risk analytics')
    st.caption('Held-out synthetic declarations; red means model-flagged, not confirmed fraud. Benchmarks for PCT and trader use training records only.')
    if a.empty: st.info('No scored declarations.');return
    history=d[d.gd_date<d.gd_date.iloc[int(len(d)*.7)]]
    st.markdown('#### 1. Unusual PCT behaviour')
    pct=st.selectbox('PCT / declared HS code',a.declared_ref_hs_code.value_counts().index,key='pct');pairs=a[a.declared_ref_hs_code==pct][['declared_uom','declared_currency_abbreviation']].drop_duplicates();uom,currency=st.selectbox('Comparable UOM and currency',list(pairs.itertuples(index=False,name=None)),format_func=lambda p:' / '.join(p));fig,n=pct_chart(a,history,pct,uom,currency);chart(fig);st.caption(f'Training benchmark: {n:,} comparable declarations. IQR is the middle 50%; it is not the model threshold. Benchmark omitted if fewer than five records.')
    st.markdown('#### 2. Unusual trader behaviour')
    ntn=st.selectbox('Trader NTN',a.importerntn.value_counts().index,key='trader');fig,n=trader_chart(a,history,ntn);chart(fig);st.caption(f'{n:,} training declarations. Hover for value deviation, quantity and new-port indicator. New ports are relative to training history; unusual values may reflect legitimate trade changes.')
    st.markdown('#### 3. Unusual collectorate behaviour')
    if a.gd_date.nunique()<2: st.info('At least two scored dates are required.');return
    fig,split,g=collectorate_chart(a);chart(fig);st.caption(f'Earlier versus recent held-out periods, split on {split.date()}. Minimum 30 declarations per collectorate in each period. Hover for counts. Changes can reflect trade mix, not collectorate misconduct.')
