"""Redraw report Figures 2-3 from Member_A_final tables (renamed legend/title; adds relative-error panel).
Usage: python report_updates/member_a_replot_figures.py Member_A_final/tables report_updates
"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
T, OUT = sys.argv[1], sys.argv[2]
RAW='Chronos2_Calendar_DepartmentShares_Raw'; REC='Chronos2_Reconciled_TopDown_ForecastProportions'
LABELS={RAW:'Chronos-2 raw',REC:'Chronos-2 top-down','RandomForest_Direct7':'Random Forest',
        'SeasonalWeekdayMean_Selected':'Weekday mean (52 weeks)','SeasonalNaive_7d':'Seasonal naive (7 days)'}
order=list(LABELS); colors=['#215B85','#D07A26','#558A74','#818DA1','#B4BBC5']
ZIPS=['78701','78702','78703','78705','78722','78723','78751','78752','78756']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
def save(fig,name):
    fig.tight_layout(); fig.savefig(f'{OUT}/{name}.png',dpi=180,bbox_inches='tight'); fig.savefig(f'{OUT}/{name}.pdf',bbox_inches='tight'); plt.close(fig)
hm=pd.read_csv(f'{T}/metrics_by_horizon.csv')
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for ax,level in zip(axes,['ZIP','TOTAL']):
    for model,color in zip(order,colors):
        q=hm[hm.split.eq('test')&hm.level.eq(level)&hm.model.eq(model)].sort_values('horizon')
        ax.plot(q.horizon,q.MAE,marker='o',label=LABELS[model],color=color)
    ax.set(xlabel='Days ahead',ylabel='MAE (requests/day)',title=level,xticks=range(1,8))
axes[1].legend(fontsize=8); save(fig,'02_test_by_horizon')
zm=pd.read_csv(f'{T}/metrics_by_zip.csv',dtype={'zip_code':str})
zm=zm[zm.split.eq('test')&zm.level.eq('ZIP')]
p=pd.read_csv(f'{T}/../data/all_predictions_with_actuals.csv',dtype={'zip_code':str})
mean=p[(p.split=='test')&(p.level=='ZIP')&(p.model==RAW)].groupby('zip_code').y_true.mean().reindex(ZIPS)
x=np.arange(len(ZIPS))
fig,ax=plt.subplots(figsize=(11,4.7))
for j,(model,color) in enumerate(zip(order[:3],colors[:3])):
    q=zm[zm.model.eq(model)].set_index('zip_code').reindex(ZIPS)
    ax.bar(x+(j-1)*.25,q.MAE,width=.25,label=LABELS[model],color=color)
ax.set(xticks=x,xticklabels=ZIPS,ylabel='MAE (requests/day)',title='Test MAE by ZIP code'); ax.legend(fontsize=9)
save(fig,'03_test_by_zip')
fig,axes=plt.subplots(1,2,figsize=(12,4.3))
for ax,norm in zip(axes,[False,True]):
    for j,(model,color) in enumerate(zip(order[:3],colors[:3])):
        q=zm[zm.model.eq(model)].set_index('zip_code').reindex(ZIPS).MAE
        v=q/mean*100 if norm else q
        ax.bar(x+(j-1)*.25,v,width=.25,label=LABELS[model],color=color)
    ax.set(xticks=x,xticklabels=ZIPS,xlabel='ZIP code',
           ylabel='MAE / mean test demand (%)' if norm else 'MAE (requests/day)',
           title='(b) Relative to mean demand' if norm else '(a) Absolute error')
    ax.tick_params(axis='x',rotation=45)
axes[0].legend(fontsize=8); save(fig,'03b_test_by_zip_abs_and_relative')
print((zm[zm.model.eq(RAW)].set_index('zip_code').reindex(ZIPS).MAE/mean*100).round(1).to_dict())
