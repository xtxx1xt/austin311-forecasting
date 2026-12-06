"""Independent evaluation of supplied team forecasts; no fitting or test tuning.

Run: python member_a_evaluate.py
All inputs are copied under inputs/. No access to the original project is needed.
"""
# %% 1. Configuration
from pathlib import Path
import ast
import hashlib
import json
import platform
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
B = ROOT / 'inputs/Member_B_final'
C = ROOT / 'inputs/member_c_outputs'
DATA = ROOT / 'data'
TABLES = ROOT / 'tables'
FIGURES = ROOT / 'figures'
for directory in [DATA, TABLES, FIGURES]:
    directory.mkdir(exist_ok=True)
RAW = 'Chronos2_Calendar_DepartmentShares_Raw'
REC = 'Chronos2_Reconciled_TopDown_ForecastProportions'
KEY = ['split', 'forecast_origin', 'target_date', 'zip_code']
COLS = KEY + ['horizon', 'model', 'y_pred']
LABELS = {RAW: 'Chronos-2 raw', REC: 'Chronos-2 reconciled',
          'RandomForest_Direct7': 'Random Forest',
          'SeasonalWeekdayMean_Selected': 'Weekday mean (52 weeks)',
          'SeasonalNaive_7d': 'Seasonal naive (7 days)'}
CHECKS = []

def check(name, condition, detail):
    CHECKS.append({'check': name, 'status': 'PASS' if condition else 'FAIL', 'detail': detail})
    if not condition:
        pd.DataFrame(CHECKS).to_csv(TABLES/'audit_checks.csv', index=False)
        raise AssertionError(name + ': ' + str(detail))

def close(name, actual, expected, atol=1e-8):
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    delta = float(np.max(np.abs(a-b))) if a.size else 0.0
    check(name, a.shape == b.shape and np.allclose(a, b, atol=atol, rtol=0),
          f'maximum absolute difference={delta:.12g}; tolerance={atol}')

def read_predictions(path):
    return pd.read_csv(path, dtype={'zip_code': str},
                       parse_dates=['forecast_origin', 'target_date'])

# %% 2. Audit and recover the shared daily panel
dept = pd.read_csv(C/'department_top5.csv', dtype={'Zip Code': str}, parse_dates=['Date'])
base_columns = ['Date', 'Zip Code', 'Request Count', 'day_of_week', 'is_weekend',
                'month', 'is_holiday', 'holiday_name']
base = dept[base_columns].copy().sort_values(['Date', 'Zip Code'])
ZIPS = sorted(z for z in base['Zip Code'].unique() if z != 'TOTAL')
NODES = ZIPS + ['TOTAL']
Y = base.pivot(index='Date', columns='Zip Code', values='Request Count')[NODES].sort_index()
check('daily panel completeness', len(ZIPS) == 9 and len(base) == 10960 and
      not base.duplicated(['Date','Zip Code']).any() and Y.notna().all().all() and
      Y.index.equals(pd.date_range('2023-01-01','2025-12-31')),
      '1,096 dates x (9 ZIP codes + their aggregate)')
check('nonnegative integer actual counts', np.isfinite(Y).all().all() and
      (Y >= 0).all().all() and np.equal(Y, np.round(Y)).all().all(), 'Request Count')
close('actual TOTAL equals nine-ZIP sum', Y.TOTAL, Y[ZIPS].sum(axis=1), atol=0)
DCOLS = [f'department_{i:02d}' for i in range(1,6)] + ['department_other']
check('department counts nonnegative', np.isfinite(dept[DCOLS]).all().all() and
      dept[DCOLS].ge(0).all().all(), '5 departments plus OTHER')
close('department counts partition every target', dept[DCOLS].sum(axis=1), dept['Request Count'], 0)
for column in DCOLS:
    d = dept.pivot(index='Date', columns='Zip Code', values=column)
    close('department aggregate '+column, d.TOTAL, d[ZIPS].sum(axis=1), 0)
cal = base.drop_duplicates('Date').set_index('Date')
check('calendar consistent across ZIPs', base.groupby('Date')[base_columns[3:-1]].nunique().eq(1).all().all(),
      'weekday, weekend, month, holiday flag')
close('weekday encoding', cal.day_of_week, cal.index.dayofweek, 0)
close('month encoding', cal.month, cal.index.month, 0)
close('weekend encoding', cal.is_weekend, (cal.index.dayofweek >= 5).astype(int), 0)
check('holiday flags binary', cal.is_holiday.isin([0,1]).all(),
      'Holiday semantics retained as supplied; not revalidated against an external calendar.')
base.to_csv(DATA/'Austin_311_UT_daily_training.csv', index=False, date_format='%Y-%m-%d')
actuals = base[['Date','Zip Code','Request Count']].rename(
    columns={'Date':'target_date','Zip Code':'zip_code','Request Count':'y_true'})

# %% 3. Verify shared forecast dates and C -> B equality
team = pd.concat([read_predictions(B/'member_b_validation_predictions.csv'),
                  read_predictions(B/'member_b_final_test_predictions.csv')], ignore_index=True)
check('model set', set(team.model) == set(LABELS), '5 supplied final comparison models')
check('prediction values', team[COLS].notna().all().all() and
      np.isfinite(team.y_pred).all() and team.y_pred.ge(0).all(), 'Finite, nonnegative, no missing fields')
check('unique prediction keys', not team.duplicated(KEY+['model']).any(), 'one forecast per model/key')
check('horizon and dates', (team.target_date-team.forecast_origin).dt.days.eq(team.horizon).all()
      and team.horizon.isin(range(1,8)).all(), 'horizon = target_date - origin, 1 through 7')
windows = team[['split','forecast_origin']].drop_duplicates().sort_values(['split','forecast_origin'])
windows['target_start'] = windows.forecast_origin + pd.Timedelta(days=1)
windows['target_end'] = windows.forecast_origin + pd.Timedelta(days=7)
for split, start, n in [('validation','2024-12-31',25), ('test','2025-06-30',26)]:
    origins = pd.date_range(start, periods=n, freq='7D')
    sw = windows[windows.split.eq(split)]
    check(split+' origins', sw.forecast_origin.tolist() == origins.tolist(), f'{n} weekly origins')
    expected = pd.DataFrame([(split, o, o+pd.Timedelta(days=h), z, h)
        for o in origins for h in range(1,8) for z in NODES], columns=KEY+['horizon'])
    for model in LABELS:
        q = team[team.split.eq(split) & team.model.eq(model)]
        joined = expected.merge(q[KEY+['horizon']], on=KEY+['horizon'], how='outer',
                                validate='one_to_one', indicator=True)
        check(split+' complete keys: '+model, joined['_merge'].eq('both').all(),
              f'{len(expected)} aligned rows, identical dates and population')
    cp = read_predictions(C/f'tsfm_{split}_predictions.csv')
    bp = team[team.split.eq(split) & team.model.eq(RAW)]
    matched = cp.merge(bp, on=KEY+['horizon'], how='outer', suffixes=('_c','_b'),
                       validate='one_to_one', indicator=True)
    check(split+' C/B full key match', matched['_merge'].eq('both').all(), 'No missing or extra records')
    check(split+' C label', cp.model.eq('Selected_TSFM').all(), 'Selected_TSFM is relabeled explicitly in B')
    close(split+' C/B forecast equality', matched.y_pred_c, matched.y_pred_b, 0)
windows.to_csv(DATA/'forecast_windows.csv', index=False, date_format='%Y-%m-%d')

# %% 4. Independently reproduce seasonal forecasts and reconciliation
for split in ['validation','test']:
    sub = team[team.split.eq(split)]
    for weeks, model in [(1,'SeasonalNaive_7d'),(52,'SeasonalWeekdayMean_Selected')]:
        p = sub[sub.model.eq(model)].sort_values(KEY)
        expected = [np.mean([Y.loc[row.target_date-pd.Timedelta(days=7*k),row.zip_code]
                    for k in range(1,weeks+1)]) for row in p.itertuples()]
        close(split+' seasonal reproduction '+str(weeks), p.y_pred, expected)
    raw = sub[sub.model.eq(RAW)].pivot(index=['forecast_origin','target_date'],
                                      columns='zip_code', values='y_pred')[NODES]
    rec = sub[sub.model.eq(REC)].pivot(index=['forecast_origin','target_date'],
                                      columns='zip_code', values='y_pred')[NODES].reindex(raw.index)
    bottom = raw[ZIPS].to_numpy()
    shares = np.zeros_like(bottom)
    totals = bottom.sum(axis=1)
    nonzero = totals > 0
    shares[nonzero] = bottom[nonzero] / totals[nonzero,None]
    for i in np.flatnonzero(~nonzero):
        origin = raw.index[i][0]
        hist = Y.loc[origin-pd.Timedelta(days=27):origin,ZIPS].sum().to_numpy(float)
        shares[i] = hist/hist.sum() if hist.sum() else np.full(len(ZIPS),1/len(ZIPS))
    expected = shares*raw.TOTAL.to_numpy()[:,None]
    close(split+' independent top-down ZIP formula', rec[ZIPS], expected)
    close(split+' top-down TOTAL preserved', rec.TOTAL, raw.TOTAL)
    close(split+' reconciliation coherence', rec.TOTAL, rec[ZIPS].sum(axis=1))
    check(split+' top-down nonnegative', rec.ge(0).all().all(), 'Nonnegative fractional point forecasts')

# %% 5. Independently score all forecasts and select reconciliation on validation only
scored = team.merge(actuals, on=['target_date','zip_code'], how='left', validate='many_to_one')
check('all actuals matched', scored.y_true.notna().all(), 'No dropped targets')
scored['level'] = np.where(scored.zip_code.eq('TOTAL'),'TOTAL','ZIP')
scored['error'] = scored.y_pred-scored.y_true
scored['absolute_error'] = scored.error.abs()
scored['squared_error'] = scored.error**2
scored['month'] = scored.target_date.dt.strftime('%Y-%m')

def metrics(frame, extra=None):
    groups = ['split','model','level'] + (extra or [])
    t = frame.groupby(groups, as_index=False).agg(MAE=('absolute_error','mean'),
        MSE=('squared_error','mean'), bias=('error','mean'), n=('error','size'))
    t['RMSE'] = np.sqrt(t.pop('MSE'))
    return t[groups+['MAE','RMSE','bias','n']]

def scored_predictions(p):
    q = p.merge(actuals, on=['target_date','zip_code'], validate='many_to_one')
    q['level'] = np.where(q.zip_code.eq('TOTAL'),'TOTAL','ZIP')
    q['error'] = q.y_pred-q.y_true
    q['absolute_error'] = q.error.abs()
    q['squared_error'] = q.error**2
    return q

candidate_records = []
vraw = team[team.split.eq('validation') & team.model.eq(RAW)]
vw = vraw.pivot(index=['split','forecast_origin','target_date'], columns='zip_code', values='y_pred')[NODES]
S = np.vstack([np.eye(9),np.ones((1,9))])
scale = np.sqrt(S.sum(axis=1))
for method in ['BottomUp','TopDown_ForecastProportions','NN_OLS','NN_WLS_Structural']:
    rows = []
    for (split,origin,date), row in vw.iterrows():
        values = row.to_numpy(float)
        if method == 'BottomUp':
            btm = values[:-1]
        elif method == 'TopDown_ForecastProportions':
            btm = values[:-1]
            hist = Y.loc[origin-pd.Timedelta(days=27):origin,ZIPS].sum().to_numpy(float)
            proportions = btm/btm.sum() if btm.sum() else hist/hist.sum() if hist.sum() else np.ones(9)/9
            btm = values[-1]*proportions
        elif method == 'NN_OLS':
            btm = nnls(S,values,maxiter=900)[0]
        else:
            btm = nnls(S/scale[:,None],values/scale,maxiter=900)[0]
        for z,pred in zip(NODES,S@btm):
            rows.append((split,origin,date,z,(date-origin).days,method,pred))
    candidate_records.append(metrics(scored_predictions(pd.DataFrame(rows,columns=COLS))))
candidate_scores = pd.concat(candidate_records, ignore_index=True)
candidate_wide = candidate_scores.pivot(index='model',columns='level',values=['MAE','RMSE'])
candidate_wide.columns = [f'{level}_{metric}' for metric,level in candidate_wide.columns]
candidate_wide = candidate_wide.reset_index().sort_values(['ZIP_MAE','TOTAL_MAE','ZIP_RMSE','model'])
check('validation reconciliation selection', candidate_wide.iloc[0].model == 'TopDown_ForecastProportions',
      'Independent comparison of 4 coherent methods; test errors never enter selection')
candidate_wide.to_csv(TABLES/'reconciliation_validation_recomputed.csv', index=False)
all_metrics = metrics(scored)
existing = pd.read_csv(B/'final_test_metrics.csv')
comp = all_metrics[all_metrics.split.eq('test')].merge(existing,
        on=['split','model','level'], how='outer', validate='one_to_one', suffixes=('_new','_old'), indicator=True)
check('final metrics full key match', comp['_merge'].eq('both').all(), 'All 10 model-level rows')
for metric in ['MAE','RMSE','n']:
    close('B final metric reproduction '+metric,comp[metric+'_new'],comp[metric+'_old'])
tuning = pd.read_csv(C/'tsfm_validation_tuning.csv')
selected_tuning = tuning[tuning.experiment.eq('shares_department_top5_full_1096_joint_zip')]
for level in ['ZIP','TOTAL']:
    new = all_metrics[all_metrics.split.eq('validation') & all_metrics.model.eq(RAW) & all_metrics.level.eq(level)].iloc[0]
    old = selected_tuning[selected_tuning.level.eq(level)].iloc[0]
    close('C selected validation metrics '+level,[new.MAE,new.RMSE],[old.MAE,old.RMSE],1e-5)
ranked = tuning[tuning.level.eq('ZIP')].sort_values(['MAE','RMSE'])
check('C selected configuration best among supplied validation rows',
      ranked.iloc[0].experiment == 'shares_department_top5_full_1096_joint_zip',
      f'{len(ranked)} configurations supplied; not all project experiments are present')
changes = []
for split in ['validation','test']:
    for level in ['ZIP','TOTAL']:
        sub = all_metrics[all_metrics.split.eq(split) & all_metrics.level.eq(level)].set_index('model')
        for metric in ['MAE','RMSE']:
            old,new = sub.loc[RAW,metric],sub.loc[REC,metric]
            changes.append(dict(split=split,level=level,metric=metric,raw=old,reconciled=new,
                error_reduction=old-new,improvement_pct=100*(old-new)/old))
changes = pd.DataFrame(changes)
original_changes = pd.read_csv(B/'reconciliation_before_after.csv')
cc = changes.merge(original_changes,on=['split','level','metric'],suffixes=('_new','_old'),validate='one_to_one')
for metric in ['raw','reconciled','error_reduction','improvement_pct']:
    close('B before/after '+metric,cc[metric+'_new'],cc[metric+'_old'])

# %% 6. Exercise the actual C preprocessing and dispatch code without GPU inference
source = (C/'ECE381K_Austin311_C.py').read_text()
tree = ast.parse(source)
functions = [n for n in tree.body if isinstance(n,ast.FunctionDef) and
             n.name in ['as_binary','encode_calendar','get_inputs','predict_chronos']]
env = {'pd':pd,'np':np,'H':7,'IDS':NODES,
       'holiday_names':sorted(base.loc[base.Date.le('2024-12-31'),'holiday_name'].dropna().astype(str).unique())}
exec(compile(ast.Module(body=functions,type_ignores=[]),'<C selected helper functions>','exec'),env)
ordered = dept.sort_values(['Zip Code','Date']).reset_index(drop=True)
encoded, known_cols = env['encode_calendar'](ordered)
share_cols = []
for k in [7,28]:
    denom = encoded.groupby('Zip Code')['Request Count'].transform(lambda s:s.rolling(k,min_periods=1).sum())
    for column in DCOLS:
        name = f'{column}_share{k}'
        numerator = encoded.groupby('Zip Code')[column].transform(lambda s:s.rolling(k,min_periods=1).sum())
        encoded[name] = (numerator/denom.replace(0,np.nan)).fillna(0)
        share_cols.append(name)
info = {'df':encoded,'targets':['Request Count'],'past':share_cols,'future':known_cols}
class CaptureModel:
    def __init__(self): self.calls=[]
    def predict_df(self,context,**kwargs):
        self.calls.append((context.copy(),kwargs))
        f = kwargs['future_df'][['id','timestamp']].copy()
        f['0.5'] = 0.0
        return f
capture = CaptureModel()
env['model'] = capture
for row in windows.itertuples():
    hist,future = env['get_inputs'](info,row.forecast_origin,1096)
    check('C context cutoff '+str(row.forecast_origin.date()), hist.Date.le(row.forecast_origin).all(),
          f'{hist.groupby("Zip Code").size().min()} historical days per series')
    check('C future fields '+str(row.forecast_origin.date()),
          set(future.columns) == {'Zip Code','Date',*known_cols} and
          future.Date.gt(row.forecast_origin).all(), 'Only calendar features, identifiers, dates')
    if row.forecast_origin in [windows.forecast_origin.min(),windows.forecast_origin.max()]:
        raw_hist = ordered[ordered.Date.le(row.forecast_origin)].copy()
        for k in [7,28]:
            sums = raw_hist.groupby('Zip Code')[DCOLS+['Request Count']].tail(k).groupby(raw_hist['Zip Code']).sum(numeric_only=True)
            # Compare each final rolling share against a direct trailing sum.
            last = hist.groupby('Zip Code').tail(1).set_index('Zip Code').reindex(NODES)
            for col in DCOLS:
                expected = (sums[col]/sums['Request Count'].replace(0,np.nan)).fillna(0).reindex(NODES)
                close(f'C trailing share {row.forecast_origin.date()} {col} {k}',last[f'{col}_share{k}'],expected)
        capture.calls=[]
        env['predict_chronos'](hist,future,info['targets'],share_cols,known_cols,'joint_zip')
        check('C joint ZIP/TOTAL separation '+str(row.forecast_origin.date()),
              len(capture.calls)==2 and capture.calls[0][0].id.nunique()==9 and
              capture.calls[1][0].id.str.startswith('TOTAL__').all(),
              'Actual helper exercised with a capture-only model; no Chronos inference')
        for context,kwargs in capture.calls:
            check('C predict_df boundary '+str(row.forecast_origin.date())+str(context.id.nunique()),
                  context.timestamp.le(row.forecast_origin).all() and kwargs['cross_learning'] is True and
                  'target' not in kwargs['future_df'].columns and
                  not set(share_cols).intersection(kwargs['future_df'].columns),
                  'Future contains neither targets nor historical-only department shares')

# %% 7. Export unified evaluation tables
all_metrics.to_csv(TABLES/'all_metrics.csv',index=False)
changes.to_csv(TABLES/'reconciliation_before_after.csv',index=False)
scored.to_csv(DATA/'all_predictions_with_actuals.csv',index=False,date_format='%Y-%m-%d')
team.sort_values(KEY+['model']).to_csv(DATA/'all_team_predictions.csv',index=False,date_format='%Y-%m-%d')
for split in ['validation','test']:
    m = all_metrics[all_metrics.split.eq(split)]
    w = m.pivot(index='model',columns='level',values=['MAE','RMSE'])
    w.columns = [f'{level}_{metric}' for metric,level in w.columns]
    w = w.reset_index().sort_values(['ZIP_MAE','TOTAL_MAE','ZIP_RMSE'])
    w['validation_selected'] = w.model.eq(REC)
    w.to_csv(TABLES/f'{split}_leaderboard.csv',index=False)
for name,groups in [('by_zip',['zip_code']),('by_horizon',['horizon']),
                    ('by_window',['forecast_origin']),('by_month',['month'])]:
    metrics(scored,groups).to_csv(TABLES/f'metrics_{name}.csv',index=False,date_format='%Y-%m-%d')
coherence_rows=[]
for (split,model),g in team.groupby(['split','model']):
    w = g.pivot(index=['forecast_origin','target_date'],columns='zip_code',values='y_pred')[NODES]
    gap = (w.TOTAL-w[ZIPS].sum(axis=1)).abs()
    coherence_rows.append({'split':split,'model':model,'mean_absolute_gap':gap.mean(),
                            'max_absolute_gap':gap.max(),'coherent_at_1e8':gap.max()<1e-8})
pd.DataFrame(coherence_rows).to_csv(TABLES/'coherence.csv',index=False)
periods=[]
for name,lo,hi in [('training','2023-01-01','2024-12-31'),('validation','2025-01-01','2025-06-30'),('test','2025-07-01','2025-12-31')]:
    period = Y.loc[lo:hi,ZIPS]
    days = windows[windows.split.eq(name)] if name!='training' else None
    periods.append({'split':name,'period_start':lo,'period_end':hi,'calendar_days':len(period),
        'raw_requests_in_selected_zips':int(period.sum().sum()),
        'evaluation_windows':0 if days is None else len(days),
        'evaluation_target_days':0 if days is None else len(days)*7,
        'first_scored_date':'' if days is None else str(days.target_start.min().date()),
        'last_scored_date':'' if days is None else str(days.target_end.max().date())})
pd.DataFrame(periods).to_csv(TABLES/'data_and_split_summary.csv',index=False)
zip_summary = Y[ZIPS].agg(['sum','mean','std','max']).T.rename_axis('zip_code').reset_index()
zip_summary.to_csv(TABLES/'selected_zip_summary.csv',index=False)
pd.DataFrame(CHECKS).to_csv(TABLES/'audit_checks.csv',index=False)

# %% 8. Produce final comparison plots
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.facecolor':'white'})
order = list(LABELS)
colors = ['#215B85','#D07A26','#558A74','#818DA1','#B4BBC5']
def save(fig,name):
    fig.tight_layout()
    fig.savefig(FIGURES/(name+'.png'),dpi=180,bbox_inches='tight')
    fig.savefig(FIGURES/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(12,7.6))
for ax,(level,metric) in zip(axes.flat,[('ZIP','MAE'),('ZIP','RMSE'),('TOTAL','MAE'),('TOTAL','RMSE')]):
    q=all_metrics.query("split == 'test'").query('level == @level').set_index('model').reindex(order)
    bars=ax.barh([LABELS[x] for x in order],q[metric],color=colors)
    ax.invert_yaxis(); ax.bar_label(bars,fmt='%.3f',padding=4,fontsize=9)
    ax.set_xlim(0,q[metric].max()*1.2); ax.set_xlabel(f'{level} {metric} (requests/day)')
fig.suptitle('Final test comparison: 26 shared seven-day windows',fontsize=15)
save(fig,'01_final_test_comparison')
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
hm=metrics(scored,['horizon'])
for ax,level in zip(axes,['ZIP','TOTAL']):
    for model,color in zip(order,colors):
        q=hm[hm.split.eq('test') & hm.level.eq(level) & hm.model.eq(model)].sort_values('horizon')
        ax.plot(q.horizon,q.MAE,marker='o',label=LABELS[model],color=color)
    ax.set(xlabel='Days ahead',ylabel='MAE (requests/day)',title=level,xticks=range(1,8))
axes[1].legend(fontsize=8);save(fig,'02_test_by_horizon')
zm=metrics(scored,['zip_code'])
fig,ax=plt.subplots(figsize=(11,4.7));x=np.arange(len(ZIPS))
for j,(model,color) in enumerate(zip(order[:3],colors[:3])):
    q=zm[zm.split.eq('test') & zm.model.eq(model)].set_index('zip_code').reindex(ZIPS)
    ax.bar(x+(j-1)*.25,q.MAE,width=.25,label=LABELS[model],color=color)
ax.set(xticks=x,xticklabels=ZIPS,ylabel='MAE (requests/day)',title='Test accuracy for each selected ZIP code')
ax.legend(fontsize=9);save(fig,'03_test_by_zip')
wm=metrics(scored,['forecast_origin'])
fig,ax=plt.subplots(figsize=(11,4.6))
for model,color in zip(order,colors):
    q=wm[wm.split.eq('test') & wm.level.eq('ZIP') & wm.model.eq(model)].sort_values('forecast_origin')
    ax.plot(q.forecast_origin,q.MAE,label=LABELS[model],color=color,linewidth=1.6)
ax.set(ylabel='ZIP MAE (requests/day)',xlabel='Forecast origin',title='Test error across all 26 windows')
ax.legend(fontsize=8,ncol=2);save(fig,'04_test_by_window')
fig,axes=plt.subplots(2,1,figsize=(11,6.7))
axes[0].plot(Y.index,Y.TOTAL,color='#215B85',linewidth=.8)
axes[0].axvspan(pd.Timestamp('2023-01-01'),pd.Timestamp('2024-12-31'),alpha=.07,color='blue')
axes[0].axvspan(pd.Timestamp('2025-01-01'),pd.Timestamp('2025-06-30'),alpha=.1,color='orange')
axes[0].axvspan(pd.Timestamp('2025-07-01'),pd.Timestamp('2025-12-31'),alpha=.08,color='green')
axes[0].set(ylabel='Requests/day',title='Observed demand in the nine selected ZIP codes')
axes[1].bar(ZIPS,Y[ZIPS].sum(),color='#558A74')
axes[1].set(ylabel='Requests, 2023–2025',xlabel='ZIP code')
save(fig,'05_data_overview')
origin=windows[windows.split.eq('test')].forecast_origin.min()
q=scored[scored.forecast_origin.eq(origin) & scored.zip_code.eq(ZIPS[0])]
fig,ax=plt.subplots(figsize=(10,4.5))
obs=q.drop_duplicates('target_date').sort_values('target_date')
ax.plot(obs.target_date,obs.y_true,color='black',marker='o',label='Observed',linewidth=2)
for model,color in zip(order,colors):
    v=q[q.model.eq(model)].sort_values('target_date')
    ax.plot(v.target_date,v.y_pred,label=LABELS[model],color=color,marker='.')
ax.set(ylabel='Requests/day',title=f'First test window: ZIP {ZIPS[0]}, origin {origin.date()}')
ax.legend(fontsize=8,ncol=2);fig.autofmt_xdate();save(fig,'06_first_test_window')
environment={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
             'matplotlib':matplotlib.__version__,'inference_rerun':False,'models_retrained':False,
             'evaluation':'Independent scoring of existing supplied forecasts; no test tuning'}
(ROOT/'evaluation_environment.json').write_text(json.dumps(environment,indent=2))
print(f'Completed {len(CHECKS)} independent checks; all passed.')
print(pd.read_csv(TABLES/'test_leaderboard.csv').to_string(index=False))
