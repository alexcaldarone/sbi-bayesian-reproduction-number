"""Audit archived horizon metrics and report training-seed variability; no fitting."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sbi_bayesianreproductionnumber.evaluation.publication import apply_publication_style, MODEL_COLORS, save_pdf

p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,required=True)
p.add_argument('--output',type=Path,default=Path('review_results/05_horizons'))
a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True)
base=a.source_root/'results/horizon_scaling';analysis=base/'analysis'
runs=pd.read_csv(analysis/'per_run_summary.csv')
runs=runs.query("region == 'whole' and stratum == 'all'").copy()
assert set(runs['T'])=={100,200,308,400,500}
assert set(runs.training_seed)=={0,1,2}
assert not runs.duplicated(['method','T','training_seed','target']).any()
assert (runs.n_epidemics==200).all()
cases=pd.read_csv(analysis/'per_epidemic_metrics.csv').query("region == 'whole'")
cases.groupby(['method','T','training_seed','target','status']).size().rename('count').reset_index().to_csv(out/'condition_counts.csv',index=False)
errors=[]
for row in runs.itertuples():
    subset=cases.query('method == @row.method and T == @row.T and training_seed == @row.training_seed and target == @row.target')
    assert len(subset)==200
    for key in ('rmse','crps','coverage90'):
        actual=np.sqrt(subset.mse.mean()) if key=='rmse' else subset[key].mean()
        error=abs(actual-getattr(row,key));errors.append(error)
        assert error<1e-9,(row.method,row.T,row.target,key,error)
metrics=['rmse','crps','coverage90','ks_distance']
summary=runs.groupby(['method','T','target'])[metrics].agg(['mean','std','count'])
assert (summary.xs('count',axis=1,level=1)==3).all().all()
summary.columns=['_'.join(c) for c in summary.columns];summary=summary.reset_index()
summary.to_csv(out/'accuracy_mean_sample_sd.csv',index=False)
runs.to_csv(out/'full_evaluation_per_seed.csv',index=False)
provenance=[]
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
for method in ('bayesflow','cfm'):
 for t in (100,200,308,400,500):
  for seed in range(3):
   relative=Path(f'results/horizon_scaling/models/T{t:04d}/{method}/seed{seed}')
   cfgpath=a.source_root/relative/'config.json';cfg=json.loads(cfgpath.read_text())
   assert cfg['mean_kind']=='flat'
   evpath=base/f'evaluation/T{t:04d}/{method}/seed{seed}/evaluation_config.json'
   ev=json.loads(evpath.read_text());checkpoint=a.source_root/ev['checkpoint']
   provenance.append({'method':method,'T':t,'seed':seed,'checkpoint':ev['checkpoint'],
     'checkpoint_sha256':digest(checkpoint),'training_config_sha256':digest(cfgpath),
     'evaluation_config_sha256':digest(evpath),'mean_kind':cfg['mean_kind'],'n_post':ev['n_post'],
     'dataset':ev['dataset'],'hardware':ev['hardware']})
for name in ('training_scaling.csv','inference_timings.csv'):
 shutil.copy2(analysis/name,out/name)
report={'source_root':str(a.source_root),'per_run_summary_sha256':digest(analysis/'per_run_summary.csv'),
  'per_epidemic_metrics_sha256':digest(analysis/'per_epidemic_metrics.csv'),
  'evaluation':'all 200 epidemics per horizon, no regular-only filtering',
  'max_reaggregation_error':max(errors),'standard_deviation':'sample SD, ddof=1, across three training seeds',
  'nonfinite_rate_max':float(runs.nonfinite_rate.max()),
  'valid_counts':runs[['method','T','training_seed','target','n_epidemics','n_valid','nonfinite_rate']].to_dict('records'),
  'provenance':provenance,'KS':'Archived pooled KS distance; dependence across days means it is descriptive. No new KS p-values.',
  'limitations':'Metrics recomputed from per-epidemic caches; archived KS distances reused. No posterior sampling or MCMC reruns.'}
(out/'provenance.json').write_text(json.dumps(report,indent=2)+'\n')
apply_publication_style()
targets=list(summary.target.unique());print('Targets',targets,flush=True)
fig,axes=plt.subplots(len(targets),4,figsize=(8.0,2.8*len(targets)),squeeze=False,layout='constrained')
labels={'rmse':'RMSE','crps':'CRPS','coverage90':'90% coverage','ks_distance':'KS distance'}
for i,target in enumerate(targets):
 for j,key in enumerate(metrics):
  ax=axes[i,j]
  for method,label in [('bayesflow','BayesFlow'),('cfm','CFM')]:
   r=summary.query('method == @method and target == @target').sort_values('T')
   ax.errorbar(r['T'],r[key+'_mean'],yerr=r[key+'_std'],label=label,color=MODEL_COLORS[method],marker='o',capsize=2)
  if key=='coverage90':ax.axhline(.9,color='#666666',linestyle='--',linewidth=1)
  ax.set(xlabel='Observation days',title=labels[key])
  ax.set_xticks([100,308,500]);ax.set_ylabel({'L':r'$L$','log1p_I':r'$\log(1+I)$','I':r'$I$'}.get(target,target) if j==0 else '')
axes[0,0].legend();save_pdf(fig,out/'accuracy_by_horizon.pdf')
lines=[r'\begin{table}[p]',r'\centering\scriptsize',r'\begin{tabular}{llrrrrr}',r'\toprule',r'Target & Estimator & $T$ & RMSE & CRPS & 90\% coverage & KS distance \\',r'\midrule']
for row in summary.itertuples():
 values=[f'{getattr(row,k+"_mean"):.4f} $\\pm$ {getattr(row,k+"_std"):.4f}' for k in metrics]
 target={'L':'$L$','log1p_I':r'$\log(1+I)$'}.get(row.target,row.target.replace('_',r'\_'))
 lines.append(f'{target} & '+{'bayesflow':'BayesFlow','cfm':'CFM'}[row.method]+f' & {row.T} & '+' & '.join(values)+r' \\')
lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Full held-out horizon evaluation. Entries are the mean $\pm$ sample standard deviation across three training seeds, with 200 epidemics and 1,000 posterior draws per seed. The prior mean is flat in this separate training profile. Pooled KS distances are descriptive.}',r'\label{tab:horizon-accuracy}',r'\end{table}']
(out/'accuracy_table.tex').write_text('\n'.join(lines)+'\n')
print(summary.to_string(index=False));print('Max reaggregation error',max(errors),'max nonfinite',runs.nonfinite_rate.max())
