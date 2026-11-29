"""Frozen-subset and full-cohort boundary analysis from saved per-case/day metrics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sbi_bayesianreproductionnumber.evaluation.reference_contract import BASELINE_IDS
from sbi_bayesianreproductionnumber.evaluation.publication import apply_publication_style, MODEL_COLORS, save_pdf

p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,required=True)
p.add_argument('--output',type=Path,default=Path('review_results/03_baseline'))
p.add_argument('--bootstrap-reps',type=int,default=2000)
a=p.parse_args();root=a.source_root;out=a.output;out.mkdir(parents=True,exist_ok=True)
cache=root/'results/paired_t100_standard_errors';data=np.load(root/'results/paired_t100/paired_t100_shared_test_set.npz')
assert data['D'].shape==(200,100) and data['I_true'].shape==(200,127)
regions={'whole':slice(None),'preceding':slice(None,-14),'final14':slice(-14,None)}
methods=['bayesflow','transformer','cfm'];labels={'bayesflow':'BayesFlow CNN-LSTM + MAF','transformer':'BayesFlow Transformer + MAF','cfm':'CFM Transformer'}
source=pd.read_csv(cache/'paired_t100_standard_errors.csv');print('Archived model labels:',source.model.unique(),flush=True)
rng=np.random.default_rng(20261129);results=[];case_results=[];hashes={};verification=[]
metric_names=['squared_error','crps','coverage90','coverage95','width90','width95','rank']
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def ks_hist(hist):
    n=hist.sum(axis=-1,keepdims=True);cumulative=np.cumsum(hist,axis=-1)/n;x=(np.arange(2001)+.5)/2001
    present=hist>0
    return np.maximum(np.where(present,cumulative-x,-np.inf).max(axis=-1),np.where(present,x-(cumulative-hist/n),-np.inf).max(axis=-1))
for method in methods:
 stacked={}
 for case in range(200):
  path=cache/f'case_cache/{method}/case_{case:04d}.npz';hashes[str(path.relative_to(root))]=digest(path)
  with np.load(path) as d:
   for key in d.files:stacked.setdefault(key,[]).append(d[key])
 stacked={k:np.stack(v) for k,v in stacked.items()}
 for target in ('L','log1p_I'):
  values={key:stacked[f'{target}__{key}'] for key in metric_names}
  assert all(v.shape==(200,127) and np.isfinite(v).all() for v in values.values())
  for cohort,ids in [('all200',np.arange(200)),('frozen25',np.array(BASELINE_IDS))]:
   weights=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=a.bootstrap_reps).astype(float)
   for region,days in regions.items():
    for key,array in values.items():
     v=array[ids,days]
     if key=='rank':
      hist=np.stack([np.bincount(x.astype(int),minlength=2001) for x in v]).astype(float);point=float(ks_hist(hist.sum(axis=0)))
      # Resampling the epidemic as a whole preserves within-epidemic day dependence.
      boot=np.concatenate([ks_hist(w@hist) for w in np.array_split(weights,20)])
      metric='ks_distance'
     else:
      case_mean=v.mean(axis=1);point=case_mean.mean();boot=(weights@case_mean)/len(ids)
      if key=='squared_error':point=np.sqrt(point);boot=np.sqrt(boot);metric='rmse_median'
      else:metric=key
      for case,value in zip(ids,case_mean):
       case_results.append({'method':method,'cohort':cohort,'target':target,'region':region,'case_id':int(case),'metric':'mse' if key=='squared_error' else key,'value':value})
     results.append({'method':method,'cohort':cohort,'target':target,'region':region,'metric':metric,'estimate':point,
       'bootstrap_se':float(np.std(boot,ddof=1)),'ci025':float(np.quantile(boot,.025)),'ci975':float(np.quantile(boot,.975)),
       'n_epidemics':len(ids),'days_per_epidemic':v.shape[1],'posterior_draws':2000})
     if cohort=='all200' and region=='whole':
      # Match archived rerun estimates, not older published estimates from different draws.
      matches=source[(source.channel==target)&(source.metric==('rank_ks' if metric=='ks_distance' else metric))]
      if method=='bayesflow':matches=matches[matches.model.str.contains('CNN')]
      elif method=='transformer':matches=matches[matches.model.str.contains('BayesFlow')&matches.model.str.contains('Transformer')]
      else:matches=matches[matches.model.str.contains('CFM|flow matching',case=False)]
      if len(matches)==1:
       error=abs(point-float(matches.iloc[0].rerun_point_estimate));assert error<1e-10,(method,target,metric,error)
       verification.append({'method':method,'target':target,'metric':metric,'error':error})
pd.DataFrame(results).to_csv(out/'neural_boundary_metrics.csv',index=False)
pd.DataFrame(case_results).to_csv(out/'per_case_metrics.csv',index=False)
I=data['I_true'];D=data['D'];extinct=np.all(I[:,-12:]==0,axis=1)
audit={'epidemics':200,'latent_days':127,'observed_days':100,
 'I_zero_fraction':float(np.mean(I==0)),'I_below5_fraction':float(np.mean(I<5)),
 'D_zero_fraction':float(np.mean(D==0)),'D_below5_fraction':float(np.mean(D<5)),
 'epidemics_with_any_zero_I':int(np.any(I==0,axis=1).sum()),
 'epidemics_extinct_at_end':int(extinct.sum()),'extinct_ids':np.flatnonzero(extinct).tolist(),
 'extinction_definition':'All final K_w=12 infection counts are zero; no imported infections in the renewal model.',
 'metric_availability':'Per-day metric/rank caches do not contain raw neural log-infection outputs or tie multiplicities. They cannot distinguish raw negative log1p outputs from clipping.',
 'rank_rule':'Strict count r=sum(samples < truth), normalized as (r+0.5)/2001 to match archived metrics; ties are not randomized. Pooled KS distances descriptive, without iid p-values.',
 'bootstrap':f'Whole epidemics, {a.bootstrap_reps} repetitions, NumPy default_rng seed20261129; seed variability not assessed for this single-checkpoint baseline.'}
# Audit the archived horizon loss histories without attributing them to baseline fits.
histories=[]
for path in sorted((root/'results/horizon_scaling/models').glob('T*/*/seed*/training_metrics.json')):
 d=json.loads(path.read_text());history=d.get('history',[])
 if isinstance(history,dict):history=list(history.values())
 vals=[float(v) for row in history if isinstance(row,dict) for k,v in row.items() if 'loss' in k and isinstance(v,(int,float))]
 histories.append({'path':str(path.relative_to(root)),'sha256':digest(path),'history_records':len(history),
   'loss_values':len(vals),'all_finite':bool(np.isfinite(vals).all()) if vals else None})
(out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');(out/'loss_history_audit.json').write_text(json.dumps(histories,indent=2)+'\n')
provenance={'source_root':str(root),'cache_metadata':json.loads((cache/'standard_error_metadata.json').read_text()),
 'cache_sha256':hashes,'cached_metric_verification':verification,'subset_ids':list(BASELINE_IDS),
 'bootstrap_repetitions':a.bootstrap_reps,'seed':20261129,'MCMC_status':'Pilot qualification required; no reference aggregate is supplied by this cache-only script.'}
(out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
apply_publication_style();frame=pd.DataFrame(results)
fig,axes=plt.subplots(2,3,figsize=(7.2,4.6),layout='constrained')
for i,target in enumerate(('L','log1p_I')):
 for j,metric in enumerate(('rmse_median','coverage90','width90')):
  ax=axes[i,j]
  for k,method in enumerate(methods):
   r=frame.query("cohort=='all200' and method==@method and target==@target and metric==@metric").set_index('region').loc[['preceding','final14']]
   x=np.array([0,1])+(k-1)*.08;ax.errorbar(x,r.estimate,yerr=[r.estimate-r.ci025,r.ci975-r.estimate],color=MODEL_COLORS[method],marker='o',capsize=2,label={'bayesflow':'BayesFlow','transformer':'Transformer','cfm':'CFM'}[method])
  if metric=='coverage90':ax.axhline(.9,color='#666666',linestyle='--',linewidth=1)
  ax.set_xticks([0,1],['Preceding days','Final 14 days']);ax.set_title({'rmse_median':'RMSE','coverage90':'90% coverage','width90':'90% interval width'}[metric])
  if j==0:ax.set_ylabel('$L$' if target=='L' else r'$\log(1+I)$')
axes[0,0].legend();save_pdf(fig,out/'neural_boundary_all200.pdf')
print(json.dumps(audit,indent=2));print(frame.query("cohort=='all200' and metric=='coverage90'").to_string(index=False))
