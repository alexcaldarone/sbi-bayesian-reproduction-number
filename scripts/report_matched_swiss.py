"""Build the Swiss artifact only from dataset-specific, input-matched posteriors."""
import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sbi_bayesianreproductionnumber.evaluation.publication import apply_publication_style, METHOD_ORDER, method_line_style, format_date_axis, save_pdf
from sbi_bayesianreproductionnumber.evaluation.reference_contract import file_hashes

p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,default=Path('review_results/inputs/swiss/manifest.json'))
p.add_argument('--neural-root',type=Path,required=True);p.add_argument('--reference',type=Path)
p.add_argument('--output',type=Path,default=Path('review_results/04_swiss'))
a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True)
m=json.loads(a.manifest.read_text());assert m['dataset_id']=='swiss' and m['T']==100
assert (m['observation_dates'][0],m['observation_dates'][-1])==('2020-08-31','2020-12-08')
assert (m['latent_dates'][0],m['latent_dates'][-1])==('2020-08-03','2020-12-07')
sha=file_hashes(a.manifest)['sha256'];dates=np.array([date.fromisoformat(s) for s in m['latent_dates']])
curves={};provenance={'manifest':m,'manifest_sha256':sha,'methods':{},'reference_status':'unavailable'}
for method in METHOD_ORDER[:-1]:
 folder=a.neural_root/'swiss'/method;meta=json.loads((folder/'metadata.json').read_text())
 assert meta['dataset']=='swiss' and meta['method']==method and meta['contract']['manifest_sha256']==sha
 assert meta['contract']['checkpoint_sha256']==m['checkpoints'][method]['sha256']
 assert meta['contract']['n_draws']==2000 and meta['archive_sha256']==file_hashes(folder/'draws.npz')['sha256']
 d=np.load(folder/'draws.npz');assert d['L'].shape==d['I'].shape==(2000,127)
 curves[method]={target:np.quantile(values,[.025,.05,.5,.95,.975],axis=0) for target,values in [('R',np.exp(d['L'])),('I',d['I'])]}
 provenance['methods'][method]=meta
if a.reference is not None:
 meta=json.loads((a.reference/'metadata.json').read_text())
 if not meta.get('passed') or meta['dataset']!='swiss':raise ValueError('a completed or simulated fit is not a qualified Swiss reference')
 assert meta['config']['manifest_md5']==file_hashes(a.manifest)['md5']
 assert (a.reference/'diagnostics_passed.flag').exists()
 provenance['reference_quantiles_sha256']=file_hashes(a.reference/'quantiles_all_retained.csv')['sha256']
 table=pd.read_csv(a.reference/'quantiles_all_retained.csv')
 curves['mcmc']={}
 for target in ('R','I'):
  t=table[table.target==target].sort_values('index');assert t['index'].tolist()==list(range(127))
  curves['mcmc'][target]=t[['q025','q05','q50','q95','q975']].to_numpy().T
 provenance['methods']['mcmc']=meta;provenance['reference_status']='qualified Swiss posterior'
rows=[];quantile_rows=[]
for method,q in curves.items():
 for target in ('R','I'):
  window=dates>=date(2020,8,31) if target=='R' else np.ones(127,dtype=bool)
  for region,mask in [('whole',window),('final14',window&(np.arange(127)>=113)),('preceding',window&(np.arange(127)<113))]:
   own=q[target][:,mask]
   row={'method':method,'target':target,'region':region,'days':int(mask.sum()),
     'width90':float(np.mean(own[3]-own[1])),'width95':float(np.mean(own[4]-own[0])),
     'rms_median_difference':None,'mean_absolute_median_difference':None,'interval_iou90':None}
   if 'mcmc' in curves and method!='mcmc':
    ref=curves['mcmc'][target][:,mask];difference=own[2]-ref[2]
    intersection=np.maximum(0,np.minimum(own[3],ref[3])-np.maximum(own[1],ref[1]))
    union=np.maximum(own[3],ref[3])-np.minimum(own[1],ref[1]);overlap=np.ones_like(union)
    np.divide(intersection,union,out=overlap,where=union>0)
    row.update(rms_median_difference=float(np.sqrt(np.mean(difference**2))),mean_absolute_median_difference=float(np.mean(np.abs(difference))),interval_iou90=float(np.mean(overlap)))
   rows.append(row)
  for i,day in enumerate(dates):quantile_rows.append({'method':method,'target':target,'date':str(day),**dict(zip(('q025','q05','q50','q95','q975'),q[target][:,i]))})
pd.DataFrame(rows).to_csv(out/'swiss_comparison.csv',index=False)
pd.DataFrame(quantile_rows).to_csv(out/'swiss_quantiles.csv',index=False)
provenance['interpretation']='Agreement between inference methods under fixed parameters; no real-data ground truth or accuracy claim.'
provenance['interval_overlap_definition']='Mean intersection/union length of paired central 90% intervals; identical zero-width intervals have overlap1.'
provenance['historical_reference']='Simulated-replicate quantile summaries are never accepted by this pipeline.'
(out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
apply_publication_style();fig,axes=plt.subplots(1,2,figsize=(7.2,3.4),layout='constrained')
labels={'bayesflow':'BayesFlow','transformer':'Transformer','cfm':'CFM','mcmc':'MCMC'}
for method in METHOD_ORDER:
 if method not in curves:continue
 for ax,target in zip(axes,('R','I')):
  mask=dates>=date(2020,8,31) if target=='R' else np.ones(127,dtype=bool)
  q=curves[method][target];style=method_line_style(method)
  ax.plot(dates[mask],q[2,mask],label=labels[method],**style)
  if method=='mcmc':
   ax.plot(dates[mask],q[1,mask],**dict(style,linewidth=.8));ax.plot(dates[mask],q[3,mask],**dict(style,linewidth=.8))
  else:ax.fill_between(dates[mask],q[1,mask],q[3,mask],color=style['color'],alpha=.12)
for ax,label in zip(axes,('Reproduction number','Infections')):
 ax.set(ylabel=label);format_date_axis(ax);ax.axvspan(date(2020,11,24),date(2020,12,7),color='#aaaaaa',alpha=.08)
axes[0].legend(ncol=2);save_pdf(fig,out/'swiss_matched_two_panels.pdf')
lines=[r'\begin{table}[ht!]',r'\centering\small',r'\begin{tabular}{llrrr}',r'\toprule',r'Target & Estimator & RMS median difference & Interval overlap & 90\% width \\',r'\midrule']
for target in ('R','I'):
 for method in METHOD_ORDER:
  selected=[r for r in rows if r['method']==method and r['target']==target and r['region']=='whole']
  if not selected:continue
  r=selected[0];diff='--' if r['rms_median_difference'] is None else f'{r["rms_median_difference"]:.3f}'
  overlap='--' if r['interval_iou90'] is None else f'{100*r["interval_iou90"]:.1f}\\%'
  lines.append(f'${target}$ & {labels[method]} & {diff} & {overlap} & {r["width90"]:.3f}'+r' \\')
lines+=[r'\bottomrule',r'\end{tabular}',r'\caption{Swiss posterior summaries on canonical rounded STL inputs. Reproduction numbers use 99 days (31 August--7 December); infections use 127 days (3 August--7 December). Median differences and interval intersection-over-union measure agreement with a qualified Swiss reference, not accuracy against real-data truth. Dashes denote unavailable comparisons or the reference itself.}',r'\label{tab:swiss-comparison}',r'\end{table}']
(out/'swiss_table.tex').write_text('\n'.join(lines)+'\n')
print(pd.DataFrame(rows).to_string(index=False));print(provenance['reference_status'])
