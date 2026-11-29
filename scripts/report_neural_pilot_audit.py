"""Report raw-versus-clipped pilot outputs and measured CPU costs without new draws."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sbi_bayesianreproductionnumber.evaluation.reference_contract import file_hashes

p=argparse.ArgumentParser();p.add_argument('--neural-root',type=Path,required=True)
p.add_argument('--inputs',type=Path,default=Path('review_results/inputs'))
p.add_argument('--output',type=Path,default=Path('review_results/03_baseline/neural_pilot'))
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
rows=[];per_day=[];sources={};missing=[]
for dataset in ('baseline_086','baseline_099','baseline_143','swiss'):
 manifest=a.inputs/dataset/'manifest.json';m=json.loads(manifest.read_text())
 for method in ('bayesflow','transformer','cfm'):
  folder=a.neural_root/dataset/method
  if not (folder/'metadata.json').exists():
   missing.append({'dataset':dataset,'method':method,'status':'no completed posterior archive'});continue
  meta=json.loads((folder/'metadata.json').read_text())
  assert meta['contract']['manifest_sha256']==file_hashes(manifest)['sha256']
  assert meta['contract']['checkpoint_sha256']==m['checkpoints'][method]['sha256']
  assert meta['archive_sha256']==file_hashes(folder/'draws.npz')['sha256']
  d=np.load(folder/'draws.npz');raw=d['raw_log1p_I'];I=d['I']
  assert raw.shape==I.shape==(2000,127) and np.isfinite(raw).all() and np.isfinite(I).all()
  assert np.all(I[raw<0]==0), 'raw negative infection outputs must agree with the documented clipping'
  audits={'raw_negative':raw<0,'raw_exact_zero':raw==0,'raw_abs_below_0_01':np.abs(raw)<.01,
    'raw_abs_below_0_1':np.abs(raw)<.1,'transformed_exact_zero':I==0}
  row={'dataset':dataset,'method':method,'posterior_draws':2000,'latent_days':127,
   'inference_seconds':meta['inference_seconds'],'checkpoint_loading_seconds':meta['checkpoint_loading_seconds'],
   **{name+'_fraction':float(mask.mean()) for name,mask in audits.items()}}
  rows.append(row);sources[dataset+'/'+method]={'metadata':meta,'archive':str((folder/'draws.npz').resolve())}
  for day in range(127):
   per_day.append({'dataset':dataset,'method':method,'latent_index':day-27,
      **{name+'_fraction':float(mask[:,day].mean()) for name,mask in audits.items()},
      'raw_q01':float(np.quantile(raw[:,day],.01)),'raw_median':float(np.median(raw[:,day])),
      'raw_q99':float(np.quantile(raw[:,day],.99))})
for name,values in [('pilot_neural_audit.csv',rows),('pilot_neural_audit_per_day.csv',per_day)]:
 if values:
  with (a.output/name).open('w') as f:
   writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
(a.output/'provenance.json').write_text(json.dumps({'sources':sources,'missing':missing,
 'scope':'The three prespecified simulated pilot cases and Switzerland; not the random25 cohort or all200 epidemics.',
 'transformation':'I=max(expm1(raw_log1p_I),0). Exact transformed zeros can be introduced by negative continuous outputs; inspect raw outputs separately.',
 'limitations':'Finite raw draws and finite archived losses cannot establish a lower bound for continuous-flow likelihood training on discrete targets. No training or dequantization is performed.',
 'timing':'Measured on the local CPU with at most four cores. Sampling excludes checkpoint loading and output serialization; loading is reported separately. These are pilot costs, not a25-case benchmark.'},indent=2)+'\n')
print(json.dumps({'completed':len(rows),'missing':missing,'summaries':rows},indent=2))
