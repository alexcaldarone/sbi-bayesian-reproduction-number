"""Generate matched neural draws and local CPU timings from existing checkpoints."""
import argparse
import json
from pathlib import Path
import platform
from importlib.metadata import version
import subprocess
import time

import numpy as np
import torch
from sbi_bayesianreproductionnumber.evaluation.campaign_neural import load_campaign_model,draw_campaign_neural
from sbi_bayesianreproductionnumber.evaluation.reference_contract import BASELINE_IDS,file_hashes

p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,required=True)
p.add_argument('--inputs',type=Path,default=Path('review_results/inputs'))
p.add_argument('--output',type=Path,required=True);p.add_argument('--datasets',nargs='+',required=True)
p.add_argument('--methods',nargs='+',default=['bayesflow','transformer','cfm']);p.add_argument('--cores',type=int,default=4)
a=p.parse_args();assert 1<=a.cores<=4;torch.set_num_threads(a.cores);torch.set_num_interop_threads(1)
datasets=[]
for dataset in a.datasets:
 datasets.extend([f'baseline_{i:03d}' for i in BASELINE_IDS] if dataset=='baseline25' else [dataset])
datasets=list(dict.fromkeys(datasets))
for method in a.methods:
 model=None;checkpoint_hash=None;load_seconds=None
 for dataset in datasets:
  mf=a.inputs/dataset/'manifest.json';manifest=json.loads(mf.read_text());assert manifest['dataset_id']==dataset
  item=manifest['checkpoints'][method];checkpoint=a.source_root/item['path']
  if checkpoint_hash!=item['sha256']:
   assert file_hashes(checkpoint)['sha256']==item['sha256']
   start=time.perf_counter();model=load_campaign_model(method,checkpoint);load_seconds=time.perf_counter()-start;checkpoint_hash=item['sha256']
  entry=manifest['files']['detections'];dpath=mf.parent/entry['path'];assert file_hashes(dpath)['sha256']==entry['sha256']
  D=np.loadtxt(dpath,skiprows=1);assert np.all(D>=0) and np.all(D==np.rint(D))
  seed=60000+{'bayesflow':0,'transformer':200000,'cfm':100000}[method]+(1000 if dataset=='swiss' else int(dataset.split('_')[1]))
  folder=a.output/dataset/method;folder.mkdir(parents=True,exist_ok=True)
  contract={'manifest_sha256':file_hashes(mf)['sha256'],'checkpoint_sha256':checkpoint_hash,'seed':seed,'n_draws':2000,'cores':a.cores,'cfm_steps':100}
  if (folder/'metadata.json').exists():
   previous=json.loads((folder/'metadata.json').read_text())
   assert previous['contract']==contract
   assert previous['archive_sha256']==file_hashes(folder/'draws.npz')['sha256']
   print('REUSE',dataset,method,flush=True);continue
  start=time.perf_counter();draws=draw_campaign_neural(method,model,D,seed=seed);elapsed=time.perf_counter()-start
  np.savez_compressed(folder/'draws.npz',**draws)
  audit={'raw_log1p_I_negative_fraction':float(np.mean(draws['raw_log1p_I']<0)),
    'raw_log1p_I_abs_below_0_01_fraction':float(np.mean(np.abs(draws['raw_log1p_I'])<.01)),
    'transformed_I_exact_zero_fraction':float(np.mean(draws['I']==0)),
    'transformation':'I=max(expm1(raw_log1p_I),0); exact zero can be introduced by clipping, not a learned discrete atom.'}
  metadata={'dataset':dataset,'method':method,'contract':contract,'inference_seconds':elapsed,
    'checkpoint_loading_seconds':load_seconds,'timing_scope':'posterior sampling with raw-output capture; excludes loading and serialization',
    'archive_sha256':file_hashes(folder/'draws.npz')['sha256'],'audit':audit,
    'software':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,
       **{name:version(name) for name in ['sbi','scipy','statsmodels']}},'platform':platform.platform(),
    'code_revision':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    'source_sha256':{str(path):file_hashes(path)['sha256'] for path in [Path(__file__),Path('src/sbi_bayesianreproductionnumber/evaluation/campaign_neural.py')]}}
  (folder/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
  print('DONE',dataset,method,elapsed,audit,flush=True)
