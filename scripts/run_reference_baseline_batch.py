"""Expand to the frozen 25 cases only after the representative pilot qualifies."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from sbi_bayesianreproductionnumber.evaluation.reference_contract import BASELINE_IDS,file_hashes

p=argparse.ArgumentParser();p.add_argument('--pilot',type=Path,required=True)
p.add_argument('--inputs',type=Path,default=Path('review_results/inputs'));p.add_argument('--output',type=Path,required=True)
a=p.parse_args();pilot=json.loads(a.pilot.read_text())
if pilot.get('pilot_passed') is not True:raise SystemExit('Production gate closed: the representative pilot did not qualify.')
boost=pilot['selected_boost_I'];a.output.mkdir(parents=True,exist_ok=True)
qualified={r['dataset']:r for r in pilot['reports'] if r.get('passed') and r['config']['boost_I']==boost}
assert all(k in qualified for k in ['baseline_086','baseline_099','baseline_143','swiss'])
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1')
records=[]
for case in BASELINE_IDS:
 key=f'baseline_{case:03d}';manifest=a.inputs/key/'manifest.json'
 if key in qualified:
  report=dict(qualified[key]);report['reused_pilot']=True
  assert report['config']['manifest_md5']==file_hashes(manifest)['md5']
 else:
  folder=a.output/key
  command=['Rscript','--vanilla','scripts/run_validated_reference.R','--manifest',str(manifest),
    '--output-dir',str(folder),'--boost-i',str(boost),'--seed',str(20261129+10007*case),
    '--max-retained','100000','--max-seconds','7200','--cores','4','--chains','4']
  print('RUN',key,flush=True)
  with (a.output/f'{key}.log').open('a') as log:r=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
  if r.returncode:
   report={'dataset':key,'passed':False,'stop_reason':'runner_error','returncode':r.returncode}
  else:report=json.loads((folder/'metadata.json').read_text())
  report.update(output=str(folder),reused_pilot=False)
 records.append(report)
 (a.output/'batch_summary.json').write_text(json.dumps({'frozen_ids':list(BASELINE_IDS),'selected_boost_I':boost,
    'pilot_summary_sha256':file_hashes(a.pilot)['sha256'],'records':records,
    'finished':len(records)==25,'qualified_count':sum(r.get('passed') is True for r in records)},indent=2)+'\n')
 print('RESULT',key,report.get('passed'),report.get('stop_reason'),flush=True)
