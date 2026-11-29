"""Sequential four-chain pilot, bounded by an eight-hour campaign budget."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

p=argparse.ArgumentParser()
p.add_argument('--output',type=Path,required=True)
p.add_argument('--inputs',type=Path,default=Path('review_results/inputs'))
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
start=time.monotonic();reports=[]
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1')

def fit(case,boost):
    remaining=8*3600-(time.monotonic()-start)
    if remaining<=0: return None
    out=a.output/f'{case}_boost{boost}'
    command=['Rscript','--vanilla','scripts/run_validated_reference.R','--manifest',
      str(a.inputs/case/'manifest.json'),'--output-dir',str(out),'--boost-i',str(boost),
      '--max-seconds',str(min(7200,remaining))]
    print('RUN',case,boost,flush=True)
    with (a.output/f'{case}_boost{boost}.log').open('a') as log:
        completed=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
    if completed.returncode:
        report={'dataset':case,'boost_I':boost,'passed':False,'error':'runner_failed','returncode':completed.returncode}
    else:
        report=json.loads((out/'metadata.json').read_text())
    report['output']=str(out);reports.append(report)
    (a.output/'pilot_progress.json').write_text(json.dumps(reports,indent=2)+'\n')
    print('RESULT',case,boost,report.get('passed'),report.get('max_rhat'),report.get('min_bulk_tail_ess'),flush=True)
    return report

for boost in (1,5,10): fit('baseline_099',boost)
passing=[r for r in reports if r.get('passed')]
chosen=max(passing,key=lambda r:r['min_ess_per_second'])['config']['boost_I'] if passing else None
if chosen is not None:
    for case in ('baseline_086','baseline_143','swiss'):
        fit(case,chosen)
qualified=chosen is not None and len(reports)==6 and all(r.get('passed') for r in reports[3:])
summary={'pilot_passed':qualified,'selected_boost_I':chosen,'elapsed_seconds':time.monotonic()-start,
         'budget_seconds':8*3600,'reports':reports,
         'production_gate':'open' if qualified else 'closed: representative pilot did not qualify'}
(a.output/'pilot_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary['production_gate'],flush=True)
