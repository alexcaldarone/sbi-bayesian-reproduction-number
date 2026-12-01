"""Report measured pilot outcomes without equating completion with qualification."""
import argparse
import csv
import json
import math
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--pilot',type=Path,required=True)
p.add_argument('--output',type=Path,default=Path('review_results/02_pilot'))
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
finished=(a.pilot/'pilot_summary.json').exists()
summary=json.loads((a.pilot/('pilot_summary.json' if finished else 'pilot_progress.json')).read_text())
reports=summary['reports'] if finished else summary
rows=[]
for report in reports:
 folder=Path(report['output']);name=folder.name
 diagnostic=list(csv.DictReader((folder/'chain_diagnostics.csv').open())) if (folder/'chain_diagnostics.csv').exists() else []
 def failed(d):
  if d['deterministic']=='TRUE':return False
  try:return not(float(d['rhat'])<1.01 and min(float(d['ess_bulk']),float(d['ess_tail']))>=400)
  except ValueError:return True
 bad=[d for d in diagnostic if failed(d)]
 def defined(d):
  if d['deterministic']=='TRUE':return True
  try:return all(math.isfinite(float(d[k])) for k in ('rhat','ess_bulk','ess_tail'))
  except ValueError:return False
 all_defined=bool(diagnostic) and all(defined(d) for d in diagnostic)
 chains=list(csv.DictReader((folder/'chain_summary.csv').open())) if (folder/'chain_summary.csv').exists() else []
 row={'dataset':report['dataset'],'boost_I':report.get('config',{}).get('boost_I',report.get('boost_I')),
   'qualified':bool(report.get('passed')),'stop_reason':report.get('stop_reason',report.get('error')),
   'retained_per_chain':report.get('common_retained'),'elapsed_seconds':report.get('elapsed_seconds'),
   'max_rhat':report.get('max_rhat'),'min_bulk_tail_ess':report.get('min_bulk_tail_ess'),
   'minimum_ess_per_second':report.get('min_ess_per_second'),
   'all_coordinate_diagnostics_defined':all_defined,
   'failing_coordinates':len(bad) if diagnostic else None,
   'failing_final14_coordinates':sum(int(d['variable'].rsplit('_',1)[1])>=113 for d in bad) if diagnostic else None}
 for target in ('L','I'):
  v=[float(c['acceptance_'+target]) for c in chains]
  row['acceptance_'+target+'_min']=min(v) if v else None;row['acceptance_'+target+'_max']=max(v) if v else None
 rows.append(row)
with (a.output/'pilot_outcomes.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(a.output/'pilot_status.json').write_text(json.dumps({'finished':finished,'summary':summary,
 'production_qualified':bool(finished and summary.get('pilot_passed')),
 'timing_scope':'Initialization, warmup, sampling, checkpointing and diagnostics; excludes final posterior-summary export.',
 'qualification':'All non-deterministic reported L/log1pI coordinates: rank-normalized split Rhat<1.01, bulk and tail ESS>=400.',
 'historical_comparison':'Archived old flags use different datasets, retained lengths and diagnostics; not a matched old-versus-new experiment.'},indent=2)+'\n')
lines=[r'\begin{table}[ht!]',r'\centering\small',r'\begin{tabular}{lrrrrrl}',r'\toprule',r'Data set & $I$ updates & Retained & Minutes & Max $\widehat R$ & Min ESS & Qualified \\',r'\midrule']
for r in rows:
 label=r['dataset'].replace('baseline_','Case ').replace('swiss','Swiss')
 def value(key,fmt):
  if r[key] is None or (key in ('max_rhat','min_bulk_tail_ess') and not r['all_coordinate_diagnostics_defined']):return '--'
  return format(int(r[key]) if fmt==',d' else float(r[key]),fmt)
 minutes='--' if r['elapsed_seconds'] is None else f'{r["elapsed_seconds"]/60:.2f}'
 lines.append(f'{label} & {r["boost_I"]} & {value("retained_per_chain",",d")} & {minutes} & {value("max_rhat",".4f")} & {value("min_bulk_tail_ess",".1f")} & '+('Yes' if r['qualified'] else 'No')+r' \\')
lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Global-reference pilot on four parallel CPU chains (Apple M4). Retained iterations are per chain, following 2,000 warm-up iterations. Minimum ESS is the minimum of bulk and tail ESS across all non-deterministic reported coordinates. Time includes sampling and diagnostic overhead; failed fits remain visible. Dashes indicate undefined diagnostics, which fail qualification.}',r'\label{tab:reference-pilot}',r'\end{table}']
(a.output/'pilot_table.tex').write_text('\n'.join(lines)+'\n')
print(json.dumps({'finished':finished,'completed_fits':len(rows),'qualified_fits':sum(r['qualified'] for r in rows)},indent=2))
