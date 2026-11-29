"""Inventory checkpoint-side training records and explicitly unattributed event logs."""
import argparse
import hashlib
import json
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,required=True)
p.add_argument('--output',type=Path,default=Path('review_results/03_baseline/archived_training_audit.json'))
a=p.parse_args();registry=json.loads(Path('review_results/reference_checkpoint_registry.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
records=[]
for method,checkpoint in registry.items():
 path=a.source_root/checkpoint;folder=path.parent.parent;files=[]
 for name in ('config.json','flow_matching_metrics.json','sbc_ou_li_metrics.json','metrics.csv'):
  f=folder/name
  if not f.exists():continue
  entry={'path':str(f.relative_to(a.source_root)),'sha256':sha(f)}
  if f.suffix=='.json':entry['keys']=list(json.loads(f.read_text()))
  files.append(entry)
 records.append({'method':method,'checkpoint':checkpoint,'checkpoint_sha256':sha(path),'sidecar_records':files,
   'attributable_training_duration_seconds':None,'attributable_training_hardware':None,
   'attributable_training_loss_history':None})
# These same-calendar-date NPE logs are candidates, not checkpoint identities.
# No link from their metadata to the three frozen checkpoint hashes is present.
logs=[]
base=a.source_root/'sbi-logs/NPE_C'
for folder in sorted(base.glob('2026-06-28*'))+sorted(base.glob('2026-07-12*')):
 accumulator=EventAccumulator(str(folder),size_guidance={'scalars':0});accumulator.Reload()
 scalars={}
 for tag in accumulator.Tags()['scalars']:
  values=accumulator.Scalars(tag)
  scalars[tag]={'records':len(values),'first':values[0].value,'last':values[-1].value,
   'minimum':min(v.value for v in values),'maximum':max(v.value for v in values),
   'first_wall_time':values[0].wall_time,'last_wall_time':values[-1].wall_time}
 logs.append({'directory':str(folder.relative_to(a.source_root)),
  'files':[{ 'path':str(f.relative_to(a.source_root)),'sha256':sha(f)} for f in folder.iterdir() if f.is_file()],
  'scalars':scalars,'checkpoint_attribution':'unverified; not used as evidence for the frozen baseline checkpoints'})
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps({'checkpoints':records,'candidate_event_logs':logs,
 'interpretation':'Checkpoint-side files do not record training duration/hardware or loss histories. Candidate event logs are not linked to the frozen checkpoint identities; calendar proximity alone is insufficient. Their durations/losses are not substituted for the baseline training records.'},indent=2)+'\n')
print('Audited three checkpoints and',len(logs),'unattributed candidate event logs.')
