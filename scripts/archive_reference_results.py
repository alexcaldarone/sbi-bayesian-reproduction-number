"""Preserve completed chain directories and publish compact checksummed evidence."""
import argparse
import json
from pathlib import Path
import shutil
from sbi_bayesianreproductionnumber.evaluation.reference_contract import file_hashes

p=argparse.ArgumentParser()
p.add_argument('--run',type=Path,required=True)
p.add_argument('--archive',type=Path,required=True)
p.add_argument('--report',type=Path,required=True)
a=p.parse_args()
if not (a.run/'completed.flag').exists():raise SystemExit('Refusing to archive an unfinished fit.')
meta=json.loads((a.run/'metadata.json').read_text())
assert meta['completed'] is True
assert bool(meta['passed'])==(a.run/'diagnostics_passed.flag').exists()
a.archive.mkdir(parents=True,exist_ok=True);a.report.mkdir(parents=True,exist_ok=True)
for entry in meta['archives']:
    source=a.run/Path(entry['path']).name
    assert file_hashes(source)['md5']==entry['md5'], 'chain changed after final diagnostics'
files=[]
for source in sorted(a.run.iterdir()):
    if not source.is_file():continue
    hashes=file_hashes(source);dest=a.archive/source.name
    if dest.exists():
        if file_hashes(dest)!=hashes:raise ValueError(f'refusing to replace differing archive: {dest}')
    elif source.resolve()!=dest.resolve():shutil.copy2(source,dest)
    assert file_hashes(dest)==hashes
    files.append({'path':str(dest.resolve()),'bytes':dest.stat().st_size,**hashes})
    if source.suffix in ('.json','.csv','.flag'):shutil.copy2(source,a.report/source.name)
(a.report/'archive_locations.json').write_text(json.dumps(files,indent=2)+'\n')
print(f'Preserved {len(files)} files; qualification={meta["passed"]}; archive={a.archive}')
