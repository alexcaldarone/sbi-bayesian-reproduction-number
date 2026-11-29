"""Matched baseline metrics, retaining failed-fit accounting and epidemic dependence."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sbi_bayesianreproductionnumber.evaluation.metrics import crps_per_day
from sbi_bayesianreproductionnumber.evaluation.reference_contract import BASELINE_IDS, file_hashes

p=argparse.ArgumentParser()
p.add_argument('--source-root',type=Path,required=True)
p.add_argument('--batch',type=Path,required=True)
p.add_argument('--neural-root',type=Path,required=True)
p.add_argument('--inputs',type=Path,default=Path('review_results/inputs'))
p.add_argument('--output',type=Path,default=Path('review_results/03_baseline/reference'))
p.add_argument('--bootstrap-reps',type=int,default=2000)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
batch=json.loads(a.batch.read_text());assert batch['frozen_ids']==list(BASELINE_IDS)
truth_path=a.source_root/'results/paired_t100/paired_t100_shared_test_set.npz'
truth=np.load(truth_path);records={r['dataset']:r for r in batch['records']}
regions={'whole':slice(None),'preceding':slice(None,-14),'final14':slice(-14,None)}
case_rows=[];agreement=[];timings=[];status=[];neural_status=[];provenance={};ranks={}

def ks_from_ranks(r):
    x=np.sort(np.ravel(r));n=len(x)
    return max(np.max(np.arange(1,n+1)/n-x),np.max(x-np.arange(n)/n))

def metrics_for_case(case,method,target,values,y,quantiles=None):
    assert values.shape==(2000,127) and np.isfinite(values).all()
    q=np.quantile(values,[.025,.05,.5,.95,.975],axis=0) if quantiles is None else quantiles
    rank=(np.sum(values<y,axis=0)+.5)/2001
    scores=crps_per_day(y[None,:],values[None,:,:])[0]
    for region,mask in regions.items():
        r={'case_id':case,'method':method,'target':target,'region':region,
           'mse':float(np.mean((q[2,mask]-y[mask])**2)),'crps':float(np.mean(scores[mask])),
           'coverage90':float(np.mean((q[1,mask]<=y[mask])&(y[mask]<=q[3,mask]))),
           'coverage95':float(np.mean((q[0,mask]<=y[mask])&(y[mask]<=q[4,mask]))),
           'width90':float(np.mean(q[3,mask]-q[1,mask])), 'width95':float(np.mean(q[4,mask]-q[0,mask]))}
        case_rows.append(r);ranks.setdefault((method,target,region),{})[case]=rank[mask]

for case in BASELINE_IDS:
    key=f'baseline_{case:03d}';manifest=a.inputs/key/'manifest.json';m=json.loads(manifest.read_text())
    assert m['source']['sha256']==file_hashes(truth_path)['sha256']
    refmeta=records.get(key);qualified=bool(refmeta and refmeta.get('passed'))
    status.append({'case_id':case,'qualified':qualified,'stop_reason':refmeta.get('stop_reason') if refmeta else 'not_run',
        'max_rhat':refmeta.get('max_rhat') if refmeta else None,'min_ess':refmeta.get('min_bulk_tail_ess') if refmeta else None})
    ref={};refq={}
    if qualified:
        folder=Path(refmeta['output']);assert (folder/'diagnostics_passed.flag').exists()
        assert refmeta['config']['manifest_md5']==file_hashes(manifest)['md5']
        q=pd.read_csv(folder/'quantiles_all_retained.csv')
        for target in ('L','log1p_I'):
            fname='L' if target=='L' else 'I';values=pd.read_csv(folder/f'posterior_{fname}.csv.gz').to_numpy()
            ref[target]=values if target=='L' else np.log1p(values)
            subset=q[q.target==target].sort_values('index');assert subset['index'].tolist()==list(range(127))
            refq[target]=subset[['q025','q05','q50','q95','q975']].to_numpy().T
            y=truth['L_true'][case] if target=='L' else np.log1p(truth['I_true'][case])
            metrics_for_case(case,'mcmc',target,ref[target],y,refq[target])
        provenance[key+'/mcmc']={'metadata':refmeta,'exports':{f:file_hashes(folder/f)['sha256'] for f in ['posterior_L.csv.gz','posterior_I.csv.gz','quantiles_all_retained.csv']}}
    if refmeta:
        timings.append({'case_id':case,'method':'mcmc','seconds':refmeta.get('elapsed_seconds'),'qualified':qualified,
                        'scope':'warmup, retained sampling, checkpointing and diagnostics; four parallel chains'})
    for method in ('bayesflow','transformer','cfm'):
        folder=a.neural_root/key/method
        available=(folder/'metadata.json').exists()
        neural_status.append({'case_id':case,'method':method,'available':available})
        if not available:continue
        meta=json.loads((folder/'metadata.json').read_text());assert meta['contract']['manifest_sha256']==file_hashes(manifest)['sha256']
        assert meta['contract']['checkpoint_sha256']==m['checkpoints'][method]['sha256']
        assert meta['archive_sha256']==file_hashes(folder/'draws.npz')['sha256']
        provenance[key+'/'+method]=meta;draws=np.load(folder/'draws.npz')
        timings.append({'case_id':case,'method':method,'seconds':meta['inference_seconds'],'qualified':True,'scope':meta['timing_scope']})
        for target in ('L','log1p_I'):
            values=draws['L'] if target=='L' else np.log1p(draws['I'])
            y=truth['L_true'][case] if target=='L' else np.log1p(truth['I_true'][case])
            metrics_for_case(case,method,target,values,y)
            if not qualified:continue
            q=np.quantile(values,[.05,.5,.95],axis=0);rq=refq[target][[1,2,3]]
            intersection=np.maximum(0,np.minimum(q[2],rq[2])-np.maximum(q[0],rq[0]))
            union=np.maximum(q[2],rq[2])-np.minimum(q[0],rq[0]);iou=np.ones_like(union)
            np.divide(intersection,union,out=iou,where=union>0)
            w=np.array([wasserstein_distance(values[:,t],ref[target][:,t]) for t in range(127)])
            d=np.array([ks_2samp(values[:,t],ref[target][:,t]).statistic for t in range(127)])
            for region,mask in regions.items():
                agreement.append({'case_id':case,'method':method,'target':target,'region':region,
                    'median_mse':float(np.mean((q[1,mask]-rq[1,mask])**2)),
                    'interval_iou90':float(np.mean(iou[mask])),'wasserstein1':float(np.mean(w[mask])),
                    'two_sample_ks':float(np.mean(d[mask]))})

frame=pd.DataFrame(case_rows,columns=['case_id','method','target','region','mse','crps','coverage90','coverage95','width90','width95']);frame.to_csv(a.output/'per_case_metrics.csv',index=False)
pd.DataFrame(agreement).to_csv(a.output/'per_case_agreement.csv',index=False)
pd.DataFrame(status).to_csv(a.output/'fit_status.csv',index=False)
pd.DataFrame(neural_status).to_csv(a.output/'neural_availability.csv',index=False)
pd.DataFrame(timings).to_csv(a.output/'inference_times.csv',index=False)
# The full-cohort MCMC row is unavailable unless every frozen case qualifies.
qualified_ids=[r['case_id'] for r in status if r['qualified']]
cohorts={'frozen25':list(BASELINE_IDS)}
if qualified_ids and len(qualified_ids)<25:cohorts['qualified_cases_only']=qualified_ids
summary=[];rng=np.random.default_rng(20261129)
for cohort,ids in cohorts.items():
    for (method,target,region),group in frame.groupby(['method','target','region']):
        group=group.set_index('case_id')
        if not set(ids).issubset(group.index):continue
        v=group.loc[ids];bootstrap=rng.integers(0,len(ids),size=(a.bootstrap_reps,len(ids)))
        for metric in ('mse','crps','coverage90','coverage95','width90','width95','ks_distance'):
            if metric=='ks_distance':
                r=np.stack([ranks[(method,target,region)][i] for i in ids]);point=ks_from_ranks(r)
                b=np.array([ks_from_ranks(r[index]) for index in bootstrap]);name=metric
            else:
                arr=v[metric].to_numpy();point=arr.mean();b=arr[bootstrap].mean(axis=1);name=metric
                if metric=='mse':point=np.sqrt(point);b=np.sqrt(b);name='rmse_median'
            summary.append({'cohort':cohort,'n_epidemics':len(ids),'method':method,'target':target,'region':region,'metric':name,
                'estimate':point,'bootstrap_se':float(b.std(ddof=1)),'ci025':float(np.quantile(b,.025)),'ci975':float(np.quantile(b,.975))})
pd.DataFrame(summary).to_csv(a.output/'matched_metrics.csv',index=False)
agreement_summary=[]
if agreement:
    agreement_frame=pd.DataFrame(agreement)
    for cohort,ids in cohorts.items():
        for (method,target,region),group in agreement_frame.groupby(['method','target','region']):
            group=group.set_index('case_id')
            if not set(ids).issubset(group.index):continue
            bootstrap=rng.integers(0,len(ids),size=(a.bootstrap_reps,len(ids)))
            for metric in ('median_mse','interval_iou90','wasserstein1','two_sample_ks'):
                arr=group.loc[ids,metric].to_numpy();point=arr.mean();b=arr[bootstrap].mean(axis=1);name=metric
                if metric=='median_mse':point=np.sqrt(point);b=np.sqrt(b);name='rms_median_difference'
                agreement_summary.append({'cohort':cohort,'n_epidemics':len(ids),'method':method,'target':target,'region':region,
                    'metric':name,'estimate':point,'bootstrap_se':float(b.std(ddof=1)),
                    'ci025':float(np.quantile(b,.025)),'ci975':float(np.quantile(b,.975))})
pd.DataFrame(agreement_summary).to_csv(a.output/'matched_agreement.csv',index=False)

(a.output/'provenance.json').write_text(json.dumps({'sources':provenance,'batch_sha256':file_hashes(a.batch)['sha256'],
    'frozen_ids':list(BASELINE_IDS),'qualified_ids':qualified_ids,'full_reference_comparison_available':len(qualified_ids)==25,
    'MCMC_summary':'Medians and intervals from all pooled retained draws; CRPS, ranks and sample distances use 2000 reproducibly selected retained draws.',
    'ranks':'Strict counts, (count+0.5)/2001; discrete ties are not randomized. MCMC draws remain dependent. KS distances are descriptive, without iid p-values.',
    'uncertainty':f'{a.bootstrap_reps} whole-epidemic bootstrap samples, seed20261129; preserves day dependence but does not estimate finite-chain Monte Carlo error.',
    'missing_policy':'No MCMC aggregate for frozen25 unless all25 qualify; any qualified-only aggregate is explicitly separate. No failed case is replaced.'},indent=2)+'\n')
print('Qualified reference fits:',len(qualified_ids),'of25; no missing fits replaced.')
