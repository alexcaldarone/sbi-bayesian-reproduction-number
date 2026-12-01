"""Report archived joint AR(1) posteriors, keeping raw and summary evidence separate."""
import argparse
import hashlib
import json
from datetime import date,timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter
from sbi_bayesianreproductionnumber.evaluation.publication import apply_publication_style, MODEL_COLORS, format_date_axis, save_pdf
from sbi_bayesianreproductionnumber.simulator.data import load_ch_window,stl_smooth

p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,required=True)
p.add_argument('--output',type=Path,default=Path('review_results/06_joint'))
a=p.parse_args();root=a.source_root;out=a.output;out.mkdir(parents=True,exist_ok=True)
sources=json.loads((Path(__file__).resolve().parents[1]/'review_results/06_joint/sources.json').read_text())
bf_run=Path(sources['bayesflow']['run']);cfm_run=Path(sources['cfm']['run'])
paths={method:Path(item['swiss_draws']) for method,item in sources.items()}
samples={};provenance={};rows=[]
def hash_file(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for method,path in paths.items():
 d=np.load(root/path);prefix='' if method=='bayesflow' else 'samples_'
 samples[method]={k:np.asarray(d[prefix+k]) for k in ('L','I','phi','sigma')}
 assert samples[method]['L'].shape[1]==127
 assert all(np.isfinite(v).all() for v in samples[method].values())
 s=samples[method]
 for key in ('phi','sigma'):
  q=np.quantile(s[key],[.05,.5,.95]);rows.append({'method':method,'parameter':key,'draws':len(s[key]),'q05':q[0],'median':q[1],'q95':q[2],
    'phi_below_0_82':float(np.mean(s['phi']<.82)),'origin':'recomputed from archived Swiss draws', 'outside_prior_fraction':float(np.mean((s[key] < (.8 if key=='phi' else .03)) | (s[key] > (.99 if key=='phi' else .25))))})
 provenance[method]={'Swiss_draws':str(path),'Swiss_draws_sha256':hash_file(root/path)}
 provenance[method]['swiss_phi_sigma_pearson_correlation'] = float(np.corrcoef(s['phi'], s['sigma'])[0, 1])
 if method=='cfm':
  raw=load_ch_window(root/'data/raw/COVID19Cases_geoRegion_July14.csv',date(2020,8,31),100)
  smoothed,label=stl_smooth(raw)
  assert label=='STL'
  delta=float(np.max(np.abs(d['D_real']-smoothed.numpy())))
  provenance[method].update({'preprocessing_max_difference_from_current_unrounded_STL':delta,
    'detections_fractional':bool(np.any(d['D_real']!=np.rint(d['D_real']))),
    'stored_D_sha256':hashlib.sha256(d['D_real'].tobytes()).hexdigest()})
 else:
  provenance[method]['input_limitation']='Swiss cache contains no detection array; historical Python STL profile inferred from generation code, not independently hash-verifiable from this cache.'
pd.DataFrame(rows).to_csv(out/'swiss_hyperparameter_quantiles.csv',index=False)
metrics=[]
for method,run,filename in [('bayesflow',bf_run,'sbc_ou_li_metrics.json'),('cfm',cfm_run,'paired_t100/flow_matching_metrics.json')]:
 source=run/filename;d=json.loads((root/source).read_text());cfg=json.loads((root/run/'config.json').read_text())
 checkpoint=root/run/'checkpoints'/('posterior.pkl' if method=='bayesflow' else 'flow_matching_li.pt')
 provenance[method].update({'summary_source':str(source),'summary_sha256':hash_file(root/source),
    'config_sha256':hash_file(root/run/'config.json'),'checkpoint':str(checkpoint.relative_to(root)),
    'checkpoint_sha256':hash_file(checkpoint),'mean_kind':cfg['mean_kind'],'lam0':cfg['lam0'],
    'test_set':'archived 200-case held-out joint-prior T=100 evaluation; methods are not asserted to share identical test cases',
    'n_post':2000 if method=='bayesflow' else 1000})
 for target in ('L','I','phi','sigma'):
  if target in ('phi','sigma'):
   v=d[target] if method=='bayesflow' else d[target]['overall']
   rmse=v['rmse_median'];coverage=v['coverage_90'];ks=v['ks_statistic_ranks_vs_uniform']
  elif method=='bayesflow':
   v=d[target];rmse=v['accuracy']['rmse'];coverage=v['mean_coverage_per_level']['0.90'];ks=v['ks_statistic_ranks_vs_uniform']
  else:
   v=d[target];rmse=v['rmse_median'];coverage=v['coverage']['0.90'];ks=v['ks_statistic_ranks_vs_uniform']
  metrics.append({'method':method,'target':target,'rmse':rmse,'coverage90':coverage,'ks_distance':ks,
   'n_test':200,'n_post':2000 if method=='bayesflow' else 1000,'origin':'archived summary','source':str(source)})
 metrics.append({'method':method,'target':'log1p_I','rmse':None,'coverage90':None,'ks_distance':None,
    'n_test':200,'n_post':2000 if method=='bayesflow' else 1000,'origin':'unavailable; no raw infection test draws','source':str(source)})
# The joint-prior simulation retries trajectories at fixed hyperparameters.
quality_source = cfm_run / 'flow_matching_metrics.json'
quality = json.loads((root / quality_source).read_text())['simulation_quality']
provenance['cfm']['simulation_quality'] = {
    'source': str(quality_source),
    'sha256': hash_file(root / quality_source),
    'training': quality['training'],
    'paired_t100': quality['paired_t100'],
}
pd.DataFrame(metrics).to_csv(out/'simulation_evidence.csv',index=False)
# Independently reproduce the BayesFlow L errors/coverage from available test draws.
raw_path=root/bf_run/'posterior_test_raw.npz';raw=np.load(raw_path)
L=raw['samples_L'];truth=raw['L_test']
if L.shape[0]!=truth.shape[0] and L.shape[1]==truth.shape[0]:L=L.transpose(1,0,2)
assert L.shape==(200,2000,127)
lo,hi=np.quantile(L,[.05,.95],axis=1)
raw_result={'rmse_median':float(np.sqrt(np.mean((np.median(L,axis=1)-truth)**2))),
 'coverage90':float(np.mean((lo<=truth)&(truth<=hi))), 'origin':'recomputed from raw BayesFlow L draws',
 'source':str(raw_path.relative_to(root)),'sha256':hash_file(raw_path)}
assert abs(raw_result['rmse_median']-metrics[0]['rmse'])<1e-7
assert abs(raw_result['coverage90']-metrics[0]['coverage90'])<1e-12
provenance['bayesflow']['raw_L_validation']=raw_result
provenance['decisions']={'boundary_region':'phi < 0.82; threshold fixed before this analysis',
 'prior':{'phi':'Uniform(0.80,0.99)','sigma':'LogUniform(0.03,0.25)'},
 'archived_profile':'T=100 observations 2020-08-31 through 2020-12-08; Python unrounded STL, smooth mean, lambda0=300. Separate from the rounded fixed-parameter campaign.',
 'limits':'No hierarchical MCMC, wider-prior sensitivity experiment or retraining. Boundary mass diagnoses proximity; it does not measure sensitivity to changing the prior.',
 'log1p_I_errors':'Unavailable; cannot transform raw-I RMSE into log1p-I RMSE.'}
apply_publication_style();dates=np.array([date(2020,8,3)+timedelta(days=i) for i in range(127)])
fig,axes=plt.subplots(1,2,figsize=(7.2,3.3),layout='constrained')
for method,label in [('bayesflow','BayesFlow'),('cfm','CFM')]:
 for ax,key in zip(axes,('R','I')):
  values=np.exp(samples[method]['L']) if key=='R' else samples[method]['I']
  q=np.quantile(values,[.05,.5,.95],axis=0)
  keep=dates>=date(2020,8,31) if key=='R' else np.ones(len(dates),dtype=bool)
  ax.plot(dates[keep],q[1,keep],label=label,color=MODEL_COLORS[method]);ax.fill_between(dates[keep],q[0,keep],q[2,keep],color=MODEL_COLORS[method],alpha=.16)
for ax,label in zip(axes,('Reproduction number','Infections')):ax.set(ylabel=label);format_date_axis(ax)
axes[0].legend();save_pdf(fig,out/'joint_trajectories.pdf')
# Estimate highest-density regions on the bounded (phi, sigma) scale. Use the
# same bin edges and bandwidth for the two methods so the panels are comparable.
bounds = np.array([[.80, .99], [.03, .25]])
bin_count = 128
bin_width = np.diff(bounds).ravel() / bin_count
pairs = {
    method: np.column_stack((draws['phi'], draws['sigma']))
    for method, draws in samples.items()
}
pooled = np.vstack(list(pairs.values()))
# A common diagonal Scott bandwidth in two dimensions, using the smaller sample size.
bandwidth = pooled.std(axis=0, ddof=1) * min(map(len, pairs.values())) ** (-1 / 6)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15), sharex=True, sharey=True,
                         layout='constrained')
contour_checks = []
for ax, (method, label) in zip(axes, [('bayesflow', 'BayesFlow'), ('cfm', 'CFM')]):
    points = pairs[method]
    counts, x_edges, y_edges = np.histogram2d(*points.T, bins=bin_count, range=bounds)
    if counts.sum() != len(points):
        raise ValueError(f'{method} draws extend beyond the documented prior bounds')
    mass = gaussian_filter(counts, bandwidth / bin_width, mode='reflect')
    mass /= mass.sum()
    descending = np.sort(mass.ravel())[::-1]
    cumulative = np.cumsum(descending)
    levels = []
    for probability in (.90, .50):
        level = descending[np.searchsorted(cumulative, probability)]
        enclosed = float(mass[mass >= level].sum())
        if not probability - 1e-12 <= enclosed <= probability + mass.max() + 1e-12:
            raise ValueError(f'Inconsistent joint contour mass for {method}')
        levels.append(level)
        contour_checks.append({'method': method, 'nominal_mass': probability,
                               'enclosed_grid_mass': enclosed})

    # Extend the edge cell values to the actual boundary for drawing only.
    x = np.r_[x_edges[0], (x_edges[:-1] + x_edges[1:]) / 2, x_edges[-1]]
    y = np.r_[y_edges[0], (y_edges[:-1] + y_edges[1:]) / 2, y_edges[-1]]
    surface = np.pad(mass.T, 1, mode='edge')
    color = MODEL_COLORS[method]
    ax.axvspan(.8, .82, color='.92', zorder=0)
    for threshold, alpha in zip(levels, (.15, .32)):
        ax.contourf(x, y, surface, levels=[threshold, surface.max() + 1e-12],
                    colors=[color], alpha=alpha)
    ax.contour(x, y, surface, levels=levels, colors=[color],
               linestyles=['dashed', 'solid'], linewidths=1.4)
    ax.axvline(.82, color='.45', linestyle=':', linewidth=.9)
    ax.set(xlabel=r'$\phi$', title=label, xlim=tuple(bounds[0]), ylim=tuple(bounds[1]),
           xticks=[.8, .85, .9, .95, .99])
axes[0].set_ylabel(r'$\sigma$')
handles = [Line2D([], [], color='.25', linestyle=style, label=label)
           for style, label in [('solid', '50% region'), ('dashed', '90% region')]]
axes[0].legend(handles=handles, loc='lower left', frameon=False)
save_pdf(fig, out/'joint_phi_sigma.pdf')
provenance['joint_density_contours'] = {
    'estimator': 'Gaussian-smoothed histogram with reflecting prior boundaries',
    'bins_per_dimension': bin_count, 'bandwidth_phi_sigma': bandwidth.tolist(),
    'coordinate_scale': ['phi', 'sigma'], 'grid_mass_checks': contour_checks,
}
(out/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(metrics).to_string(index=False));print('Raw L check',raw_result)

lines=[r'\begin{table}[ht!]',r'\centering\small',r'\begin{tabular}{llrrr}',r'\toprule',r'Estimator & Target & RMSE & 90\% coverage & KS distance \\',r'\midrule']
for row in metrics:
 label={'L':'$L$','I':'$I$ (raw counts)','phi':r'$\phi$','sigma':r'$\sigma$','log1p_I':r'$\log(1+I)$'}[row['target']]
 values=['Unavailable']*3 if row['rmse'] is None else [f'{row[k]:.4f}' for k in ('rmse','coverage90','ks_distance')]
 lines.append(('BayesFlow' if row['method']=='bayesflow' else 'CFM')+' & '+label+' & '+' & '.join(values)+r' \\')
lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Archived joint-inference simulation evidence on 200 held-out $T=100$ epidemics per method, using 2,000 posterior draws for BayesFlow and 1,000 for CFM. Metrics use their named scales. BayesFlow $L$ RMSE and coverage were independently reproduced from raw draws; remaining values are saved summaries. The test sets are not asserted to be identical. Missing log-infection metrics are not inferred from raw-count errors.}',r'\label{tab:joint-simulation-evidence}',r'\end{table}']
(out/'simulation_evidence.tex').write_text('\n'.join(lines)+'\n')
