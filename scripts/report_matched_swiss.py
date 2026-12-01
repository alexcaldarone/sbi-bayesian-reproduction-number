"""Report fixed-parameter posteriors on the frozen Swiss detections."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sbi_bayesianreproductionnumber.evaluation.publication import (
    METHOD_ORDER, apply_publication_style, format_date_axis, method_line_style, save_pdf,
)
from sbi_bayesianreproductionnumber.evaluation.reference_contract import file_hashes


LEVELS = np.array([.025, .05, .50, .95, .975])
QUANTILES = ['q025', 'q05', 'q50', 'q95', 'q975']
METHOD_NAMES = {'bayesflow': 'BayesFlow CNN–LSTM', 'transformer': 'BayesFlow Transformer',
                'cfm': 'CFM', 'mcmc': 'MCMC'}
TARGET_LABELS = {'R': r'$R_{e,t}$', 'I': r'$I_t$'}


def swiss_dates(manifest):
    first = date(2020, 8, 31)
    observations = [first + timedelta(days=i) for i in range(100)]
    latent = [first + timedelta(days=i - 28) for i in range(127)]
    if (manifest['dataset_id'] != 'swiss' or manifest['T'] != len(observations)
            or manifest['observation_dates'] != list(map(str, observations))
            or manifest['latent_dates'] != list(map(str, latent))):
        raise ValueError('Expected the complete fixed-parameter Swiss calendar')
    return np.array(latent)


def neural_quantiles(folder, method, manifest, manifest_hash):
    metadata = json.loads((folder / 'metadata.json').read_text())
    contract = metadata['contract']
    archive = folder / 'draws.npz'
    if (metadata['dataset'] != 'swiss' or metadata['method'] != method
            or contract['manifest_sha256'] != manifest_hash or contract['n_draws'] != 2000
            or contract['checkpoint_sha256'] != manifest['checkpoints'][method]['sha256']
            or file_hashes(archive)['sha256'] != metadata['archive_sha256']):
        raise ValueError(f'{method} archive differs from its Swiss input or checkpoint contract')
    with np.load(archive) as draws:
        if any(draws[key].shape != (2000, 127) for key in ('I', 'L')):
            raise ValueError(f'{method} archive has incomplete trajectories')
        values = {'R': np.exp(draws['L'].astype(float)), 'I': draws['I']}
        if any(np.any(~np.isfinite(x)) or np.any(x < 0) for x in values.values()):
            raise ValueError(f'Invalid {method} posterior output')
        return {k: np.quantile(x, LEVELS, axis=0) for k, x in values.items()}, metadata


def reference_quantiles(folder, manifest_hash):
    metadata = json.loads((folder / 'metadata.json').read_text())
    if not (metadata['dataset'] == 'swiss' and metadata.get('completed') is True
            and metadata.get('passed') is True and metadata.get('stop_reason') == 'diagnostics_passed'
            and (folder / 'diagnostics_passed.flag').is_file()
            and metadata['config']['manifest_md5'] == manifest_hash):
        raise ValueError('The reference must be a qualified fit on the Swiss manifest')
    path = folder / 'quantiles_all_retained.csv'
    table = pd.read_csv(path)
    curves = {}
    for target in TARGET_LABELS:
        rows = table.loc[table.target == target].sort_values('index')
        if rows['index'].tolist() != list(range(127)):
            raise ValueError(f'Incomplete Swiss reference coordinates for {target}')
        values = rows[QUANTILES].to_numpy().T
        if (not np.isfinite(values).all() or (values < 0).any()
                or (np.diff(values, axis=0) < 0).any()):
            raise ValueError(f'Invalid Swiss reference quantiles for {target}')
        curves[target] = values
    return curves, metadata, file_hashes(path)['sha256']


def summarize(curves, dates):
    rows = []
    daily = []
    for method, targets in curves.items():
        for target, q in targets.items():
            window = dates >= (date(2020, 8, 31) if target == 'R' else dates[0])
            final = dates >= date(2020, 11, 24)
            regions = {'whole': window, 'final14': window & final, 'preceding': window & ~final}
            for region, mask in regions.items():
                lo, hi = q[1, mask], q[3, mask]
                row = dict(method=method, target=target, region=region, days=int(mask.sum()),
                           width90=float(np.mean(hi - lo)), width95=float(np.mean(q[4, mask] - q[0, mask])),
                           rms_median_difference=None, mean_absolute_median_difference=None, interval_iou90=None)
                if method != 'mcmc' and 'mcmc' in curves:
                    ref = curves['mcmc'][target][:, mask]
                    diff = q[2, mask] - ref[2]
                    intersection = np.maximum(0, np.minimum(hi, ref[3]) - np.maximum(lo, ref[1]))
                    union = np.maximum(hi, ref[3]) - np.minimum(lo, ref[1])
                    overlap = np.divide(intersection, union, out=np.ones_like(union, dtype=float), where=union > 0)
                    row.update(rms_median_difference=float(np.sqrt(np.mean(diff**2))),
                               mean_absolute_median_difference=float(np.mean(np.abs(diff))),
                               interval_iou90=float(np.mean(overlap)))
                rows.append(row)
            for i, day in enumerate(dates):
                daily.append(dict(method=method, target=target, date=str(day), **dict(zip(QUANTILES, q[:, i]))))
    return pd.DataFrame(rows), pd.DataFrame(daily)


def write_figure(curves, dates, path):
    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), layout='constrained')
    for ax, target, label in zip(axes, TARGET_LABELS, ('Reproduction number', 'Infections')):
        mask = dates >= (date(2020, 8, 31) if target == 'R' else dates[0])
        for method, targets in curves.items():
            q = targets[target][:, mask]
            style = method_line_style(method)
            ax.plot(dates[mask], q[2], label=METHOD_NAMES[method], **style)
            if method == 'mcmc':
                for edge in q[[1, 3]]:
                    ax.plot(dates[mask], edge, **dict(style, linewidth=.8))
            else:
                ax.fill_between(dates[mask], q[1], q[3], color=style['color'], alpha=.12)
        ax.set(ylabel=label)
        format_date_axis(ax)
        ax.axvspan(date(2020, 11, 24), dates[-1], color='#aaaaaa', alpha=.08)
    axes[0].legend()
    save_pdf(fig, path)


def write_table(frame, path):
    has_reference = 'mcmc' in frame.method.values
    if has_reference:
        headings = r'Target & Estimator & RMS median difference & 90\% overlap & 90\% width'
        description = ('Differences are measured between posterior medians. Overlap is the mean '
                       'intersection divided by union of the two daily intervals. The reference '
                       'width uses all retained MCMC draws.')
    else:
        headings = 'Target & Estimator & All days & Preceding days & Final 14 days'
        description = ('Columns give mean central 90\\% interval widths. The final 14 days run from '
                       '24 November to 7 December. MCMC widths and agreement metrics are unavailable.')
    lines = [r'\begin{table}[ht!]', r'\centering\small', r'\begin{tabular}{llrrr}',
             r'\toprule', headings + r' \\', r'\midrule']
    for target, target_label in TARGET_LABELS.items():
        data = frame.loc[frame.target == target]
        for method, group in data.groupby('method', sort=False):
            summary = group.set_index('region')
            whole = summary.loc['whole']
            if has_reference:
                diff = '--' if method == 'mcmc' else f'{whole.rms_median_difference:.3f}'
                overlap = '--' if method == 'mcmc' else f'{100 * whole.interval_iou90:.1f}\\%'
                cells = [diff, overlap, f'{whole.width90:.3f}']
            else:
                cells = [f'{summary.loc[window, "width90"]:,.3f}' for window in ('whole', 'preceding', 'final14')]
            label = METHOD_NAMES[method].replace('–', '--')
            lines.append(' & '.join([target_label, label, *cells]) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}',
                  r'\caption{Fixed-parameter Swiss posterior summaries. ' + description
                  + ' Reproduction numbers cover 31 August--7 December (99 days), '
                    'and infections cover 3 August--7 December (127 days).}',
                  r'\label{tab:swiss-comparison}', r'\end{table}'])
    path.write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('review_results/inputs/swiss/manifest.json'))
    parser.add_argument('--neural-root', type=Path, required=True)
    parser.add_argument('--reference', type=Path, help='Directory containing a qualified Swiss reference')
    parser.add_argument('--output', type=Path, default=Path('review_results/04_swiss'))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    hashes = file_hashes(args.manifest)
    dates = swiss_dates(manifest)
    curves = {}
    methods = {}
    provenance = dict(manifest=manifest, manifest_sha256=hashes['sha256'], methods=methods,
                      reference_status='unavailable',
                      interval_overlap_definition='Mean daily intersection/union of 90% intervals. Identical point intervals have overlap one.')
    for method in METHOD_ORDER[:-1]:
        folder = args.neural_root / 'swiss' / method
        curves[method], methods[method] = neural_quantiles(folder, method, manifest, hashes['sha256'])
    if args.reference:
        curves['mcmc'], methods['mcmc'], quantile_hash = reference_quantiles(args.reference, hashes['md5'])
        provenance.update(reference_status='qualified Swiss posterior', reference_quantiles_sha256=quantile_hash)
    rows, daily = summarize(curves, dates)
    args.output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output / 'swiss_comparison.csv', index=False)
    daily.to_csv(args.output / 'swiss_quantiles.csv', index=False)
    (args.output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    write_figure(curves, dates, args.output / 'swiss_matched_two_panels.pdf')
    write_table(rows, args.output / 'swiss_table.tex')
    print(rows.to_string(index=False))
    print(provenance['reference_status'])


if __name__ == '__main__':
    main()
