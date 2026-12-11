"""Reproduce the early-stopping single-point comparisons from the archived run CSVs."""
from pathlib import Path

import numpy as np
import pandas as pd

from analyse import holm, signed, transform

BATCH = 'SMD1_2_3_4_5_6_7_8_20runs'
METRICS = ['upper_error', 'lower_error', 'UFE', 'LFE']
JOINT = ['D3', 'H1', 'H2']
VARIANTS = ['A0', 'A1', 'A2', *JOINT]


def load_variants(path, names):
    frame = pd.read_csv(path)
    return frame.loc[frame.variant.isin(names)].assign(source_file=str(path))


def collect_runs(root):
    keys = ['SMD', 'run_no', 'seed', 'variant']
    columns = keys + METRICS + ['joint_success', 'source_file']
    joint = load_variants(root/'early/analysis/runs.csv', ['A0', *JOINT])
    qp = pd.concat([load_variants(Path('results_cooperative_rbf')/BATCH/f'runs_SMD{s}.csv', ['A1'])
                    for s in range(1, 9)])
    rbf = load_variants(Path('results_historical_mean_injection')/BATCH/'runs.csv', ['A2'])
    rbf = rbf.rename(columns={'success': 'joint_success'})
    runs = pd.concat([part[columns] for part in (joint, qp, rbf)], ignore_index=True)
    assert len(runs) == 960 and not runs.duplicated(['SMD', 'seed', 'variant']).any()
    assert (runs.groupby(['SMD', 'variant']).size() == 20).all()
    assert (runs.seed == 20*(runs.SMD-1) + runs.run_no).all()
    assert runs.run_no.between(1, 20).all() and np.isfinite(runs[METRICS]).all().all()
    runs['TFE'] = runs.UFE + runs.LFE
    runs['alpha'] = runs.variant.map(dict(A0=0, A1=0, A2=0, D3=0, H1=.25, H2=.5))
    runs['max_injected'] = runs.variant.map(dict(A0=0, A1=1, A2=1, D3=2, H1=2, H2=2))
    runs['upper_success'] = (runs.upper_error < 1e-6).astype(int)
    runs['lower_success'] = (runs.lower_error < 1e-6).astype(int)
    assert (runs.joint_success == (runs.upper_success & runs.lower_success)).all()
    original = load_variants(Path('results_nonlinear_direct_injection')/BATCH/'runs.csv', ['A0','A1','A2'])
    check = original.merge(runs, on=keys, validate='one_to_one')
    assert len(check) == 480
    for col in ['UFE','LFE','joint_success']:
        np.testing.assert_array_equal(check[col+'_x'], check[col+'_y'])
    for col in METRICS[:2]:
        np.testing.assert_allclose(check[col+'_x'], check[col+'_y'], rtol=5e-7, atol=5.1e-10)
    return runs.sort_values(['SMD','run_no','variant'])


def paired_tests(runs, contrasts):
    rows = []
    for left, ref in contrasts:
        for metric in METRICS:
            for smd, group in runs.groupby('SMD'):
                w = group.pivot(index='seed', columns='variant', values=metric)
                a, b = w[left], w[ref]
                test_diff = transform(a, metric) - transform(b, metric)
                n, nz, median, effect, p = signed(test_diff)
                rows.append([smd, left, ref, metric, n, nz, b.median(), a.median(),
                             (a-b).median(), median, effect, p])
    cols = ['SMD','variant','reference','metric','pairs','nonzero','reference_median','variant_median',
            'paired_median_raw_difference','paired_median_test_scale','rank_biserial','p_raw']
    tests = pd.DataFrame(rows, columns=cols)
    tests['p_holm'] = tests.groupby(['variant','reference','metric']).p_raw.transform(holm)
    tests['symbol'] = np.where(tests.p_holm > .05, '=', np.where(tests.rank_biserial < 0, '+', '-'))
    return tests


def export(root, dest):
    runs = collect_runs(root)
    dest.mkdir(parents=True, exist_ok=True)
    def write(data, name):
        data.to_csv(dest/name, index=False, float_format='%.16g', encoding='utf-8-sig')
    write(runs, 'runs.csv')
    groups = runs.groupby(['SMD','variant'])
    metrics = groups[METRICS+['TFE']]
    summary = metrics.median().join((metrics.quantile(.75)-metrics.quantile(.25)).add_suffix('_IQR'))
    summary = summary.join(groups[['upper_success','lower_success','joint_success']].sum())
    write(summary.reset_index(), 'summary_by_problem.csv')
    contrasts = [(v,'A0') for v in VARIANTS[1:]] + [(v,ref) for v in JOINT for ref in ('A1','A2')]
    all_tests = paired_tests(runs, contrasts)
    write(all_tests.drop(columns=['reference_median','variant_median']), 'paired_wilcoxon_holm.csv')
    # The focused analysis uses the precision of the saved merged CSV.
    focused = paired_tests(pd.read_csv(dest/'runs.csv'), [(v, 'A2') for v in JOINT])
    focused['metric'] = pd.Categorical(focused.metric, categories=METRICS, ordered=True)
    focused = focused.sort_values(['SMD','metric','variant']).rename(columns={'reference_median':'A2_median'})
    write(focused, 'D3_H1_H2_vs_A2.csv')


if __name__ == '__main__':
    root = Path('results_joint_weights')
    export(root, root/'single_point_comparison')
