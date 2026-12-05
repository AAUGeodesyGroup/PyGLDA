"""Step 43 - is MAGIC better than NGGM and GRACE-C below 60 d? Mission differences with three seeds.

Products (alpha 1e18, 1 deg, nominal VCM, paper epochs 634..875): main = cases jog_<M>_<basin>_s<seed>_nominal, R34 (periodic
10/15/30-d observation errors removed) = cases jog_<M>_<basin>_s<seed>_R34, seeds 1-3; model = the shared OL mean.
1. Sub-monthly (60-d Butterworth high-pass, hpf 1): spatial-mean NSE / KGE (paper definition, clipped at -1) and RMSE of every
   product; mission differences MAGIC - NGGM, MAGIC - GRACE-C, NGGM - GRACE-C per run (main, R34): seed-mean difference, seed range
   of the per-seed differences, 95 % interval of the seed-mean difference from the paired moving-block bootstrap (18 epochs, 1000
   draws, the same draws for every seed, mission and run; seed 20021 as step 02).
2. Band errors (stats.band_errors, < 30 d and 30-90 d): DA RMS error differences of the same pairs (negative = first mission has
   the smaller error), seed mean and seed range.
Output: results/43_mission_diff_submonthly/{summary.json, table.csv}
Usage: python 43_mission_diff_submonthly.py [--n-boot 1000] [--block 18]
"""
import importlib

import numpy as np

from _common import parser, outdir, write_csv, write_json, C
from jog_eval import evaluate as E, metrics as M, stats as ST

S40 = importlib.import_module('40_r34_submonthly')
S42 = importlib.import_module('42_r34_seeds')
SEEDS = (1, 2, 3)
RUNS = {'main': 'nominal', 'R34': 'R34'}
PAIRS = (('MAGIC', 'NGGM'), ('MAGIC', 'GRACEC'), ('NGGM', 'GRACEC'))
NAMES = ('nse', 'kge', 'rmse')
BANDS = {k: v for k, v in S40.BANDS.items() if k in ('<30 d', '30-90 d')}


def main():
    p = parser(__doc__)
    p.add_argument('--n-boot', type=int, default=1000)
    p.add_argument('--block', type=int, default=18)
    args = p.parse_args()
    out = outdir(args, '43_mission_diff_submonthly')
    ep = np.arange(*C.PAPER_EPOCHS)
    summ, rows = {'definition': 'paper', 'hpf_cutoff_days': S40.HPF_CUTOFF_DAYS, 'seeds': list(SEEDS), 'block': args.block,
                  'n_boot': args.n_boot, 'basins': {}}, []
    for b in args.basins:
        sims, truth, model, cells = {}, None, None, None
        for run, tag in RUNS.items():
            for s in SEEDS:
                d = E.load_basin(b, ep, folders=S42.folders(b, s, tag))
                assert not any(d['missing'].values()), (run, s, d['missing'])
                if truth is None:
                    truth, model, cells = d['truth'], d['sims']['model'], d['cells']
                assert np.array_equal(np.isfinite(truth), np.isfinite(d['truth'])), 'truth cells differ'
                assert np.allclose(model, d['sims']['model'], equal_nan=True), 'OL differs'
                for m in C.MISSIONS:
                    sims['%s_%s_s%d' % (run, m, s)] = d['sims'][m]
        th = S40.hpf(truth)
        sh = {k: S40.hpf(v) for k, v in sims.items()}
        T = th.shape[0]
        idx = ST.block_bootstrap_indices(T, args.block, args.n_boot, 20021)
        point = S42.means(th, sh, np.arange(T), NAMES)
        boot = [S42.means(th, sh, i, NAMES) for i in idx]
        be = {k: ST.band_errors(truth, v, BANDS) for k, v in sims.items()}
        R = {'cells': cells, 'metrics_seed_mean': {}, 'pairs': {}, 'band_error_pairs': {}}
        for run in RUNS:
            R['metrics_seed_mean'][run] = {m: {n: float(np.mean([point['%s_%s_s%d' % (run, m, s)][n] for s in SEEDS]))
                                               for n in NAMES} for m in C.MISSIONS}
            for a, c in PAIRS:
                key = '%s_%s-%s' % (run, a, c)
                R['pairs'][key] = {}
                for n in NAMES:
                    per = [point['%s_%s_s%d' % (run, a, s)][n] - point['%s_%s_s%d' % (run, c, s)][n] for s in SEEDS]
                    bd = [np.mean([x['%s_%s_s%d' % (run, a, s)][n] - x['%s_%s_s%d' % (run, c, s)][n] for s in SEEDS])
                          for x in boot]
                    ci = [float(v) for v in np.percentile(bd, [2.5, 97.5])]
                    R['pairs'][key][n] = {'seed_mean': float(np.mean(per)), 'per_seed': [float(v) for v in per],
                                          'range': [float(min(per)), float(max(per))], 'ci': ci,
                                          'excludes_zero': bool(ci[0] > 0 or ci[1] < 0)}
                    rows.append({'basin': b, 'run': run, 'pair': '%s-%s' % (a, c), 'metric': n + '_lt60d',
                                 'seed_mean': round(float(np.mean(per)), 4), 'range': '%.3f..%.3f' % (min(per), max(per)),
                                 'ci_low': round(ci[0], 4), 'ci_high': round(ci[1], 4),
                                 'excludes_zero': bool(ci[0] > 0 or ci[1] < 0)})
                R['band_error_pairs'][key] = {}
                for band in BANDS:
                    per = [be['%s_%s_s%d' % (run, a, s)][band] - be['%s_%s_s%d' % (run, c, s)][band] for s in SEEDS]
                    R['band_error_pairs'][key][band] = {'seed_mean_mm': float(np.mean(per)),
                                                        'range_mm': [float(min(per)), float(max(per))]}
                    rows.append({'basin': b, 'run': run, 'pair': '%s-%s' % (a, c), 'metric': 'DA_err_' + band,
                                 'seed_mean': round(float(np.mean(per)), 3), 'range': '%.2f..%.2f' % (min(per), max(per)),
                                 'ci_low': '', 'ci_high': '', 'excludes_zero': ''})
        R['band_errors_model'] = ST.band_errors(truth, model, BANDS)
        summ['basins'][b] = R
        print(b, cells, {k: {n: round(v[n]['seed_mean'], 3) for n in ('nse', 'kge')} for k, v in R['pairs'].items()}, flush=True)
    write_json(out / 'summary.json', summ)
    write_csv(out / 'table.csv', rows)
    print('written', out)


if __name__ == '__main__':
    main()
