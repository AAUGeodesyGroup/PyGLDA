"""Step 42 - periodic errors removed (R3.4) with three seeds: sub-monthly and full-band NSE, seed means and ranges.

Products (alpha 1e18, 1 deg, nominal VCM, paper epochs 634..875): main = cases jog_<M>_<basin>_s<seed>_nominal, R34 = cases
jog_<M>_<basin>_s<seed>_R34, seeds 1-3; model = the shared OL mean (identical for all cases, checked).
For each basin, mission, run (main, R34) and seed: spatial-mean NSE / KGE (paper definition, clipped at -1) of the full series
(hpf 0) and of the 60-d high-passed series (hpf 1); seed mean and min-max range.
Bootstrap of the seed-mean differences: paired moving blocks (18 epochs, 1000 draws, same draws for every seed and run); per draw
the metric of each seed, then the seed mean; 95 % intervals of R34 mean, main mean, R34 mean - main mean, R34 mean - model.
Band errors (< 30, 30-90, 90-365, > 365 d) of model and DA per seed, seed mean of the DA gain.
Output: results/42_r34_seeds/{summary.json, seeds_fig.json (input of the sub-monthly figure driver, submonthly_fig.py --seeds), table.csv}
Usage: python 42_r34_seeds.py [--n-boot 1000] [--block 18]
"""
import importlib

import numpy as np

from _common import parser, outdir, write_csv, write_json, C
from jog_eval import baselines as B, evaluate as E, metrics as M, sources as S, stats as ST

S40 = importlib.import_module('40_r34_submonthly')
SEEDS = (1, 2, 3)
RUNS = {'main': 'nominal', 'R34': 'R34'}


def folders(basin, seed, tag):
    dom = 'jog_%s1degree' % basin
    f = {}
    for m in C.MISSIONS:
        p = S.case_products('jog_%s_%s_s%d_%s' % (m, basin, seed, tag), dom, B.ENSEMBLE)
        f.setdefault('model', ('OL', p['OL'], C.case_name('MAGIC', '1e18', '1degree', basin)))
        f[m] = ('DA', p['DA'], C.case_name(m, '1e18', '1degree', basin))
    return f


def means(truth, sims, sel, names=('nse', 'kge')):
    out = {}
    for k, s in sims.items():
        mm = M.all_metrics(truth[sel], s[sel], 'paper')
        out[k] = {n: M.spatial_mean(mm[n], n) for n in names}
    return out


def main():
    p = parser(__doc__)
    p.add_argument('--n-boot', type=int, default=1000)
    p.add_argument('--block', type=int, default=18)
    args = p.parse_args()
    out = outdir(args, '42_r34_seeds')
    ep = np.arange(*C.PAPER_EPOCHS)
    summ, figj, rows = {'definition': 'paper', 'seeds': list(SEEDS), 'block': args.block, 'n_boot': args.n_boot,
                        'basins': {}}, {}, []
    for b in args.basins:
        sims, truth, model, cells = {}, None, None, None
        for run, tag in RUNS.items():
            for s in SEEDS:
                d = E.load_basin(b, ep, folders=folders(b, s, tag))
                assert not any(d['missing'].values()), (run, s, d['missing'])
                if truth is None:
                    truth, model, cells = d['truth'], d['sims']['model'], d['cells']
                assert np.array_equal(np.isfinite(truth), np.isfinite(d['truth'])), 'truth cells differ'
                assert np.allclose(model, d['sims']['model'], equal_nan=True), 'OL differs'
                for m in C.MISSIONS:
                    sims['%s_%s_s%d' % (run, m, s)] = d['sims'][m]
        sims['model'] = model
        T = truth.shape[0]
        idx = ST.block_bootstrap_indices(T, args.block, args.n_boot, 20021)
        R = {'cells': cells, 'hpf0': {}, 'hpf1': {}, 'band_errors': {}}
        figj[b] = {}
        for hpf in (0, 1):
            th = S40.hpf(truth) if hpf else truth
            sh = {k: (S40.hpf(v) if hpf else v) for k, v in sims.items()}
            point = means(th, sh, np.arange(T))
            boot = [means(th, sh, i, ('nse',)) for i in idx]
            H = R['hpf%d' % hpf]
            H['model'] = point['model']
            for m in C.MISSIONS:
                H[m] = {}
                for run in RUNS:
                    ks = ['%s_%s_s%d' % (run, m, s) for s in SEEDS]
                    v = {n: [point[k][n] for k in ks] for n in ('nse', 'kge')}
                    bm = [np.mean([x[k]['nse'] for k in ks]) for x in boot]
                    H[m][run] = {'per_seed': v, 'mean': {n: float(np.mean(v[n])) for n in v},
                                 'range': {n: [float(min(v[n])), float(max(v[n]))] for n in v},
                                 'nse_mean_ci': [float(x) for x in np.percentile(bm, [2.5, 97.5])]}
                kr = ['R34_%s_s%d' % (m, s) for s in SEEDS]
                km = ['main_%s_s%d' % (m, s) for s in SEEDS]
                d1 = [np.mean([x[k]['nse'] for k in kr]) - np.mean([x[k]['nse'] for k in km]) for x in boot]
                d2 = [np.mean([x[k]['nse'] for k in kr]) - x['model']['nse'] for x in boot]
                H[m]['R34-main'] = {'point': H[m]['R34']['mean']['nse'] - H[m]['main']['mean']['nse'],
                                    'ci': [float(x) for x in np.percentile(d1, [2.5, 97.5])]}
                H[m]['R34-model'] = {'point': H[m]['R34']['mean']['nse'] - point['model']['nse'],
                                     'ci': [float(x) for x in np.percentile(d2, [2.5, 97.5])]}
                for run in RUNS:
                    rows.append({'basin': b, 'hpf': hpf, 'mission': m, 'run': run,
                                 **{'nse_s%d' % s: round(H[m][run]['per_seed']['nse'][i], 4) for i, s in enumerate(SEEDS)},
                                 'nse_mean': round(H[m][run]['mean']['nse'], 4),
                                 'nse_mean_ci': '[%.3f, %.3f]' % tuple(H[m][run]['nse_mean_ci']),
                                 'kge_mean': round(H[m][run]['mean']['kge'], 4), 'model_nse': round(point['model']['nse'], 4)})
                if hpf == 1:
                    figj[b][m] = {run: {'mean': H[m][run]['mean']['nse'], 'range': H[m][run]['range']['nse'],
                                        'ci': H[m][run]['nse_mean_ci']} for run in RUNS}
            print(b, 'hpf', hpf, {m: {run: round(H[m][run]['mean']['nse'], 3) for run in RUNS} for m in C.MISSIONS},
                  flush=True)
        be = {k: ST.band_errors(truth, v, S40.BANDS) for k, v in sims.items()}
        for m in C.MISSIONS:
            R['band_errors'][m] = {'model': be['model']}
            for run in RUNS:
                per = [be['%s_%s_s%d' % (run, m, s)] for s in SEEDS]
                R['band_errors'][m][run + '_DA_seed_mean'] = {band: float(np.mean([x[band] for x in per])) for band in S40.BANDS}
                R['band_errors'][m][run + '_DA_per_seed'] = per
            figj[b][m]['gain'] = {run: {band: be['model'][band] - R['band_errors'][m][run + '_DA_seed_mean'][band]
                                        for band in S40.BANDS} for run in RUNS}
        figj[b]['model_nse_hpf1'] = R['hpf1']['model']['nse']
        summ['basins'][b] = R
    write_json(out / 'summary.json', summ)
    write_json(out / 'seeds_fig.json', figj)
    write_csv(out / 'table.csv', rows)
    print('written', out)


if __name__ == '__main__':
    main()
