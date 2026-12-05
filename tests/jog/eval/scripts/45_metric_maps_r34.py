"""Step 45 - metric maps and spatial statistics of the runs with the periodic observation errors removed (R3.4).

Cases jog_<M>_<basin>_s<seed>_R34 (alpha 1e18, 1 deg, nominal VCM), model = the shared OL mean, paper epochs 634..875, paper
definition, 0.5 deg grid; hpf 0 = full series, hpf 1 = 60-d Butterworth high-pass (as step 07).
1. metrics_R34_s1.h5: seed-1 maps in the layout of step 07 / metrics_paper.h5 (group <basin>_<MISSION>_F1E18_G1_<hpf> with
   nse/kge/rmse _model and _DA), the input of the Fig. 7 / 11 drivers.
2. Spatial statistics per seed and their 3-seed mean (hpf 0 and 1): % of cells with NSE / KGE > 0.5 (model, DA), % of cells where
   the DA improves the model (NSE, KGE), spatial means of NSE / KGE (clipped at -1) and RMSE.
Output: results/45_metric_maps_r34/{metrics_R34_s1.h5, stats.json}
Usage: python 45_metric_maps_r34.py
"""
import importlib

import h5py
import numpy as np

from _common import parser, outdir, write_json, C
from jog_eval import evaluate as E, metrics as M

S40 = importlib.import_module('40_r34_submonthly')
S42 = importlib.import_module('42_r34_seeds')
SEEDS = (1, 2, 3)
NAMES = ('nse', 'kge', 'rmse')


def stats(mo, da):
    r = {}
    for n in ('nse', 'kge'):
        ok = np.isfinite(mo[n]) & np.isfinite(da[n])
        a, d = mo[n][ok], da[n][ok]
        r[n] = {'model_gt_0.5_pct': float(100 * np.mean(a > 0.5)), 'DA_gt_0.5_pct': float(100 * np.mean(d > 0.5)),
                'improved_pct': float(100 * np.mean(d > a)), 'model_mean': M.spatial_mean(a, n), 'DA_mean': M.spatial_mean(d, n),
                'cells': int(ok.sum())}
    r['rmse'] = {'model_mean': M.spatial_mean(mo['rmse'], 'rmse'), 'DA_mean': M.spatial_mean(da['rmse'], 'rmse')}
    return r


def main():
    args = parser(__doc__).parse_args()
    out = outdir(args, '45_metric_maps_r34')
    ep = np.arange(*C.PAPER_EPOCHS)
    res = {'definition': 'paper', 'seeds': list(SEEDS), 'basins': {}}
    with h5py.File(out / 'metrics_R34_s1.h5', 'w') as h5:
        for b in args.basins:
            per = {}
            for s in SEEDS:
                d = E.load_basin(b, ep, folders=S42.folders(b, s, 'R34'))
                assert not any(d['missing'].values()), (s, d['missing'])
                for hpf in (0, 1):
                    t = S40.hpf(d['truth']) if hpf else d['truth']
                    mo = M.all_metrics(t, S40.hpf(d['sims']['model']) if hpf else d['sims']['model'], 'paper')
                    for m in C.MISSIONS:
                        da = M.all_metrics(t, S40.hpf(d['sims'][m]) if hpf else d['sims'][m], 'paper')
                        per[(m, hpf, s)] = stats(mo, da)
                        if s == 1:
                            g = h5.create_group('%s_%s_F1E18_G1_%d' % (b, m, hpf))
                            for n in NAMES:
                                g.create_dataset(n + '_model', data=mo[n])
                                g.create_dataset(n + '_DA', data=da[n])
            R = {}
            for m in C.MISSIONS:
                for hpf in (0, 1):
                    ps = [per[(m, hpf, s)] for s in SEEDS]
                    mean = {n: {k: float(np.mean([p[n][k] for p in ps])) for k in ps[0][n]} for n in ps[0]}
                    R['%s_hpf%d' % (m, hpf)] = {'seed_mean': mean, 'per_seed': {str(s): per[(m, hpf, s)] for s in SEEDS}}
            res['basins'][b] = R
            print(b, {k: [round(v['seed_mean']['nse']['DA_mean'], 3), round(v['seed_mean']['nse']['improved_pct'], 1)]
                      for k, v in R.items() if k.endswith('hpf1')}, flush=True)
    write_json(out / 'stats.json', res)
    print('written', out)


if __name__ == '__main__':
    main()
