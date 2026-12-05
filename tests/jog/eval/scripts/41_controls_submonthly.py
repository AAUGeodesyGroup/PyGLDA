"""Step 41 - sub-monthly DA performance of the same-climate controls (R1.1), each against its own W3RA truth.

Variants (seed 1, alpha 1e18, 1 deg, nominal VCM; products and truth as step 28):
  R11    twin control: truth = member 1 of r11truth_s101, obs = truth units + (published obs - ESM2.0 HIS)
  R11x3  harder truth: truth = r11truth_s103x3 (perturbations x3), same observation errors
  (more with --variants, e.g. R11x3R34: harder truth + the R3.4-cleaned observation errors)
The observation errors of R11 / R11x3 are the published ones, so they still contain the periodic 10/15/30-d errors.

1. Sub-monthly metrics (60-d Butterworth high-pass, hpf 1, paper definition, 0.5 deg grid, paper epochs 634..875): spatial
   mean NSE / KGE (clipped at -1) and RMSE, % of cells with NSE > 0.5, % of cells where the DA improves the model (NSE, KGE);
   paired moving-block bootstrap (18 epochs, 1000 draws) of DA - model in NSE.
2. Band errors (stats.band_errors, < 30, 30-90, 90-365, > 365 d): model, DA (0.5 deg grid vs the W3RA truth grid) and the
   observation units (GRACE/output_<variant>/<M>/1e18/<unit>_signal.hdf5 sub_basin_k vs the truth units
   GRACE/output_<variant>/truth_units_<unit>_s<truth seed><tag>.hdf5, same epochs); DA gain = model - DA.
Output: results/41_controls_submonthly/{summary.json, submonthly.csv, band_errors.csv}
Usage: python 41_controls_submonthly.py [--variants R11 R11x3] [--boot 0|1]
"""
import importlib

import h5py
import numpy as np

from _common import parser, outdir, write_csv, write_json, C
from jog_eval import metrics as M, stats as ST

S28 = importlib.import_module('28_r11_truth')
S40 = importlib.import_module('40_r34_submonthly')
TRUTH = {'R11': ('101', ''), 'R11x3': ('103', 'x3'), 'R11x3R34': ('103', 'x3')}
OBS_FIRST_EPOCH = 561


def obs_unit_errors(basin, variant, ep):
    seed, tag = TRUTH[variant]
    root = C.V1_DATA_ROOT / 'GRACE' / ('output_%s' % variant)
    unit = '%s1degree' % basin
    with h5py.File(root / ('truth_units_%s_s%s%s.hdf5' % (unit, seed, tag)), 'r') as h:
        keys = sorted([k for k in h if k.startswith('sub_basin_')], key=lambda s: int(s[10:]))
        tru = np.stack([h[k][()] for k in keys], 1)
        te = h['time_epoch'][()]
    rows = ep - OBS_FIRST_EPOCH
    assert rows.min() >= 0 and rows.max() < tru.shape[0]
    out = {}
    for m in C.MISSIONS:
        fn = root / m / '1e18' / ('%s_signal.hdf5' % unit)
        with h5py.File(fn, 'r') as h:
            assert np.array_equal(h['time_epoch'][()].astype('S10'), te.astype('S10')), 'time_epoch differs'
            obs = np.stack([h[k][()] for k in keys], 1)
        out[m] = dict(err=ST.band_errors(tru[rows], obs[rows], S40.BANDS), file=str(fn), units=len(keys))
    return out


def main():
    p = parser(__doc__)
    p.add_argument('--variants', nargs='+', default=['R11', 'R11x3'])
    p.add_argument('--boot', type=int, default=1, choices=[0, 1])
    p.add_argument('--block', type=int, default=18)
    p.add_argument('--n-boot', type=int, default=1000)
    args = p.parse_args()
    out = outdir(args, '41_controls_submonthly')
    ep = np.arange(*C.PAPER_EPOCHS)
    summ, rows, brows = {'definition': 'paper', 'hpf_cutoff_days': S40.HPF_CUTOFF_DAYS, 'variants': {}}, [], []
    for v in args.variants:
        seed, tag = TRUTH[v]
        summ['variants'][v] = {}
        for b in args.basins:
            x, cells, missing, folders = S28.load(b, '1', seed, ep, tag, v)
            assert not missing, missing
            truth = x.pop('truth')
            th = S40.hpf(truth)
            sh = {k: S40.hpf(s) for k, s in x.items()}
            maps = {k: M.all_metrics(th, s, 'paper') for k, s in sh.items()}
            R = {'cells': cells, 'folders': {k: str(f[1]) for k, f in folders.items()}, 'submonthly': {}, 'band_errors': {}}
            for k, mp in maps.items():
                r = {n: M.spatial_mean(mp[n], n) for n in ('nse', 'kge', 'rmse')}
                r['nse_gt_0.5_pct'] = S40.share(mp['nse'], 0.5)
                row = {'variant': v, 'basin': b, 'product': k, 'improved_vs_model_nse_pct': '', 'improved_vs_model_kge_pct': ''}
                if k != 'model':
                    for n in ('nse', 'kge'):
                        r['improved_vs_model_%s_pct' % n] = S40.share(mp[n] - maps['model'][n], 0)
                R['submonthly'][k] = r
                row.update({kk: round(val, 4) for kk, val in r.items()})
                rows.append(row)
            if args.boot:
                bt = ST.bootstrap_table(th, sh, ('nse',), 'paper', args.block, args.n_boot,
                                        pairs=[(m, 'model') for m in C.MISSIONS])
                R['bootstrap_nse'] = {k: {'point': float(bt['point'][k]['nse']), 'ci': [float(c) for c in bt['ci'][k]['nse']]}
                                      for k in bt['ci']}
            be = {k: ST.band_errors(truth, s, S40.BANDS) for k, s in x.items()}
            uo = obs_unit_errors(b, v, ep)
            for m in C.MISSIONS:
                R['band_errors'][m] = {'model': be['model'], 'obs_units': uo[m]['err'], 'DA': be[m],
                                       'obs_file': uo[m]['file'], 'units': uo[m]['units']}
                for band in S40.BANDS:
                    brows.append({'variant': v, 'basin': b, 'mission': m, 'band': band,
                                  'model_err': round(be['model'][band], 2), 'obs_units_err': round(uo[m]['err'][band], 2),
                                  'DA_err': round(be[m][band], 2), 'DA_gain_mm': round(be['model'][band] - be[m][band], 2)})
            summ['variants'][v][b] = R
            print(v, b, cells, {k: [round(r['nse'], 3), round(r['kge'], 3)] for k, r in R['submonthly'].items()}, flush=True)
    write_csv(out / 'submonthly.csv', rows)
    write_csv(out / 'band_errors.csv', brows)
    write_json(out / 'summary.json', summ)
    print('written', out)


if __name__ == '__main__':
    main()
