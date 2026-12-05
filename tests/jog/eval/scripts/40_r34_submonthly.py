"""Step 40 - sub-monthly DA performance with the periodic 10/15/30-day observation errors removed (R3.4 runs).

Products (alpha 1e18, 1 deg, seed 1, nominal VCM, paper epochs 634..875 = 242 five-day epochs):
  main : cases jog_<M>_<basin>_s1_nominal (baselines.load), model = shared OL mean (pub_magic1e19)
  R34  : cases jog_<M>_<basin>_s1_R34 (as step 36), same shared OL
Truth = ESM2.0 HIS on the 0.5 deg evaluation grid (evaluate.load_basin).

1. Sub-monthly metrics: 60-day third-order Butterworth high-pass (butter_band(demean(x), low_days=60), hpf 1 of steps
   02/07) on truth and every product; paper definition; per basin and for model, main DA and R34 DA of each mission:
   spatial mean NSE / KGE (clipped at -1) and RMSE, % of cells with NSE > 0.5, % of cells where the DA improves the
   model (NSE, KGE; DA - model > 0). Optional (--boot 1): paired moving-block bootstrap of the high-passed series
   (block 18 epochs, 1000 draws, seed as step 02) for R34 - model and R34 - main in NSE.
2. Band errors (stats.band_errors; bands < 30, 30-90, 90-365, > 365 d): RMS error of model, main DA, R34 DA on the
   0.5 deg grid (as step 04) and DA gain = model - DA. Observation errors two ways:
     obs_grid   the 0.5 deg gridded product Global_EWH_05_<M>_1e+18 (step 04); the R3.4 cleaning (step 18) changes only
                the 1-degree unit series, so this value is the same for main and R34;
     obs_units  the 1-degree unit series the DA assimilated (GRACE/output[_R34]/<M>/1e18/<basin>1degree_signal.hdf5)
                vs the Grid_1 truth units of basin_signal.hdf5 (step 08 loader), nominal and cleaned, same epochs;
                share of the observation-error variance removed by the cleaning in < 30 d and 30-90 d:
                100 * (1 - (obs_units cleaned / obs_units nominal)^2).
Check: main hpf-1 values against the posted ones (Brahmaputra MAGIC NSE 0.33 / KGE 0.60, Danube MAGIC NSE -0.64 /
KGE 0.20).
Output: results/40_r34_submonthly/{summary.json, submonthly.csv, band_errors.csv}
Usage: python 40_r34_submonthly.py [--boot 0|1]
"""
import importlib

import h5py
import numpy as np

from _common import parser, outdir, write_csv, write_json, C
from jog_eval import baselines as B, evaluate as E, metrics as M, sources as S, stats as ST

S08 = importlib.import_module('08_periodic_errors')
HPF_CUTOFF_DAYS = 60
BANDS = {k: v for k, v in ST.BANDS.items() if k != '<60 d'}
POSTED = {('Brahmaputra', 'MAGIC'): {'nse': 0.33, 'kge': 0.60}, ('Danube', 'MAGIC'): {'nse': -0.64, 'kge': 0.20}}


def hpf(x):
    return ST.butter_band(M.demean(x), low_days=HPF_CUTOFF_DAYS)


def share(x, thr):
    x = x[np.isfinite(x)]
    return float(100 * np.mean(x > thr)) if x.size else float('nan')


def r34_folders(basin):
    dom = 'jog_%s1degree' % basin
    f = {}
    for m in C.MISSIONS:
        p = S.case_products('jog_%s_%s_s1_R34' % (m, basin), dom, B.ENSEMBLE)
        f.setdefault('model', ('OL', p['OL'], C.case_name('MAGIC', '1e18', '1degree', basin)))
        f[m] = ('DA', p['DA'], C.case_name(m, '1e18', '1degree', basin))
    return f


def unit_obs_errors(basin, ep):
    """band errors of the assimilated 1-degree unit series (nominal and cleaned) vs the Grid_1 truth units"""
    truth_all, prods, w, starts, _ = S08.load_basin(basin)
    rows = ep - S08.DA_EPOCHS[0]
    assert rows.min() >= 0
    truth = truth_all[ep]
    out = {}
    for m in C.MISSIONS:
        # nominal: step-08 loader (maps sub_basin_<k> to the Grid_1 index by matching the Grid_1 product)
        obs, mapping, fn = S08.load_obs(basin, m, prods[m], starts)
        out[('nominal', m)] = dict(err=ST.band_errors(truth, obs[rows], BANDS), file=fn, units=len(mapping))
        # cleaned: same file layout, read with the nominal key -> Grid_1 mapping (the cleaned values no longer match the
        # Grid_1 product, so the step-08 matching cannot be used); time_epoch must equal the nominal file
        cfn = C.V1_DATA_ROOT / 'GRACE' / 'output_R34' / m / '1e18' / ('%s1degree_signal.hdf5' % basin)
        with h5py.File(fn, 'r') as a, h5py.File(cfn, 'r') as h:
            assert np.array_equal(a['time_epoch'][:], h['time_epoch'][:]), 'cleaned time_epoch differs'
            cl = np.full_like(obs, np.nan)
            for mp in mapping:
                cl[:, mp['grid1_index']] = h[mp['key']][()]
        dmax = float(np.nanmax(np.abs(cl - obs)))
        out[('cleaned', m)] = dict(err=ST.band_errors(truth, cl[rows], BANDS), file=str(cfn), units=len(mapping),
                                   max_abs_change_mm=dmax)
    return out


def main():
    p = parser(__doc__)
    p.add_argument('--boot', type=int, default=1, choices=[0, 1])
    p.add_argument('--block', type=int, default=18)
    p.add_argument('--n-boot', type=int, default=1000)
    args = p.parse_args()
    out = outdir(args, '40_r34_submonthly')
    ep = np.arange(*C.PAPER_EPOCHS)
    summ, rows, brows = {'definition': 'paper', 'hpf_cutoff_days': HPF_CUTOFF_DAYS, 'epochs': [int(ep[0]), int(ep[-1])],
                         'basins': {}}, [], []
    for b in args.basins:
        dm = B.load(b, ep, seed=1)
        dr = E.load_basin(b, ep, folders=r34_folders(b))
        assert not any(dm['missing'].values()) and not any(dr['missing'].values()), (dm['missing'], dr['missing'])
        assert np.array_equal(np.isfinite(dm['truth']), np.isfinite(dr['truth'])), 'truth cells differ'
        assert np.allclose(dm['sims']['model'], dr['sims']['model'], equal_nan=True), 'R34 OL differs from the main OL'
        truth = dm['truth']
        sims = {'model': dm['sims']['model']}
        for m in C.MISSIONS:
            sims['main_' + m] = dm['sims'][m]
            sims['R34_' + m] = dr['sims'][m]
        th = hpf(truth)
        sh = {k: hpf(v) for k, v in sims.items()}
        maps = {k: M.all_metrics(th, v, 'paper') for k, v in sh.items()}
        S_ = {'cells': int(dm['cells']), 'submonthly': {}, 'band_errors': {}, 'checks': {}}
        for k, mp in maps.items():
            r = {n: M.spatial_mean(mp[n], n) for n in ('nse', 'kge', 'rmse')}
            r['nse_gt_0.5_pct'] = share(mp['nse'], 0.5)
            if k != 'model':
                for n in ('nse', 'kge'):
                    r['improved_vs_model_%s_pct' % n] = share(mp[n] - maps['model'][n], 0)
            S_['submonthly'][k] = r
            row = {'basin': b, 'product': k, 'improved_vs_model_nse_pct': '', 'improved_vs_model_kge_pct': ''}
            row.update({kk: round(v, 4) for kk, v in r.items()})
            rows.append(row)
        for (bb, m), ref in POSTED.items():
            if bb == b:
                got = S_['submonthly']['main_' + m]
                S_['checks']['main_%s_vs_posted' % m] = {n: {'posted': ref[n], 'now': round(got[n], 4),
                                                              'ok': abs(got[n] - ref[n]) < 0.006} for n in ref}
        if args.boot:
            pairs = [('R34_%s' % m, 'model') for m in C.MISSIONS] + [('R34_%s' % m, 'main_%s' % m) for m in C.MISSIONS]
            bt = ST.bootstrap_table(th, sh, ('nse',), 'paper', args.block, args.n_boot, pairs=pairs)
            S_['bootstrap_nse'] = {k: {'point': float(bt['point'][k]['nse']), 'ci': [float(x) for x in bt['ci'][k]['nse']]}
                                   for k in bt['ci']}
            S_['bootstrap_setup'] = {'block': args.block, 'n_boot': args.n_boot, 'hpf': 1}
        # band errors
        ok = np.isfinite(truth).all(0)
        be = {k: ST.band_errors(truth, v, BANDS) for k, v in sims.items()}
        uo = unit_obs_errors(b, ep)
        for m in C.MISSIONS:
            og, _, _ = S.obs_grid(b, m, C.BEST['alpha'], ep)
            og = ST.band_errors(truth, np.where(ok[None], og, np.nan), BANDS)
            for run in ('main', 'R34'):
                da = be['%s_%s' % (run, m)]
                uk = ('nominal' if run == 'main' else 'cleaned', m)
                for band in BANDS:
                    brows.append({'basin': b, 'mission': m, 'run': run, 'band': band,
                                  'model_err': round(be['model'][band], 2), 'obs_grid_err': round(og[band], 2),
                                  'obs_units_err': round(uo[uk]['err'][band], 2), 'DA_err': round(da[band], 2),
                                  'DA_gain_mm': round(be['model'][band] - da[band], 2)})
            S_['band_errors'][m] = {'model': be['model'], 'obs_grid': og, 'obs_units_nominal': uo[('nominal', m)]['err'],
                                    'obs_units_cleaned': uo[('cleaned', m)]['err'], 'main_DA': be['main_' + m],
                                    'R34_DA': be['R34_' + m],
                                    'obs_unit_files': [uo[('nominal', m)]['file'], uo[('cleaned', m)]['file']],
                                    'units': uo[('nominal', m)]['units'],
                                    'cleaned_max_abs_change_mm': uo[('cleaned', m)]['max_abs_change_mm'],
                                    'obs_var_removed_by_cleaning_pct': {
                                        band: 100.0 * (1 - (uo[('cleaned', m)]['err'][band] / uo[('nominal', m)]['err'][band]) ** 2)
                                        for band in ('<30 d', '30-90 d')}}
        summ['basins'][b] = S_
        print(b, 'cells', S_['cells'], {k: [round(v['nse'], 3), round(v['kge'], 3)] for k, v in S_['submonthly'].items()},
              S_['checks'], flush=True)
    write_csv(out / 'submonthly.csv', rows)
    write_csv(out / 'band_errors.csv', brows)
    write_json(out / 'summary.json', summ)
    print('written', out)


if __name__ == '__main__':
    main()
