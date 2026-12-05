"""Step 44 - band errors with the 60-d (monthly Nyquist) break: < 30 d, 30-60 d, 60-365 d, > 365 d.

Same zero-phase third-order Butterworth band filter as step 04 (stats.butter_band / band_errors); only the band edges change.
RMS error (mm, spatial mean of the per-cell std of the band-filtered error) of model and DA on the 0.5 deg grid and of the
observations, for alpha 1e18 / 1 deg:
  main  = cases jog_<M>_<basin>_s<seed>_nominal, seeds 1-3       (truth ESM2.0 HIS; obs: 0.5 deg gridded product as step 04 and
  R34   = cases jog_<M>_<basin>_s<seed>_R34, seeds 1-3             the assimilated 1-deg unit series, nominal / R3.4-cleaned)
  R11, R11x3, R11x3R34 = controls, seed 1, against their own W3RA truth (obs units of GRACE/output_<variant>, as step 41)
Gain = model - DA; ratio = model / obs.
Main seed 1 (Fig. 12 basis): criterion "DA improves the model in a band iff model error > obs error" over 2 basins x 3 missions
x 4 bands, with the 0.5 deg gridded obs (step 04 / Fig. 12) and with the unit obs.
Mission differences of the DA error (MAGIC - NGGM, MAGIC - GRACE-C, NGGM - GRACE-C), seed means and ranges, main and R34; share of
the obs-error variance removed by the cleaning = 1 - (cleaned / nominal unit obs RMS)^2.
Output: results/44_bands_b60/{summary.json, band_errors_b60.csv (Fig. 12 format), band_errors_all.csv, gain_fig_b60.json}
Usage: python 44_bands_b60.py
"""
import importlib

import h5py
import numpy as np

from _common import parser, outdir, write_csv, write_json, C
from jog_eval import evaluate as E, sources as S, stats as ST

BANDS60 = {'<30 d': (30, None), '30-60 d': (60, 30), '60-365 d': (365, 60), '>365 d': (None, 365)}
S40 = importlib.import_module('40_r34_submonthly')
S40.BANDS = BANDS60                                  # the unit-obs helpers of steps 40 / 41 read this
S41 = importlib.import_module('41_controls_submonthly')
S42 = importlib.import_module('42_r34_seeds')
S28 = importlib.import_module('28_r11_truth')
S08 = importlib.import_module('08_periodic_errors')
SEEDS = (1, 2, 3)
RUNS = {'main': 'nominal', 'R34': 'R34'}
PAIRS = (('MAGIC', 'NGGM'), ('MAGIC', 'GRACEC'), ('NGGM', 'GRACEC'))


def be(t, s):
    return ST.band_errors(t, s, BANDS60)


def unit_obs(basin, ep):
    """nominal (step 08 loader) and cleaned (nominal key mapping, as step 40) unit obs band errors"""
    truth_all, prods, w, starts, _ = S08.load_basin(basin)
    rows = ep - S08.DA_EPOCHS[0]
    truth = truth_all[ep]
    out = {}
    for m in C.MISSIONS:
        obs, mapping, fn = S08.load_obs(basin, m, prods[m], starts)
        cfn = C.V1_DATA_ROOT / 'GRACE' / 'output_R34' / m / '1e18' / ('%s1degree_signal.hdf5' % basin)
        with h5py.File(fn, 'r') as a, h5py.File(cfn, 'r') as h:
            assert np.array_equal(a['time_epoch'][:], h['time_epoch'][:])
            cl = np.full_like(obs, np.nan)
            for mp in mapping:
                cl[:, mp['grid1_index']] = h[mp['key']][()]
        out[m] = {'nominal': be(truth, obs[rows]), 'cleaned': be(truth, cl[rows])}
    return out


def main():
    args = parser(__doc__).parse_args()
    out = outdir(args, '44_bands_b60')
    ep = np.arange(*C.PAPER_EPOCHS)
    summ = {'bands': {k: list(v) for k, v in BANDS60.items()}, 'basins': {}}
    fig12, allrows, gainfig = [], [], {}
    for b in args.basins:
        R = {'main_R34': {}, 'controls': {}, 'criterion_main_s1': {}, 'mission_diff': {}, 'obs_var_removed_pct': {}}
        uo = unit_obs(b, ep)
        sims, truth, model = {}, None, None
        for run, tag in RUNS.items():
            for s in SEEDS:
                d = E.load_basin(b, ep, folders=S42.folders(b, s, tag))
                assert not any(d['missing'].values()), (run, s, d['missing'])
                if truth is None:
                    truth, model = d['truth'], d['sims']['model']
                assert np.allclose(model, d['sims']['model'], equal_nan=True), 'OL differs'
                for m in C.MISSIONS:
                    sims['%s_%s_s%d' % (run, m, s)] = d['sims'][m]
        ok = np.isfinite(truth).all(0)
        bm = be(truth, model)
        bs = {k: be(truth, v) for k, v in sims.items()}
        og = {}
        for m in C.MISSIONS:
            g, _, _ = S.obs_grid(b, m, C.BEST['alpha'], ep)
            og[m] = be(truth, np.where(ok[None], g, np.nan))
        for run in RUNS:
            for m in C.MISSIONS:
                ou = uo[m]['nominal' if run == 'main' else 'cleaned']
                per = {s: bs['%s_%s_s%d' % (run, m, s)] for s in SEEDS}
                R['main_R34']['%s_%s' % (run, m)] = {
                    'model': bm, 'obs_grid': og[m], 'obs_units': ou, 'DA_per_seed': per,
                    'DA_seed_mean': {k: float(np.mean([per[s][k] for s in SEEDS])) for k in BANDS60}}
                for band in BANDS60:
                    for s in SEEDS:
                        da = per[s][band]
                        allrows.append({'basin': b, 'variant': run, 'seed': s, 'mission': m, 'band': band,
                                        'model_err': round(bm[band], 2), 'obs_grid_err': round(og[m][band], 2),
                                        'obs_units_err': round(ou[band], 2), 'DA_err': round(da, 2),
                                        'DA_gain_mm': round(bm[band] - da, 2),
                                        'model_over_obs_grid': round(bm[band] / og[m][band], 3),
                                        'model_over_obs_units': round(bm[band] / ou[band], 3)})
                    if run == 'main':                 # Fig. 12 basis: seed 1, gridded obs (step 04 columns)
                        da = per[1][band]
                        fig12.append({'basin': b, 'mission': m, 'band': band, 'model_err': round(bm[band], 2),
                                      'obs_err': round(og[m][band], 2), 'DA_err': round(da, 2),
                                      'model_over_obs': round(bm[band] / og[m][band], 3),
                                      'DA_gain_mm': round(bm[band] - da, 2)})
                        for obsname, ob in (('grid', og[m]), ('units', ou)):
                            pred, gain = bm[band] > ob[band], bm[band] - da
                            R['criterion_main_s1'].setdefault(obsname, []).append(
                                {'mission': m, 'band': band, 'model': bm[band], 'obs': ob[band], 'DA': da, 'gain': gain,
                                 'model_over_obs': bm[band] / ob[band], 'predicted_improve': bool(pred),
                                 'improves': bool(gain > 0), 'match': bool(pred == (gain > 0))})
            for a, c in PAIRS:
                R['mission_diff']['%s_%s-%s' % (run, a, c)] = {
                    band: {'seed_mean_mm': float(np.mean([bs['%s_%s_s%d' % (run, a, s)][band] - bs['%s_%s_s%d' % (run, c, s)][band]
                                                          for s in SEEDS])),
                           'range_mm': [float(f(bs['%s_%s_s%d' % (run, a, s)][band] - bs['%s_%s_s%d' % (run, c, s)][band]
                                                for s in SEEDS)) for f in (min, max)]} for band in BANDS60}
        for m in C.MISSIONS:
            R['obs_var_removed_pct'][m] = {band: 100.0 * (1 - (uo[m]['cleaned'][band] / uo[m]['nominal'][band]) ** 2)
                                           for band in BANDS60}
        gainfig[b] = {m: {'gain': {run: {band: bm[band] - R['main_R34']['%s_%s' % (run, m)]['DA_seed_mean'][band]
                                         for band in BANDS60} for run in RUNS}} for m in C.MISSIONS}
        # controls, seed 1, own W3RA truth
        for v in ('R11', 'R11x3', 'R11x3R34'):
            seed, tag = S41.TRUTH[v]
            x, cells, missing, folders = S28.load(b, '1', seed, ep, tag, v)
            assert not missing, missing
            t = x.pop('truth')
            cm = be(t, x['model'])
            ou = S41.obs_unit_errors(b, v, ep)
            R['controls'][v] = {}
            for m in C.MISSIONS:
                d = be(t, x[m])
                R['controls'][v][m] = {'model': cm, 'obs_units': ou[m]['err'], 'DA': d}
                for band in BANDS60:
                    allrows.append({'basin': b, 'variant': v, 'seed': 1, 'mission': m, 'band': band,
                                    'model_err': round(cm[band], 2), 'obs_grid_err': '',
                                    'obs_units_err': round(ou[m]['err'][band], 2), 'DA_err': round(d[band], 2),
                                    'DA_gain_mm': round(cm[band] - d[band], 2), 'model_over_obs_grid': '',
                                    'model_over_obs_units': round(cm[band] / ou[m]['err'][band], 3)})
        summ['basins'][b] = R
        crit = R['criterion_main_s1']['grid']
        print(b, 'criterion (grid obs) matches %d / %d' % (sum(c['match'] for c in crit), len(crit)),
              [(c['mission'], c['band']) for c in crit if not c['match']], flush=True)
    write_json(out / 'summary.json', summ)
    write_csv(out / 'band_errors_b60.csv', fig12)
    write_csv(out / 'band_errors_all.csv', allrows)
    write_json(out / 'gain_fig_b60.json', gainfig)
    print('written', out)


if __name__ == '__main__':
    main()
