"""Export of a real-v1 Danube run in the file format of the PyGLDA v2 paper extras (series_daily.csv, windows.csv,
seasonal_increment.csv), on the D11 mask, so that one script can compare v1 and v2 storage by storage.

Definitions follow the v2 script that wrote gmd_sens/GMD_D11R/*.csv (paper_extras_rda.py of PyGLDA v2):
  series_daily.csv        date,stage,group,unit,ens_mean,ens_std; rows ordered stage (OL, DA) -> group -> unit -> date;
                          ens_std with ddof 1; float format %.3f; absolute storage [mm], members 1..30
  windows.csv             window,unit,OL,DA,GRACE,sigma,OL_spread,DA_spread; a window runs from the first day of its GRACE month
                          to the day before the next GRACE month (the last one to 2006-12-31); OL / DA = mean of the daily
                          ensemble mean over the window; *_spread = mean of the daily ensemble SD; GRACE = <basin>_signal.hdf5
                          value of the sub-basin (empty for the basin, as v2: the file has no basin series); sigma = sqrt of
                          the diagonal of <basin>_cov.hdf5 (paper-run files of v2, copied read-only)
  seasonal_increment.csv  unit,group,m01..m12,s_k; c_g(month) = mean over the days of that calendar month of
                          DA_ensmean - OL_ensmean of group g, minus its 12-month mean; s_k = sum(c_g c_tws) / sum(c_tws^2)
                          for gw, soil, snow, surface (empty for canopy and tws, as v2)
v1 storage groups (W3RA): gw = Sg; soil = S0+Ss+Sd; snow = FreeWater+DrySnow; surface = Sr; canopy = 4 Mleaf; tws = their sum
(v1's TotalWater: src_postprocessing/DataManager.py counts the leaf store as 4 Mleaf).
Cells: the 0.1-deg W3RA cells are averaged (cos lat) to the 0.5-deg cells (collect_v1_gmd.py cubes); unit = cos-lat mean
over its 0.5-deg D11 cells; basin = area-weighted mean of the 6 sub-basins with the D11 weights (= the cos-lat areas of the
sub-basin cells, i.e. the cos-lat mean over the 376 cells).

    python export_v2_format.py --cubes <case>/eval/cubes --ref <data_root>/v2_reference --out <folder> [--members 30]
"""
import argparse
import datetime as dt
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

GROUPS = ['gw', 'soil', 'snow', 'surface', 'canopy', 'tws']
I0, J0 = 80, 378
GLAT = 89.75 - 0.5 * np.arange(360)


def weights(mask_file):
    W = []
    with h5py.File(mask_file, 'r') as h:
        for n in ['sub_basin_%d' % k for k in range(1, 7)]:
            m = h[n][:][I0:I0 + 16, J0:J0 + 41] > 0
            assert m.sum() == (h[n][:] > 0).sum()
            W.append((m * np.cos(np.deg2rad(GLAT[I0:I0 + 16]))[:, None]).ravel())
    return np.array(W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cubes', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--members', type=int, default=30)
    a = ap.parse_args()
    C, REF, OUT = Path(a.cubes), Path(a.ref), Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    W = weights(REF / 'basin_D11/Danube_res_0.5.h5')
    w11 = np.loadtxt(REF / 'd11_weights.txt')
    w11 = w11 / w11.sum()
    gz = np.load(C / 'grid.npz')
    dates = pd.to_datetime(gz['days'])
    nday = len(dates)
    keys = ['basin'] + ['sub_basin_%d' % k for k in range(1, 7)]
    S = {}
    for st in ('OL', 'DA'):
        mem = []
        for k in range(1, a.members + 1):
            c = np.load(C / ('%s_%02d.npy' % (st, k))).astype(float).reshape(nday, 6, 656)
            ok = np.isfinite(c)
            sub = (np.where(ok, c, 0.0) @ W.T) / (ok.astype(float) @ W.T)          # (nday, 6 groups, 6 sub-basins)
            mem.append(np.concatenate([(sub @ w11)[..., None], sub], axis=-1))     # basin first
        mem = np.array(mem)                                                          # (nmem, nday, group, unit)
        for gi, g in enumerate(GROUPS):
            for ui, key in enumerate(keys):
                S[(st, g, key)] = mem[:, :, gi, ui]
    rows = []
    for st in ('OL', 'DA'):
        for g in GROUPS:
            for key in keys:
                arr = S[(st, g, key)]
                rows.append(pd.DataFrame({'date': dates.strftime('%Y-%m-%d'), 'stage': st, 'group': g, 'unit': key,
                                          'ens_mean': arr.mean(0), 'ens_std': arr.std(0, ddof=1)}))
    pd.concat(rows).to_csv(OUT / 'series_daily.csv', index=False, float_format='%.3f')

    # windows (paper-run signal / cov of v2)
    with h5py.File(REF / 'grace_D11/Danube_signal.hdf5', 'r') as f:
        ep = [str(e) for e in f['time_epoch'][:].astype(str)]
        G = {k: f[k][:] for k in f.keys() if k.startswith('sub_basin') and not k.endswith('area')}
        Gb = f['basin'][:] if 'basin' in f else None
    with h5py.File(REF / 'grace_D11/Danube_cov.hdf5', 'r') as f:
        cov = f['data'][:]
    ym = [e[:7] for e in ep]
    sel = [i for i, m in enumerate(ym) if '2002' <= m[:4] <= '2006']
    wrows = []
    for j, i in enumerate(sel):
        m = ym[i]
        start = pd.Timestamp(m + '-01')
        end = pd.Timestamp(ym[sel[j + 1]] + '-01') if j + 1 < len(sel) else dates[-1] + pd.Timedelta(days=1)
        msk = (dates >= start) & (dates < end)
        for key in keys:
            gval = Gb[i] if key == 'basin' and Gb is not None else G.get(key, [np.nan] * len(ep))[i]
            ku = int(key.split('_')[-1]) - 1 if key.startswith('sub_basin') else None
            sig = float(np.sqrt(cov[i][ku, ku])) if ku is not None else np.nan
            wrows.append(dict(window=m, unit=key, OL=S[('OL', 'tws', key)].mean(0)[msk].mean(),
                              DA=S[('DA', 'tws', key)].mean(0)[msk].mean(), GRACE=gval, sigma=sig,
                              OL_spread=S[('OL', 'tws', key)].std(0, ddof=1)[msk].mean(),
                              DA_spread=S[('DA', 'tws', key)].std(0, ddof=1)[msk].mean()))
    pd.DataFrame(wrows).to_csv(OUT / 'windows.csv', index=False, float_format='%.3f')

    # seasonal increment
    mon = dates.month.values
    srows, SK = [], {}
    for key in keys:
        c = {g: np.array([(S[('DA', g, key)].mean(0) - S[('OL', g, key)].mean(0))[mon == mo].mean() for mo in range(1, 13)])
             for g in GROUPS}
        c = {g: v - v.mean() for g, v in c.items()}
        ctot = c['tws']
        den = (ctot ** 2).sum()
        sk = {g: float((c[g] * ctot).sum() / den) if den > 0 else np.nan for g in ('gw', 'soil', 'snow', 'surface')}
        sk_canopy = float((c['canopy'] * ctot).sum() / den) if den > 0 else np.nan
        SK[key] = dict(sk, canopy=sk_canopy)
        for g in GROUPS:
            srows.append(dict(unit=key, group=g, **{'m%02d' % mo: c[g][mo - 1] for mo in range(1, 13)}, s_k=sk.get(g, np.nan)))
    pd.DataFrame(srows).to_csv(OUT / 'seasonal_increment.csv', index=False, float_format='%.3f')
    json.dump(SK, open(OUT / 's_k_seasonal.json', 'w'), indent=1)
    print('written', OUT, json.dumps(SK['basin']))


if __name__ == '__main__':
    main()
