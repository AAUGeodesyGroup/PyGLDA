"""0.1-deg maps of each W3RA storage group of a real-v1 Danube run, DA and OL (same grid and basin_mask as maps01_v1_gmd.py).

Groups: gw = Sg; soil = S0+Ss+Sd; snow = FreeWater+DrySnow; surface = Sr; canopy = 4 Mleaf (their sum = v1 TotalWater).
For each group g and stage (DA, OL), fitted on the monthly ensemble means (members 1..30) over the 54 GRACE months
2002-04..2006-12, t = year + (month - 0.5)/12:
  <g>_trendlin_<stage>  linear-only trend                                                            [mm/yr]
  <g>_amp_<stage>       annual amplitude of the fit bias + trend + annual + semi-annual (as tws_amp)   [mm]
  <g>_mean_<stage>      mean storage over the 54 months                                                [mm]
Checks: (a) the sum of the five groups vs tws_trendlin_* (and the TWS mean) of the run's *_maps_0.1deg.nc, every cell;
(b) cos-lat basin means (basin_mask cells) of the DA - OL trends vs d<g>_trendlin of the run's 0.5-deg maps file.

    V1GMD_VARIANT=d11rv2 python storages01_v1_gmd.py --out <file.nc> --maps01 <*_maps_0.1deg.nc> --maps05 <*_maps.nc>
"""
import argparse
import datetime as dt
import json
import os
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import maps01_v1_gmd as M01                                        # noqa: E402  (grid, mask, member folders, fits)

GROUPS = {'gw': ['Sg'], 'soil': ['S0', 'Ss', 'Sd'], 'snow': ['FreeWater', 'DrySnow'], 'surface': ['Sr'], 'canopy': ['Mleaf']}
NAMES = list(GROUPS)


def task(args):
    stage, k, tmpd = args
    G = M01.G
    days = [M01.DAY0 + dt.timedelta(days=n) for n in range((M01.DAY1 - M01.DAY0).days + 1)]
    months = sorted({(d.year, d.month) for d in days})
    acc = np.zeros((len(months), len(NAMES), int(G['mask'].sum())))
    cnt = np.zeros(len(months))
    started = False
    for d in days:
        name = 'state.%s.h5' % d.strftime('%Y%m%d')
        fn = M01.member_state(stage, k) / name
        if stage == 'DA' and not fn.exists() and not started:
            fn = M01.member_state('OL', k) / name
        elif stage == 'DA':
            started = True
        q = months.index((d.year, d.month))
        with h5py.File(fn, 'r') as h:
            for gi, g in enumerate(NAMES):
                v = 0.0
                for key in GROUPS[g]:
                    x = h[key][:]
                    x = np.sum(x * G['fhru'], axis=0) if x.ndim == 2 else x
                    v = v + (4.0 * x if key == 'Mleaf' else x)
                acc[q, gi] += v
        cnt[q] += 1
    np.save(Path(tmpd) / ('%s_%02d.npy' % (stage, k)), (acc / cnt[:, None, None]).astype(np.float32))
    return stage, k


def main():
    import shutil
    import xarray as xr
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--maps01', required=True)
    ap.add_argument('--maps05', required=True)
    ap.add_argument('--chain-dir')
    ap.add_argument('--nproc', type=int, default=16)
    ap.add_argument('--members', type=int, default=30)
    a = ap.parse_args()
    I = M01.info()
    tmpd = tempfile.mkdtemp(dir=str(Path(a.out).parent))
    pinfo = {k: v for k, v in I.items() if k in ('mask', 'fhru', 'ol_dir', 'da_dir')}
    with Pool(a.nproc, initializer=M01._init, initargs=(pinfo,)) as p:
        for _ in p.imap_unordered(task, [(st, k, tmpd) for st in ('OL', 'DA') for k in range(1, a.members + 1)]):
            pass
    days = [M01.DAY0 + dt.timedelta(days=n) for n in range((M01.DAY1 - M01.DAY0).days + 1)]
    months = sorted({(d.year, d.month) for d in days})
    miss = {(2002, 6), (2002, 7), (2003, 6)}
    gm = [q for q, m in enumerate(months) if (2002, 4) <= m and m not in miss]
    assert len(gm) == 54
    t = np.array([y + (m - 0.5) / 12 for y, m in months])[gm]
    MEAN = {st: np.mean([np.load(Path(tmpd) / ('%s_%02d.npy' % (st, k))).astype(float) for k in range(1, a.members + 1)],
                        axis=0)[gm] for st in ('OL', 'DA')}                       # (54, 5, ncell)
    shutil.rmtree(tmpd)
    V = {}
    for st in ('DA', 'OL'):
        for gi, g in enumerate(NAMES):
            tl, am = M01.fits(MEAN[st][:, gi], t)
            V['%s_trendlin_%s' % (g, st)] = tl
            V['%s_amp_%s' % (g, st)] = am
            V['%s_mean_%s' % (g, st)] = MEAN[st][:, gi].mean(0)
    mask = I['mask']

    def to2d(v):
        out = np.full(mask.shape, np.nan)
        out[mask] = v
        return out
    m01 = xr.open_dataset(a.maps01)
    assert m01['tws_trendlin_DA'].shape == mask.shape
    code = {}
    if a.chain_dir and (Path(a.chain_dir) / 'code_state.json').exists():
        code = json.load(open(Path(a.chain_dir) / 'code_state.json'))
    units = {k: ('mm/yr' if '_trendlin_' in k else 'mm') for k in V}
    ds = xr.Dataset({k: (('lat', 'lon'), to2d(v).astype(np.float32), {'units': units[k]}) for k, v in V.items()},
                    coords=dict(lat=m01['lat'], lon=m01['lon']))
    ds['basin_mask'] = m01['basin_mask']
    ds.attrs = dict(case=I['case'], grid=m01.attrs.get('grid', 'W3RA 0.1 deg'), period='2002-01..2006-12', grace_months=54,
                    members='1..%d (member 0 excluded)' % a.members,
                    groups='gw = Sg; soil = S0+Ss+Sd; snow = FreeWater+DrySnow; surface = Sr; canopy = 4 Mleaf; '
                           'sum = v1 TotalWater',
                    fit='LS on the monthly ensemble means of the 54 GRACE months 2002-04..2006-12, t = year + (month - 0.5)/12; '
                        '<g>_trendlin = linear-only fit (bias + trend); <g>_amp = annual amplitude of the fit bias + trend + '
                        'annual + semi-annual (identical to tws_amp of the maps file); <g>_mean = mean over the 54 months',
                    v1_commit=str(code.get('head')), v1_diff_md5=str(code.get('diff_md5')),
                    created=dt.datetime.now().isoformat(timespec='seconds'))
    ds.to_netcdf(a.out)

    # checks
    chk = {}
    for st in ('DA', 'OL'):
        s = sum(to2d(V['%s_trendlin_%s' % (g, st)]) for g in NAMES)
        ref = m01['tws_trendlin_%s' % st].values
        ok = np.isfinite(s) & np.isfinite(ref)
        chk['a_sum_trend_vs_tws_trendlin_%s_max_abs' % st] = float(np.abs(s - ref)[ok].max())
        chk['a_cells_compared_%s' % st] = int(ok.sum())
    m05 = xr.open_dataset(a.maps05)
    bm = m01['basin_mask'].values[mask].astype(bool)
    la = np.meshgrid(m01['lat'].values, m01['lon'].values, indexing='ij')[0][mask]
    w = np.cos(np.deg2rad(la)) * bm

    def bmean(v):
        ok = np.isfinite(v) & (w > 0)
        return float(np.sum(w[ok] * v[ok]) / np.sum(w[ok]))
    # TWS mean sanity check: sum of the group means = mean of TWS (from the same monthly cubes)
    for st in ('DA', 'OL'):
        tw = MEAN[st].sum(1).mean(0)
        dd = np.abs(sum(V['%s_mean_%s' % (g, st)] for g in NAMES) - tw)
        chk['a_sum_mean_vs_tws_mean_%s_max_abs' % st] = float(np.nanmax(dd))
        chk['a_cells_without_value_%s' % st] = int((~np.isfinite(tw)).sum())
        chk['cells_in_grid_mask'] = int(mask.sum())
    b = {}
    for g in NAMES:
        d01 = bmean(V['%s_trendlin_DA' % g] - V['%s_trendlin_OL' % g])
        key = 'd%s_trendlin' % g
        if key in m05:
            # cos-lat mean of the 0.5-deg map over the 0.5-deg D11 cells (the D11 mask of v2_reference)
            with h5py.File(os.path.join(os.environ.get('PYGLDA_V1_DATA', '/work/data_for_w3'), 'v2_reference', 'basin_D11', 'Danube_res_0.5.h5'), 'r') as h:
                dm = h['basin'][:][80:96, 378:419] > 0
            lat05 = m05['lat'].values
            ww = (dm * np.cos(np.deg2rad(lat05))[:, None])
            x = m05[key].values
            ok = np.isfinite(x) & (ww > 0)
            d05 = float(np.sum(ww[ok] * x[ok]) / np.sum(ww[ok]))
        else:
            d05 = None
        b[g] = dict(trend_DA_minus_OL_01deg_basin=d01, d_trendlin_05deg_basin=d05)
    basin = {k: bmean(v) for k, v in V.items()}
    out = dict(file=a.out, checks=chk, check_b_trend_diff=b, basin_coslat_mean=basin, basin_cells=int(bm.sum()))
    json.dump(out, open(str(a.out).replace('.nc', '_check.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
