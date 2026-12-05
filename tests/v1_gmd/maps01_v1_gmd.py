"""Native 0.1-deg maps of a real-v1 Danube run (W3RA grid of the model box; lat/lon = cell centres).

Variables (same definitions as <case>_maps.nc of evaluate_v1_gmd.py, without the 0.5-deg aggregation):
  tws_trendlin_DA / _OL  linear-only trend of the monthly ensemble-mean TWS (members 1..30) over the GRACE months,
                         t = year + (month - 0.5)/12                                              [mm/yr]
  tws_amp_DA / _OL       annual amplitude from the LS fit bias + trend + annual + semi-annual         [mm]
  dgw_amp, dsoil_amp     annual amplitude of DA - OL of gw (Sg) and soil (S0+Ss+Sd), same fit         [mm]
  basin_mask             1 = the 0.1-deg model cells v1 assimilated in the units (shp2mask of the unit shapefile cut by the
                         model mask, as the design matrix uses them)
TWS = v1 TotalWater (4 Mleaf). Monthly means per member from the daily states (DA before its first day = the OL member).
Checks against <case>_maps.nc (0.5 deg): (a) the 0.1-deg maps averaged to 0.5 deg (cos lat), (b) the 0.1-deg monthly
ensemble means averaged to 0.5 deg and then fitted (= the definition of the 0.5-deg file); max |diff| per variable.

    V1GMD_VARIANT=d11 python maps01_v1_gmd.py --out <file.nc> --maps05 <case>_maps.nc --chain-dir <chain logs> [--nproc 16]
"""
import argparse
import datetime as dt
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

STORES = {'tws': ['S0', 'Ss', 'Sd', 'Sr', 'Sg', 'Mleaf', 'FreeWater', 'DrySnow'], 'gw': ['Sg'], 'soil': ['S0', 'Ss', 'Sd']}
DAY0, DAY1 = dt.date(2002, 1, 1), dt.date(2006, 12, 31)
G = {}


def info():
    import run_v1_gmd as R
    from src_FlowControl import run_context as rc
    from src_GHM.config_settings import config_settings
    from src_DA.shp2mask import basin_shp_process
    RDA = R.setup(None)
    sdir = Path(RDA.activate())
    s = config_settings.loadjson(str(sdir / 'setting.json')).process()
    res = s.run.res
    lats = np.arange(90 - res / 2, -90 + res / 2 - res / 10, -res)
    lons = np.arange(-180 + res / 2, 180 - res / 2 + res / 10, res)
    dl = s.RoI[res]
    lat, lon = lats[dl[0]:dl[1]], lons[dl[2]:dl[3]]
    mask = np.asarray(s.mask, bool)
    with h5py.File(str(Path(s.input.pars) / 'par.h5'), 'r') as f:
        fhru = f['data']['Fhru'][:]
    L = rc.get_layout()
    bs = basin_shp_process(res=0.1, basin_name=R.UNITS).shp_to_mask(shp_path=str(rc.resolve_shp(R.SHP)))
    bs.mask_to_vec(model_mask_global=str(L.w3ra / 'domains' / R.DOMAIN / 'input/mask/mask_global.h5'))
    m1 = bs.collect_mask[1]
    keys = [k for k in m1 if k != 'basin_0'] or list(m1)
    b1 = np.zeros(int(mask.sum()), bool)
    for k in keys:
        b1 |= np.asarray(m1[k], bool)
    return dict(lat=lat, lon=lon, mask=mask, fhru=fhru, basin1=b1, case=R.CASE,
                ol_dir=str(L.ol_dir), da_dir=str(Path(L.case_dir) / 'DA'))


def _init(i):
    G.update(i)


def member_state(stage, k):
    return Path(G['da_dir'] if stage == 'DA' else G['ol_dir']) / ('ens_%02d' % k) / 'state'


def task(args):
    stage, k, tmpd = args
    days = [DAY0 + dt.timedelta(days=n) for n in range((DAY1 - DAY0).days + 1)]
    months = sorted({(d.year, d.month) for d in days})
    acc = np.zeros((len(months), 3, int(G['mask'].sum())))
    cnt = np.zeros(len(months))
    started = False
    for d in days:
        name = 'state.%s.h5' % d.strftime('%Y%m%d')
        fn = member_state(stage, k) / name
        if stage == 'DA' and not fn.exists() and not started:
            fn = member_state('OL', k) / name
        elif stage == 'DA':
            started = True
        q = months.index((d.year, d.month))
        with h5py.File(fn, 'r') as h:
            for gi, g in enumerate(('tws', 'gw', 'soil')):
                v = 0.0
                for key in STORES[g]:
                    x = h[key][:]
                    x = np.sum(x * G['fhru'], axis=0) if x.ndim == 2 else x
                    v = v + (4.0 * x if key == 'Mleaf' else x)
                acc[q, gi] += v
        cnt[q] += 1
    out = (acc / cnt[:, None, None]).astype(np.float32)
    np.save(Path(tmpd) / ('%s_%02d.npy' % (stage, k)), out)
    return stage, k


def fits(Y, t):
    """Y (nt, ncell) -> trendlin, amp (annual, from bias + trend + annual + semi-annual)"""
    ok = np.isfinite(Y).all(0)
    A1 = np.column_stack([np.ones_like(t), t])
    A = np.column_stack([np.ones_like(t), t - t.mean(), np.cos(2 * np.pi * t), np.sin(2 * np.pi * t),
                         np.cos(4 * np.pi * t), np.sin(4 * np.pi * t)])
    tl = np.full(Y.shape[1], np.nan)
    am = np.full(Y.shape[1], np.nan)
    tl[ok] = np.linalg.lstsq(A1, Y[:, ok], rcond=None)[0][1]
    c = np.linalg.lstsq(A, Y[:, ok], rcond=None)[0]
    am[ok] = np.hypot(c[2], c[3])
    return tl, am


def main():
    import tempfile
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--maps05', required=True)
    ap.add_argument('--chain-dir')
    ap.add_argument('--nproc', type=int, default=16)
    ap.add_argument('--members', type=int, default=30)
    a = ap.parse_args()
    I = info()
    tmpd = tempfile.mkdtemp(dir=str(Path(a.out).parent))
    jobs = [(st, k, tmpd) for st in ('OL', 'DA') for k in range(1, a.members + 1)]
    pinfo = {k: v for k, v in I.items() if k in ('mask', 'fhru', 'ol_dir', 'da_dir')}
    with Pool(a.nproc, initializer=_init, initargs=(pinfo,)) as p:
        for r in p.imap_unordered(task, jobs):
            pass
    days = [DAY0 + dt.timedelta(days=n) for n in range((DAY1 - DAY0).days + 1)]
    months = sorted({(d.year, d.month) for d in days})
    miss = {(2002, 6), (2002, 7), (2003, 6)}
    gm = [q for q, m in enumerate(months) if (2002, 4) <= m and m not in miss]
    assert len(gm) == 54
    t = np.array([y + (m - 0.5) / 12 for y, m in months])[gm]
    M = {st: np.mean([np.load(Path(tmpd) / ('%s_%02d.npy' % (st, k))).astype(float) for k in range(1, a.members + 1)], axis=0)
         for st in ('OL', 'DA')}                                                     # (60, 3, ncell)
    V = {}
    for st in ('DA', 'OL'):
        V['tws_trendlin_' + st], V['tws_amp_' + st] = fits(M[st][gm, 0], t)
    V['dgw_amp'] = fits(M['DA'][gm, 1] - M['OL'][gm, 1], t)[1]
    V['dsoil_amp'] = fits(M['DA'][gm, 2] - M['OL'][gm, 2], t)[1]
    mask, lat, lon = I['mask'], I['lat'], I['lon']

    def to2d(v):
        g = np.full(mask.shape, np.nan)
        g[mask] = v
        return g
    import xarray as xr
    code = {}
    if a.chain_dir and (Path(a.chain_dir) / 'code_state.json').exists():
        code = json.load(open(Path(a.chain_dir) / 'code_state.json'))
    units = {k: ('mm/yr' if 'trend' in k else 'mm') for k in V}
    ds = xr.Dataset({k: (('lat', 'lon'), to2d(v).astype(np.float32), {'units': units[k]}) for k, v in V.items()},
                    coords=dict(lat=('lat', lat), lon=('lon', lon)))
    ds['basin_mask'] = (('lat', 'lon'), np.nan_to_num(to2d(I['basin1'].astype(float))).astype(np.int8))
    ds.attrs = dict(case=I['case'], grid='W3RA 0.1 deg, crop of the model box, cell centres', period='2002-01..2006-12',
                    grace_months=54, members='1..%d (member 0 excluded)' % a.members,
                    groups='tws = v1 TotalWater (S0+Ss+Sd+Sr+Sg+4 Mleaf+FreeWater+DrySnow); gw = Sg; soil = S0+Ss+Sd',
                    definitions='LS fit on the monthly ensemble means of the 54 GRACE months, t = year + (month - 0.5)/12; '
                                'tws_trendlin_* = linear-only fit; *_amp = annual amplitude of the fit bias + trend + annual '
                                '+ semi-annual; d<g>_amp = of DA - OL; basin_mask = model cells of the assimilated units',
                    v1_commit=str(code.get('head')), v1_diff_md5=str(code.get('diff_md5')),
                    created=dt.datetime.now().isoformat(timespec='seconds'))
    ds.to_netcdf(a.out)

    # checks against the 0.5-deg maps
    m05 = xr.open_dataset(a.maps05)
    la1, lo1 = np.meshgrid(lat, lon, indexing='ij')
    la1, lo1 = la1[mask], lo1[mask]
    i = np.floor((49.75 + 0.25 - la1) / 0.5).astype(int)
    j = np.floor((lo1 - (9.25 - 0.25)) / 0.5).astype(int)
    inside = (i >= 0) & (i < 16) & (j >= 0) & (j < 41)
    w = np.cos(np.deg2rad(la1)) * inside
    cell = np.where(inside, i * 41 + j, 0)

    def agg(v):
        ok = np.isfinite(v) & (w > 0)
        num = np.bincount(cell[ok], weights=(w * v)[ok], minlength=656)
        den = np.bincount(cell[ok], weights=w[ok], minlength=656)
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan).reshape(16, 41)
    chk = {}
    for k, v in V.items():
        ref = m05[k].values
        a1 = agg(v)
        okc = np.isfinite(a1) & np.isfinite(ref)
        chk[k] = dict(a_map_mean_to_05deg=float(np.abs(a1 - ref)[okc].max()))
    Magg = {st: np.array([[agg(M[st][q, g]) for g in range(3)] for q in range(len(months))]) for st in M}
    for k in V:
        if k.startswith('tws_'):
            st = k[-2:]
            Y = Magg[st][gm, 0].reshape(54, -1)
        else:
            gi = 1 if k == 'dgw_amp' else 2
            Y = (Magg['DA'][gm, gi] - Magg['OL'][gm, gi]).reshape(54, -1)
        tl, am = fits(Y, t)
        b = (tl if 'trendlin' in k else am).reshape(16, 41)
        ref = m05[k].values
        okc = np.isfinite(b) & np.isfinite(ref)
        chk[k]['b_monthly_to_05deg_then_fit'] = float(np.abs(b - ref)[okc].max())
    bw = np.cos(np.deg2rad(la1)) * I['basin1']
    basin = {k: float(np.nansum(v * bw) / np.sum(bw[np.isfinite(v)])) for k, v in V.items()}
    out = dict(file=a.out, checks_max_abs_diff_vs_05deg=chk, basin_coslat_mean=basin,
               basin_cells_01deg=int(I['basin1'].sum()))
    json.dump(out, open(str(a.out).replace('.nc', '_check.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))
    import shutil
    shutil.rmtree(tmpd)


if __name__ == '__main__':
    main()
