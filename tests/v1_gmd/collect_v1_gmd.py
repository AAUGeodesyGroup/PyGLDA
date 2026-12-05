"""Daily storage groups of every member on the 0.5-deg cells of the Danube evaluation crop (after the OL and DA stages).

For member k = 1..30 of the open loop (domains/Danube_v1/OL/n30/ens_kk/state) and of the DA (cases/Danube_v1_GMD/DA/
ens_kk/state; days before the DA start are taken from OL member k, which the DA member continues), every daily state
file 2002-01-01..2006-12-31 is read and reduced to
    groups  gw = Sg, soil = S0 + Ss + Sd, snow = FreeWater + DrySnow, surface = Sr, canopy = 4 Mleaf (as the TotalWater
            product of src_postprocessing/DataManager.py: HRU-weighted with Fhru), tws = sum of the five [mm]
    cells   0.5-deg cells of the crop lat 49.75..42.25, lon 9.25..29.25 (16 x 41, the D11 crop of v2; it contains the
            GDRB units): cos(lat)-weighted mean of the 0.1-deg model cells whose centre lies in the 0.5-deg cell
The 1-D state vectors are mapped to the 2-D domain grid in C order (map2d[mask] = v), as DataManager does for 2-D
products. Output: <out>/cubes/{OL,DA}_kk.npy float32 (nday, 6, 16, 41) and <out>/cubes/grid.npz (lat, lon, days,
groups, n01 = number of model cells per 0.5-deg cell).

    cd <repo>/tests/v1_gmd;  python collect_v1_gmd.py --out <data_root>/w3ra/cases/Danube_v1_GMD/eval [--nproc 16]
"""
import argparse
import datetime as dt
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

GROUPS = ['gw', 'soil', 'snow', 'surface', 'canopy', 'tws']
STORES = {'gw': ['Sg'], 'soil': ['S0', 'Ss', 'Sd'], 'snow': ['FreeWater', 'DrySnow'], 'surface': ['Sr'],
          'canopy': ['Mleaf']}
LAT05 = 49.75 - 0.5 * np.arange(16)
LON05 = 9.25 + 0.5 * np.arange(41)
DAY0, DAY1 = dt.date(2002, 1, 1), dt.date(2006, 12, 31)
G = {}                                          # per-process globals (grid, weights, folders)


def grid_info():
    """domain grid, mask (C order), Fhru and the member folders from the run copy of the case"""
    import run_v1_gmd as R
    from src_FlowControl import run_context as rc
    from src_GHM.config_settings import config_settings
    RDA = R.setup(None)
    sdir = Path(RDA.activate())
    s = config_settings.loadjson(str(sdir / 'setting.json')).process()
    res = s.run.res
    lats = np.arange(90 - res / 2, -90 + res / 2 - res / 10, -res)
    lons = np.arange(-180 + res / 2, 180 - res / 2 + res / 10, res)
    dl = s.RoI[res]
    lat, lon = lats[dl[0]:dl[1]], lons[dl[2]:dl[3]]
    mask = np.asarray(s.mask, bool)
    assert mask.shape == (lat.size, lon.size), (mask.shape, lat.size, lon.size)
    with h5py.File(str(Path(s.input.pars) / 'par.h5'), 'r') as f:
        fhru = f['data']['Fhru'][:]
    LA, LO = np.meshgrid(lat, lon, indexing='ij')
    la1, lo1 = LA[mask], LO[mask]                                     # 1-D cells in C order
    i = np.floor((49.75 + 0.25 - la1) / 0.5).astype(int)
    j = np.floor((lo1 - (9.25 - 0.25)) / 0.5).astype(int)
    inside = (i >= 0) & (i < 16) & (j >= 0) & (j < 41)
    w = np.cos(np.deg2rad(la1)) * inside
    cell = np.where(inside, i * 41 + j, 0)
    L = rc.get_layout()
    assert L.member_dir('OL', 3) == Path(L.ol_dir) / 'ens_03' and L.member_dir('DA', 3) == Path(L.case_dir) / 'DA' / 'ens_03'
    return dict(cell=cell, w=w, fhru=fhru, ncell=int(mask.sum()), ol_dir=str(L.ol_dir), da_dir=str(Path(L.case_dir) / 'DA'))


def member_state(stage, k):
    return Path(G['da_dir'] if stage == 'DA' else G['ol_dir']) / ('ens_%02d' % k) / 'state'


def _init(info):
    G.update(info)


def reduce_day(fn):
    out = np.full((6, 16 * 41), np.nan)
    with h5py.File(fn, 'r') as h:
        vals = {}
        for g, keys in STORES.items():
            v = 0.0
            for key in keys:
                x = h[key][:]
                x = np.sum(x * G['fhru'], axis=0) if x.ndim == 2 else x
                v = v + (4.0 * x if key == 'Mleaf' else x)
            vals[g] = v
    vals['tws'] = sum(vals[g] for g in STORES)
    w = G['w']
    den = np.bincount(G['cell'], weights=w, minlength=16 * 41)
    for n, g in enumerate(GROUPS):
        x = vals[g]
        ok = np.isfinite(x) & (w > 0)
        num = np.bincount(G['cell'][ok], weights=(w * x)[ok], minlength=16 * 41)
        d = np.bincount(G['cell'][ok], weights=w[ok], minlength=16 * 41)
        out[n] = np.where(d > 0, num / np.where(d > 0, d, 1), np.nan)
    assert den.size == 16 * 41
    return out.reshape(6, 16, 41)


def task(args):
    stage, k, out = args
    t0 = time.time()
    days = [DAY0 + dt.timedelta(days=n) for n in range((DAY1 - DAY0).days + 1)]
    cube = np.full((len(days), 6, 16, 41), np.nan, np.float32)
    first_da = None
    for n, d in enumerate(days):
        name = 'state.%s.h5' % d.strftime('%Y%m%d')
        fn = member_state(stage, k) / name
        if stage == 'DA' and not fn.exists():
            if first_da is None:
                fn = member_state('OL', k) / name                 # before the DA start: the OL member the DA member continues
            else:
                raise FileNotFoundError(fn)
        elif stage == 'DA' and first_da is None:
            first_da = d
        if not fn.exists():
            raise FileNotFoundError(fn)
        cube[n] = reduce_day(fn)
    np.save(Path(out) / 'cubes' / ('%s_%02d.npy' % (stage, k)), cube)
    return stage, k, str(first_da), round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--nproc', type=int, default=16)
    ap.add_argument('--members', default='1-30')
    a = ap.parse_args()
    k0, k1 = map(int, a.members.split('-'))
    (Path(a.out) / 'cubes').mkdir(parents=True, exist_ok=True)
    info = grid_info()
    n01 = np.bincount(info['cell'][info['w'] > 0], minlength=16 * 41).reshape(16, 41)
    days = np.array([(DAY0 + dt.timedelta(days=n)).isoformat() for n in range((DAY1 - DAY0).days + 1)])
    np.savez(Path(a.out) / 'cubes' / 'grid.npz', lat=LAT05, lon=LON05, days=days, groups=np.array(GROUPS), n01=n01)
    print('model cells %d, of them in the crop %d; 0.5-deg cells with model cells %d' %
          (info['ncell'], int((info['w'] > 0).sum()), int((n01 > 0).sum())), flush=True)
    jobs = [(st, k, a.out) for st in ('OL', 'DA') for k in range(k0, k1 + 1)]
    with Pool(a.nproc, initializer=_init, initargs=(info,)) as p:
        for r in p.imap_unordered(task, jobs):
            print('done %s member %02d (first DA day %s) in %s s' % r, flush=True)
    print('collect finished: %d cubes' % len(jobs), flush=True)


if __name__ == '__main__':
    main()
