"""Spin-up check: basin TWS of the new 2001-12-31 state of domain Danube_v1 vs the published spin-up state
initial_states/RDA_GDRB_BasinScale_state.20011231.h5 (Jun 2024, single run), over the area of the 19 GDRB units.

The published state has no grid file: its cells are rebuilt from the global land mask of the new domain
(input/mask/mask_global.h5) cropped to the published box (bounds of GDRB_subbasins.shp + 0.2 deg, the set_box rule:
lat 50.2..42.3, lon 8.8..29.2) with the RoI rule of src_GHM/preprocess.py, 1-D in C order; the rebuild is accepted only if
it gives exactly the published number of cells. Cells of the 19 units: 0.1-deg cell centres inside the polygons.
TWS = sum of the 8 stores, HRU-weighted with Fhru, Mleaf x 4 (as the TotalWater product). cos(lat)-weighted means.

    python spinup_check.py --out <chain log dir>/spinup_check.json
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
KEYS = ['S0', 'Ss', 'Sd', 'Sr', 'Sg', 'Mleaf', 'FreeWater', 'DrySnow']
GROUPS = {'gw': ['Sg'], 'soil': ['S0', 'Ss', 'Sd'], 'snow': ['FreeWater', 'DrySnow'], 'surface': ['Sr'], 'canopy': ['Mleaf']}


def roi(bounds_lat, bounds_lon, res=0.1):
    err = res / 10
    lats = np.arange(90 - res / 2, -90 + res / 2 - err, -res)
    lons = np.arange(-180 + res / 2, 180 - res / 2 + err, res)
    li = [np.argmin(np.fabs(lats - max(bounds_lat))), np.argmin(np.fabs(lats - min(bounds_lat)))]
    lo = [np.argmin(np.fabs(lons - min(bounds_lon))), np.argmin(np.fabs(lons - max(bounds_lon)))]
    return [li[0], li[1] + 1, lo[0], lo[1] + 1], lats, lons


def groups(fn, fhru):
    out = {}
    with h5py.File(fn, 'r') as h:
        for g, keys in GROUPS.items():
            v = 0.0
            for k in keys:
                x = h[k][:]
                x = np.sum(x * fhru, axis=0) if x.shape[0] == fhru.shape[0] else x[0]
                v = v + (4.0 * x if k == 'Mleaf' else x)
            out[g] = v
    out['tws'] = sum(out[g] for g in GROUPS)
    return out


def main():
    import geopandas as gpd
    from shapely.geometry import Point
    import run_v1_gmd as R
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    RDA = R.setup(None)
    RDA.activate()
    from src_FlowControl import run_context as rc
    L = rc.get_layout()
    root = Path(rc.resolve_data_root(RDA.data_root))
    new_state = sorted(Path(L.w3ra / 'domains' / R.DOMAIN / 'spinup' / 'init').glob('*state.20011231.h5'))
    old_state = root / 'w3ra/initial_states/RDA_GDRB_BasinScale_state.20011231.h5'
    gmask = h5py.File(L.w3ra / 'domains' / R.DOMAIN / 'input/mask/mask_global.h5', 'r')['mask'][:].astype(bool)
    res = dict(new_state=str(new_state[0]) if new_state else None, published_state=str(old_state))
    if not new_state:
        res['error'] = 'no new 2001-12-31 state'
        json.dump(res, open(a.out, 'w'), indent=1)
        return
    # new domain grid
    import json as _j
    st = _j.loads((Path(RDA.activate()) / 'setting.json').read_text())
    dl_new, lats, lons = roi(st['bounds']['lat'], st['bounds']['lon'])
    m_new = gmask[dl_new[0]:dl_new[1], dl_new[2]:dl_new[3]]
    la_n, lo_n = np.meshgrid(lats[dl_new[0]:dl_new[1]], lons[dl_new[2]:dl_new[3]], indexing='ij')
    la_n, lo_n = la_n[m_new], lo_n[m_new]
    with h5py.File(L.w3ra / 'domains' / R.DOMAIN / 'input/par/par.h5', 'r') as f:
        fhru_new = f['data']['Fhru'][:]
    assert fhru_new.shape[1] == la_n.size, (fhru_new.shape, la_n.size)
    # published grid rebuilt
    dl_old, _, _ = roi([50.2, 42.3], [8.8, 29.2])
    m_old = gmask[dl_old[0]:dl_old[1], dl_old[2]:dl_old[3]]
    la_o, lo_o = np.meshgrid(lats[dl_old[0]:dl_old[1]], lons[dl_old[2]:dl_old[3]], indexing='ij')
    la_o, lo_o = la_o[m_old], lo_o[m_old]
    with h5py.File(old_state, 'r') as h:
        n_pub = h['Sg'].shape[-1]
    res['published_cells'], res['rebuilt_cells'] = int(n_pub), int(la_o.size)
    if la_o.size != n_pub:
        res['error'] = 'published grid not rebuilt (cell count differs); no comparison'
        json.dump(res, open(a.out, 'w'), indent=1)
        print(res)
        return
    key_new = {(round(x, 2), round(y, 2)): i for i, (x, y) in enumerate(zip(la_n, lo_n))}
    idx = np.array([key_new[(round(x, 2), round(y, 2))] for x, y in zip(la_o, lo_o)])     # published cell -> new cell
    fhru_old = fhru_new[:, idx]
    # 19-unit area: 0.1-deg centres inside the polygons
    shp = gpd.read_file(rc.resolve_shp(R.SHP)).to_crs(4326)
    poly = shp.unary_union
    inside = np.array([poly.covers(Point(lo, la)) for la, lo in zip(la_o, lo_o)])
    w = np.cos(np.deg2rad(la_o)) * inside
    gn = groups(new_state[0], fhru_new)
    go = groups(old_state, fhru_old)
    res['cells_in_19_units'] = int(inside.sum())

    def wmean(x):                                   # cos-lat mean over the 19-unit cells with finite values
        ok = np.isfinite(x) & (w > 0)
        return float(np.sum(w[ok] * x[ok]) / np.sum(w[ok])), int(ok.sum())
    res['nonfinite_cells_in_units'] = {g: dict(new=int((~np.isfinite(gn[g][idx]) & inside).sum()),
                                               published=int((~np.isfinite(go[g]) & inside).sum())) for g in gn}
    res['tws_mean_mm'] = dict(new=wmean(gn['tws'][idx])[0], published=wmean(go['tws'])[0])
    res['difference_new_minus_published_mm'] = {g: wmean(gn[g][idx] - go[g])[0] for g in gn}
    res['cells_used'] = {g: wmean(gn[g][idx] - go[g])[1] for g in gn}
    d = gn['tws'][idx] - go['tws']
    ok = np.isfinite(d) & (w > 0)
    res['cell_rms_difference_tws_mm'] = float(np.sqrt(np.sum(w[ok] * d[ok] ** 2) / np.sum(w[ok])))
    res['note'] = ('single-run spin-up states (no ensemble); new spin-up 1994-01-01..2001-12-31, ERA5 forcing_day same; '
                   'published spin-up period not recorded')
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
