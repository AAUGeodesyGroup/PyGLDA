"""Cells per D11 sub-basin: v1's unit mask on the W3RA 0.1-deg grid (v1's normal procedure: shp2mask at 0.1 deg, cut by
the model mask of the domain, as the design matrix uses it), v1's own 0.5-deg GRACE unit mask (units/D11/mask), and v2's
0.5-deg D11 mask (v2_reference/basin_D11). Areas: cos-lat cell areas (R = 6371.0088 km), and the HydroBASINS SUB_AREA.

    V1GMD_VARIANT=d11 python units_table.py --out <file.json>
"""
import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))


def cell_km2(lat, res):
    r = 6371.0088
    return r ** 2 * np.deg2rad(res) * (np.sin(np.deg2rad(lat + res / 2)) - np.sin(np.deg2rad(lat - res / 2)))


def main():
    import geopandas as gpd
    import run_v1_gmd as R
    from src_DA.shp2mask import basin_shp_process
    from src_FlowControl import run_context as rc
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    RDA = R.setup(None)
    RDA.activate()
    L = rc.get_layout()
    shp = rc.resolve_shp(R.SHP)
    bs = basin_shp_process(res=0.1, basin_name=R.UNITS).shp_to_mask(shp_path=str(shp))
    bs.mask_to_vec(model_mask_global=str(L.w3ra / 'domains' / R.DOMAIN / 'input/mask/mask_global.h5'))
    m2d, m1d, lat, lon, res = bs.collect_mask
    out = {'shapefile': str(shp), 'units': {}}
    sub = gpd.read_file(shp).set_index('ID')['SUB_AREA'].to_dict() if 'SUB_AREA' in gpd.read_file(shp).columns else {}
    v1h = sorted((L.w3ra / 'units' / R.UNITS / 'mask').glob('*res_0.5.h5'))
    v1m = h5py.File(v1h[0], 'r') if v1h else None
    v2m = h5py.File(os.path.join(os.environ.get('PYGLDA_V1_DATA', '/work/data_for_w3'), 'v2_reference', 'basin_D11', 'Danube_res_0.5.h5'), 'r')
    glat = 89.75 - 0.5 * np.arange(360)
    for k in range(1, 7):
        key = 'basin_%d' % k if 'basin_%d' % k in m2d else [x for x in m2d if x.endswith('_%d' % k)][0]
        mk = m2d[key]
        n01 = int(mk.sum())
        a01 = float(cell_km2(lat, 0.1)[mk].sum())
        row = dict(v1_cells_01deg=n01, v1_area_01deg_km2=round(a01))
        if v1m is not None and 'sub_basin_%d' % k in v1m:
            x = v1m['sub_basin_%d' % k][:] > 0
            row.update(v1_cells_05deg=int(x.sum()), v1_area_05deg_km2=round(float((x * cell_km2(glat, 0.5)[:, None]).sum())))
        y = v2m['sub_basin_%d' % k][:] > 0
        row.update(v2_cells_05deg=int(y.sum()), v2_area_05deg_km2=round(float((y * cell_km2(glat, 0.5)[:, None]).sum())))
        if v1m is not None and 'sub_basin_%d' % k in v1m:
            row['v1_05deg_equals_v2_05deg'] = bool(np.array_equal(v1m['sub_basin_%d' % k][:] > 0, y))
        row['hydrobasins_SUB_AREA_km2'] = sub.get(k)
        out['units']['sub_basin_%d' % k] = row
    out['mask_keys_01deg'] = sorted(m2d)
    out['v1_mask_05deg_file'] = str(v1h[0]) if v1h else None
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
