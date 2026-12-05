"""PyGLDA v1 (W3RA) in the Danube with the filter of the published v1 runs, for the comparison with PyGLDA v2.

Set-up (settings/Danube_v1_GMD): units GDRB (19 units, 3-deg grid clipped to the basin; v1's own Danube units), model
box 8.5-29.5 E / 42.0-50.5 N at 0.1 deg (RDA.domain_box: covers the D11 evaluation mask of v2 as well as the units),
CSR RL06.3 mascons (Mascon_monthly) with the full DDK3 covariance, 30 members + unperturbed member 0, run.seed 42,
spin-up 1994-01-01..2001-12-31 (cold), open loop 2002-01-01..2006-12-31, DA 2002-04-01..2006-12-31 (54 calendar months
with CSR data), fusion_method EnKF_diagR (gain with diag(R), inflation 1.0), run.forcing_day same, innovations saved.

    cd <repo>/tests/v1_gmd
    export PYGLDA_V1_DATA=/work/data_for_w3
    python run_v1_gmd.py check | forcing | grace | spinup
    mpiexec -n 31 python run_v1_gmd.py ol | da
    python run_v1_gmd.py paths            # folders of the case (for collect / evaluate)
Layout: domain Danube_v1, ensemble n30, unit set GDRB, GRACE product CSR_mascon, case Danube_v1_GMD.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import os as _os
# variant (environment variable V1GMD_VARIANT): 'gdrb' = v1's own 19 GDRB units; 'd11' = the 6 HydroBASINS
# sub-basins of the v2 paper run D11 (shapefile of the read-only v2 reference copy). Domain, ensemble, periods, filter and
# seed are the same, so the forcing crop, spin-up state and open loop of the domain are reused (layout, made_with.json).
VARIANT = _os.environ.get('V1GMD_VARIANT', 'gdrb')
DOMAIN, ENSEMBLE = 'Danube_v1', 'n30'
if VARIANT == 'd11rv2':
    # as d11, but the observation error as in v2: R = the paper-run covariance of the D11 sub-basins (obs_cov_file),
    # diagonal draws, centred perturbations (settings/Danube_v1_GMD_D11_Rv2); reuses ensemble n30d11 and its open loop
    CASE, UNITS = 'Danube_v1_GMD_D11_Rv2', 'D11'
    SHP = 'D11_shapefiles/D11_subbasins.shp'
    SETTINGS = REPO / 'settings' / 'Danube_v1_GMD_D11_Rv2'
    CLIP = True
    ENSEMBLE = 'n30d11'
elif VARIANT == 'd11':
    CASE, UNITS = 'Danube_v1_GMD_D11', 'D11'
    # own ensemble name: the shared open loop keeps the per-member unit series (basin_ts_OL.h5) of the case that made it
    # (GDRB), and a reuse does not recompute them for other units. With run.seed every perturbation depends only on
    # (seed, purpose, member, date), so ensemble n30d11 and its open loop are bit-identical to n30 (checked by md5).
    ENSEMBLE = 'n30d11'
    SHP = 'D11_shapefiles/D11_subbasins.shp'     # <data_root>/basin/shp: v1 naming; symlinks to v2_reference/basin_D11/shp/Danube.*
    SETTINGS = REPO / 'settings' / 'Danube_v1_GMD_D11'
    CLIP = True        # D11 polygons reach 8.15-29.72 E: 9 of 9 318 0.1-deg cells lie outside the box and are not modelled
else:
    CASE, UNITS = 'Danube_v1_GMD', 'GDRB'
    SHP = 'GDRB_shapefiles/GDRB_subbasins.shp'               # relative to <data_root>/basin/shp
    SETTINGS = REPO / 'settings' / 'Danube_v1_GMD'
    CLIP = False
BOX = [50.5, 42.0, 8.5, 29.5]                            # latmax, latmin, lonmin, lonmax
ENS = 30
PERIODS = dict(cold=('1994-01-01', '2001-12-31'), warm=('2002-01-01', '2006-12-31'), resume=('2002-04-01', '2006-12-31'))


def setup(data_root):
    import os
    from src_FlowControl.Regional_DA import RDA
    RDA.data_root = data_root or os.environ.get('PYGLDA_V1_DATA')
    RDA.legacy_layout = False
    RDA.setting_dir = str(SETTINGS)
    RDA.case, RDA.basin, RDA.shp_path, RDA.ens = CASE, UNITS, SHP, ENS
    RDA.domain, RDA.ensemble, RDA.unit_set = DOMAIN, ENSEMBLE, UNITS
    RDA.domain_box = BOX
    RDA.domain_box_clips_units = CLIP
    RDA.cold_begin_time, RDA.cold_end_time = PERIODS['cold']
    RDA.warm_begin_time, RDA.warm_end_time = PERIODS['warm']
    RDA.resume_begin_time, RDA.resume_end_time = PERIODS['resume']
    RDA.isSet = False
    return RDA


def check(RDA):
    """settings and inputs, before any stage"""
    from src_DA.filter_registry import resolve_name
    st = json.loads((SETTINGS / 'setting.json').read_text())
    da = json.loads((SETTINGS / 'DA_setting.json').read_text())
    assert resolve_name(da['method']['fusion_method']) == 'EnKF_diagR' and float(da['method']['inflation']) == 1.0
    assert st['run']['forcing_day'] == 'same' and st['run']['seed'] == 42 and st['output']['save_innovations']
    assert da['basic']['ensemble'] == ENS and da['obs']['GRACE']['kind'] == 'Mascon_monthly'
    RDA.set_box(create_folder=False)
    print('variant', VARIANT, 'box', RDA.box, 'case', RDA.case, 'domain', RDA.domain, 'units', RDA.unit_set, 'shp', SHP,
          'data root', RDA.data_root)
    print('filter EnKF_diagR, inflation 1.0, forcing_day same, seed 42, save_innovations true: OK')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['check', 'forcing', 'grace', 'spinup', 'ol', 'da', 'paths'])
    ap.add_argument('--data-root')
    a = ap.parse_args()
    RDA = setup(a.data_root)
    if a.stage == 'check':
        check(RDA)
    elif a.stage == 'forcing':
        RDA.prepare_Forcing()
    elif a.stage == 'grace':
        g = json.loads((Path(RDA._settings()) / 'DA_setting.json').read_text())['obs']
        for d in (g['dir'], g['GRACE']['preprocess_res'], g['GRACE']['OL_mean']):
            Path(d).mkdir(parents=True, exist_ok=True)
        RDA.prepare_GRACE_Mascon(dir_in=g['GRACE']['EWH_grid_dir'], cov_dir_in=g['GRACE']['cov_dir'],
                                 dir_out=g['GRACE']['preprocess_res'], is_diagonal=False)
    elif a.stage == 'spinup':
        RDA.single_run(skip_croping_data=True, skip_signal_extraction=True)
    elif a.stage == 'ol':
        RDA.OL_run(skip_perturbation=False)
    elif a.stage == 'da':
        RDA.DA_run(skip_obs_perturbation=False)
    elif a.stage == 'paths':
        s = RDA.activate()
        print('run copy of the settings:', s)


if __name__ == '__main__':
    main()
