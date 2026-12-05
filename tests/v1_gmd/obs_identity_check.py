"""Run-level check of the observation-error options on the real D11 files (job, after the D11 case of V1 results 3).

1. Options off: the perturbed observations of the D11 case are re-created with the current code (same prepared GRACE
   product units/D11/grace/CSR_mascon, same windows, run.seed 42, same OL mean) into a temporary folder and compared dataset by
   dataset with the case's file cases/Danube_v1_GMD_D11/grace/obs/D11_obs_GRACE.hdf5 (expected: bitwise identical).
2. Options on (paper covariance, diagonal, centred): zero ensemble mean of the perturbations per window and unit, R = the paper
   covariance, and the ratio of the perturbation variance to diag(R) over the 54 windows x 6 units.

    V1GMD_VARIANT=d11 python obs_identity_check.py --out <json>
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))


def make(settings_dir, case, basin, out_dir, opts):
    from src_DA.configure_DA import config_DA
    from src_FlowControl.DA_GRACE import DA_GRACE_flexibile
    from src_OBS.GRACE_perturbation import GRACE_perturbed_obs
    from src_FlowControl import run_context as rc
    configDA = config_DA.loadjson(Path(settings_dir) / 'DA_setting.json').process()
    d = DA_GRACE_flexibile(case=case, setting_dir=str(settings_dir), ens=configDA.basic.ensemble)
    obs_aux = d.get_obs_aux(configDA=configDA, begin_day=configDA.basic.fromdate, end_day=configDA.basic.todate)
    rc.set_seed(42)
    ob = GRACE_perturbed_obs(ens=configDA.basic.ensemble, basin_name=basin)
    ob.configure_dir(input_dir=configDA.obs.GRACE['preprocess_res'], obs_dir=str(out_dir))
    ob.configure_obs_aux(obs_aux=obs_aux)
    if opts:
        ob.configure_error(**opts)
    ob.perturb_TWS().remove_temporal_mean()
    ob.add_temporal_mean(fn=str(rc.ol_mean_path(configDA.obs.GRACE['OL_mean'], case, basin)))
    ob.save()
    return Path(out_dir) / ('%s_obs_GRACE.hdf5' % basin), ob


def main():
    import run_v1_gmd as R
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--paper-cov', default=os.path.join(os.environ.get('PYGLDA_V1_DATA', '/work/data_for_w3'), 'v2_reference', 'grace_D11', 'Danube_cov.hdf5'))
    a = ap.parse_args()
    RDA = R.setup(None)
    sdir = Path(RDA.activate())                     # run copy of the D11 case (paths of its layout)
    from src_FlowControl import run_context as rc
    L = rc.get_layout()
    ref = Path(L.case_dir) / 'grace' / 'obs' / ('%s_obs_GRACE.hdf5' % R.UNITS)
    res = dict(case=R.CASE, reference_file=str(ref))
    tmp = Path(tempfile.mkdtemp())
    fn, _ = make(sdir, R.CASE, R.UNITS, tmp, None)
    same = {}
    with h5py.File(ref, 'r') as A, h5py.File(fn, 'r') as B:
        for k in A.keys():
            x, y = A[k][:], B[k][:]
            same[k] = bool(np.array_equal(x, y)) if x.dtype.kind != 'O' else bool(list(x) == list(y))
        same['_same_keys'] = sorted(A.keys()) == sorted(B.keys())
    res['options_off_identical'] = all(same.values())
    res['options_off_datasets'] = same
    tmp2 = Path(tempfile.mkdtemp())
    fn2, ob = make(sdir, R.CASE, R.UNITS, tmp2, dict(cov_file=a.paper_cov, perturbation='diagonal', centering=True))
    t = ob.TWS
    dev = t['ens'] - t['unperturbation'][:, None, :]
    with h5py.File(a.paper_cov, 'r') as h:
        te = list(h['time_epoch'][:].astype(str))
        P = h['data'][:]
    Rref = np.array([P[te.index(m)] for m in t['time']])
    ratio = dev.var(1, ddof=1) / np.einsum('kjj->kj', Rref)
    res['options_on'] = dict(max_abs_ensemble_mean_mm=float(np.abs(dev.mean(1)).max()),
                             R_equals_paper_cov=bool(np.array_equal(np.array(t['cov']), Rref)),
                             variance_ratio=dict(mean=float(ratio.mean()), median=float(np.median(ratio)),
                                                 p05=float(np.percentile(ratio, 5)), p95=float(np.percentile(ratio, 95)),
                                                 min=float(ratio.min()), max=float(ratio.max()),
                                                 per_unit_mean=[float(x) for x in ratio.mean(0)]),
                             windows=len(t['time']))
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
