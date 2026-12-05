"""Checks of the observation-error options of the perturbed GRACE observations (DA_setting.json obs.GRACE:
obs_cov_file, obs_perturbation full|diagonal, obs_perturbation_centering).

test A  options off: src_OBS/GRACE_perturbation.py gives bitwise the same perturbed observations, R and unperturbed
        observations as the module of git HEAD (seeded with run.seed and unseeded with numpy's global generator).
test B  options on (obs_cov_file, diagonal, centring): the perturbations have zero ensemble mean in every epoch and unit, the
        R passed to the filter is the matrix of obs_cov_file, and the variance of the perturbations matches diag(R)
        (ratio over epochs; with a large ensemble close to 1).
Synthetic files by default (6 units, 54 monthly epochs). With --signal/--cov/--cov-file the real prepared GRACE files
(e.g. units/D11/grace/CSR_mascon/D11_signal.hdf5, D11_cov.hdf5 and the paper Danube_cov.hdf5) are used instead.

    cd py-w3ra/tests/v1_filter; python check_obs_error_options.py [--signal S --cov C --cov-file F]
"""
import argparse
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src_FlowControl import run_context as rc            # noqa: E402
import src_OBS.GRACE_perturbation as NEW                 # noqa: E402

FAILED = []


def check(name, ok, detail=''):
    print('%-4s %s %s' % ('OK' if ok else 'FAIL', name, detail))
    if not ok:
        FAILED.append(name)


class Aux:
    def __init__(self, epochs):
        self.t = dict(time_epoch=list(epochs), duration=['%s-01_%s-28' % (e[:7], e[:7]) for e in epochs])

    def getTimeReference(self):
        return self.t


def synthetic(d, rng, n=6, shift=0.0):
    months = ['%d-%02d-15' % (2002 + i // 12, 1 + i % 12) for i in range(3, 57)]
    dt = h5py.special_dtype(vlen=str)
    with h5py.File(d / 'X_signal.hdf5', 'w') as f:
        for k in range(n):
            f['sub_basin_%d' % (k + 1)] = rng.normal(0, 40, len(months))
        f['sub_basin_area'] = rng.uniform(1e5, 2e5, n)
        f.create_dataset('time_epoch', data=months, dtype=dt)
    for name, sc in (('X_cov.hdf5', 1.0), ('ext_cov.hdf5', 1.7)):
        C = []
        for _ in months:
            L = rng.normal(0, 4, (n, n))
            C.append(sc * (L @ L.T + np.eye(n) * 150))
        with h5py.File(d / name, 'w') as f:
            f['data'] = np.array(C)
            f.create_dataset('time_epoch', data=months, dtype=dt)
    return months


def run(mod, indir, months, ens, seed, basin='X', **opts):
    rc.set_seed(seed)
    if seed is None:
        np.random.seed(7)
    ob = mod.GRACE_perturbed_obs(ens=ens, basin_name=basin).configure_dir(input_dir=str(indir), obs_dir=str(indir))
    ob.configure_obs_aux(Aux(months))
    if opts:
        ob.configure_error(**opts)
    ob.perturb_TWS()
    return ob.TWS


def head_module():
    src = subprocess.run(['git', '-C', str(REPO), 'show', 'HEAD:src_OBS/GRACE_perturbation.py'], capture_output=True,
                         text=True, check=True).stdout
    p = Path(tempfile.mkdtemp()) / 'grace_perturbation_head.py'
    p.write_text(src)
    spec = importlib.util.spec_from_file_location('grace_perturbation_head', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--signal')
    ap.add_argument('--cov')
    ap.add_argument('--cov-file')
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp())
    if a.signal:
        import shutil
        shutil.copy(a.signal, tmp / 'X_signal.hdf5')
        shutil.copy(a.cov, tmp / 'X_cov.hdf5')
        ext = Path(a.cov_file)
        with h5py.File(tmp / 'X_signal.hdf5', 'r') as f:
            months = list(f['time_epoch'][:].astype(str))
    else:
        months = synthetic(tmp, np.random.default_rng(3))
        ext = tmp / 'ext_cov.hdf5'
    HEAD = head_module()

    # test A: options off == HEAD
    for seed in (42, None):
        o = run(HEAD, tmp, months, 30, seed)
        n = run(NEW, tmp, months, 30, seed)
        n2 = run(NEW, tmp, months, 30, seed, cov_file=None, perturbation='full', centering=False)
        same = all(np.array_equal(np.asarray(o[k]), np.asarray(x[k])) for x in (n, n2) for k in ('ens', 'cov', 'unperturbation'))
        check('A  options off == HEAD (bitwise), seed %s' % seed, same)

    # test B: options on
    with h5py.File(ext, 'r') as f:
        te = list(f['time_epoch'][:].astype(str))
        E = f['data'][:]
    for ens in (30, 2000):
        t = run(NEW, tmp, months, ens, 42, cov_file=str(ext), perturbation='diagonal', centering=True)
        dev = t['ens'] - t['unperturbation'][:, None, :]                      # (epoch, member, unit)
        Rref = np.array([E[te.index(m)] for m in t['time']])
        check('B  ens %d: ensemble mean of the perturbations = 0' % ens, np.abs(dev.mean(1)).max() < 1e-9,
              'max |mean| %.2e mm' % np.abs(dev.mean(1)).max())
        check('B  ens %d: R passed to the filter = obs_cov_file' % ens, np.array_equal(np.array(t['cov']), Rref))
        ratio = dev.var(1, ddof=1) / np.einsum('kjj->kj', Rref)
        print('     variance / diag(R): median %.3f, 5-95 %% %.3f-%.3f, mean %.3f (ens %d, %d epochs x %d units)'
              % (np.median(ratio), np.percentile(ratio, 5), np.percentile(ratio, 95), ratio.mean(), ens, *ratio.shape))
        if ens == 2000:
            check('B  ens 2000: mean variance ratio within 0.97-1.03', 0.97 < ratio.mean() < 1.03, '%.4f' % ratio.mean())
        cc = np.array([np.corrcoef(dev[k].T)[np.triu_indices(dev.shape[2], 1)] for k in range(dev.shape[0])])
        print('     cross-unit correlation of the perturbations: median %.3f, max |r| %.3f (diagonal draws: ~0)'
              % (np.median(cc), np.abs(cc).max()))
    print('ALL PASSED' if not FAILED else 'FAILED: %s' % FAILED)
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
