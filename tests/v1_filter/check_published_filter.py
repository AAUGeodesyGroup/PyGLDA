"""Checks that EnKF_diagR (method.fusion_method) reproduces the filter of the published v1 regional runs.

test 1  EnKF_diagR.update == DataAssimilation_monthly_diag.update, bit for bit:
        (a) on synthetic arrays (19 units, full non-diagonal R, 30 members), against the class in
            src_DA/EnKF_fixed_time_old.py and against the update of the tag V1.0 (src_DA/data_assimilaton.py, from git);
        (b) optionally on a dump of a real analysis (PYGLDA_V1_INNOV_DUMP npz: y, ens_obs, obs_cov, ens_states,
            states_update, DM), given with --dump.
        Also: method.inflation other than 1.0 is refused.
test 2  windows of the flexible DA path for CSR mascons (obs.GRACE.kind = Mascon_monthly) between two dates: calendar
        months (first to last day), one analysis per month present in the CSR file. For 2002-04..2006-12 the expected
        result is 54 windows, missing 2002-06, 2002-07 and 2003-06.

    cd py-w3ra/tests/v1_filter
    python check_published_filter.py [--mascon-dir <folder of the CSR RL06.3 file>] [--dump <npz>]
Exit code 0 if all checks pass.
"""
import argparse
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src_DA.EnKF import EnKF, EnKF_diagR                                    # noqa: E402
from src_DA.EnKF_fixed_time_old import DataAssimilation_monthly_diag      # noqa: E402

FAILED = []


def check(name, ok, detail=''):
    print('%-4s %s %s' % ('OK' if ok else 'FAIL', name, detail))
    if not ok:
        FAILED.append(name)


def bare(cls, N, H=None, op=None):
    """filter object without model/obs set-up: only what update() uses"""
    f = object.__new__(cls)
    f.DA_setting = types.SimpleNamespace(basic=types.SimpleNamespace(ensemble=N))
    f._DM = op if op is not None else (lambda states: H @ states)
    f._inflation = 1.0
    return f


def v10_update_class():
    """DataAssimilation_monthly_diag.update as released in V1.0 (21 Jun 2024), from git"""
    src = subprocess.run(['git', '-C', str(REPO), 'show', 'V1.0:src_DA/data_assimilaton.py'], capture_output=True,
                         text=True, check=True).stdout
    i = src.index('class DataAssimilation_monthly_diag')
    j = src.index('\nclass ', i + 10)
    body = src[i:j].split('def update', 1)[1]
    code = 'import numpy as np\nclass V10:\n    def update' + body
    ns = {}
    exec(compile(code, 'V1.0:src_DA/data_assimilaton.py', 'exec'), ns)
    return ns['V10']


def test1_synthetic():
    rng = np.random.default_rng(20021231)
    n_state, n_obs, N = 400, 19, 30
    H = np.zeros((n_obs, n_state))
    for k in range(n_obs):                                   # basin-average operator over disjoint cell blocks
        H[k, k * 20:(k + 1) * 20] = 1.0 / 20
    X = rng.normal(100.0, 20.0, (n_state, N))
    L = rng.normal(0.0, 3.0, (n_obs, n_obs))
    R = L @ L.T + np.diag(rng.uniform(5.0, 50.0, n_obs))    # full, non-diagonal
    y = H @ X.mean(1) + rng.normal(0, 10, n_obs)
    Y = rng.multivariate_normal(y, R, size=N).T             # perturbed with the full R, not centred

    new = bare(EnKF_diagR, N, H).update(obs=Y, obs_cov=R, ens_states=X)
    old = bare(DataAssimilation_monthly_diag, N, H).update(obs=Y, obs_cov=R, ens_states=X)
    V10 = v10_update_class()
    v10 = bare(V10, N, H).update(obs=Y, obs_cov=R, ens_states=X)
    full = bare(EnKF, N, H).update(obs=Y, obs_cov=R, ens_states=X)
    check('1a EnKF_diagR == EnKF_fixed_time_old.DataAssimilation_monthly_diag (bitwise)', np.array_equal(new, old),
          'max |diff| %.3g' % np.abs(new - old).max())
    check('1a EnKF_diagR == V1.0 DataAssimilation_monthly_diag (bitwise)', np.array_equal(new, v10),
          'max |diff| %.3g' % np.abs(new - v10).max())
    check('1a full-R EnKF differs (R is non-diagonal, so the test can tell them apart)', not np.allclose(new, full),
          'max |diff| %.3g' % np.abs(new - full).max())
    try:
        bare(EnKF_diagR, N, H).configure_inflation_factor(1.1)
        check('1a inflation 1.1 refused', False)
    except ValueError:
        check('1a inflation 1.1 refused', True)
    f = object.__new__(EnKF_diagR)
    check('1a inflation 1.0 accepted', f.configure_inflation_factor(1.0) is f)


def test1_dump(fn):
    d = np.load(fn, allow_pickle=True)
    X, Y, R, DM = d['ens_states'], d['ens_obs'], np.atleast_2d(d['obs_cov']), d['DM']
    if DM.dtype == object:                                  # a pickled (sparse) design matrix
        DM = DM.item()
    N = X.shape[1]
    op = (lambda states: DM @ states)
    new = bare(EnKF_diagR, N, op=op).update(obs=Y, obs_cov=R, ens_states=X)
    old = bare(DataAssimilation_monthly_diag, N, op=op).update(obs=Y, obs_cov=R, ens_states=X)
    v10 = bare(v10_update_class(), N, op=op).update(obs=Y, obs_cov=R, ens_states=X)
    check('1b dump %s: EnKF_diagR == monthly_diag (bitwise)' % Path(fn).name, np.array_equal(new, old),
          'max |diff| %.3g' % np.abs(new - old).max())
    check('1b dump: EnKF_diagR == V1.0 (bitwise)', np.array_equal(new, v10))
    check('1b dump: equals the update saved by that run (%s filter)' % d['epoch'],
          np.array_equal(new, d['states_update']), '(expected only if the run used EnKF_diagR)')


def test2_windows(mascon_dir, begin='2002-04-01', end='2006-12-31'):
    from datetime import datetime
    import calendar
    from src_OBS.obs_auxiliary import aux_GRACE_mascon_monthly
    from src_GHM.GeoMathKit import GeoMathKit
    aux = aux_GRACE_mascon_monthly().setTimeReference(month_begin=begin[:7], month_end=end[:7], dir_in=mascon_dir)
    aux = aux.getTimeReference() if hasattr(aux, 'getTimeReference') else aux._TimeRef
    dur = aux['duration']
    months = [d[:7] for d in dur]
    allm = [m.strftime('%Y-%m') for m in GeoMathKit.monthListByMonth(begin=begin[:7], end=end[:7])]
    missing = [m for m in allm if m not in months]
    cal = all(d == '%s-01_%s-%02d' % (d[:7], d[:7], calendar.monthrange(int(d[:4]), int(d[5:7]))[1]) for d in dur)
    check('2  %d windows %s..%s' % (len(dur), months[0], months[-1]), len(dur) == 54)
    check('2  missing months %s' % missing, missing == ['2002-06', '2002-07', '2003-06'])
    check('2  every window = whole calendar month (first..last day)', cal)

    '''the filter's own schedule: analysis on the last day of each window, increment over all its days'''
    f = object.__new__(EnKF)
    f.DA_setting = types.SimpleNamespace(basic=types.SimpleNamespace(fromdate=begin, todate=end))
    info = f.helper_resolve_time(aux)['AssimilationInfo']
    ok = len(info) == 54
    for (epoch, days, _), d in zip(info, dur):
        a, b = d.split('_')
        ok &= (days[0].strftime('%Y-%m-%d') == a and days[-1].strftime('%Y-%m-%d') == b and
               len(days) == (datetime.strptime(b, '%Y-%m-%d') - datetime.strptime(a, '%Y-%m-%d')).days + 1)
    check('2  helper_resolve_time: 54 analyses, each over all days of its calendar month', bool(ok),
          '(first %s %s..%s)' % (info[0][0], info[0][1][0].date(), info[0][1][-1].date()))


def main():
    ap = argparse.ArgumentParser()
    root = os.environ.get('PYGLDA_V1_DATA', '')
    ap.add_argument('--mascon-dir', default=str(Path(root) / 'GRACE/SaGEA/signal_Mascon') if root else None)
    ap.add_argument('--dump', help='npz written with PYGLDA_V1_INNOV_DUMP')
    a = ap.parse_args()
    test1_synthetic()
    if a.dump:
        test1_dump(a.dump)
    if a.mascon_dir:
        test2_windows(a.mascon_dir)
    else:
        check('2  windows (no --mascon-dir and no PYGLDA_V1_DATA)', False)
    print('ALL PASSED' if not FAILED else 'FAILED: %s' % FAILED)
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
