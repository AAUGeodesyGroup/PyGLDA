"""Numbers and maps of the v1 Danube run (case Danube_v1_GMD) in the definitions of the PyGLDA v2 evaluation, so that
the real-v1 row can be put next to the v2 runs D11 / v1units / v1full.

Inputs: the cubes of collect_v1_gmd.py; the case's innovations.h5 (filter's own numbers per GDRB unit); the CSR RL06.3
mascon file of the v1 data root; and ONE read-only reference folder copied from v2 (--ref, default
<data_root>/v2_reference): basin_D11/Danube_res_0.5.h5, basin_GDRB/Danube_GDRB_res_0.5.h5, grace_D11/GRACE_Danube.h5 (GRACE
on the D11 sub-basins), grace_D11/Danube_cov.hdf5 (covariance of the paper run; optional: without it the sub-basin sigma
of series/GMD_D11R/windows.csv is used and the basin chi2 is not computed),
jpl/GRCTellus.JPL.200204_202508.GLO.RL06.3M.MSCNv04CRI.nc, series/<v2 case>/windows.csv (v2 rows for the JPL table).

Cell sets (0.5-deg masks): D11 = basin + 6 HydroBASINS sub-basins of v2; GDRB = v1's 19 units; GDRB union (370 cells).
Unit value = cos(lat)-weighted mean over its cells; D11 basin = area-weighted mean of the 6 sub-basins (areas of the
D11 obs file), as v2.

Definitions (as src_postprocessing/da_evaluation.py of v2, re-implemented here):
  window      the 54 analysis windows (calendar months 2002-04..2006-12 with CSR data); window mean of the daily
              members 1..30 (member 0 excluded); ensemble mean
  GRACE       anomalies on the OL mean: g - mean(g - OL)  (datum = OL ensemble mean over the 54 windows)
  RMSD, r     window means DA (or OL) vs GRACE; trend = linear fit vs the decimal year of the window centres
  increment   jump of DA - OL on the first day of a window (members), its ensemble mean `inc`; forecast fc = DA - inc
  chi2        d^2 / (sd_fc^2 + sigma^2), d = g - mean(fc), sd_fc = SD(fc) (ddof 1), sigma = GRACE error of the unit
  gain        sum(inc d) / sum(d^2)
  s_k         share of the linear trend of the window-mean DA - OL of each storage group in that of tws (state_trend)
  water added per calendar year: sum of the basin increments (net, added, removed) [mm and km3]
JPL table (as gmd_G11L0/independent/jpl_run.py): monthly means of the 54 months, each series minus its own mean;
  corr, RMSD, std ratio, annual-amplitude ratio, trend difference (LS bias + trend + annual + semi-annual,
  t = year + (month - 0.5)/12); JPL lwe x 10 -> mm at 0.5 deg, CSR 0.25 deg block mean to 0.5 deg.

    python evaluate_v1_gmd.py --eval <data_root>/w3ra/cases/Danube_v1_GMD/eval [--ref ...] [--chain-dir <chain logs>]
"""
import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

GROUPS = ['gw', 'soil', 'snow', 'surface', 'canopy', 'tws']
SK_GROUPS = ['gw', 'soil', 'snow', 'surface', 'canopy']
I0, J0 = 80, 378                                    # crop of the global 0.5-deg grid: lat 49.75.., lon 9.25..
CSR_NAME = 'CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc'
JPL_NAME = 'GRCTellus.JPL.200204_202508.GLO.RL06.3M.MSCNv04CRI.nc'
V2_CASES = {'v2 D11 (paper)': 'GMD_D11R', 'v2 v1units (onD11)': 'GMD_DA_v1units/onD11mask',
            'v2 v1full (onD11)': 'GMD_DA_v1full/onD11mask'}
GLAT = 89.75 - 0.5 * np.arange(360)
GLON = -179.75 + 0.5 * np.arange(720)


# ------------------------------------------------------------------------------------------------ helpers
def rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.nanmean(x ** 2)))


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def trend(t, x):
    return float(np.polyfit(t, x, 1)[0])


def decyear(d):
    y0 = dt.date(d.year, 1, 1)
    return d.year + (d - y0).days / (dt.date(d.year + 1, 1, 1) - y0).days


def harm_fit(t, x):
    """LS bias + trend + annual + semi-annual -> (trend, annual amplitude)"""
    A = np.column_stack([np.ones_like(t), t - t.mean(), np.cos(2 * np.pi * t), np.sin(2 * np.pi * t),
                         np.cos(4 * np.pi * t), np.sin(4 * np.pi * t)])
    c = np.linalg.lstsq(A, x, rcond=None)[0]
    return float(c[1]), float(np.hypot(c[2], c[3]))


def unit_weights(mask_file, names):
    """W (nunit, 16*41): cos(lat) weights of the unit cells inside the crop (normalised per unit), per mask name"""
    W = []
    with h5py.File(mask_file, 'r') as h:
        for n in names:
            m = h[n][:][I0:I0 + 16, J0:J0 + 41] > 0
            full = (h[n][:] > 0).sum()
            assert m.sum() == full, '%s: %d of %d cells outside the crop' % (n, full - m.sum(), full)
            w = (m * np.cos(np.deg2rad(GLAT[I0:I0 + 16]))[:, None]).ravel()
            W.append(w)
    return np.array(W)


def apply_w(W, x):
    """x (..., 656) with NaN for cells without model value -> (..., nunit), renormalised over valid cells"""
    ok = np.isfinite(x)
    num = np.where(ok, x, 0.0) @ W.T
    den = ok.astype(float) @ W.T
    return num / den


def gridded(fn, var, months, kind):
    """monthly 0.5-deg grids (len(months), 360, 720) north-up, lon -179.75..179.75, mm"""
    import netCDF4 as nc
    with nc.Dataset(fn) as d:
        t = d['time'][:]
        if kind == 'csr':
            t0 = dt.datetime.strptime(d.time_epoch.split('T')[0], '%Y-%m-%d')
        else:
            t0 = dt.datetime(2002, 1, 1)
        idx = {}
        for i, x in enumerate(t):
            dd = t0 + dt.timedelta(days=float(x))
            key = '%d-%02d' % (dd.year, dd.month)
            if kind == 'csr':
                idx[key] = i                                  # as src_OBS.obs_auxiliary.aux_GRACE_mascon_monthly
            else:
                idx.setdefault(key, i)                        # as jpl_run.py
        out = np.full((len(months), 360, 720), np.nan)
        for k, m in enumerate(months):
            if m not in idx:
                continue
            x = np.ma.filled(d[var][idx[m]], np.nan).astype(float) * 10.0
            if kind == 'csr':                                 # 0.25 deg, lat ascending, lon 0..360 -> 0.5 deg
                x = x.reshape(360, 2, 720, 2).mean(axis=(1, 3))
            out[k] = np.roll(x[::-1, :], 360, axis=1)
    return out


def jpl_metrics(prod, ref, t):
    a, b = prod - prod.mean(), ref - ref.mean()
    tp, ap = harm_fit(t, a)
    tr, ar = harm_fit(t, b)
    return dict(corr=corr(a, b), rmsd_mm=rms(a - b), std_ratio=float(a.std() / b.std()),
                annual_amp_ratio=ap / ar, trend_diff_mm_yr=tp - tr)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    root = os.environ.get('PYGLDA_V1_DATA', '/work/data_for_w3')
    ap.add_argument('--eval', required=True, help='folder with cubes/ (collect_v1_gmd.py); results are written here')
    ap.add_argument('--ref', default=str(Path(root) / 'v2_reference'))
    ap.add_argument('--csr', default=str(Path(root) / 'GRACE/SaGEA/signal_Mascon' / CSR_NAME))
    ap.add_argument('--innovations', default=str(Path(root) / 'w3ra/cases/Danube_v1_GMD/DA/innovations.h5'))
    ap.add_argument('--chain-dir', help='logs of run_chain.sh (stage_times.csv, memory.csv)')
    ap.add_argument('--case', default='Danube_v1_GMD')
    ap.add_argument('--members', type=int, default=30, help='members 1..n (default 30)')
    ap.add_argument('--filter-units', default='GDRB', choices=['GDRB', 'D11'],
                    help='units the run assimilated (innovations.h5): GDRB (19) or D11 (6 sub-basins)')
    ap.add_argument('--own-cov', help="the run's own unit covariance (default <data_root>/w3ra/units/<units>/grace/"
                                      "CSR_mascon/<units>_cov.hdf5)")
    a = ap.parse_args()
    E, REF = Path(a.eval), Path(a.ref)
    (E / 'maps').mkdir(parents=True, exist_ok=True)
    R = dict(case=a.case, created=dt.datetime.now().isoformat(timespec='seconds'), checks={})
    cs = Path(a.chain_dir) / 'code_state.json' if a.chain_dir else None
    R['code_state'] = json.load(open(cs)) if cs and cs.exists() else None
    sc = Path(a.chain_dir) / 'spinup_check.json' if a.chain_dir else None
    R['spinup_check'] = json.load(open(sc)) if sc and sc.exists() else None

    # ---------------- windows: v1's own analyses (innovations.h5) = v2's 54 D11 windows
    with h5py.File(a.innovations, 'r') as f:
        grp = sorted(f.keys(), key=lambda k: f[k].attrs['start'])
        durs = [(dt.date.fromisoformat(f[k].attrs['start']), dt.date.fromisoformat(f[k].attrs['end'])) for k in grp]
        INN = {k: {v: f[k][v][:] for v in f[k]} for k in grp}
    with h5py.File(REF / 'grace_D11/GRACE_Danube.h5', 'r') as g:
        GR11 = {u: g['original/basin_%d' % u][:] for u in range(7)}
        n_gr = g['original/basin_0'].shape[0]
    months = ['%d-%02d' % (d0.year, d0.month) for d0, _ in durs]
    R['checks']['windows'] = dict(n=len(durs), first=str(durs[0][0]), last=str(durs[-1][1]),
                                  equal_to_v2_grace_windows=(len(durs) == n_gr == 54))
    assert len(durs) == 54 and n_gr == 54, (len(durs), n_gr)
    wf = REF / 'd11_weights.txt'                             # basin = weighted mean of the 6 sub-basins (v2 weights)
    w11 = (np.loadtxt(wf) if wf.exists() else np.array([0.1586, 0.162, 0.1202, 0.191, 0.1632, 0.205])).ravel()
    w11 = w11 / w11.sum()
    # GRACE error of the D11 units: the full covariance of the paper run (GRACE/output/Danube_cov.hdf5 of v2, 29 Oct) if it
    # was copied; else the sub-basin sigma of the paper run from GMD_D11R/windows.csv (diagonal only: no basin sigma)
    cf = REF / 'grace_D11' / 'Danube_cov.hdf5'
    if cf.exists():
        with h5py.File(cf, 'r') as h:
            te = [x.decode()[:7] if isinstance(x, bytes) else str(x)[:7] for x in h['time_epoch'][:]]
            cov11 = h['data'][:][[te.index(m) for m in months]]
        sig11 = {0: np.sqrt(np.einsum('i,kij,j->k', w11, cov11, w11))}
        sig11.update({u: np.sqrt(cov11[:, u - 1, u - 1]) for u in range(1, 7)})
        R['d11_sigma_source'] = 'grace_D11/Danube_cov.hdf5 (paper run covariance)'
    else:
        import csv
        rows = {(r_['window'], r_['unit']): r_ for r_ in csv.DictReader(open(REF / 'series/GMD_D11R/windows.csv'))}
        sig11 = {0: np.full(54, np.nan)}
        sig11.update({u: np.array([float(rows[(m, 'sub_basin_%d' % u)]['sigma']) for m in months]) for u in range(1, 7)})
        R['d11_sigma_source'] = 'series/GMD_D11R/windows.csv sigma (paper run, sub-basins only; basin chi2 not available)'
    if (REF / 'grace_D11' / 'Danube_cov.hdf5').exists() and (REF / 'series/GMD_D11R/windows.csv').exists():
        import csv
        rows = {(r_['window'], r_['unit']): r_ for r_ in csv.DictReader(open(REF / 'series/GMD_D11R/windows.csv'))}
        ps = np.array([[float(rows[(m, 'sub_basin_%d' % u)]['sigma']) for u in range(1, 7)] for m in months])
        R['checks']['sigma_cov_vs_paper_windows_csv_max_mm'] = float(np.abs(np.column_stack([sig11[u] for u in range(1, 7)]) - ps).max())
    R['d11_area_weights'] = [round(float(x), 4) for x in w11]

    # ---------------- cubes -> daily member series per unit and group
    gz = np.load(E / 'cubes/grid.npz')
    days = [dt.date.fromisoformat(s) for s in gz['days']]
    nday = len(days)
    W11 = unit_weights(REF / 'basin_D11/Danube_res_0.5.h5', ['sub_basin_%d' % k for k in range(1, 7)] + ['basin'])
    gd = REF / 'basin_GDRB/Danube_GDRB_res_0.5.h5'
    WG = unit_weights(gd, ['sub_basin_%d' % k for k in range(1, 20)] + ['basin'])
    cellmask = gz['n01'] > 0
    R['checks']['d11_cells_without_model'] = int(((W11[-1].reshape(16, 41) > 0) & ~cellmask).sum())
    R['checks']['gdrb_cells_without_model'] = int(((WG[-1].reshape(16, 41) > 0) & ~cellmask).sum())
    sets = {'D11': W11, 'GDRB': WG}
    MASKS = {'D11': REF / 'basin_D11/Danube_res_0.5.h5', 'GDRB': gd}
    gc = REF / 'basin_GDRBc/Danube_GDRBc_res_0.5.h5'          # v2's like-for-like set: GDRB minus 4 cells (366 cells)
    if gc.exists():
        sets['GDRBc'] = unit_weights(gc, ['sub_basin_%d' % k for k in range(1, 20)] + ['basin'])
        MASKS['GDRBc'] = gc
        R['checks']['gdrbc_cells_without_model'] = int(((sets['GDRBc'][-1].reshape(16, 41) > 0) & ~cellmask).sum())
    S = {st: {s: [] for s in sets} for st in ('OL', 'DA')}            # (nmem, nday, ngroup, nunit)
    MON = {st: [] for st in ('OL', 'DA')}                               # monthly member grids (nmem, 60, 6, 16, 41)
    mkeys = sorted({(d.year, d.month) for d in days})
    for st in ('OL', 'DA'):
        for k in range(1, a.members + 1):
            c = np.load(E / 'cubes' / ('%s_%02d.npy' % (st, k))).astype(float).reshape(nday, 6, 656)
            for s, W in sets.items():
                S[st][s].append(apply_w(W, c))
            ym = np.array([(d.year, d.month) for d in days])
            MON[st].append(np.array([np.nanmean(c[(ym[:, 0] == y) & (ym[:, 1] == m)], axis=0) for y, m in mkeys]))
        for s in sets:
            S[st][s] = np.array(S[st][s])
        MON[st] = np.array(MON[st]).reshape(a.members, len(mkeys), 6, 16, 41)
    # D11 basin = area-weighted mean of the 6 sub-basins (v2); the 'basin' mask row is kept as a check
    for st in ('OL', 'DA'):
        x = S[st]['D11']
        S[st]['D11'] = np.concatenate([np.einsum('mdgu,u->mdg', x[..., :6], w11)[..., None], x[..., :6]], axis=-1)
        R['checks'].setdefault('d11_basin_weighted_vs_cellmean_max_mm', 0.0)
        R['checks']['d11_basin_weighted_vs_cellmean_max_mm'] = max(
            R['checks']['d11_basin_weighted_vs_cellmean_max_mm'],
            float(np.nanmax(np.abs(S[st]['D11'][..., 0] - x[..., 6]))))
        for s in [s for s in sets if s != 'D11']:          # order: union, unit 1..19
            y = S[st][s]
            S[st][s] = np.concatenate([y[..., 19:20], y[..., :19]], axis=-1)
    U = {'D11': ['basin'] + ['sub_basin_%d' % k for k in range(1, 7)],
         'GDRB': ['union'] + ['unit_%d' % k for k in range(1, 20)], 'GDRBc': ['union'] + ['unit_%d' % k for k in range(1, 20)]}

    # ---------------- GRACE per set: D11 as v2 (v2's series + D11 covariance); GDRB from the CSR file + filter's R
    csr = gridded(a.csr, 'lwe_thickness', months, 'csr')[:, I0:I0 + 16, J0:J0 + 41].reshape(54, 656)
    jpl = gridded(REF / 'jpl' / JPL_NAME, 'lwe_thickness', months, 'jpl')[:, I0:I0 + 16, J0:J0 + 41].reshape(54, 656)
    csr11 = apply_w(W11, csr)
    csr11 = np.column_stack([csr11[:, :6] @ w11, csr11[:, :6]])
    g11 = np.column_stack([GR11[u] for u in range(7)])
    R['checks']['csr_from_file_vs_v2_grace_D11'] = {
        u: dict(corr=corr(csr11[:, j] - csr11[:, j].mean(), g11[:, j] - g11[:, j].mean()),
                rms_diff_mm=rms((csr11[:, j] - csr11[:, j].mean()) - (g11[:, j] - g11[:, j].mean())))
        for j, u in enumerate(U['D11'])}
    csrG = apply_w(WG, csr)
    csrG = np.column_stack([csrG[:, 19], csrG[:, :19]])
    rdiag = np.array([INN[k]['R_diag'] for k in grp])                 # (54, nunit) filter's R of the assimilated units
    FU = a.filter_units
    R['filter_units'] = FU
    sigG = np.sqrt(rdiag) if FU == 'GDRB' else np.full((54, 19), np.nan)   # GDRB sets: sigma only if GDRB was assimilated
    GRACE = {'D11': (g11, np.column_stack([sig11[u] for u in range(7)])),
             'GDRB': (csrG, np.column_stack([np.full(54, np.nan), sigG]))}
    own11 = None
    if FU == 'D11':                     # the run's own R on the D11 units (v1 procedure: DDK3 samples -> 6 x 6 per month)
        oc = Path(a.own_cov or Path(root) / 'w3ra/units/D11/grace/CSR_mascon/D11_cov.hdf5')
        with h5py.File(oc, 'r') as h:
            te = [x.decode()[:7] if isinstance(x, bytes) else str(x)[:7] for x in h['time_epoch'][:]]
            C = h['data'][:][[te.index(m) for m in months]]
        own11 = np.column_stack([np.sqrt(np.einsum('i,kij,j->k', w11, C, w11))] + [np.sqrt(C[:, u, u]) for u in range(6)])
        R['own_cov_file'] = str(oc)
        R['checks']['own_R_diag_vs_innovations_R_diag_max'] = float(np.abs(np.einsum('kjj->kj', C) - rdiag).max())
        if (REF / 'grace_D11' / 'Danube_cov.hdf5').exists():          # v1's R vs the paper covariance (item 4)
            with h5py.File(REF / 'grace_D11' / 'Danube_cov.hdf5', 'r') as h:
                te = [x.decode()[:7] if isinstance(x, bytes) else str(x)[:7] for x in h['time_epoch'][:]]
                P = h['data'][:][[te.index(m) for m in months]]
            so, sp = np.sqrt(np.einsum('kjj->kj', C)), np.sqrt(np.einsum('kjj->kj', P))
            co = C / (so[:, :, None] * so[:, None, :])
            cp = P / (sp[:, :, None] * sp[:, None, :])
            iu = np.triu_indices(6, 1)
            R['R_vs_paper_cov'] = dict(
                sigma_median_mm={'sub_basin_%d' % (u + 1): dict(v1=float(np.median(so[:, u])), paper=float(np.median(sp[:, u])),
                                                                 ratio_median=float(np.median(so[:, u] / sp[:, u])))
                                 for u in range(6)},
                sigma_basin_median_mm=dict(v1=float(np.median(own11[:, 0])), paper=float(np.median(sig11[0]))),
                corr_offdiag_median=dict(v1=float(np.median(co[:, iu[0], iu[1]])), paper=float(np.median(cp[:, iu[0], iu[1]]))),
                corr_offdiag_max_abs_diff=float(np.abs(co[:, iu[0], iu[1]] - cp[:, iu[0], iu[1]]).max()),
                corr_offdiag_median_abs_diff=float(np.median(np.abs(co[:, iu[0], iu[1]] - cp[:, iu[0], iu[1]]))),
                corr_per_pair_median={'%d-%d' % (i + 1, j + 1): dict(v1=float(np.median(co[:, i, j])), paper=float(np.median(cp[:, i, j])))
                                      for i, j in zip(*iu)})
    if 'GDRBc' in sets:                     # sigma: the filter's R of the (full) GDRB units, see R['sigma_note']
        cg = apply_w(sets['GDRBc'], csr)
        GRACE['GDRBc'] = (np.column_stack([cg[:, 19], cg[:, :19]]), np.column_stack([np.full(54, np.nan), sigG]))
        R['sigma_note'] = ('GDRB and GDRBc units: sigma = sqrt(R_diag) of the run (v1 GDRB units at 0.1 deg); for GDRBc units '
                           '1, 9, 14, 15 (one 0.5-deg cell less) this is an approximation; unions: no sigma (no chi2)')

    # ---------------- window statistics (v2 definitions)
    d0 = days[0]
    win = [((a_ - d0).days, (b_ - d0).days) for a_, b_ in durs]
    assert all(i0 >= 1 for i0, _ in win)
    tdec = np.array([decyear(a_ + (b_ - a_) / 2) for a_, b_ in durs])
    out, wrows, frows = {}, [], []
    for s in sets:
        out[s] = {}
        g_all, sig_all = GRACE[s]
        for j, u in enumerate(U[s]):
            ol_d, da_d = S['OL'][s][:, :, 5, j], S['DA'][s][:, :, 5, j]
            ol = np.array([ol_d[:, i0:i1 + 1].mean(1) for i0, i1 in win]).T
            da = np.array([da_d[:, i0:i1 + 1].mean(1) for i0, i1 in win]).T
            g = g_all[:, j] - np.mean(g_all[:, j] - ol.mean(0))
            inc = np.array([(da_d[:, i0] - da_d[:, i0 - 1]) - (ol_d[:, i0] - ol_d[:, i0 - 1]) for i0, _ in win]).T
            fc = da - inc
            d = g - fc.mean(0)
            sdf = fc.std(0, ddof=1)
            sig = sig_all[:, j]
            chi2 = d ** 2 / (sdf ** 2 + sig ** 2)
            r = dict(rmsd_OL=rms(ol.mean(0) - g), rmsd_DA=rms(da.mean(0) - g), r_OL=corr(ol.mean(0), g),
                     r_DA=corr(da.mean(0), g), trend_GRACE=trend(tdec, g), trend_OL=trend(tdec, ol.mean(0)),
                     trend_DA=trend(tdec, da.mean(0)), gain=float(np.sum(inc.mean(0) * d) / np.sum(d * d)),
                     chi2_median=float(np.nanmedian(chi2)) if np.isfinite(sig).any() else None,
                     chi2_mean=float(np.nanmean(chi2)) if np.isfinite(sig).any() else None,
                     innovation_rms=rms(d), spread_fc_median=float(np.median(sdf)))
            # storage split (state_trend shares) and increments per group
            st_tr = {}
            for gi, gname in enumerate(GROUPS):
                corr_g = np.array([(S['DA'][s][:, i0:i1 + 1, gi, j] - S['OL'][s][:, i0:i1 + 1, gi, j]).mean()
                                   for i0, i1 in win])
                st_tr[gname] = trend(tdec, corr_g)
            r['state_trend'] = st_tr
            r['s_k'] = {gname: st_tr[gname] / st_tr['tws'] for gname in SK_GROUPS}
            cum = np.cumsum(inc.mean(0))
            r['tws_inc_rate'] = trend(tdec, cum)
            if s == 'D11' and own11 is not None:                       # chi2 with the run's own R
                c2 = d ** 2 / (sdf ** 2 + own11[:, j] ** 2)
                r['chi2_median_ownR'], r['chi2_mean_ownR'] = float(np.median(c2)), float(np.mean(c2))
            if s == 'D11' and u == 'basin':                            # basin-mean methods
                gw = g11[:, 1:7] @ w11                                  # GRACE basin = weighted mean of the 6 sub-basins
                gw = gw - np.mean(gw - ol.mean(0))
                r['basin_method'] = ('model basin = area-weighted mean of the 6 sub-basins (weights = cos-lat cell areas '
                                     'of the sub-basin masks = cos-lat mean over the 376 cells); GRACE basin = v2 '
                                     'GRACE_Danube.h5 original/basin_0')
                r['alt_grace_weighted_subbasins'] = dict(rmsd_OL=rms(ol.mean(0) - gw), rmsd_DA=rms(da.mean(0) - gw),
                                                        r_DA=corr(da.mean(0), gw), trend_GRACE=trend(tdec, gw))
            out[s][u] = r
            for n_ in range(54):
                wrows.append([s, months[n_], u, ol.mean(0)[n_], da.mean(0)[n_], g[n_], sig[n_], ol.std(0, ddof=1)[n_],
                              da.std(0, ddof=1)[n_], inc.mean(0)[n_], d[n_], sdf[n_], chi2[n_]])
            if u in ('basin', 'union'):
                with h5py.File(MASKS[s], 'r') as h:
                    bm = h['basin'][:] > 0
                cell_km2 = (6371.0088 ** 2 * np.deg2rad(0.5) * (np.sin(np.deg2rad(GLAT + 0.25)) -
                                                                np.sin(np.deg2rad(GLAT - 0.25))))
                area_km2 = float((bm * cell_km2[:, None]).sum())
                yrs = {}
                for n_, (a_, _) in enumerate(durs):
                    y = yrs.setdefault(a_.year, dict(net_mm=0.0, added_mm=0.0, removed_mm=0.0))
                    x = float(inc.mean(0)[n_])
                    y['net_mm'] += x
                    y['added_mm' if x > 0 else 'removed_mm'] += x
                for y in yrs.values():
                    y.update({k.replace('_mm', '_km3'): v * area_km2 * 1e-6 for k, v in list(y.items())})
                wa = dict(area_km2=area_km2, per_year=yrs, n_windows=len(durs),
                          net_total_mm=float(inc.mean(0).sum()),
                          net_mean_per_calendar_year_mm=float(np.mean([v['net_mm'] for v in yrs.values()])),
                          net_per_year_over_57_months_mm=float(inc.mean(0).sum() / (57 / 12)),
                          trend_of_cumulated_jumps_mm_yr=r['tws_inc_rate'],
                          state_trend_tws_mm_yr=r['state_trend']['tws'],
                          definition='increment of a window = ensemble mean (members 1..30) of the jump of DA - OL on the '
                                     'first day of the window: (DA[d0] - DA[d0-1]) - (OL[d0] - OL[d0-1]); unit value = '
                                     'cos-lat (D11 basin: sub-basin weighted) mean over the cells; per year = sum of the '
                                     'increments of the windows starting in that calendar year (2002: Apr-Dec, 7 windows); '
                                     'trend = linear trend of the cumulated increments vs the window centres (v2 inc_trend / '
                                     'tws_inc_rate)')
                R.setdefault('water_added', {})[s] = wa
                if s == 'D11':
                    R['water_added_D11_basin'] = wa
    R['metrics'] = out

    # ---------------- filter's own numbers on the GDRB units (innovations.h5)
    y = np.array([INN[k]['y'] for k in grp]); hx = np.array([INN[k]['hx_mean'] for k in grp])
    hv = np.array([INN[k]['hx_var'] for k in grp]); hxa = np.array([INN[k]['hxa_mean'] for k in grp])
    dd = y - hx
    chi = dd ** 2 / (hv + rdiag)
    R['filter_own_GDRB'] = dict(chi2_median_all=float(np.median(chi)),
                                chi2_median_of_unit_medians=float(np.median(np.median(chi, 0))),
                                gain_all=float(np.sum((hxa - hx) * dd) / np.sum(dd * dd)),
                                inc_by_store_mean_mm={v[4:]: float(np.mean([INN[k][v] for k in grp]))
                                                      for v in INN[grp[0]] if v.startswith('inc_')})

    # ---------------- JPL table (monthly means of the 54 months; v1 sets and the v2 rows on D11)
    tm = np.array([int(m[:4]) + (int(m[5:]) - 0.5) / 12 for m in months])
    mi = [mkeys.index((int(m[:4]), int(m[5:]))) for m in months]
    jrows = []
    jsets = {'D11': (W11, True), 'GDRB': (WG, False)}
    if 'GDRBc' in sets:
        jsets['GDRBc'] = (sets['GDRBc'], False)
    for s, (W, is11) in jsets.items():
        jj = apply_w(W, jpl)
        jj = np.column_stack([jj[:, :6] @ w11, jj[:, :6]]) if is11 else np.column_stack([jj[:, 19], jj[:, :19]])
        cc = csr11 if is11 else GRACE[s][0]
        for j, u in enumerate(U[s]):
            if not is11 and j > 0:
                continue                                     # GDRB: union only in the table (units in results json)
            for st in ('OL', 'DA'):
                x = S[st][s][:, :, 5, j].mean(0)
                mon = np.array([x[[n for n, d in enumerate(days) if (d.year, d.month) == mkeys[q]]].mean() for q in mi])
                jrows.append(dict(set=s, unit=u, product='real v1 %s' % st, **jpl_metrics(mon, jj[:, j], tm)))
            jrows.append(dict(set=s, unit=u, product='CSR', **jpl_metrics(cc[:, j], jj[:, j], tm)))
            if is11:
                for lab, case in V2_CASES.items():
                    fn = REF / 'series' / case / 'windows.csv'
                    if not fn.exists():
                        continue
                    import csv
                    rows = {(r_['window'], r_['unit']): r_ for r_ in csv.DictReader(open(fn))}
                    if all((m, u) in rows for m in months):
                        x = np.array([float(rows[(m, u)]['DA']) for m in months])
                        jrows.append(dict(set=s, unit=u, product=lab + ' DA', **jpl_metrics(x, jj[:, j], tm)))
    R['jpl'] = jrows

    # ---------------- run cost from the chain logs
    if a.chain_dir and (Path(a.chain_dir) / 'stage_times.csv').exists():
        import csv
        st_t = {r_['stage']: float(r_['seconds']) for r_ in csv.DictReader(open(Path(a.chain_dir) / 'stage_times.csv'))}
        ndays = dict(spinup=(dt.date(2001, 12, 31) - dt.date(1994, 1, 1)).days + 1, ol=nday,
                     da=(dt.date(2006, 12, 31) - dt.date(2002, 4, 1)).days + 1)
        R['cost'] = dict(stage_seconds=st_t, seconds_per_model_day={k: st_t[k] / v for k, v in ndays.items() if k in st_t})
        if (Path(a.chain_dir) / 'memory.csv').exists():
            mm = [r_ for r_ in csv.DictReader(open(Path(a.chain_dir) / 'memory.csv'))]
            R['cost']['peak_rss_GB'] = max(float(r_['rss_GB']) for r_ in mm)
            R['cost']['peak_rss_GB_by_stage'] = {}
            for r_ in mm:
                k = r_['stage']
                R['cost']['peak_rss_GB_by_stage'][k] = max(R['cost']['peak_rss_GB_by_stage'].get(k, 0),
                                                           float(r_['rss_GB']))

    # ---------------- maps (layout of v2 gmd_sens/maps/<case>_maps.nc) and monthly grids
    write_maps(E, a.case, MON, mkeys, months, win, durs, tdec, cellmask, days, a.members, R['code_state'])

    # ---------------- outputs
    import csv
    with open(E / 'windows.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['set', 'window', 'unit', 'OL', 'DA', 'GRACE', 'sigma', 'OL_spread', 'DA_spread', 'inc', 'innovation',
                    'spread_fc', 'chi2'])
        for r_ in wrows:
            w.writerow([r_[0], r_[1], r_[2]] + ['%.4f' % x if np.isfinite(x) else '' for x in r_[3:]])
    with open(E / 'series_daily.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['date', 'stage', 'group', 'unit', 'ens_mean', 'ens_std'])
        for st in ('OL', 'DA'):
            x = S[st]['D11']
            for gi, gname in enumerate(GROUPS):
                for j, u in enumerate(U['D11']):
                    m_, s_ = x[:, :, gi, j].mean(0), x[:, :, gi, j].std(0, ddof=1)
                    for n_, d in enumerate(days):
                        w.writerow([d.isoformat(), st, gname, u, '%.3f' % m_[n_], '%.3f' % s_[n_]])
    with open(E / 'jpl_table.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(jrows[0].keys()))
        w.writeheader()
        w.writerows(jrows)
    json.dump(R, open(E / 'results_v1_gmd.json', 'w'), indent=1, default=float)
    write_block(E, R)
    print('written:', E)


def write_maps(E, case, MON, mkeys, months, win, durs, tdec, cellmask, days, nmem=30, code=None):
    import xarray as xr
    tm = np.array([y + (m - 0.5) / 12 for y, m in mkeys])
    gm = [mkeys.index((int(m[:4]), int(m[5:]))) for m in months]           # GRACE months in the 60
    t = tm[gm]
    mean = {st: np.nanmean(MON[st], axis=0) for st in MON}                  # (60, 6, 16, 41)
    V, attrs = {}, {}

    def fit(cube):                                                           # cube (54, 16, 41) -> trend, amp, trendlin
        tr, am, tl = (np.full((16, 41), np.nan) for _ in range(3))
        for i in range(16):
            for j in range(41):
                x = cube[:, i, j]
                if np.isfinite(x).all():
                    tr[i, j], am[i, j] = harm_fit(t, x)
                    tl[i, j] = np.polyfit(t, x, 1)[0]
        return tr, am, tl

    gi = {g: n for n, g in enumerate(['gw', 'soil', 'snow', 'surface', 'canopy', 'tws'])}
    for st in ('DA', 'OL'):
        tr, am, tl = fit(mean[st][gm, gi['tws']])
        V['tws_trend_' + st], V['tws_amp_' + st], V['tws_trendlin_' + st] = tr, am, tl
        V['sd_tws_' + st] = np.nanmean(np.nanstd(MON[st][:, gm, gi['tws']], axis=0, ddof=1), axis=0)
    diff = mean['DA'] - mean['OL']
    V['tws_corr_trend'] = fit(diff[gm, gi['tws']])[2]
    # increments per cell need the jump on the first window day: from the daily cubes
    inc = {g: np.zeros((54, 16, 41)) for g in gi}
    for k in range(1, nmem + 1):
        da = np.load(E / 'cubes' / ('DA_%02d.npy' % k), mmap_mode='r')
        ol = np.load(E / 'cubes' / ('OL_%02d.npy' % k), mmap_mode='r')
        for n_, (i0, _) in enumerate(win):
            jump = (da[i0].astype(float) - da[i0 - 1]) - (ol[i0].astype(float) - ol[i0 - 1])
            for g, q in gi.items():
                inc[g][n_] += jump[q] / nmem
    for g, q in gi.items():
        cum = np.cumsum(inc[g], axis=0)
        rate = np.full((16, 41), np.nan)
        for i in range(16):
            for j in range(41):
                if np.isfinite(cum[:, i, j]).all():
                    rate[i, j] = np.polyfit(tdec, cum[:, i, j], 1)[0]
        if g == 'tws':
            V['tws_inc_rate'], V['tws_inc_mean'] = rate, np.mean(inc[g], axis=0)
        else:
            tr, am, tl = fit(diff[gm, q])
            V['d%s_trend' % g], V['d%s_amp' % g], V['d%s_trendlin' % g], V['d%s_inc_rate' % g] = tr, am, tl, rate
    units = {k: 'mm/yr' for k in V}
    units.update({k: 'mm' for k in V if '_amp' in k or k.startswith('sd_') or k == 'tws_inc_mean'})
    coords = dict(lat=('lat', 49.75 - 0.5 * np.arange(16)), lon=('lon', 9.25 + 0.5 * np.arange(41)))
    ds = xr.Dataset({k: (('lat', 'lon'), np.where(cellmask, v, np.nan).astype(np.float32), {'units': units[k]})
                     for k, v in V.items()}, coords=coords)
    ds['cell_mask'] = (('lat', 'lon'), cellmask.astype(np.int8))
    ds.attrs = dict(case=case, model='W3RA (PyGLDA v1), 0.1 deg, mean to 0.5 deg cells (cos lat)',
                    region='Danube crop of v2 D11 (0.5 deg); cells = 0.5-deg cells with model cells',
                    period='2002-01..2006-12', grace_months=54, members='1..%d (member 0 excluded)' % nmem,
                    groups='gw = Sg; soil = S0+Ss+Sd; snow = FreeWater+DrySnow; surface = Sr; canopy = 4 Mleaf; tws = sum',
                    definitions='as v2 gmd_sens/maps (R465): fit = LS bias+trend+annual+semi-annual on the monthly '
                                'ensemble means of the 54 GRACE months, t = year + (month - 0.5)/12; *_trendlin = linear '
                                'only; d<g>_* = DA - OL of group g; *_inc_rate = trend of the cumulated window '
                                'increments (jump of DA - OL on the first window day, ensemble mean); tws_inc_mean = '
                                'mean window increment [mm]; tws_corr_trend = linear trend of monthly DA - OL tws; '
                                'sd_tws_* = ensemble SD (ddof 1) of the monthly tws, mean over the GRACE months. '
                                'Extra group canopy (W3RA Mleaf), not in v2.',
                    created=dt.datetime.now().isoformat(timespec='seconds'),
                    v1_commit=str((code or {}).get('head')), v1_diff_md5=str((code or {}).get('diff_md5')),
                    v1_code_note=str((code or {}).get('note')))
    ds.to_netcdf(E / 'maps' / ('%s_maps.nc' % case))
    # monthly grids: ensemble means, anomalies relative to the OL ensemble mean over the 54 GRACE months (v2 datum)
    datum = np.nanmean(mean['OL'][gm], axis=0)                                # (6, 16, 41)
    tt = np.array(['%d-%02d-15' % k for k in mkeys], dtype='datetime64[ns]')
    mv = {}
    for st in ('DA', 'OL'):
        for g, q in gi.items():
            mv['%s_%s' % (g, st)] = (('time', 'lat', 'lon'), np.where(cellmask, mean[st][:, q] - datum[q], np.nan)
                                     .astype(np.float32), {'units': 'mm'})
        mv['sd_tws_%s' % st] = (('time', 'lat', 'lon'), np.where(cellmask, np.nanstd(MON[st][:, :, gi['tws']], axis=0,
                                                                                     ddof=1), np.nan).astype(np.float32),
                                {'units': 'mm'})
    dm = xr.Dataset(mv, coords=dict(time=tt, **coords))
    dm['grace_month'] = ('time', np.isin(np.arange(len(mkeys)), gm).astype(np.int8))
    dm.attrs = dict(case=case, v1_commit=ds.attrs['v1_commit'], v1_diff_md5=ds.attrs['v1_diff_md5'], definitions='monthly ensemble means (members 1..30) of the storage groups; anomalies '
                                           'relative to the OL ensemble mean over the 54 GRACE months (per cell and '
                                           'group); sd_tws_* = ensemble SD of monthly tws', groups=ds.attrs['groups'])
    dm.to_netcdf(E / 'maps' / ('%s_monthly.nc' % case))


def write_block(E, R):
    m = R['metrics']['D11']
    b = m['basin']
    sub = [m['sub_basin_%d' % k]['rmsd_DA'] for k in range(1, 7)]
    sk = b['s_k']
    L = ['# Numbers block %s (real PyGLDA v1, W3RA; v2 evaluation definitions)' % R['case'], '',
         '## Row for the v1-vs-v2 table (D11 mask, 6 sub-basins)', '',
         '| Case | Basin RMSD to GRACE (mm) | Sub-basin RMSD (mm) | Trend DA (GRACE / OL) | chi2 median | gain | '
         's_k gw / soil / snow / surface (/ canopy) |', '|---|---|---|---|---|---|---|',
         '| real v1 on W3RA | %.2f (OL %.2f) | %.1f-%.1f | %.2f (%.2f / %.2f) | %s | %.3f | %.2f / %.2f / %.2f / %.2f (/ %.2f) |'
         % (b['rmsd_DA'], b['rmsd_OL'], min(sub), max(sub), b['trend_DA'], b['trend_GRACE'], b['trend_OL'],
            ('%.3f' % b['chi2_median'] if b['chi2_median'] is not None else 'n/a (paper cov missing)') +
            (' (own R %.3f)' % b['chi2_median_ownR'] if 'chi2_median_ownR' in b else ''), b['gain'],
            sk['gw'], sk['soil'], sk['snow'], sk['surface'], sk['canopy']), '',
         'GRACE error of the D11 units: %s' % R.get('d11_sigma_source'), '',
         '## All units', '', '| set | unit | RMSD OL | RMSD DA | r OL | r DA | trend GRACE | trend OL | trend DA | chi2 med | gain |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for s, us in R['metrics'].items():
        for u, r in us.items():
            L.append('| %s | %s | %.2f | %.2f | %.3f | %.3f | %.2f | %.2f | %.2f | %s | %.3f |' % (
                s, u, r['rmsd_OL'], r['rmsd_DA'], r['r_OL'], r['r_DA'], r['trend_GRACE'], r['trend_OL'], r['trend_DA'],
                '%.3f' % r['chi2_median'] if r['chi2_median'] is not None and np.isfinite(r['chi2_median']) else '-',
                r['gain']))
    if 'alt_grace_weighted_subbasins' in b:
        L += ['', 'Basin-mean method: %s.' % b['basin_method'],
              'With the GRACE basin as the weighted mean of the 6 sub-basins instead: %s' % json.dumps(
                  {k: round(v, 3) for k, v in b['alt_grace_weighted_subbasins'].items()})]
    if 'chi2_median_ownR' in b:
        L += ['', 'chi2 median with the run\'s own R: basin %.3f; sub-basins %s' % (b['chi2_median_ownR'], ', '.join(
            '%.2f' % m['sub_basin_%d' % k]['chi2_median_ownR'] for k in range(1, 7)))]
    if 'R_vs_paper_cov' in R:
        L += ['', '## v1 R vs the paper covariance (D11 units)', '', '```', json.dumps(R['R_vs_paper_cov'], indent=1), '```']
    L += ['', '## Filter numbers of the run itself (%s units, innovations.h5)' % R.get('filter_units', 'GDRB'), '', '```',
          json.dumps(R['filter_own_GDRB'], indent=1), '```', '', '## Water added / removed (D11 basin, GDRB union, GDRBc union)', '', '```',
          json.dumps(R.get('water_added'), indent=1), '```', '', '## JPL RL06.3M agreement', '',
          '| set | unit | product | corr | RMSD | std ratio | annual amp ratio | trend diff |', '|---|---|---|---|---|---|---|---|']
    for r in R['jpl']:
        L.append('| %s | %s | %s | %.3f | %.2f | %.3f | %.3f | %.2f |' % (r['set'], r['unit'], r['product'], r['corr'],
                                                                         r['rmsd_mm'], r['std_ratio'],
                                                                         r['annual_amp_ratio'], r['trend_diff_mm_yr']))
    L += ['', '## Checks', '', '```', json.dumps(R['checks'], indent=1), '```',
          '', '## Spin-up check (new 2001-12-31 state vs published RDA_GDRB_BasinScale_state.20011231.h5)', '', '```',
          json.dumps(R.get('spinup_check'), indent=1), '```', '', '## Code state', '', '```',
          json.dumps(R.get('code_state'), indent=1), '```']
    if 'cost' in R:
        L += ['', '## Cost', '', '```', json.dumps(R['cost'], indent=1), '```']
    (E / 'numbers_block.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
