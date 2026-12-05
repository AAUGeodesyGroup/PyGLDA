"""Step 38 - model-truth mismatch with one consistent set of numbers (SI Text S8, Table S1, Fig. S10).

Series: basin mean (cos-lat weights) over the 0.5 deg evaluation cells of the paper metrics (cells valid for the truth, the
model and the three seed-1 DA products at 1e18 / 1 deg), epochs 634..875 (2003-09-05..2006-12-27, 5-day).
truth = ESM2.0 HIS; OL = shared open-loop mean (model of the paper); I+S = HIS - (HIS minus I+S)
(<components>/truth_minus_IS/Global_EWH_05_HIS_minus_IS.hdf5); real GRACE = CSR RL06.3 mascons (as step 10), monthly
2003-09..2006-12, with truth and OL averaged over the 5-day epochs whose centre falls in the month.
Fit: d = c + b (t - tm) + annual + semi-annual, jointly by least squares (t in years). Variance shares: stepwise removal
of the jointly fitted terms in the order trend, annual, semi-annual: share_k = [var(d - sum_{j<k} f_j) - var(d - sum_{j<=k} f_j)]
/ var(d), residual = var(d - all) / var(d); the four shares add up to 100 %.
Output: results/10_mismatch/table_r52.md, table_r52.json, series_r52.npz (for Fig. S10).
Usage: python 38_mismatch_basin.py [--components DIR]
"""
import importlib.util
import json
from datetime import timedelta
from pathlib import Path

import numpy as np

from _common import parser, outdir, C
from jog_eval import baselines as B, sources as S

spec = importlib.util.spec_from_file_location('mm', str(Path(__file__).with_name('10_mismatch.py')))
MM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MM)


def fit(d, t):
    d = np.asarray(d, float) - np.mean(d)
    A = MM.design(t, True)
    c, *_ = np.linalg.lstsq(A, d, rcond=None)
    f = {'trend': A[:, 1] * c[1], 'annual': A[:, 2:4] @ c[2:4], 'semiannual': A[:, 4:6] @ c[4:6]}
    v = np.var(d)
    sh, rest = {}, d.copy()
    for k in ('trend', 'annual', 'semiannual'):
        new = rest - f[k]
        sh[k] = (np.var(rest) - np.var(new)) / v * 100
        rest = new
    sh['residual'] = np.var(rest) / v * 100
    return dict(trend_mm_yr=float(c[1]), annual_amp_mm=float(np.hypot(c[2], c[3])), semiannual_amp_mm=float(np.hypot(c[4], c[5])),
                std_mm=float(np.sqrt(v)), shares_pct={k: float(x) for k, x in sh.items()}), f, d


def main():
    ap = parser(__doc__)
    ap.add_argument('--components', default=str(C.ESM2_ROOT / 'components'))
    args = ap.parse_args()
    out = outdir(args, '10_mismatch')
    ep = np.arange(*C.PAPER_EPOCHS)
    starts, ends = S.epoch_windows()
    cen = np.array([s + timedelta(days=(e - s).days / 2) for s, e in zip(starts[ep], ends[ep])])
    t = MM.decimal_year(cen)
    fis = Path(args.components) / 'truth_minus_IS' / 'Global_EWH_05_HIS_minus_IS.hdf5'
    res, ser, md = {'series': 'cos-lat weighted basin mean over the evaluation cells (truth, model and 3 DA valid), epochs 634..875',
                    'shares': 'stepwise removal of the jointly fitted trend, annual, semi-annual terms; sum 100 %',
                    'mascon': str(MM.MASCON)}, {'t': t}, []
    for b in args.basins:
        d = B.load(b, ep, seed=1)
        truth, ol, lat, lon = d['truth'], d['sims']['model'], d['lat'], d['lon']
        ok = np.isfinite(truth).all(0)
        for v in d['sims'].values():
            ok &= np.isfinite(v).all(0)
        w = np.cos(np.radians(lat))[:, None] * np.ones(len(lon))[None]
        msk = lambda x: np.where(ok[None], x, np.nan)
        tb, ob = MM.basin_mean(msk(truth), w), MM.basin_mean(msk(ol), w)
        tmi, _, _ = S._global_grid(fis, b, ep)
        isb = tb - MM.basin_mean(msk(tmi), w)                                   # I+S of the truth
        r = {'cells': int(ok.sum())}
        r['OL-truth'], f, dd = fit(ob - tb, t)
        ser[b + '_d'] = dd
        for k, v in f.items():
            ser['%s_%s' % (b, k)] = v
        r['OL'] = fit(ob, t)[0]
        r['truth'] = fit(tb, t)[0]
        r['I+S'] = fit(isb, t)[0]
        r['I+S']['share_of_truth_variance_pct'] = float(np.var(isb) / np.var(tb - tb.mean()) * 100)
        r['I+S']['trend_over_OL-truth_trend_pct'] = float(r['I+S']['trend_mm_yr'] / r['OL-truth']['trend_mm_yr'] * 100)
        ser[b + '_minusIS_trend'] = -(r['I+S']['trend_mm_yr'] * (t - t.mean()))
        # monthly, same months for OL - GRACE and OL - truth
        box = np.isfinite(truth).all(0)
        g, gm, _ = MM.mascon_grid(lat, lon, box, (2003, 9), (2006, 12))
        g = np.where(ok[None], g, np.nan)
        gb = MM.basin_mean(g, w)
        keep = np.isfinite(gb)
        months = [m for m, k in zip(gm, keep) if k]
        gb = gb[keep]
        tmo, nn = MM.monthly(tb[:, None, None], cen, months)
        omo, _ = MM.monthly(ob[:, None, None], cen, months)
        tmo, omo = tmo[:, 0, 0], omo[:, 0, 0]
        tm = MM.mid_month(months)
        r['monthly'] = {'months': len(months), 'first': '%d-%02d' % months[0], 'last': '%d-%02d' % months[-1],
                        'epochs_per_month_min': int(min(nn)),
                        'GRACE': fit(gb, tm)[0], 'OL-GRACE': fit(omo - gb, tm)[0], 'OL-truth': fit(omo - tmo, tm)[0],
                        'truth-GRACE': fit(tmo - gb, tm)[0]}
        res[b] = r
        print(b, json.dumps(r, default=float)[:400], flush=True)
    (out / 'table_r52.json').write_text(json.dumps(res, indent=1, default=float))
    np.savez(out / 'series_r52.npz', **ser)
    L = ['# Model-truth mismatch, basin mean over the evaluation cells (cos-lat weights), %s' % res['series'],
         'Fit: trend + annual + semi-annual jointly (least squares); shares: %s.\n' % res['shares']]
    L += ['| quantity | Brahmaputra | Danube |', '|---|---|---|']
    g = lambda b, *k: (lambda x: x)(res[b] if len(k) == 0 else __import__('functools').reduce(lambda a, kk: a[kk], k, res[b]))
    def row(lab, fmt, *k):
        L.append('| %s | %s | %s |' % (lab, fmt % g('Brahmaputra', *k), fmt % g('Danube', *k)))
    row('cells', '%d', 'cells')
    L.append('| **1. 5-day OL - truth** | | |')
    for s in ('trend', 'annual', 'semiannual', 'residual'):
        row('share %s [%%]' % s, '%.1f', 'OL-truth', 'shares_pct', s)
    row('trend [mm/yr]', '%.2f', 'OL-truth', 'trend_mm_yr'); row('annual amplitude [mm]', '%.1f', 'OL-truth', 'annual_amp_mm')
    row('semi-annual amplitude [mm]', '%.1f', 'OL-truth', 'semiannual_amp_mm'); row('std [mm]', '%.1f', 'OL-truth', 'std_mm')
    L.append('| **2. OL and truth (5-day)** | | |')
    for n in ('OL', 'truth'):
        row('%s trend [mm/yr]' % n, '%.2f', n, 'trend_mm_yr'); row('%s annual amplitude [mm]' % n, '%.1f', n, 'annual_amp_mm')
    L.append('| **3. monthly (same months)** | | |')
    row('months', '%d', 'monthly', 'months')
    row('GRACE (CSR RL06.3) trend [mm/yr]', '%.2f', 'monthly', 'GRACE', 'trend_mm_yr')
    row('GRACE annual amplitude [mm]', '%.1f', 'monthly', 'GRACE', 'annual_amp_mm')
    for p in ('OL-GRACE', 'OL-truth', 'truth-GRACE'):
        row('%s std [mm]' % p, '%.1f', 'monthly', p, 'std_mm')
        for s in ('trend', 'annual', 'semiannual', 'residual'):
            row('%s share %s [%%]' % (p, s), '%.1f', 'monthly', p, 'shares_pct', s)
    L.append('| **4. I+S of the truth (5-day)** | | |')
    row('I+S trend [mm/yr]', '%.2f', 'I+S', 'trend_mm_yr'); row('I+S annual amplitude [mm]', '%.2f', 'I+S', 'annual_amp_mm')
    row('I+S share of the truth variance [%]', '%.1f', 'I+S', 'share_of_truth_variance_pct')
    row('I+S trend / (OL - truth) trend [%]', '%+.1f', 'I+S', 'trend_over_OL-truth_trend_pct')
    (out / 'table_r52.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
