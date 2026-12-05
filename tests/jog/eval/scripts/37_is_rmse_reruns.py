"""Step 37 - effect of the ice (I) and solid-Earth (S) components of the truth on the cell RMSE, rerun products.

RMSE (paper definition, de-meaned, 0.5 deg cells, epochs 634..875) of the model (shared OL) and the nominal seed-1 DA of the three
missions at alpha 1e18 / 1 deg, against the HIS truth and against HIS minus (I+S)
(<components>/truth_minus_IS/Global_EWH_05_HIS_minus_IS.hdf5, built by 19_ice_solid_earth_detail.py).
Per product: median, mean, min, max over cells of RMSE(truth - I - S) - RMSE(truth) and of its absolute value, and the spatial-mean RMSE.
Output: results/37_is_rmse_reruns/{summary.json, table.md}
Usage: python 37_is_rmse_reruns.py [--components DIR]
"""
from pathlib import Path

import numpy as np

from _common import parser, outdir, write_json, C
from jog_eval import baselines as B, metrics as M, sources as S


def main():
    ap = parser(__doc__)
    ap.add_argument('--components', default=str(C.ESM2_ROOT / 'components'))
    args = ap.parse_args()
    out = outdir(args, '37_is_rmse_reruns')
    fn = Path(args.components) / 'truth_minus_IS' / 'Global_EWH_05_HIS_minus_IS.hdf5'
    ep = np.arange(*C.PAPER_EPOCHS)
    res, md = {'truth_minus_IS': str(fn)}, ['# RMSE(truth - I - S) - RMSE(truth), mm, 0.5 deg cells, 1e18 / 1 deg, seed 1\n',
                                           '| basin | product | cells | spatial-mean RMSE HIS -> HIS-IS | median d | mean d | min d | max d | median abs d | max abs d |',
                                           '|---|---|---|---|---|---|---|---|---|---|']
    for b in args.basins:
        d = B.load(b, ep, seed=1)
        assert not any(d['missing'].values()), d['missing']
        t1 = d['truth']
        t2, _, _ = S._global_grid(fn, b, ep)
        ok = np.isfinite(t1).all(0) & np.isfinite(t2).all(0)
        res[b] = {}
        for k in ['model'] + list(C.MISSIONS):
            s = d['sims'][k]
            ok_k = ok & np.isfinite(s).all(0)
            r1, r2 = M.rmse(t1, s)[ok_k], M.rmse(t2, s)[ok_k]
            dd = r2 - r1
            q = dict(cells=int(ok_k.sum()), rmse_his=float(r1.mean()), rmse_his_minus_is=float(r2.mean()),
                     median=float(np.median(dd)), mean=float(dd.mean()), min=float(dd.min()), max=float(dd.max()),
                     median_abs=float(np.median(np.abs(dd))), max_abs=float(np.abs(dd).max()),
                     p90_abs=float(np.percentile(np.abs(dd), 90)))
            res[b][k] = q
            md.append('| %s | %s | %d | %.1f -> %.1f | %+.2f | %+.2f | %+.2f | %+.2f | %.2f | %.2f |' % (
                b, k, q['cells'], q['rmse_his'], q['rmse_his_minus_is'], q['median'], q['mean'], q['min'], q['max'],
                q['median_abs'], q['max_abs']))
            print(md[-1], flush=True)
    write_json(out / 'summary.json', res)
    (out / 'table.md').write_text('\n'.join(md) + '\n')
    print('written', out)


if __name__ == '__main__':
    main()
