"""Step 39 - Table 1B (best filtering strength per mission, 1 deg DA unit cell) on the three-seed basis of Table 1A.

For every existing nominal run at 1 deg (seeds 1-3) of the listed (basin, mission, alpha) combinations: spatial-mean NSE, KGE
(paper definition, clipped at -1) and RMSE over the 0.5 deg cells, epochs 634..875, and the share of the model RMSE removed
(1 - RMSE_DA / RMSE_model). Cases: jog_<M>_<basin>_s<seed>_nominal (1e18) and jog_<M>_<basin>_<alpha>_1degree_s<seed>_nominal.
Output: results/39_best_alpha_seeds/{summary.json, table.md}
Usage: python 39_best_alpha_seeds.py
"""
import json

import numpy as np

from _common import parser, outdir, write_json, C
from jog_eval import evaluate as E, metrics as M

COMBOS = {'Brahmaputra': {'GRACEC': ['1e18'], 'NGGM': ['1e18'], 'MAGIC': ['1e18', '1e19']},
          'Danube': {'GRACEC': ['1e16', '1e17', '1e18'], 'NGGM': ['1e15', '1e18'], 'MAGIC': ['1e17', '1e18']}}
MET = ('nse', 'kge', 'rmse')


def main():
    args = parser(__doc__).parse_args()
    out = outdir(args, '39_best_alpha_seeds')
    ep = np.arange(*C.PAPER_EPOCHS)
    res = {}
    for b in args.basins:
        res[b] = {}
        for m, alphas in COMBOS[b].items():
            for a in alphas:
                for s in (1, 2, 3):
                    f = E.v1_folders(b, a, '1degree', missions=(m,), seed=str(s))
                    try:
                        d = E.load_basin(b, ep, missions=(m,), alpha=a, grid='1degree', folders=f)
                    except FileNotFoundError as e:
                        print('missing', b, m, a, s, e, flush=True)
                        continue
                    if any(d['missing'].values()):
                        print('incomplete', b, m, a, s, {k: len(v) for k, v in d['missing'].items()}, flush=True)
                        continue
                    r = {}
                    for k in ('model', m):
                        mm = M.all_metrics(d['truth'], d['sims'][k], 'paper')
                        r[k] = {n: float(M.spatial_mean(mm[n], n)) for n in MET}
                    r['share_rmse_removed_pct'] = 100 * (1 - r[m]['rmse'] / r['model']['rmse'])
                    r['cells'] = d['cells']
                    res[b]['%s_%s_s%d' % (m, a, s)] = r
                    print(b, m, a, s, {n: round(r[m][n], 4) for n in MET}, round(r['share_rmse_removed_pct'], 1), flush=True)
    write_json(out / 'summary.json', res)
    L = ['| basin | mission | alpha | seeds | NSE mean (range) | KGE mean (range) | RMSE mean (range) | RMSE removed % mean (range) |',
         '|---|---|---|---|---|---|---|---|']
    for b, rb in res.items():
        for m, alphas in COMBOS[b].items():
            for a in alphas:
                rs = [rb[k] for k in sorted(rb) if k.startswith('%s_%s_s' % (m, a))]
                if not rs:
                    continue
                def f(key, fmt):
                    v = [r[m][key] for r in rs] if key in MET else [r[key] for r in rs]
                    return (fmt + ' (' + fmt + '-' + fmt + ')') % (np.mean(v), min(v), max(v))
                L.append('| %s | %s | %s | %d | %s | %s | %s | %s |' % (b, m, a, len(rs), f('nse', '%.3f'), f('kge', '%.3f'),
                                                                        f('rmse', '%.1f'), f('share_rmse_removed_pct', '%.1f')))
    (out / 'table.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
