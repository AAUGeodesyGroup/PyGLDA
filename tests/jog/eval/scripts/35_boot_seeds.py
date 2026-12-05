"""Step 35 - bootstrap intervals of Table 1A for each seed (Table 1A gives the seed-1 interval).

Same definition as 24_tables (paper metrics, NSE/KGE clipped at -1, epochs 634..875, moving-block bootstrap, block 18,
1000 resamples, paired over products). Output: results/35_boot_seeds/{boot_seeds.json, boot_seeds.md}
Usage: python 35_boot_seeds.py [--seeds 1 2 3] [--n-boot 1000] [--block 18]
"""
import numpy as np

from _common import parser, outdir, write_json, C
from jog_eval import baselines as B, evaluate as E, metrics as M, stats as ST

MET = ('nse', 'kge', 'rmse')
PAIRS = [('NGGM', 'GRACEC'), ('MAGIC', 'GRACEC'), ('MAGIC', 'NGGM')]


def main():
    ap = parser(__doc__)
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--block', type=int, default=18)
    args = ap.parse_args()
    out = outdir(args, '35_boot_seeds')
    epochs = np.arange(*C.PAPER_EPOCHS)
    res, md = {}, ['# Table 1A per seed: point [95% block-bootstrap CI]\n']
    for basin in args.basins:
        for seed in args.seeds:
            d = E.load_basin(basin, epochs, folders=B.folders(basin, seed))
            assert not any(d['missing'].values()), (basin, seed)
            pt = {}
            for k in ['model'] + list(C.MISSIONS):
                m = M.all_metrics(d['truth'], d['sims'][k], 'paper')
                pt[k] = {n: float(M.spatial_mean(m[n], n)) for n in MET}
            for a, b in PAIRS:
                pt['%s-%s' % (a, b)] = {n: pt[a][n] - pt[b][n] for n in MET}
            bt = ST.bootstrap_table(d['truth'], d['sims'], definition='paper', block=args.block, n_boot=args.n_boot,
                                    pairs=PAIRS)
            key = '%s_s%d' % (basin, seed)
            res[key] = {c: {n: [pt[c][n]] + [float(x) for x in bt['ci'].get(c, {}).get(n, (np.nan, np.nan))]
                            for n in MET} for c in pt}
            md.append('\n## %s seed %d\n\n| | NSE | KGE | RMSE |\n|---|---|---|---|' % (basin, seed))
            for c, v in res[key].items():
                md.append('| %s | %s |' % (c, ' | '.join('%.3f [%.3f, %.3f]' % tuple(v[n]) for n in MET)))
            print(basin, seed, flush=True)
    write_json(out / 'boot_seeds.json', res)
    (out / 'boot_seeds.md').write_text('\n'.join(md) + '\n')
    print('written', out)


if __name__ == '__main__':
    main()
