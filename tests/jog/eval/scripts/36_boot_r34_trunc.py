"""Step 36 - bootstrap intervals of the robustness figure that need UCloud products (paper NSE, epochs 634..875,
moving block 18 epochs, 1000 draws, paired; stats.bootstrap_table):
  r34   : periodic errors removed (cases jog_<M>_<basin>_s1_R34) with the shared OL as model;
  trunc : model and nominal seed-1 DA of all three missions truncated to d/o 70 ('nnbuf' embedding of 15_truncation);
          the truncation is applied once to the full period, the bootstrap resamples the truncated series.
Output: results/36_boot_r34_trunc/summary.json
Usage: python 36_boot_r34_trunc.py
"""
import importlib.util
from pathlib import Path

import numpy as np
from scipy import ndimage

from _common import parser, outdir, write_json, C
from jog_eval import baselines as B, evaluate as E, metrics as M, sources as S, stats as ST

spec = importlib.util.spec_from_file_location('trunc', str(Path(__file__).with_name('15_truncation.py')))
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


def summ(r):
    return {k: [float(r['point'][k]['nse'])] + [float(x) for x in r['ci'][k]['nse']] for k in r['ci']}


def main():
    args = parser(__doc__).parse_args()
    out = outdir(args, '36_boot_r34_trunc')
    ep = np.arange(*C.PAPER_EPOCHS)
    res = {}
    pj = T.Projector()
    G = T.global_truth_anomaly(ep)
    for b in args.basins:
        dom = 'jog_%s1degree' % b
        f = {}
        for m in C.MISSIONS:
            p = S.case_products('jog_%s_%s_s1_R34' % (m, b), dom, B.ENSEMBLE)
            f.setdefault('model', ('OL', p['OL'], C.case_name('MAGIC', '1e18', '1degree', b)))
            f[m] = ('DA', p['DA'], C.case_name(m, '1e18', '1degree', b))
        d = E.load_basin(b, ep, folders=f)
        assert not any(d['missing'].values()), d['missing']
        res['r34_' + b] = dict(cells=d['cells'], nse=summ(ST.bootstrap_table(d['truth'], d['sims'], ('nse',), 'paper', 18, 1000)))
        print('r34', b, d['cells'], {k: [round(x, 4) for x in v] for k, v in res['r34_' + b]['nse'].items()}, flush=True)

        d = B.load(b, ep, seed=1)
        assert not any(d['missing'].values()), d['missing']
        truth, ok = d['truth'], np.isfinite(d['truth']).all(0)
        box, lat, lon, full = S.region_mask(b)
        r, c = np.where(full)
        R, Cl = np.arange(r.min(), r.max() + 1), np.arange(c.min(), c.max() + 1)
        BUF = T.BUF

        def trunc(x):                                   # 'nnbuf' branch of 15_truncation
            a = np.where(ok[None], M.demean(x), 0.0)
            Rp = np.arange(max(R[0] - BUF, 0), min(R[-1] + BUF + 1, len(pj.lat)))
            Cp = np.arange(Cl[0] - BUF, Cl[-1] + BUF + 1) % len(pj.lon)
            okp = np.zeros((len(Rp), len(Cp)), bool)
            r0, c0 = R[0] - Rp[0], BUF
            okp[r0:r0 + len(R), c0:c0 + len(Cl)] = ok
            dist, (ii, jj) = ndimage.distance_transform_edt(~okp, return_indices=True)
            err = np.zeros((a.shape[0],) + okp.shape)
            e_box = a - G[:, R[0]:R[-1] + 1, Cl[0]:Cl[-1] + 1]
            err[:, r0:r0 + len(R), c0:c0 + len(Cl)] = np.where(ok[None], e_box, 0.0)
            ext = err[:, ii, jj] * (dist <= BUF)[None]
            Fg = G.copy()
            Fg[:, Rp[:, None], Cp[None, :]] += ext
            Cc, Ss = pj.analyse(Fg)
            return np.where(ok[None], pj.synthesise(Cc, Ss, R, Cl), np.nan)

        tr = {k: trunc(v) for k, v in d['sims'].items()}
        res['trunc_' + b] = dict(cells=d['cells'], nse=summ(ST.bootstrap_table(truth, tr, ('nse',), 'paper', 18, 1000)))
        print('trunc', b, d['cells'], {k: [round(x, 4) for x in v] for k, v in res['trunc_' + b]['nse'].items()}, flush=True)
    write_json(out / 'summary.json', res)
    print('written', out)


if __name__ == '__main__':
    main()
