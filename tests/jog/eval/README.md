# JoG evaluation (JOGE-D-26-00146, ESM2.0)

Evaluation of the 5-day GRACE-C / NGGM / MAGIC data assimilation into W3RA (Brahmaputra, Danube) for the revision.
Runs anywhere; set the data roots below (defaults: the PyGLDA v1 data root `/work/data_for_w3`). Results go to `results/`.

## Layout
```
jog_eval/config.py     roots, names, best configuration, paper period (epochs 634..875 = 2003-09-05..2006-12-27)
jog_eval/metrics.py    NSE, KGE, RMSE, r; definition='paper' (Appendix B) or 'published_code' (ESAsing/paper_RSE)
jog_eval/sources.py    truth / observations (0.5 deg global files), OL / DA (daily 0.1 deg -> 5-day, 0.5 deg),
                       basin series, products of runs made with the v1 data layout
jog_eval/evaluate.py   load one basin on common cells, Table-1 numbers, improvements
jog_eval/stats.py      block bootstrap, split sample, band-pass errors, record length
scripts/01_reproduce_table1.py   Table 1 and metrics.h5 from the published outputs (both definitions)
scripts/02_bootstrap_ci.py       R1.3  95 % CIs of the headline numbers and mission differences
scripts/03_split_sample.py       R1.2  choose the configuration on 2003-09..2004, evaluate on 2005-2006 (and reverse)
scripts/04_band_errors.py        R1.4 / R4.8  model, observation and DA error per frequency band
scripts/05_extension_R35.py      R3.5  1996-2006 Brahmaputra extension, CIs, record-length sensitivity
scripts/06_compare_variants.py   R3.4, R4.1, R4.6, R1.1, seeds: variant vs seeded baseline
scripts/07_recompute_all.py      every published grid number with both definitions (Table 1, abstract, Sect. 5.2,
                                 Figs 7-11, Table 2 via --results-root Analysis_cov_residuals) + side-by-side table
scripts/35_boot_seeds.py         R1.3  bootstrap intervals of Table 1A for each seed
scripts/36_boot_r34_trunc.py     bootstrap intervals of the robustness figure (periodic errors removed, truncation)
scripts/37_is_rmse_reruns.py     effect of the ice and solid-Earth components of the truth on the cell RMSE (reruns)
scripts/38_mismatch_basin.py     model-truth mismatch (SI Text S8, Table S1, Fig. S10)
scripts/39_best_alpha_seeds.py   Table 1B (best filtering strength per mission) on the three-seed basis of Table 1A
scripts/40_r34_submonthly.py     R3.4  sub-monthly DA performance with the periodic 10/15/30-day observation errors removed
scripts/41_controls_submonthly.py  R1.1  sub-monthly DA performance of the same-climate controls (own W3RA truth)
scripts/42_r34_seeds.py          R3.4  periodic errors removed, three seeds: sub-monthly and full-band NSE
scripts/43_mission_diff_submonthly.py  mission differences below 60 d with three seeds and bootstrap intervals
scripts/44_bands_b60.py          band errors with the 60-day break (< 30, 30-60, 60-365, > 365 d)
scripts/45_metric_maps_r34.py    R3.4  metric maps and spatial statistics of the runs without the periodic errors
tests/test_eval.py               metrics = published functions, 5-day alignment = published, up-scaling = published
```

## Inputs (environment variables, defaults for UCloud)
| variable | default | content |
|---|---|---|
| `JOG_ESM2_ROOT` | `/work/data_for_w3/GRACE/ESA_SING/ESM2.0` | `globe/Global_EWHA_all/Global_EWH_05_{HIS,<mission>_<alpha>}.hdf5`, `globe/global_mask/<basin>/0.5/mask.h5`, `<basin>/truth/basin_signal*.hdf5` |
| `JOG_RESULTS_ROOT` | `<JOG_ESM2_ROOT>/Analysis` | published products `<basin>/{OL,DA}_mean/<case>/TotalWater.<year>.h5`, `Mask/<case>.h5` |
| `PYGLDA_V1_DATA` | `/work/data_for_w3` | new runs (`w3ra/cases`, `w3ra/domains`) |
| `JOG_OUT` | `results/` | outputs |

## Conventions (as in the paper)
- anomalies: every series is de-meaned over the evaluated period;
- truth = ESM2.0 HIS; OL/DA ensemble means averaged over each truth epoch and up-scaled to 0.5 deg by 5x5 block means;
- spatial means of NSE/KGE with values < -1 set to -1; RMSE = std of the difference (centred);
- Table 1 "improvement" = (mission - GRACE-C) and its ratio to (GRACE-C - model).

## Order of use
1. `python tests/test_eval.py` (no data needed except basin_signal for the epoch dates).
2. `python scripts/01_reproduce_table1.py --all-configs --metrics-h5 <ESAsing>/paper_RSE/res/metrics.h5`
   must reproduce metrics.h5 exactly with `published_code`; then compare with Table 1.
3. `python scripts/07_recompute_all.py --metrics-h5 <metrics.h5>` (all 180 configurations, HPF 0/1), then
   `--results-root <ESM2.0>/Analysis_cov_residuals --tag cov_residual --best-only` for Table 2.
4. Steps 02-04 on the published outputs (no new runs needed).
5. Steps 05-06 when the revision runs exist.
