# Analysis modules

These modules hold the computations behind the article. They read `../data/tabel_fitur.csv` (copy or link it into the working folder; the modules open it as `tabel_fitur.csv`) and, for the benchmarks, the external files described in `../data/external/README.md`. Their output tables are in `../results/`. Some comments and docstrings are in Indonesian. The reusable methods are packaged, with tests, in `../metaaudit/`.

| Article | Modules |
|---|---|
| Audit of electrode-role errors (Sections 4.1, 5.1, 5.2; Tables 4, 5; Supplementary S1, S12, S13, S15) | `audit_dua_tingkat.py` (two-level audit), `audit_compare.py` (classical outlier diagnostics), `audit_combo.py` (robust calibration-direction score), `audit_extra.py` (Q residual, batch tests), `audit_crossconf.py` (cross-conformal variant), `mspc_curves.py` (conformal vs parametric limits), `ref_size.py` (reference-set size, Proposition 2), `flag_list.py` (units flagged in the real data), `audit_campaign1.py` (audit of the campaign with exchanged leads: numbers of Section 5.1; run from the repository root) |
| Figures 2 and S6 | `plot_fig2_figS6.py` (run after `audit_campaign1.py`, from the repository root) |
| Explanation-stable selection (Sections 4.3, 4.4, 5.4; Supplementary S4, S6) | `msfs_problem.py`, `msfs_fast.py` (objectives f1, f2, f3), `msfs_multi.py` (two or more campaigns, centred f1), `msfs_algos.py`, `msfs_algos_eg.py` (optimisers, explanation-guided operators), `msfs_metrics.py` (IGD and front metrics), `msfs_jobs_eg.py` (optimiser study 2), `select_rules.py` (knee and accuracy-bounded rules), `f2_pls.py`, `f2_gbm.py` (f2 from PLS and TreeSHAP), `release_front.py` (exact-front files in `../exact_fronts/`) |
| Cross-campaign transfer (Sections 4.5, 5.5, 5.6; Table 6; Supplementary S2, S8, S10, S11, S20) | `msfs_invariance.py` (ICP, IRM, CORAL baselines), `chemo_transfer.py`, `chemo_transfer_reg.py` (bias correction, DS, PCA-DS, ridge-DS), `dipls_transfer.py`, `dipls_run.py` (di-PLS), `f2_risk.py` (f2 as a predictor of transfer error), `nb_tests.py` (corrected resampled t-test of Nadeau and Bengio, Holm correction), `subset_stability.py` (Table S15 and the knee on all units; run from the repository root) |
| Corn NIR benchmark (Sections 3.4, 4.6, 5.7; Table 7; Supplementary S3, S14) | `corn_data.py`, `corn_problem.py`, `corn_audit.py`, `corn_audit2.py`, `corn_transfer.py`, `corn_windows.py`, `corn_centring.py`, `corn_multi.py` |
| Tablet NIR data (Section 5.8; Supplementary S16) | `tablet_audit.py` (functions), `run_tablet_audit.py` (writes the three CSVs) |

The `run_*.py` scripts call these modules and write the per-run CSVs (set-up in `_rundir.py`); run them from the repository root. They do not rebuild the summary and test tables derived from those CSVs.

`msfs_jobs_eg.py` stores intermediate files in a scratch folder named by the environment variable `CS_WORKDIR`; set it to any writable folder before running it.
