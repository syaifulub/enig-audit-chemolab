# enig-audit-chemolab

Data, code and benchmark files for the article

> S. Anam, A. Zarkasi, Z. Md Rodzi. *Conformal Auditing of Recorded Metadata and Explanation-Stable Variable Selection in Multi-Campaign Electrochemical Data.* Submitted to Chemometrics and Intelligent Laboratory Systems.

The article audits recorded measurement metadata, such as which electrode was wired as counter and which as reference, against measured responses, with split-conformal limits that fix the false-alarm rate in advance. It also selects small variable subsets whose signed importances agree between measurement campaigns, and scores optimisers against the exact Pareto front of that selection problem.

## Contents

| Folder | What it holds |
|---|---|
| `metaaudit/` | Python package with the methods of the article: conformal per-unit audit (residual and counterfactual scores, robust PRM variant, reconstruction-based contributions), batch permutation test, the selection objectives f1, f2, f3, exact Pareto front, knee and IGD. Installable with `pip install ./metaaudit`. |
| `data/` | `tabel_fitur.csv`: the derived variable table of the ENIG sensor data (233 measurements, 100 sensor designs, two campaigns). See `data/README.md`. External benchmark data are not redistributed; see `data/external/README.md`. |
| `analysis/` | Analysis modules used for the article (audit, selection problem, optimisers, transfer, corn and tablet benchmarks, statistical tests). See `analysis/README.md`. |
| `results/` | Results of all replicate experiments and comparisons, as CSV (two large files gzipped). |
| `figures/` | Figs. 2 and S6, redrawn by `analysis/plot_fig2_figS6.py`. |
| `exact_fronts/` | Every non-empty variable subset of each selection problem with f1, f2, size and front membership (2^21 - 1 rows for the sensor targets, 2^20 - 1 for corn). See `exact_fronts/README.md`. |

## Quick start

```bash
pip install ./metaaudit
python metaaudit/examples/corn_example.py   # needs corn.mat, see data/external/README.md
```

```python
import pandas as pd
d = pd.read_csv('exact_fronts/exact_front_sensor_ln_ca_end.csv.gz')
front = d[d.on_front == 1]
```

## Rerunning the experiments

Run from the repository root after `pip install -r requirements.txt`. Output goes to `rerun/` (or the folder given as the first argument), so the files in `results/` are left as they are.

| Command | What it reruns |
|---|---|
| `python analysis/run_sensor_transfer.py` | cross-campaign transfer and invariance baselines |
| `python analysis/run_calibration_transfer.py` | calibration-transfer corrections and the CA diagnosis |
| `python analysis/run_dipls.py` | di-PLS, sensor and corn (needs `corn.mat`) |
| `python analysis/run_optimisers.py` | both optimiser studies (about 15 minutes on two cores) |
| `python analysis/run_tablet_audit.py` | tablet audit (needs `nir_shootout_2002.mat`; writes to `results/`) |

## Audit of the campaign with exchanged leads (Section 5.1, Fig. 2)

```bash
pip install -r requirements.txt
python analysis/audit_campaign1.py     # writes results/audit_campaign1_*.csv
python analysis/plot_fig2_figS6.py     # writes figures/
```

## Software

The analyses were run with Python 3.13, NumPy 2.5, pandas 3.0, SciPy 1.18, scikit-learn 1.9, SHAP 0.54, diPLSlib 2.5 and Matplotlib 3.11 (`requirements.txt`). The package `metaaudit` itself needs only NumPy and pandas.

## Raw data

The raw impedance, voltammetric and chronoamperometric files of the sensor are archived on Zenodo (A. Zarkasi, D.R. Santoso, A. Naba, Masruroh, version 2.0, CC BY 4.0): https://doi.org/10.5281/zenodo.25624810. The raw DPV files are available from the corresponding author on reasonable request.

## Citation

Please cite the article (see `CITATION.cff`).

## Licence

Code: MIT licence (`LICENSE`). Data in `data/`, `results/` and `exact_fronts/`: CC BY 4.0.

Corresponding author: Ahmad Zarkasi, Department of Physics, Universitas Mulawarman (ahmad.zarkasi@fmipa.unmul.ac.id). Code: Syaiful Anam, Department of Mathematics, Universitas Brawijaya (syaiful@ub.ac.id).
