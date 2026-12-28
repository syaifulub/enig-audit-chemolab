# Exact Pareto fronts of the explanation-stable variable-selection problem

Benchmark data for the article "Conformal Auditing of Recorded Metadata and Explanation-Stable Variable Selection in Multi-Campaign Electrochemical Data" (S. Anam, A. Zarkasi, Z. Md Rodzi).

Each file lists **every** non-empty variable subset of one selection problem with its objective values, so that any variable-selection method or optimiser can be scored against the true Pareto front (for example by inverted generational distance) without rebuilding it.

## Files

| File | Problem | Rows |
|---|---|---|
| `exact_front_sensor_ln_ca_end.csv.gz` | ENIG sensor data, final CA current (log), 21 variables | 2,097,151 |
| `exact_front_sensor_ln_dpv_max.csv.gz` | ENIG sensor data, DPV peak current (log), 21 variables | 2,097,151 |
| `exact_front_corn_moisture.csv.gz`, `..._oil`, `..._protein`, `..._starch` | Corn NIR benchmark (m5 and mp6), 20 windows of 70 nm | 1,048,575 each |
| `variables_sensor.csv`, `variables_corn.csv` | Meaning of each bit of the subset mask | 21 / 20 |

## Columns

- `mask`: integer whose bit *j* (value 2^j) is set when variable *j* is selected; see `variables_*.csv`.
- `k`: number of selected variables.
- `f1`: cross-validated RMSE of a ridge regression (alpha = 1, variables standardised within each training fold), five folds grouped by sensor design or corn sample, both campaigns/instruments pooled.
- `f2`: instability, the mean over folds of the total-variation distance between the normalised signed linear-SHAP importance profiles of ridge models fitted separately to the two campaigns (instruments m5 and mp6 for corn), computed on training data only.
- `on_front`: 1 if the subset is non-dominated in (`f1`, `f2`, `k`).

The third objective of the article is f3 = k / p (p = 21 or 20). Values are rounded to six decimals. Fold assignment, preprocessing and all settings are those of the article; the analysis code reproduces every row.

## Reading a mask

```python
import pandas as pd
d = pd.read_csv('exact_front_sensor_ln_ca_end.csv.gz')
names = pd.read_csv('variables_sensor.csv').variable.tolist()
front = d[d.on_front == 1]
front['variables'] = front['mask'].apply(lambda m: [names[j] for j in range(len(names)) if m >> j & 1])
```
