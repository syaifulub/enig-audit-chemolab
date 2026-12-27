# metaaudit

Calibrated audit of recorded metadata and explanation-stable variable selection for multi-campaign chemometric data.

This package contains the methods of the article *Conformal Auditing of Recorded Metadata and
Explanation-Stable Variable Selection in Multi-Campaign Electrochemical Data* (S. Anam, A. Zarkasi, Z. Md Rodzi):

| Function | What it does |
|---|---|
| `ConformalAudit` | Per-unit audit: residual score and counterfactual score (best of a family of candidate metadata corrections), split-conformal limits at alpha/2 per score, optional per-group (Mondrian) limits, reconstruction-based contributions of each metadata covariate |
| `CalibrationAudit` | The same audit in the calibration direction (signals -> recorded metadata), with a PLS2 or PRM model; metadata columns such as an instrument indicator can enter as predictors and be corrected by the counterfactual score |
| `robust_pooled_scores`, `conformal_flags` | Robust score from PRM models fitted to all units of a batch, thresholded at the conformal quantile of the reference units (per group if needed) |
| `PLS`, `PRM` | PLS2 (SIMPLS) and partial robust M-regression in NumPy |
| `residual_permutation_test` | Batch-level permutation test on the mean residual distance; whole groups can be permuted |
| `SubsetProblem` | Objectives of explanation-stable variable selection: cross-validated RMSE (f1), mean pairwise total-variation distance of signed linear-SHAP importances over two or more campaigns (f2), subset size (f3); `centred=True` gives the correction-aware f1 |
| `exact_front`, `knee`, `igd` | Exact Pareto front by enumeration of all subsets (up to about 22 variables), knee solution, and the inverted generational distance of an approximate front |

## Install

```
pip install .            # from this folder
pip install .[test]      # with pytest, then: pytest
```

Requires Python 3.9 or later, NumPy and pandas.

## Quick start

```python
import numpy as np
from metaaudit import ConformalAudit, residual_permutation_test

swap = lambda Z: Z[:, [0, 2, 1, 3]]          # candidate correction: exchange two recorded roles
audit = ConformalAudit(corrections=[swap], alpha=0.05).fit(Z_ref, Y_ref, groups=design_ref)
flags = audit.flag(Z_audit, Y_audit)          # per-unit flags; false-alarm rate at most alpha under exchangeability
stat, p = residual_permutation_test(Z_ref, Y_ref, Z_audit, Y_audit)
contrib = audit.contributions(Z_audit, Y_audit)   # which metadata covariate explains a batch-level shift
```

`Z` holds the recorded metadata (for example, log electrode areas, or reference values and an instrument indicator),
`Y` the responses. The model is linear in `design(Z)` (intercept plus the columns of `Z` by default; pass another
`design` function for transformed metadata).

When the metadata are reference values that a calibration predicts more precisely than the metadata predict the
signals (Proposition 2 of the article), audit in the calibration direction:

```python
from metaaudit import CalibrationAudit, robust_pooled_scores, conformal_flags

flip = lambda Z: np.c_[Z[:, :4], 1 - Z[:, 4]]        # Z = four reference values + instrument indicator
cal = CalibrationAudit(model="pls", n_components=8, predictor_cols=[4], corrections=[flip])
cal.fit(X_ref, Z_ref, groups=sample_ref, mondrian=Z_ref[:, 4])
flags = cal.flag(X_audit, Z_audit, mondrian=Z_audit[:, 4])

# robust score from all units of the batch, conformal limit from the reference units
sc = robust_pooled_scores(np.vstack([X_ref, X_audit]), np.vstack([Z_ref, Z_audit]), n_components=8, predictor_cols=[4])
flags_robust = conformal_flags(sc[:len(X_ref)], sc[len(X_ref):], alpha=0.05)
```

`examples/corn_example.py` runs the audit, the batch test and the exact front on the public corn NIR benchmark.

## Data of the article

The exact fronts of the article (all subsets of the 21 sensor variables and of the 20 corn windows, with f1, f2 and
front membership) are in the folder `exact_fronts/` of the article's repository; see `exact_fronts/README.md`.

## License

MIT.
