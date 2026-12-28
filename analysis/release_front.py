"""Write all exact-front evaluations as gzip CSV files for public release.

Sensor data: every non-empty subset of the 21 variables, for the CA and DPV targets (2^21 - 1 rows each),
taken from the cached enumeration (same evaluator, folds and settings as the article) and checked against a
fresh evaluation of a sample of subsets. Corn: every non-empty subset of the 20 windows for each property
(2^20 - 1 rows each), computed with corn_problem.ArrayProblem on m5 and mp6 with folds grouped by sample.
Each row: mask (integer whose bit j is variable j), size k, f1 (cross-validated RMSE), f2 (instability),
on_front (1 if the subset is on the exact Pareto front).
"""
import os, gzip, numpy as np, pandas as pd
from itertools import combinations


def masks_by_size(n):
    out = []
    for k in range(1, n + 1):
        C = np.array(list(combinations(range(n), k)), dtype=np.int64)
        out.append((np.left_shift(1, C)).sum(1))
    return np.concatenate(out)


def front_flags(f1, f2, k):
    """Non-dominated in (f1, f2, k), all minimised."""
    o = np.lexsort((f2, f1, k)); flag = np.zeros(len(f1), bool); kept = []
    for kk in np.unique(k):
        idx = o[k[o] == kk]; best = np.inf
        for i in idx:  # within size: sorted by f1 then f2
            if f2[i] < best - 1e-15:
                if not any(p_f1 <= f1[i] and p_f2 <= f2[i] for p_f1, p_f2 in kept):
                    flag[i] = True
                best = f2[i]
        kept += [(f1[i], f2[i]) for i in idx if flag[i]]
    return flag


def write(path, mask, k, f1, f2, flag):
    df = pd.DataFrame(dict(mask=mask, k=k.astype(int), f1=np.round(f1, 6), f2=np.round(f2, 6), on_front=flag.astype(int)))
    df.to_csv(path, index=False, compression='gzip')
    return df
