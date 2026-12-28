"""Exact Pareto front of the three-objective subset problem by exhaustive enumeration (feasible up to p of about 22).

``exact_front`` returns every non-empty subset as an integer bit mask with its objectives and a flag for the
non-dominated subsets; ``knee`` picks the front solution closest to the ideal point after min-max normalisation;
``igd`` scores an approximate front against the exact one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stability import SubsetProblem


def _nondominated(F: np.ndarray) -> np.ndarray:
    nd = np.ones(len(F), bool)
    for a in range(len(F)):
        if nd[a]:
            dom = np.all(F <= F[a], 1) & np.any(F < F[a], 1)
            if dom.any():
                nd[a] = False
    return nd


def exact_front(problem: SubsetProblem, max_p: int = 22) -> pd.DataFrame:
    """All 2^p - 1 subsets with columns mask, k, f1, f2, f3, on_front."""
    p = problem.p
    if p > max_p:
        raise ValueError(f"p = {p} > {max_p}: exhaustive enumeration would be too large")
    rows = []
    for size in range(1, p + 1):
        C, f1, f2 = problem.enumerate_size(size)
        mask = (np.left_shift(1, C.astype(np.int64))).sum(1)
        rows.append(pd.DataFrame(dict(mask=mask, k=size, f1=f1, f2=f2, f3=size / p)))
    D = pd.concat(rows, ignore_index=True)
    # candidates: per size, the f1-f2 staircase; then a full non-dominance check among candidates
    cand = []
    for size, g in D.groupby("k"):
        g = g.sort_values(["f1", "f2"]); best = np.inf
        for i, v in zip(g.index, g.f2.values):
            if v < best - 1e-15:
                cand.append(i); best = v
    cand = np.array(cand)
    nd = _nondominated(D.loc[cand, ["f1", "f2", "f3"]].values)
    D["on_front"] = 0
    D.loc[cand[nd], "on_front"] = 1
    return D


def mask_to_indices(mask: int, p: int) -> list:
    return [j for j in range(p) if (int(mask) >> j) & 1]


def knee(front: pd.DataFrame) -> pd.Series:
    F = front[["f1", "f2", "f3"]].values
    lo, hi = F.min(0), F.max(0); hi = np.where(hi > lo, hi, lo + 1)
    return front.iloc[int(np.argmin((((F - lo) / (hi - lo)) ** 2).sum(1)))]


def igd(approx: np.ndarray, exact: np.ndarray) -> float:
    """Inverted generational distance in the objective space normalised by the exact front's ideal and nadir points."""
    lo, hi = exact.min(0), exact.max(0); hi = np.where(hi > lo, hi, lo + 1)
    A = (np.asarray(approx) - lo) / (hi - lo); E = (np.asarray(exact) - lo) / (hi - lo)
    return float(np.sqrt(((E[:, None, :] - A[None]) ** 2).sum(2)).min(1).mean())
