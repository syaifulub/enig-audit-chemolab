"""Calibrated two-level audit of recorded metadata.

A metadata-response model is fitted on a clean reference set. Each audit unit receives

* a residual score d: the Mahalanobis distance of its residual, with the covariance of the out-of-fold reference
  residuals, and
* a counterfactual score s = d - min_c d(c): how much the residual distance falls when the recorded metadata are
  replaced by the best of a family of candidate corrections (for example, two electrode roles exchanged).

Thresholds are split-conformal: the k-th order statistic of the out-of-fold reference scores, k = ceil((n+1)(1-a)),
with a = alpha/2 per score, so that a clean audit unit exchangeable with the reference units is flagged with
probability at most alpha (Bonferroni over the two scores). With ``mondrian`` groups, thresholds are computed
within each group (for example, per instrument when one sample was measured on several instruments).

At batch level, ``residual_permutation_test`` compares the mean residual distance of the audit set with that of
permuted splits of the pooled units, and ``contributions`` gives reconstruction-based contributions of each
metadata covariate to the residual distance, to attribute a detected shift.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

Correction = Callable[[np.ndarray], np.ndarray]


def linear_design(Z: np.ndarray) -> np.ndarray:
    """Intercept plus the metadata columns."""
    return np.c_[np.ones(len(Z)), Z]


def _mahal(E: np.ndarray, S: np.ndarray) -> np.ndarray:
    Si = np.linalg.inv(S)
    return np.sqrt(np.einsum("ij,jk,ik->i", E, Si, E))


def _mahal_loo(E: np.ndarray, *others: np.ndarray):
    """Distance of each row with the covariance of all other rows (same scale as a new unit)."""
    out = [np.empty(len(E)) for _ in range(1 + len(others))]
    for i in range(len(E)):
        Si = np.linalg.inv(np.cov(np.delete(E, i, 0), rowvar=False))
        for o, M in zip(out, (E,) + others):
            o[i] = np.sqrt(M[i] @ Si @ M[i])
    return out


def conformal_threshold(scores: np.ndarray, a: float) -> float:
    """k-th smallest calibration score, k = ceil((n+1)(1-a)); +inf if k > n."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n else float(np.sort(scores)[k - 1])


def _folds(groups: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    f = dict(zip(ug, rng.permutation(len(ug)) % k))
    return np.array([f[g] for g in groups])


@dataclass
class ConformalAudit:
    """Two-score audit with split-conformal limits.

    Parameters
    ----------
    corrections : candidate corrections of the metadata, each a function Z -> Z' (applied row-wise to a matrix).
    design : maps metadata Z to the regressor matrix of the linear model Y ~ design(Z) B.
    alpha : nominal per-unit false-alarm rate (split as alpha/2 over the two scores).
    n_folds : folds (grouped) for the out-of-fold reference residuals.
    """

    corrections: Sequence[Correction] = field(default_factory=list)
    design: Callable[[np.ndarray], np.ndarray] = linear_design
    alpha: float = 0.05
    n_folds: int = 5
    seed: int = 0

    def fit(self, Z_ref, Y_ref, groups=None, mondrian=None):
        Z_ref = np.asarray(Z_ref, float); Y_ref = np.asarray(Y_ref, float).reshape(len(Z_ref), -1)
        groups = np.arange(len(Z_ref)) if groups is None else np.asarray(groups)
        fid = _folds(groups, self.n_folds, self.seed)
        X = self.design(Z_ref)
        R = np.zeros_like(Y_ref); Rc = [np.zeros_like(Y_ref) for _ in self.corrections]
        for i in range(self.n_folds):
            tr = fid != i
            B = np.linalg.lstsq(X[tr], Y_ref[tr], rcond=None)[0]
            R[~tr] = Y_ref[~tr] - X[~tr] @ B
            for Rk, c in zip(Rc, self.corrections):
                Rk[~tr] = Y_ref[~tr] - self.design(c(Z_ref[~tr])) @ B
        self.B_ = np.linalg.lstsq(X, Y_ref, rcond=None)[0]
        self.S_ = np.cov(R, rowvar=False).reshape(Y_ref.shape[1], Y_ref.shape[1])
        self.resid_ref_ = R
        d, *dc = _mahal_loo(R, *Rc)
        s = d - np.min(dc, axis=0) if dc else np.zeros_like(d)
        self.mondrian_ = None if mondrian is None else np.asarray(mondrian)
        a = self.alpha / 2 if self.corrections else self.alpha
        if self.mondrian_ is None:
            self.tau_ = {None: (conformal_threshold(d, a), conformal_threshold(s, a))}
        else:
            self.tau_ = {g: (conformal_threshold(d[self.mondrian_ == g], a), conformal_threshold(s[self.mondrian_ == g], a))
                         for g in np.unique(self.mondrian_)}
        self.cal_scores_ = (d, s)
        return self

    def residuals(self, Z, Y):
        return np.asarray(Y, float).reshape(len(Z), -1) - self.design(np.asarray(Z, float)) @ self.B_

    def scores(self, Z, Y):
        """Residual score d and counterfactual score s of each audit unit."""
        Z = np.asarray(Z, float); E = self.residuals(Z, Y)
        d = _mahal(E, self.S_)
        if not self.corrections:
            return d, np.zeros_like(d)
        dc = np.array([_mahal(self.residuals(c(Z), Y), self.S_) for c in self.corrections])
        return d, d - dc.min(0)

    def flag(self, Z, Y, mondrian=None):
        d, s = self.scores(Z, Y)
        if self.mondrian_ is None:
            td, ts = self.tau_[None]
            return (d > td) | (s > ts)
        mondrian = np.asarray(mondrian)
        out = np.zeros(len(d), bool)
        for g, (td, ts) in self.tau_.items():
            m = mondrian == g
            out[m] = (d[m] > td) | (s[m] > ts)
        return out

    def contributions(self, Z, Y, baseline: bool = True):
        """Reconstruction-based contribution of each metadata covariate (Alcala and Qin 2009) to the squared residual
        distance, averaged over the audit units; with ``baseline`` the mean over the reference residuals is subtracted."""
        Bc = self.B_[1:]
        Si = np.linalg.inv(self.S_)
        den = np.einsum("jk,kl,jl->j", Bc, Si, Bc)
        rbc = lambda E: ((E @ Si @ Bc.T) ** 2 / den).mean(0)
        c = rbc(self.residuals(Z, Y))
        return c - rbc(self.resid_ref_) if baseline else c


def residual_permutation_test(Z_ref, Y_ref, Z_aud, Y_aud, design=linear_design, n_perm=500, seed=0, groups=None):
    """Batch-level test: mean Mahalanobis residual distance of the audit units under a model fitted on the reference
    units, against the same statistic for random splits of the pooled units (whole groups are permuted when
    ``groups`` is given, as for linked spectra of one sample). Returns (statistic, p-value)."""
    Z = np.vstack([Z_ref, Z_aud]).astype(float); Y = np.vstack([np.asarray(Y_ref).reshape(len(Z_ref), -1), np.asarray(Y_aud).reshape(len(Z_aud), -1)])
    X = design(Z); nr = len(Z_ref)

    def stat(a, b):
        B = np.linalg.lstsq(X[a], Y[a], rcond=None)[0]
        S = np.cov(Y[a] - X[a] @ B, rowvar=False).reshape(Y.shape[1], Y.shape[1])
        return _mahal(Y[b] - X[b] @ B, S).mean()

    idx = np.arange(len(Z)); obs = stat(idx[:nr], idx[nr:])
    rng = np.random.default_rng(seed); cnt = 0
    if groups is None:
        for _ in range(n_perm):
            p = rng.permutation(len(Z)); cnt += stat(p[:nr], p[nr:]) >= obs
    else:
        groups = np.asarray(groups)
        if len(groups) != len(Z):
            raise ValueError("groups must label the stacked reference and audit units, in that order")
        ug = np.unique(groups); g_ref = np.unique(groups[:nr])
        for _ in range(n_perm):
            gr = set(rng.choice(ug, len(g_ref), replace=False)); a = np.isin(groups, list(gr))
            cnt += stat(idx[a], idx[~a]) >= obs
    return float(obs), (1 + cnt) / (1 + n_perm)
