"""Audit in the calibration direction: recorded metadata are predicted from the measured signals.

This direction is preferable when a calibration predicts the metadata more precisely than the metadata predict the
signals, for example when the metadata are reference values of similar samples (Proposition 2 of the article: the
non-centrality of an error is larger in this direction).

``CalibrationAudit`` mirrors ``ConformalAudit``: out-of-fold residuals on a clean reference set, a residual score d
(Mahalanobis distance of the metadata residuals), a counterfactual score s for candidate corrections of the
metadata, and split-conformal limits, optionally per group (Mondrian). Metadata columns listed in
``predictor_cols`` (such as an instrument indicator) enter the model as predictors together with the signals; the
other metadata columns are the responses whose residuals are scored. A correction may change both.

``robust_pooled_scores`` gives the third score of the article: robust standardised residuals of PRM models fitted to
all units of a batch (reference and audit), whose largest absolute value is thresholded at the conformal quantile of
the reference units' scores (``conformal_flags``). Because the fit treats all units alike, a clean audit unit is
exchangeable with the reference units.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from .audit import _folds, _mahal, _mahal_loo, conformal_threshold
from .pls import PLS, PRM


def _split(Z, predictor_cols):
    Z = np.asarray(Z, float); pc = list(predictor_cols)
    rc = [j for j in range(Z.shape[1]) if j not in pc]
    return Z[:, pc], Z[:, rc]


@dataclass
class CalibrationAudit:
    """Two-score audit in the calibration direction (signals -> metadata).

    Parameters
    ----------
    model : 'pls', 'prm' or a callable returning an object with fit(X, Y) and predict(X).
    n_components : components of the PLS or PRM model.
    predictor_cols : metadata columns used as predictors (not scored).
    corrections : candidate corrections of the metadata, each Z -> Z'.
    """

    model: object = "pls"
    n_components: int = 2
    predictor_cols: Sequence[int] = field(default_factory=list)
    corrections: Sequence[Callable[[np.ndarray], np.ndarray]] = field(default_factory=list)
    alpha: float = 0.05
    n_folds: int = 5
    seed: int = 0

    def _new(self):
        if self.model == "pls":
            return PLS(self.n_components)
        if self.model == "prm":
            return PRM(self.n_components)
        return self.model()

    def _resid(self, m, X, Z):
        P, T = _split(Z, self.predictor_cols)
        return T - m.predict(np.c_[X, P])

    def fit(self, X_ref, Z_ref, groups=None, mondrian=None):
        X = np.asarray(X_ref, float); Z = np.asarray(Z_ref, float)
        groups = np.arange(len(X)) if groups is None else np.asarray(groups)
        fid = _folds(groups, self.n_folds, self.seed)
        P, T = _split(Z, self.predictor_cols)
        R = np.zeros_like(T); Rc = [np.zeros_like(T) for _ in self.corrections]
        for i in range(self.n_folds):
            tr = fid != i
            m = self._new().fit(np.c_[X[tr], P[tr]], T[tr])
            R[~tr] = self._resid(m, X[~tr], Z[~tr])
            for Rk, c in zip(Rc, self.corrections):
                Rk[~tr] = self._resid(m, X[~tr], c(Z[~tr]))
        self.model_ = self._new().fit(np.c_[X, P], T)
        self.S_ = np.cov(R, rowvar=False).reshape(T.shape[1], T.shape[1]); self.resid_ref_ = R
        d, *dc = _mahal_loo(R, *Rc)
        s = d - np.min(dc, axis=0) if dc else np.zeros_like(d)
        a = self.alpha / 2 if self.corrections else self.alpha
        self.mondrian_ = None if mondrian is None else np.asarray(mondrian)
        if self.mondrian_ is None:
            self.tau_ = {None: (conformal_threshold(d, a), conformal_threshold(s, a))}
        else:
            self.tau_ = {g: (conformal_threshold(d[self.mondrian_ == g], a), conformal_threshold(s[self.mondrian_ == g], a))
                         for g in np.unique(self.mondrian_)}
        return self

    def scores(self, X, Z):
        X = np.asarray(X, float); Z = np.asarray(Z, float)
        d = _mahal(self._resid(self.model_, X, Z), self.S_)
        if not self.corrections:
            return d, np.zeros_like(d)
        dc = np.array([_mahal(self._resid(self.model_, X, c(Z)), self.S_) for c in self.corrections])
        return d, d - dc.min(0)

    def flag(self, X, Z, mondrian=None):
        d, s = self.scores(X, Z)
        if self.mondrian_ is None:
            td, ts = self.tau_[None]; return (d > td) | (s > ts)
        out = np.zeros(len(d), bool); mondrian = np.asarray(mondrian)
        for g, (td, ts) in self.tau_.items():
            m = mondrian == g; out[m] = (d[m] > td) | (s[m] > ts)
        return out


def robust_pooled_scores(X_all, Z_all, n_components=2, predictor_cols=()):
    """Largest absolute robust standardised PRM residual of each unit, from PRM models (one per scored metadata
    column) fitted to all units together."""
    P, T = _split(Z_all, predictor_cols)
    m = PRM(n_components).fit(np.c_[np.asarray(X_all, float), P], T)
    return np.abs(m.robust_residuals_).max(1)


def conformal_flags(scores_ref, scores_aud, alpha=0.05, mondrian_ref=None, mondrian_aud=None):
    """Flag audit units whose score exceeds the split-conformal quantile of the reference units' scores
    (computed per group when Mondrian labels are given)."""
    scores_ref = np.asarray(scores_ref); scores_aud = np.asarray(scores_aud)
    if mondrian_ref is None:
        return scores_aud > conformal_threshold(scores_ref, alpha)
    out = np.zeros(len(scores_aud), bool); mondrian_ref = np.asarray(mondrian_ref); mondrian_aud = np.asarray(mondrian_aud)
    for g in np.unique(mondrian_ref):
        m = mondrian_aud == g; out[m] = scores_aud[m] > conformal_threshold(scores_ref[mondrian_ref == g], alpha)
    return out
