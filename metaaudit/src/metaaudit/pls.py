"""PLS regression (SIMPLS) and partial robust M-regression (PRM), in NumPy."""
from __future__ import annotations

import numpy as np


def simpls(X: np.ndarray, Y: np.ndarray, n_components: int):
    """SIMPLS (de Jong 1993) on centred X (n x p) and centred Y (n x q). Returns (coefficients p x q, weights p x A)."""
    Y = Y.reshape(len(Y), -1)
    S = X.T @ Y; p = X.shape[1]; A = n_components
    R = np.zeros((p, A)); Q = np.zeros((Y.shape[1], A)); V = np.zeros((p, A))
    for a in range(A):
        if Y.shape[1] == 1:
            r = S[:, 0].copy()
        else:
            _, U = np.linalg.eigh(S.T @ S); r = S @ U[:, -1]
        t = X @ r; nt = np.linalg.norm(t)
        if nt < 1e-12:
            R, Q = R[:, :a], Q[:, :a]; break
        t /= nt; r /= nt; pa = X.T @ t; Q[:, a] = Y.T @ t
        v = pa - V[:, :a] @ (V[:, :a].T @ pa); v /= np.linalg.norm(v) + 1e-15; V[:, a] = v
        S = S - np.outer(v, v @ S); R[:, a] = r
    return R @ Q.T, R


class PLS:
    """PLS2 with autoscaled X and centred Y."""

    def __init__(self, n_components: int = 2):
        self.n_components = n_components

    def fit(self, X, Y):
        X = np.asarray(X, float); Y = np.asarray(Y, float).reshape(len(X), -1)
        self.mx_, self.sx_ = X.mean(0), X.std(0) + 1e-12; self.my_ = Y.mean(0)
        self.B_, _ = simpls((X - self.mx_) / self.sx_, Y - self.my_, min(self.n_components, X.shape[1]))
        return self

    def predict(self, X):
        return self.my_ + ((np.asarray(X, float) - self.mx_) / self.sx_) @ self.B_


def _fair(z, c=4.0):
    return 1.0 / (1.0 + np.abs(z / c)) ** 2


def _l1median(X, it=200):
    m = np.median(X, 0)
    for _ in range(it):
        d = np.maximum(np.linalg.norm(X - m, axis=1), 1e-10); w = 1 / d
        m2 = (w[:, None] * X).sum(0) / w.sum()
        if np.linalg.norm(m2 - m) < 1e-8:
            break
        m = m2
    return m


def _mad(r):
    return 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12


class PRM:
    """Partial robust M-regression (Serneels, Croux, Filzmoser, Van Espen, Chemom. Intell. Lab. Syst. 79 (2005) 55-64)
    with the Fair weight function (c = 4) for residuals and score distances; one model per response column.
    After ``fit``, ``robust_residuals_`` holds the robust standardised residuals of the fitted units."""

    def __init__(self, n_components: int = 2, max_iter: int = 100, tol: float = 1e-3):
        self.n_components = n_components; self.max_iter = max_iter; self.tol = tol

    def _fit1(self, Z, y):
        A = min(self.n_components, Z.shape[1])
        mz = _l1median(Z); dz = np.linalg.norm(Z - mz, axis=1)
        r = y - np.median(y); sig = _mad(r)
        w = _fair(r / sig) * _fair(dz / np.median(dz)); beta_old = None
        for _ in range(self.max_iter):
            sw = np.sqrt(w); mxw = (w[:, None] * Z).sum(0) / w.sum(); myw = (w * y).sum() / w.sum()
            B, R = simpls(sw[:, None] * (Z - mxw), sw * (y - myw), A)
            beta = B[:, 0]; T = (Z - mxw) @ R
            r = y - myw - (Z - mxw) @ beta; sig = _mad(r)
            dt = np.linalg.norm(T - _l1median(T), axis=1)
            w = _fair(r / sig) * _fair(dt / (np.median(dt) + 1e-12))
            if beta_old is not None and np.linalg.norm(beta - beta_old) / (np.linalg.norm(beta_old) + 1e-12) < self.tol:
                break
            beta_old = beta
        return mxw, myw, beta, r / sig

    def fit(self, X, Y):
        X = np.asarray(X, float); Y = np.asarray(Y, float).reshape(len(X), -1)
        self.med_ = np.median(X, 0); sc = np.array([_mad(c) for c in X.T]); sd = X.std(0) + 1e-12
        self.scale_ = np.where(sc < 1e-6 * sd + 1e-10, sd, sc)      # binary columns (e.g. an instrument indicator): MAD is 0
        Z = (X - self.med_) / self.scale_
        fits = [self._fit1(Z, Y[:, j]) for j in range(Y.shape[1])]
        self.params_ = [(a, b, c) for a, b, c, _ in fits]
        self.robust_residuals_ = np.column_stack([f[3] for f in fits])
        return self

    def predict(self, X):
        Z = (np.asarray(X, float) - self.med_) / self.scale_
        return np.column_stack([myw + (Z - mxw) @ beta for mxw, myw, beta in self.params_])
