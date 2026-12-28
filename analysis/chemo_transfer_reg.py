"""Direct standardization yang diregularisasi: PCA-DS (SVD terpotong) dan ridge-DS.

Jumlah komponen (PCA-DS) atau lambda (ridge-DS) dipilih dengan leave-one-out pada standar transfer:
tiap standar target dipetakan dengan matriks yang diestimasi dari standar lain, dan galat terhadap
pasangan sumbernya (variabel diskalakan dengan simpangan baku standar sumber) dijumlahkan.
"""
import numpy as np

RIDGE_GRID = np.array([1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0])


def _fit_pca(A, B, a):
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    a = min(a, int((s > 1e-10 * s[0]).sum()))
    return Vt[:a].T @ np.diag(1 / s[:a]) @ U[:, :a].T @ B


def _fit_ridge(A, B, c):
    k = A.shape[1]; G = A.T @ A; lam = c * np.trace(G) / k
    return np.linalg.solve(G + lam * np.eye(k), A.T @ B)


def _loo(Xs, Xt, fitter, par):
    n = len(Xs); sc = Xs.std(0) + 1e-12; err = 0.0
    for i in range(n):
        m = np.arange(n) != i
        ms, mt = Xs[m].mean(0), Xt[m].mean(0)
        F = fitter(Xt[m] - mt, Xs[m] - ms, par)
        err += (((((Xt[i] - mt) @ F + ms) - Xs[i]) / sc) ** 2).sum()
    return err


def pcads_transform(Xs, Xt):
    n, k = Xs.shape; amax = max(1, min(k, n - 2))
    errs = [_loo(Xs, Xt, _fit_pca, a) for a in range(1, amax + 1)]; a = int(np.argmin(errs)) + 1
    ms, mt = Xs.mean(0), Xt.mean(0); F = _fit_pca(Xt - mt, Xs - ms, a)
    return (lambda X: ms + (X - mt) @ F), a


def ridgeds_transform(Xs, Xt):
    errs = [_loo(Xs, Xt, _fit_ridge, c) for c in RIDGE_GRID]; c = float(RIDGE_GRID[int(np.argmin(errs))])
    ms, mt = Xs.mean(0), Xt.mean(0); F = _fit_ridge(Xt - mt, Xs - ms, c)
    return (lambda X: ms + (X - mt) @ F), c
