"""Transfer kalibrasi klasik (DS, koreksi bias, koreksi slope/bias) untuk subset variabel terpilih.

Standar transfer: desain dari separuh seleksi (A) yang diukur di kedua kampanye (salinan pertama,
papan A dan papan C). Model sumber dilatih pada kampanye sumber di separuh A; uji pada kampanye
target di separuh B (desain yang tidak dipakai untuk seleksi maupun standar).
"""
import numpy as np, pandas as pd
from sklearn.cross_decomposition import PLSRegression
import msfs_problem as mp, msfs_fast as mf, msfs_algos as ma


def ridge_fit(X, y):
    mu, sd, ym, b = mp.Problem.ridge(X, y)
    return lambda Z: ym + ((Z - mu) / sd) @ b


def pls_ncomp(X, y, groups, maxc=5, k=5, seed=0):
    maxc = max(1, min(maxc, X.shape[1]))
    rng = np.random.default_rng(seed); ug = np.unique(groups); f = dict(zip(ug, rng.permutation(len(ug)) % k))
    fid = np.array([f[g] for g in groups]); best = (np.inf, 1)
    for a in range(1, maxc + 1):
        se = 0.0
        for i in range(k):
            tr = fid != i
            m = PLSRegression(n_components=a, scale=True).fit(X[tr], y[tr]); se += ((y[~tr] - m.predict(X[~tr]).ravel()) ** 2).sum()
        if se < best[0]: best = (se, a)
    return best[1]


def pls_fit(X, y, groups, maxc=5):
    a = pls_ncomp(X, y, groups, maxc)
    m = PLSRegression(n_components=a, scale=True).fit(X, y)
    return (lambda Z: m.predict(Z).ravel()), a


def vip(m):
    t = m.x_scores_; w = m.x_weights_; q = m.y_loadings_
    p = w.shape[0]; ss = np.diag(t.T @ t @ q.T @ q).reshape(-1)
    wn = (w / np.linalg.norm(w, axis=0)) ** 2
    return np.sqrt(p * (wn @ ss) / ss.sum())


def plsvip_select(X, y, groups, maxc=7):
    a = pls_ncomp(X, y, groups, maxc)
    m = PLSRegression(n_components=a, scale=True).fit(X, y)
    s = vip(m) > 1
    if not s.any(): s[np.argmax(vip(m))] = True
    return s


def ds_transform(Xs_std, Xt_std, ridge=1e-6):
    """Direct standardization: memetakan spektrum/variabel target ke ruang sumber dari pasangan standar."""
    ms, mt = Xs_std.mean(0), Xt_std.mean(0)
    A = Xt_std - mt; Bm = Xs_std - ms
    F = np.linalg.pinv(A.T @ A + ridge * np.eye(A.shape[1])) @ A.T @ Bm
    return lambda Xt: ms + (Xt - mt) @ F


def knee_and_acc(P, seed, budget=3000):
    ma.run_hybrid(P, budget, np.random.default_rng(seed))
    K = list(P.cache); Xm = np.array([np.frombuffer(k, dtype=bool) for k in K]); F = np.array([P.cache[k] for k in K])
    NX, NF = ma.nondom(Xm, F); lo, hi = NF.min(0), NF.max(0); hi = np.where(hi > lo, hi, lo + 1)
    knee = NX[np.argmin((((NF - lo) / (hi - lo)) ** 2).sum(1))]; acc = NX[np.argmin(NF[:, 0])]
    return knee, acc


def metrics(y, p):
    r = y - p
    return dict(rmse=float(np.sqrt((r ** 2).mean())), bias=float(r.mean()))
