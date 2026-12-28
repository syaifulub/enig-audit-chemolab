"""Audit dua tingkat untuk kesalahan metadata elektroda.

Tingkat sensor: skor residual multi-respons (jarak Mahalanobis) dan skor kontrafaktual tukar CE/RE,
masing-masing dengan ambang yang dikalibrasi dari residual out-of-fold separuh rujukan bersih.
Tingkat batch: uji permutasi pergeseran penjelasan (jarak total-variasi SHAP linear bertanda antara
model rujukan dan model audit).
Model log-linear dipakai hanya sebagai alat audit; koefisiennya tidak dilaporkan.
"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

RESP = ['ln_ca_end', 'ln_Cdl', 'ln_Z1', 'ln_dpv_max']


def design(G):
    """G: kolom AWE, ACE, ARE, g (luas mm², celah mm)."""
    return np.c_[np.ones(len(G)), np.log(G)]


def fit(Xd, Y):
    return np.linalg.lstsq(Xd, Y, rcond=None)[0]


def oof_resid(Xd, Y, groups, k=5, seed=0):
    """Residual out-of-fold, dan residual kontrafaktual (label CE/RE ditukar) dengan model fold yang sama."""
    rng = np.random.default_rng(seed); ug = np.unique(groups)
    f = dict(zip(ug, rng.permutation(len(ug)) % k)); fid = np.array([f[g] for g in groups])
    R = np.zeros_like(Y); Rs = np.zeros_like(Y); Xs = Xd.copy(); Xs[:, [2, 3]] = Xd[:, [3, 2]]
    for i in range(k):
        tr = fid != i; b = fit(Xd[tr], Y[tr]); R[~tr] = Y[~tr] - Xd[~tr] @ b; Rs[~tr] = Y[~tr] - Xs[~tr] @ b
    return R, Rs


def mahal(R, S):
    Si = np.linalg.inv(S); return np.sqrt(np.einsum('ij,jk,ik->i', R, Si, R))


def mahal_loo(R, R2=None):
    """Mahalanobis tiap baris dengan kovarians tanpa baris itu (agar skala sama dengan titik baru)."""
    R2 = R if R2 is None else R2; out1 = np.empty(len(R)); out2 = np.empty(len(R))
    for i in range(len(R)):
        Si = np.linalg.inv(np.cov(np.delete(R, i, 0), rowvar=False))
        out1[i] = np.sqrt(R[i] @ Si @ R[i]); out2[i] = np.sqrt(R2[i] @ Si @ R2[i])
    return out1, out2


def shap_vec(Xd, Y):
    """Kepentingan SHAP linear bertanda, dinormalisasi per respons; vektor gabungan."""
    B = fit(Xd, Y)[1:]; m = np.abs(Xd[:, 1:] - Xd[:, 1:].mean(0)).mean(0)[:, None]
    imp = B * m; return imp / np.abs(imp).sum(0, keepdims=True)


def tv(a, b):
    return 0.5 * np.abs(a - b).sum(0).mean()


def corrupt(G, kind, idx, rng, Gpool):
    G = G.copy()
    if kind == 'tukar CE/RE':
        G[idx, 1], G[idx, 2] = G[idx, 2].copy(), G[idx, 1].copy()
    elif kind == 'ID desain tertukar':
        # derangement di antara sensor terpilih; bila hanya satu, ambil desain lain dari kumpulan
        if len(idx) == 1:
            G[idx] = Gpool[rng.integers(len(Gpool))]
        else:
            p = rng.permutation(len(idx))
            while (p == np.arange(len(idx))).any(): p = rng.permutation(len(idx))
            G[idx] = G[idx][p]
    elif kind == 'salah satuan luas WE (x10)':
        G[idx, 0] = G[idx, 0] * 10
    return G


def one_rep(df, kind, frac, rep, B=200, alpha=0.05):
    rng = np.random.default_rng(10_000 * rep + int(frac * 1000) + sum(map(ord, kind)))
    des = np.unique(df.desain); ref = df.desain.isin(rng.choice(des, len(des) // 2, replace=False)).values
    Gall = df[['AWE', 'ACE', 'ARE', 'g']].values.astype(float); Y = df[RESP].values
    Gr, Yr = Gall[ref], Y[ref]; Ga0, Ya = Gall[~ref], Y[~ref]
    m = 0 if frac == 0 else max(1, int(round(frac * len(Ga0)))); bad = np.zeros(len(Ga0), bool); bad[rng.choice(len(Ga0), m, replace=False)] = True
    Ga = corrupt(Ga0, kind, np.where(bad)[0], rng, Gall)
    Xr, Xa = design(Gr), design(Ga)
    # kalibrasi pada rujukan bersih (out-of-fold)
    Rr, Rr_sw = oof_resid(Xr, Yr, df.desain.values[ref], seed=rep); S = np.cov(Rr, rowvar=False)
    br = fit(Xr, Yr)
    d_r, d_r_sw = mahal_loo(Rr, Rr_sw); sw_r = d_r - d_r_sw
    k = min(len(d_r), int(np.ceil((len(d_r) + 1) * (1 - alpha / 2))))   # k-te statistik terurut (konformal terpisah)
    tau_res = np.sort(d_r)[k - 1]; tau_sw = np.sort(sw_r)[k - 1]
    # skor audit
    Ra = Ya - Xa @ br; Xa_sw = Xa.copy(); Xa_sw[:, [2, 3]] = Xa[:, [3, 2]]
    d_a = mahal(Ra, S); sw_a = d_a - mahal(Ya - Xa_sw @ br, S)
    flag = (d_a > tau_res) | (sw_a > tau_sw)
    out = dict(jenis=kind, p=frac, rep=rep, n_audit=len(Ga), n_salah=int(bad.sum()),
               sens=flag[bad].mean() if bad.any() else np.nan, fpr=flag[~bad].mean(),
               sens_residual=(d_a > tau_res)[bad].mean() if bad.any() else np.nan, sens_tukar=(sw_a > tau_sw)[bad].mean() if bad.any() else np.nan,
               auc_residual=roc_auc_score(bad, d_a) if 0 < bad.sum() < len(bad) else np.nan,
               auc_tukar=roc_auc_score(bad, sw_a) if 0 < bad.sum() < len(bad) else np.nan)
    # tingkat batch: uji permutasi pergeseran penjelasan
    Xp = np.vstack([Xr, Xa]); Yp = np.vstack([Yr, Ya]); nr = len(Xr)
    obs = tv(shap_vec(Xr, Yr), shap_vec(Xa, Ya)); cnt = 0
    for _ in range(B):
        p = rng.permutation(len(Xp)); a, b = p[:nr], p[nr:]
        cnt += tv(shap_vec(Xp[a], Yp[a]), shap_vec(Xp[b], Yp[b])) >= obs
    out['tv_batch'] = obs; out['p_batch'] = (1 + cnt) / (1 + B); out['batch_ditandai'] = out['p_batch'] < alpha
    return out


def clean_rep(df, rep, B=200, alpha=0.05):
    """Tanpa kesalahan: laju alarm palsu sensor dan batch."""
    r = one_rep(df, 'tukar CE/RE', 0.0, rep, B, alpha)
    return r
