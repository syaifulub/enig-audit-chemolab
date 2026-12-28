"""Audit dua tingkat pada Corn NIR (m5 dan mp6).

Unit = spektrum (sampel x instrumen). Metadata tercatat z = [1, moisture, oil, protein, starch, instrumen].
Respons = 4 skor PCA dari 20 variabel jendela (PCA dari unit rujukan). Model linear z -> respons hanya alat audit.
Kesalahan yang disuntikkan: label instrumen tertukar (analog peran CE/RE; skor kontrafaktual membalik
instrumen), ID sampel tertukar (derangement nilai rujukan), dan salah desimal (oil x10).
Ambang: konformal terpisah (statistik terurut ke-k) per skor pada alpha/2; tingkat batch: uji permutasi
pergeseran kepentingan SHAP linear bertanda.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

KINDS = ['instrument label swap', 'sample-ID mix-up', 'oil decimal slip (x10)']


def design(Ymeta, inst):
    return np.c_[np.ones(len(inst)), Ymeta, inst]


def fit(Xd, Y):
    return np.linalg.lstsq(Xd, Y, rcond=None)[0]


def mahal(R, S):
    Si = np.linalg.inv(S); return np.sqrt(np.einsum('ij,jk,ik->i', R, Si, R))


def mahal_loo(R, R2):
    o1 = np.empty(len(R)); o2 = np.empty(len(R))
    for i in range(len(R)):
        Si = np.linalg.inv(np.cov(np.delete(R, i, 0), rowvar=False))
        o1[i] = np.sqrt(R[i] @ Si @ R[i]); o2[i] = np.sqrt(R2[i] @ Si @ R2[i])
    return o1, o2


def flip(Xd):
    X = Xd.copy(); X[:, -1] = 1 - X[:, -1]; return X


def shap_vec(Xd, Y):
    B = fit(Xd, Y)[1:]; m = np.abs(Xd[:, 1:] - Xd[:, 1:].mean(0)).mean(0)[:, None]
    imp = B * m; return imp / (np.abs(imp).sum(0, keepdims=True) + 1e-12)


def tv(a, b):
    return 0.5 * np.abs(a - b).sum(0).mean()


def corrupt(Ym, inst, kind, idx, rng):
    Ym = Ym.copy(); inst = inst.copy()
    if kind == KINDS[0]:
        inst[idx] = 1 - inst[idx]
    elif kind == KINDS[1]:
        if len(idx) == 1:
            Ym[idx] = Ym[rng.integers(len(Ym))]
        else:
            p = rng.permutation(len(idx))
            while (p == np.arange(len(idx))).any(): p = rng.permutation(len(idx))
            Ym[idx] = Ym[idx][p]
    else:
        Ym[idx, 1] = Ym[idx, 1] * 10
    return Ym, inst


def one_rep(W, Ymeta, inst, sample, kind, frac, rep, B=200, alpha=0.05, k=5, ncomp=4):
    rng = np.random.default_rng(10_000 * rep + int(frac * 1000) + sum(map(ord, kind)))
    us = np.unique(sample); ref = np.isin(sample, rng.choice(us, len(us) // 2, replace=False))
    # responses: PCA scores from reference units
    mu = W[ref].mean(0); U, s, Vt = np.linalg.svd(W[ref] - mu, full_matrices=False); V = Vt[:ncomp].T
    Yr_all = (W - mu) @ V
    Ymr, ir = Ymeta[ref], inst[ref]; Yma0, ia0 = Ymeta[~ref], inst[~ref]
    na = (~ref).sum(); m = 0 if frac == 0 else max(1, int(round(frac * na)))
    bad = np.zeros(na, bool); bad[rng.choice(na, m, replace=False)] = True
    Yma, ia = corrupt(Yma0, ia0, kind, np.where(bad)[0], rng)
    Xr, Xa = design(Ymr, ir), design(Yma, ia); Yr, Ya = Yr_all[ref], Yr_all[~ref]
    # out-of-fold residuals on the reference, folds grouped by sample
    g = sample[ref]; r2 = np.random.default_rng(rep); ug = np.unique(g); f = dict(zip(ug, r2.permutation(len(ug)) % k)); fid = np.array([f[x] for x in g])
    R = np.zeros_like(Yr); Rs = np.zeros_like(Yr)
    for i in range(k):
        tr = fid != i; b = fit(Xr[tr], Yr[tr]); R[~tr] = Yr[~tr] - Xr[~tr] @ b; Rs[~tr] = Yr[~tr] - flip(Xr)[~tr] @ b
    S = np.cov(R, rowvar=False); br = fit(Xr, Yr)
    d_r, d_rs = mahal_loo(R, Rs); sw_r = d_r - d_rs
    kk = min(len(d_r), int(np.ceil((len(d_r) + 1) * (1 - alpha / 2))))
    tau_d = np.sort(d_r)[kk - 1]; tau_s = np.sort(sw_r)[kk - 1]
    d_a = mahal(Ya - Xa @ br, S); sw_a = d_a - mahal(Ya - flip(Xa) @ br, S)
    flag = (d_a > tau_d) | (sw_a > tau_s)
    out = dict(jenis=kind, p=frac, rep=rep, n_ref=int(ref.sum()), n_audit=int(na), n_bad=int(bad.sum()),
               fpr=flag[~bad].mean(), sens=flag[bad].mean() if bad.any() else np.nan,
               auc_residual=roc_auc_score(bad, d_a) if 0 < bad.sum() < na else np.nan,
               auc_swap=roc_auc_score(bad, sw_a) if 0 < bad.sum() < na else np.nan)
    # permutation of whole samples (both instrument spectra of a sample stay together), the exchangeable unit
    Xp = np.vstack([Xr, Xa]); Yp = np.vstack([Yr, Ya]); sp = np.r_[sample[ref], sample[~ref]]
    usp = np.unique(sp); nrs = len(np.unique(sample[ref]))
    obs = tv(shap_vec(Xr, Yr), shap_vec(Xa, Ya)); cnt = 0
    for _ in range(B):
        ga = np.isin(sp, rng.permutation(usp)[:nrs])
        cnt += tv(shap_vec(Xp[ga], Yp[ga]), shap_vec(Xp[~ga], Yp[~ga])) >= obs
    out['p_batch'] = (1 + cnt) / (1 + B); out['batch_flag'] = out['p_batch'] < alpha
    return out
