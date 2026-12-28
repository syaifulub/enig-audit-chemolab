"""Audit Corn versi 2.

(1) Konformal Mondrian per instrumen: ambang untuk unit audit dari instrumen c dihitung hanya dari skor
    kalibrasi unit rujukan instrumen c (satu spektrum per sampel), sehingga unit audit dan kalibrasi dapat
    dipertukarkan pada tingkat sampel.
(2) Arah residual:
    'forward'  : metadata (nilai rujukan + instrumen) -> 4 skor PCA variabel jendela (seperti versi 1);
    'inverse'  : arah kalibrasi NIR: nilai rujukan diprediksi dari variabel jendela + indikator instrumen
                 dengan PLS2 (jumlah komponen tetap, 8); residual = nilai tercatat - prediksi.
    Skor kontrafaktual: indikator instrumen dibalik.
Uji batch tidak diubah (corn_audit.one_rep), sehingga hanya tingkat sensor yang dihitung di sini.
"""
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import roc_auc_score
import corn_audit as CA


def _pls(X, Y, ncomp):
    mu, sd = X.mean(0), X.std(0) + 1e-12; my, sy = Y.mean(0), Y.std(0) + 1e-12
    m = PLSRegression(n_components=ncomp, scale=False).fit((X - mu) / sd, (Y - my) / sy)
    return lambda Z: my + m.predict((Z - mu) / sd) * sy


def one_rep(W, Ymeta, inst, sample, kind, frac, rep, direction='inverse', mondrian=True, alpha=0.05, k=5, ncomp=8, npc=4):
    rng = np.random.default_rng(10_000 * rep + int(frac * 1000) + sum(map(ord, kind)))
    us = np.unique(sample); ref = np.isin(sample, rng.choice(us, len(us) // 2, replace=False))
    Ymr, ir = Ymeta[ref], inst[ref]; Yma0, ia0 = Ymeta[~ref], inst[~ref]
    na = (~ref).sum(); m = 0 if frac == 0 else max(1, int(round(frac * na)))
    bad = np.zeros(na, bool); bad[rng.choice(na, m, replace=False)] = True
    Yma, ia = CA.corrupt(Yma0, ia0, kind, np.where(bad)[0], rng)
    Wr, Wa = W[ref], W[~ref]
    g = sample[ref]; r2 = np.random.default_rng(rep); ug = np.unique(g); f = dict(zip(ug, r2.permutation(len(ug)) % k)); fid = np.array([f[x] for x in g])
    if direction == 'forward':
        mu = Wr.mean(0); V = np.linalg.svd(Wr - mu, full_matrices=False)[2][:npc].T
        Rr_, Ra_ = (Wr - mu) @ V, (Wa - mu) @ V
        Xr, Xa = CA.design(Ymr, ir), CA.design(Yma, ia)
        R = np.zeros_like(Rr_); Rs = np.zeros_like(Rr_)
        for i in range(k):
            tr = fid != i; b = CA.fit(Xr[tr], Rr_[tr])
            R[~tr] = Rr_[~tr] - Xr[~tr] @ b; Rs[~tr] = Rr_[~tr] - CA.flip(Xr)[~tr] @ b
        b = CA.fit(Xr, Rr_); Ea = Ra_ - Xa @ b; Eas = Ra_ - CA.flip(Xa) @ b
    else:
        Zr = np.c_[Wr, ir]; Zrs = np.c_[Wr, 1 - ir]
        R = np.zeros_like(Ymr); Rs = np.zeros_like(Ymr)
        for i in range(k):
            tr = fid != i; fm = _pls(Zr[tr], Ymr[tr], ncomp)
            R[~tr] = Ymr[~tr] - fm(Zr[~tr]); Rs[~tr] = Ymr[~tr] - fm(Zrs[~tr])
        fm = _pls(Zr, Ymr, ncomp)
        Ea = Yma - fm(np.c_[Wa, ia]); Eas = Yma - fm(np.c_[Wa, 1 - ia])
    S = np.cov(R, rowvar=False)
    d_r, d_rs = CA.mahal_loo(R, Rs); sw_r = d_r - d_rs
    d_a = CA.mahal(Ea, S); sw_a = d_a - CA.mahal(Eas, S)
    groups = [(ir == c, ia == c) for c in (0, 1)] if mondrian else [(np.ones(len(ir), bool), np.ones(na, bool))]
    flag = np.zeros(na, bool)
    for gr, ga in groups:
        n = gr.sum(); kk = min(n, int(np.ceil((n + 1) * (1 - alpha / 2))))
        td = np.sort(d_r[gr])[kk - 1]; ts = np.sort(sw_r[gr])[kk - 1]
        flag[ga] = (d_a[ga] > td) | (sw_a[ga] > ts)
    return dict(jenis=kind, p=frac, rep=rep, direction=direction, mondrian=mondrian,
                fpr=flag[~bad].mean(), sens=flag[bad].mean() if bad.any() else np.nan,
                auc_residual=roc_auc_score(bad, d_a) if 0 < bad.sum() < na else np.nan,
                auc_swap=roc_auc_score(bad, sw_a) if 0 < bad.sum() < na else np.nan)
