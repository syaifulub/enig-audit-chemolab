"""Varian cross-conformal untuk audit tingkat sensor.

Split-conformal (versi utama) memakai skor out-of-fold rujukan sebagai kalibrasi tetapi menilai unit audit
dengan model yang dilatih pada seluruh rujukan. Cross-conformal menilai unit audit dengan setiap model fold k
dan membandingkannya dengan skor kalibrasi fold k yang dihitung dengan model dan kovarians yang sama;
p-value digabung atas fold (Vovk 2015):
    p(x) = (1 + sum_k #{i in fold k : s_i >= s_k(x)}) / (n + 1).
Replikasi dan seed sama dengan audit utama dan audit_mspc_replikasi.csv.
"""
import numpy as np, pandas as pd
import audit_dua_tingkat as AU

ALPHAS = np.r_[0.002, 0.005, np.arange(0.01, 0.301, 0.01)]


def rep_scores(df, kind, frac, rep, k=5):
    rng = np.random.default_rng(10_000 * rep + int(frac * 1000) + sum(map(ord, kind)))
    des = np.unique(df.desain); ref = df.desain.isin(rng.choice(des, len(des) // 2, replace=False)).values
    Gall = df[['AWE', 'ACE', 'ARE', 'g']].values.astype(float); Y = df[AU.RESP].values
    Gr, Yr = Gall[ref], Y[ref]; Ga0, Ya = Gall[~ref], Y[~ref]
    m = 0 if frac == 0 else max(1, int(round(frac * len(Ga0)))); bad = np.zeros(len(Ga0), bool); bad[rng.choice(len(Ga0), m, replace=False)] = True
    Ga = AU.corrupt(Ga0, kind, np.where(bad)[0], rng, Gall); Xr, Xa = AU.design(Gr), AU.design(Ga)
    groups = df.desain.values[ref]
    # same fold assignment as AU.oof_resid(seed=rep)
    r2 = np.random.default_rng(rep); ug = np.unique(groups)
    f = dict(zip(ug, r2.permutation(len(ug)) % k)); fid = np.array([f[g] for g in groups])
    sw = lambda X: X[:, [0, 1, 3, 2, 4]]
    R = np.zeros_like(Yr); Rs = np.zeros_like(Yr); B = []
    for i in range(k):
        tr = fid != i; b = AU.fit(Xr[tr], Yr[tr]); B.append(b)
        R[~tr] = Yr[~tr] - Xr[~tr] @ b; Rs[~tr] = Yr[~tr] - sw(Xr)[~tr] @ b
    cal_d, cal_s, aud_d, aud_s = [], [], [], []
    for i in range(k):
        S = np.cov(R[fid != i], rowvar=False); b = B[i]; inf = fid == i
        dc = AU.mahal(R[inf], S); cal_d.append(dc); cal_s.append(dc - AU.mahal(Rs[inf], S))
        da = AU.mahal(Ya - Xa @ b, S); aud_d.append(da); aud_s.append(da - AU.mahal(Ya - sw(Xa) @ b, S))
    return cal_d, cal_s, aud_d, aud_s, bad


def pvals(cal, aud):
    n = sum(len(c) for c in cal)
    cnt = sum((c[None, :] >= a[:, None]).sum(1) for c, a in zip(cal, aud))
    return (1 + cnt) / (n + 1)


def run(df):
    rows = []; curves = []
    conds = [('bersih', 'tukar CE/RE', 0.0, 500)] + [(kd, kd, fr, 300) for kd in ['tukar CE/RE', 'ID desain tertukar', 'salah satuan luas WE (x10)'] for fr in [0.05, 0.10, 0.20, 0.30, 0.50]]
    for lab, kind, frac, nrep in conds:
        for r in range(nrep):
            cd, cs, ad, as_, bad = rep_scores(df, kind, frac, r)
            pd_, ps = pvals(cd, ad), pvals(cs, as_)
            flag = (pd_ <= 0.025) | (ps <= 0.025)           # full audit: both scores at alpha/2
            rows.append(dict(jenis=lab if frac == 0 else kind, p=frac, rep=r,
                             fpr=flag[~bad].mean(), sens=flag[bad].mean() if bad.any() else np.nan,
                             fpr_res=(pd_ <= 0.05)[~bad].mean(), sens_res=(pd_ <= 0.05)[bad].mean() if bad.any() else np.nan))
            for a in ALPHAS:
                fl = pd_ <= a
                curves.append(dict(jenis=lab if frac == 0 else kind, p=frac, rep=r, alpha=a, limit='cross_conformal',
                                   fpr=fl[~bad].mean(), sens=fl[bad].mean() if bad.any() else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(curves)
