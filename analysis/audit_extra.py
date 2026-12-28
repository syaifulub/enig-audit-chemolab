"""Tambahan untuk audit: (1) statistik Q-residual (SPE) per unit dengan batas Box dan batas konformal;
(2) dua uji batch pembanding untuk uji SHAP-shift: Hotelling T² dua-sampel pada vektor residual
(rujukan out-of-fold vs audit) dan uji permutasi rata-rata jarak residual unit audit.

Urutan pemakaian generator acak sama dengan audit_dua_tingkat.one_rep (sensor) dan corn_audit.one_rep
(Corn), sehingga pembagian, kesalahan yang disuntikkan, permutasi dan p-nilai SHAP-shift identik dengan
analisis yang sudah dilaporkan; statistik pembanding dihitung pada permutasi yang sama.
"""
import numpy as np
from scipy import stats
import audit_dua_tingkat as AU
import corn_audit as CA

ALPHAS = np.r_[0.002, 0.005, np.arange(0.01, 0.301, 0.01)]


def hotelling2(R1, R2):
    """Uji Hotelling T² dua-sampel (kovarians gabungan); p-nilai dari distribusi F."""
    n1, n2, p = len(R1), len(R2), R1.shape[1]
    d = R1.mean(0) - R2.mean(0)
    Sp = ((n1 - 1) * np.cov(R1, rowvar=False) + (n2 - 1) * np.cov(R2, rowvar=False)) / (n1 + n2 - 2)
    T2 = n1 * n2 / (n1 + n2) * d @ np.linalg.solve(Sp, d)
    F = (n1 + n2 - p - 1) / (p * (n1 + n2 - 2)) * T2
    return stats.f.sf(F, p, n1 + n2 - p - 1)


def mean_resid_dist(Xr, Yr, Xa, Ya, fitf, mahalf):
    b = fitf(Xr, Yr); Er = Yr - Xr @ b
    return mahalf(Ya - Xa @ b, np.cov(Er, rowvar=False)).mean()


def q_scores(Rr, Ra):
    """Q = jumlah kuadrat residual terstandar; kalibrasi dengan simpangan baku tanpa unit itu sendiri."""
    sd = Rr.std(0, ddof=1)
    qa = ((Ra / sd) ** 2).sum(1)
    qc = np.empty(len(Rr))
    for i in range(len(Rr)):
        sdi = np.delete(Rr, i, 0).std(0, ddof=1); qc[i] = ((Rr[i] / sdi) ** 2).sum()
    return qc, qa


def q_limits(qc, a):
    m, v = qc.mean(), qc.var(ddof=1); g, h = v / (2 * m), 2 * m * m / v      # Box (1954); Nomikos & MacGregor (1995)
    n = len(qc); k = min(n, int(np.ceil((n + 1) * (1 - a))))
    return dict(Q_box=g * stats.chi2.ppf(1 - a, h), Q_conformal=np.sort(qc)[k - 1])


def sensor_rep(df, kind, frac, rep, B=500, alpha=0.05):
    rng = np.random.default_rng(10_000 * rep + int(frac * 1000) + sum(map(ord, kind)))
    des = np.unique(df.desain); ref = df.desain.isin(rng.choice(des, len(des) // 2, replace=False)).values
    Gall = df[['AWE', 'ACE', 'ARE', 'g']].values.astype(float); Y = df[AU.RESP].values
    Gr, Yr = Gall[ref], Y[ref]; Ga0, Ya = Gall[~ref], Y[~ref]
    m = 0 if frac == 0 else max(1, int(round(frac * len(Ga0)))); bad = np.zeros(len(Ga0), bool); bad[rng.choice(len(Ga0), m, replace=False)] = True
    Ga = AU.corrupt(Ga0, kind, np.where(bad)[0], rng, Gall)
    Xr, Xa = AU.design(Gr), AU.design(Ga)
    Rr, _ = AU.oof_resid(Xr, Yr, df.desain.values[ref], seed=rep)
    br = AU.fit(Xr, Yr); Ra = Ya - Xa @ br
    # per-unit Q statistic over nominal levels
    qc, qa = q_scores(Rr, Ra); curve = []
    for a in ALPHAS:
        for nm, tau in q_limits(qc, a).items():
            fl = qa > tau
            curve.append(dict(alpha=a, limit=nm, fpr=fl[~bad].mean(), sens=fl[bad].mean() if bad.any() else np.nan))
    # batch level: SHAP shift (as reported), Hotelling T², permutation of mean residual distance
    Xp = np.vstack([Xr, Xa]); Yp = np.vstack([Yr, Ya]); nr = len(Xr)
    obs_shap = AU.tv(AU.shap_vec(Xr, Yr), AU.shap_vec(Xa, Ya))
    obs_res = mean_resid_dist(Xr, Yr, Xa, Ya, AU.fit, AU.mahal)
    c_shap = c_res = 0
    for _ in range(B):
        p = rng.permutation(len(Xp)); a_, b_ = p[:nr], p[nr:]
        c_shap += AU.tv(AU.shap_vec(Xp[a_], Yp[a_]), AU.shap_vec(Xp[b_], Yp[b_])) >= obs_shap
        c_res += mean_resid_dist(Xp[a_], Yp[a_], Xp[b_], Yp[b_], AU.fit, AU.mahal) >= obs_res
    out = dict(jenis=kind, p=frac, rep=rep, p_shap=(1 + c_shap) / (1 + B), p_resperm=(1 + c_res) / (1 + B),
               p_hotelling=hotelling2(Rr, Ra))
    return out, curve


def corn_rep(W, Ymeta, inst, sample, kind, frac, rep, B=200, k=5, ncomp=4):
    rng = np.random.default_rng(10_000 * rep + int(frac * 1000) + sum(map(ord, kind)))
    us = np.unique(sample); ref = np.isin(sample, rng.choice(us, len(us) // 2, replace=False))
    mu = W[ref].mean(0); V = np.linalg.svd(W[ref] - mu, full_matrices=False)[2][:ncomp].T
    Yr_all = (W - mu) @ V
    Ymr, ir = Ymeta[ref], inst[ref]; Yma0, ia0 = Ymeta[~ref], inst[~ref]
    na = (~ref).sum(); m = 0 if frac == 0 else max(1, int(round(frac * na)))
    bad = np.zeros(na, bool); bad[rng.choice(na, m, replace=False)] = True
    Yma, ia = CA.corrupt(Yma0, ia0, kind, np.where(bad)[0], rng)
    Xr, Xa = CA.design(Ymr, ir), CA.design(Yma, ia); Yr, Ya = Yr_all[ref], Yr_all[~ref]
    g = sample[ref]; r2 = np.random.default_rng(rep); ug = np.unique(g); f = dict(zip(ug, r2.permutation(len(ug)) % k)); fid = np.array([f[x] for x in g])
    R = np.zeros_like(Yr)
    for i in range(k):
        tr = fid != i; b = CA.fit(Xr[tr], Yr[tr]); R[~tr] = Yr[~tr] - Xr[~tr] @ b
    br = CA.fit(Xr, Yr); Ea = Ya - Xa @ br
    Xp = np.vstack([Xr, Xa]); Yp = np.vstack([Yr, Ya]); sp = np.r_[sample[ref], sample[~ref]]
    usp = np.unique(sp); nrs = len(np.unique(sample[ref]))
    obs_shap = CA.tv(CA.shap_vec(Xr, Yr), CA.shap_vec(Xa, Ya))
    obs_res = mean_resid_dist(Xr, Yr, Xa, Ya, CA.fit, CA.mahal)
    c_shap = c_res = 0
    for _ in range(B):
        ga = np.isin(sp, rng.permutation(usp)[:nrs])
        c_shap += CA.tv(CA.shap_vec(Xp[ga], Yp[ga]), CA.shap_vec(Xp[~ga], Yp[~ga])) >= obs_shap
        c_res += mean_resid_dist(Xp[ga], Yp[ga], Xp[~ga], Yp[~ga], CA.fit, CA.mahal) >= obs_res
    return dict(jenis=kind, p=frac, rep=rep, p_shap=(1 + c_shap) / (1 + B), p_resperm=(1 + c_res) / (1 + B),
                p_hotelling=hotelling2(R, Ea))
