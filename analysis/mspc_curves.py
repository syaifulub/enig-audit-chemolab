"""Batas kendali pada laju alarm palsu yang sama: konformal vs Hotelling T² vs chi².

Untuk tiap replikasi disimpan skor kalibrasi (LOO, out-of-fold) dan skor audit, sehingga ambang
dapat dihitung untuk banyak alpha tanpa mengulang pencocokan model. Replikasi dan seed sama
dengan audit_mspc_replikasi.csv.
"""
import numpy as np, pandas as pd
from scipy import stats
import audit_dua_tingkat as AU

ALPHAS = np.r_[0.002, 0.005, np.arange(0.01, 0.301, 0.01)]


def rep_scores(df, kind, frac, rep):
    rng = np.random.default_rng(10_000 * rep + int(frac * 1000) + sum(map(ord, kind)))
    des = np.unique(df.desain); ref = df.desain.isin(rng.choice(des, len(des) // 2, replace=False)).values
    Gall = df[['AWE', 'ACE', 'ARE', 'g']].values.astype(float); Y = df[AU.RESP].values
    Gr, Yr = Gall[ref], Y[ref]; Ga0, Ya = Gall[~ref], Y[~ref]
    m = 0 if frac == 0 else max(1, int(round(frac * len(Ga0)))); bad = np.zeros(len(Ga0), bool); bad[rng.choice(len(Ga0), m, replace=False)] = True
    Ga = AU.corrupt(Ga0, kind, np.where(bad)[0], rng, Gall); Xr, Xa = AU.design(Gr), AU.design(Ga)
    Rr, Rr_sw = AU.oof_resid(Xr, Yr, df.desain.values[ref], seed=rep); S = np.cov(Rr, rowvar=False); br = AU.fit(Xr, Yr)
    d_r, _ = AU.mahal_loo(Rr, Rr_sw)
    d_a = AU.mahal(Ya - Xa @ br, S)
    # residual dalam-sampel rujukan dengan model penuh (untuk menjelaskan konservatisme)
    d_in = AU.mahal(Yr - Xr @ br, S)
    return d_r, d_a, bad, d_in


def thresholds(d_r, n, p, a):
    k = min(n, int(np.ceil((n + 1) * (1 - a))))            # k-te statistik terurut (konformal terpisah)
    return dict(conformal=np.sort(d_r)[k - 1],
                T2_F=np.sqrt(p * (n + 1) * (n - 1) / (n * (n - p)) * stats.f.ppf(1 - a, p, n - p)),
                chi2=np.sqrt(stats.chi2.ppf(1 - a, p)))


def run(df):
    rows = []; diag = []
    conds = [('bersih', 'tukar CE/RE', 0.0, 500)] + [(k, k, f, 300) for k in ['tukar CE/RE', 'ID desain tertukar', 'salah satuan luas WE (x10)'] for f in [0.05, 0.10, 0.20, 0.30, 0.50]]
    for lab, kind, frac, nrep in conds:
        for r in range(nrep):
            d_r, d_a, bad, d_in = rep_scores(df, kind, frac, r); n, p = len(d_r), 4
            if frac == 0:
                diag.append(dict(rep=r, med_cal=np.median(d_r), med_audit=np.median(d_a), med_insample=np.median(d_in)))
            for a in ALPHAS:
                for nm, tau in thresholds(d_r, n, p, a).items():
                    fl = d_a > tau
                    rows.append(dict(jenis=lab if frac == 0 else kind, p=frac, rep=r, alpha=a, limit=nm,
                                     fpr=fl[~bad].mean(), sens=fl[bad].mean() if bad.any() else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(diag)
