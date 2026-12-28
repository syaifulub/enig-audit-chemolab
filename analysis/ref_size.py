"""Reference-set size and detection power under Proposition 2.

For each error type, the non-centralities delta^2 of the corrupted units are collected from the replicates of the
article (fraction 10%, first 100 replicates; sensor: forward residual of the four responses; corn: calibration-
direction residual of the four reference values). For a reference set of n units the conformal limit of the residual
score is approximated by the k-th of n order statistics, k = ceil((n+1)(1 - a)), of the clean Hotelling T^2 law,
q(n-1)/(n-q) F(q, n-q), and the predicted power is the mean over units of P(T^2(delta^2) > limit), with T^2 following
the non-central F law. The limit does not exist for n < 1/a - 1."""
import numpy as np
from scipy import stats
import audit_dua_tingkat as AU, corn_audit as CA, corn_audit2 as CA2


def sensor_delta2(df, kind, frac=0.1, reps=range(100)):
    out = []
    for rep in reps:
        rng = np.random.default_rng(10_000 * rep + int(frac * 1000) + sum(map(ord, kind)))
        des = np.unique(df.desain); ref = df.desain.isin(rng.choice(des, len(des) // 2, replace=False)).values
        Gall = df[['AWE', 'ACE', 'ARE', 'g']].values.astype(float); Y = df[AU.RESP].values
        Gr, Yr = Gall[ref], Y[ref]; Ga0 = Gall[~ref]
        m = max(1, int(round(frac * len(Ga0)))); bad = np.zeros(len(Ga0), bool); bad[rng.choice(len(Ga0), m, replace=False)] = True
        Ga = AU.corrupt(Ga0, kind, np.where(bad)[0], rng, Gall)
        Xr = AU.design(Gr); Rr, _ = AU.oof_resid(Xr, Yr, df.desain.values[ref], seed=rep); S = np.cov(Rr, rowvar=False); br = AU.fit(Xr, Yr)
        Dmu = (AU.design(Ga0[bad]) - AU.design(Ga[bad])) @ br
        out += list(np.einsum('ij,jk,ik->i', Dmu, np.linalg.inv(S), Dmu))
    return np.array(out)


def corn_delta2(W, Ymeta, inst, sample, kind, frac=0.1, reps=range(100), k=5, ncomp=8):
    out = []
    for rep in reps:
        rng = np.random.default_rng(10_000 * rep + int(frac * 1000) + sum(map(ord, kind)))
        us = np.unique(sample); ref = np.isin(sample, rng.choice(us, len(us) // 2, replace=False))
        Ymr, ir = Ymeta[ref], inst[ref]; Yma0, ia0 = Ymeta[~ref], inst[~ref]
        na = (~ref).sum(); m = max(1, int(round(frac * na))); bad = np.zeros(na, bool); bad[rng.choice(na, m, replace=False)] = True
        Yma, ia = CA.corrupt(Yma0, ia0, kind, np.where(bad)[0], rng)
        Wr, Wa = W[ref], W[~ref]
        g = sample[ref]; r2 = np.random.default_rng(rep); ug = np.unique(g); f = dict(zip(ug, r2.permutation(len(ug)) % k)); fid = np.array([f[x] for x in g])
        Zr = np.c_[Wr, ir]; R = np.zeros_like(Ymr)
        for i in range(k):
            tr = fid != i; fm = CA2._pls(Zr[tr], Ymr[tr], ncomp); R[~tr] = Ymr[~tr] - fm(Zr[~tr])
        fm = CA2._pls(Zr, Ymr, ncomp); S = np.cov(R, rowvar=False)
        D = ((Yma - fm(np.c_[Wa, ia])) - (Yma0 - fm(np.c_[Wa, ia0])))[bad]
        out += list(np.einsum('ij,jk,ik->i', D, np.linalg.inv(S), D))
    return np.array(out)


def power_curve(delta2, q, ns, a=0.025):
    out = []
    for n in ns:
        k = int(np.ceil((n + 1) * (1 - a)))
        if k > n or n <= q + 1: out.append(0.0); continue
        c = q * (n - 1) / (n - q); lim = c * stats.f.ppf(k / (n + 1), q, n - q)
        out.append(float(stats.ncf.sf(lim / c, q, n - q, delta2).mean()))
    return np.array(out)
