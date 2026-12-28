"""f2 dihitung dengan vektor regresi PLS sebagai pengganti Ridge (cek ketahanan kriteria stabilitas)."""
import numpy as np
from sklearn.cross_decomposition import PLSRegression


def f2_pls(P, mask, ncomp=2):
    """P: msfs_fast.FastProblem (memberi data, kampanye, dan fold yang sama). ncomp dibatasi oleh ukuran subset."""
    S = np.where(np.asarray(mask, bool))[0]; a = min(ncomp, len(S)); inst = []
    for i in range(P.k):
        tr = P.fold != i; Sv = []
        for c in (0, 1):
            t = tr & (P.camp == c); X = P.F[t][:, S]; mu, sd = X.mean(0), X.std(0) + 1e-12; Z = (X - mu) / sd
            m = PLSRegression(n_components=a, scale=False).fit(Z, P.y[t] - P.y[t].mean())
            b = np.ravel(m.coef_); imp = b * np.abs(Z).mean(0); Sv.append(imp / (np.abs(imp).sum() + 1e-12))
        inst.append(0.5 * np.abs(Sv[0] - Sv[1]).sum())
    return float(np.mean(inst))
