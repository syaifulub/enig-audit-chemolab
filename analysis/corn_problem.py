"""ArrayProblem: evaluator msfs_fast.FastProblem untuk data berbentuk array (dua 'kampanye' = dua instrumen).

f1 = RMSE CV (fold dikelompokkan per sampel, kedua instrumen dipool), f2 = jarak total-variasi SHAP linear
bertanda antara model ridge per instrumen (hanya data latih), f3 = ukuran subset / p.
"""
import numpy as np
import msfs_fast as mf


class ArrayProblem(mf.FastProblem):
    def __init__(self, F, y, camp, groups, k=5, seed=0):
        self.F = np.asarray(F, float); self.y = np.asarray(y, float); self.camp = np.asarray(camp, int)
        rng = np.random.default_rng(seed); ug = np.unique(groups); f = dict(zip(ug, rng.permutation(len(ug)) % k))
        self.fold = np.array([f[g] for g in groups]); self.k = k; self.n = self.F.shape[1]
        self.cache = {}; self.info = {}; self.nevals = 0; self.parts = []
        for i in range(k):
            tr = self.fold != i; P = {'pool': self._prep(self.F[tr], self.y[tr], self.F[~tr], self.y[~tr])}
            for c in (0, 1):
                t = tr & (self.camp == c); P[c] = self._prep(self.F[t], self.y[t], None, None)
            self.parts.append(P)


def exact_front(P):
    """Semua 2^p - 1 subset; mengembalikan masker, f1, f2, f3 seluruh subset dan indeks front non-dominasi."""
    import msfs_algos as ma
    masks, F = [], []
    for kk in range(1, P.n + 1):
        C, f1, f2 = P.enumerate_size(kk)
        M = np.zeros((len(C), P.n), bool); M[np.repeat(np.arange(len(C)), kk), C.ravel()] = True
        masks.append(M); F.append(np.c_[f1, f2, np.full(len(C), kk / P.n)])
    M = np.vstack(masks); F = np.vstack(F)
    # front: non-dominated over (f1, f2, f3); per size keep candidates first for speed
    cand = []
    for kk in range(1, P.n + 1):
        idx = np.where(np.isclose(F[:, 2], kk / P.n))[0]; sub = F[idx][:, :2]
        o = np.lexsort((sub[:, 1], sub[:, 0])); best = np.inf; keep = []
        for j in o:
            if sub[j, 1] < best - 1e-15: keep.append(idx[j]); best = sub[j, 1]
        cand += keep
    cand = np.array(cand); Fc = F[cand]
    nd = np.ones(len(cand), bool)
    for a in range(len(cand)):
        dom = np.all(Fc <= Fc[a], 1) & np.any(Fc < Fc[a], 1)
        if dom.any(): nd[a] = False
    return M, F, cand[nd]


def knee(F):
    lo, hi = F.min(0), F.max(0); hi = np.where(hi > lo, hi, lo + 1)
    return int(np.argmin((((F - lo) / (hi - lo)) ** 2).sum(1)))
