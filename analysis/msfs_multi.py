"""Generalised selection problem: C >= 2 campaigns (or instruments) and an optional label-free centring.

f1: cross-validated RMSE of a ridge model on all campaigns pooled (alpha = 1, standardised in each training fold);
    with centred=True the variables are first centred on the mean of their own campaign (computed from all units of
    the problem, no labels used), which is what target centring does at deployment.
f2: mean over folds of the mean pairwise total-variation distance between the normalised signed linear-SHAP
    importance profiles of ridge models fitted separately to each campaign's training units. For C = 2 this is the
    f2 of the article. Because the variables are standardised within each campaign, f2 does not depend on centring.
f3: |S| / p.
"""
import numpy as np
from itertools import combinations
from msfs_problem import ALPHA


def _prep(X, y, Xt=None, yt=None):
    mu, sd = X.mean(0), X.std(0) + 1e-12; Z = (X - mu) / sd; ym = y.mean()
    out = dict(G=Z.T @ Z, c=Z.T @ (y - ym), ym=ym, mabs=np.abs(Z).mean(0))
    if Xt is not None:
        out['Zt'] = (Xt - mu) / sd; out['yt'] = yt
    return out


class MultiProblem:
    def __init__(self, F, y, camp, groups, k=5, seed=0, centred=False):
        F = np.asarray(F, float); self.y = np.asarray(y, float); self.camp = np.asarray(camp, int)
        self.cs = np.unique(self.camp); self.pairs = list(combinations(range(len(self.cs)), 2))
        Fp = F.copy()
        if centred:
            for c in self.cs:
                Fp[self.camp == c] -= F[self.camp == c].mean(0)
        rng = np.random.default_rng(seed); ug = np.unique(groups); f = dict(zip(ug, rng.permutation(len(ug)) % k))
        self.fold = np.array([f[g] for g in groups]); self.k = k; self.n = F.shape[1]
        self.cache = {}; self.nevals = 0; self.parts = []
        for i in range(k):
            tr = self.fold != i
            P = {'pool': _prep(Fp[tr], self.y[tr], Fp[~tr], self.y[~tr])}
            for j, c in enumerate(self.cs):
                t = tr & (self.camp == c); P[j] = _prep(F[t], self.y[t])
            self.parts.append(P)

    def _solve(self, P, S):
        return np.linalg.solve(P['G'][np.ix_(S, S)] + ALPHA * np.eye(len(S)), P['c'][S])

    def evaluate(self, mask):
        mask = np.asarray(mask, bool)
        if not mask.any(): mask = mask.copy(); mask[0] = True
        key = mask.tobytes()
        if key in self.cache: return self.cache[key]
        self.nevals += 1; S = np.where(mask)[0]; se = 0.0; inst = []
        for P in self.parts:
            b = self._solve(P['pool'], S); r = P['pool']['yt'] - (P['pool']['ym'] + P['pool']['Zt'][:, S] @ b); se += (r ** 2).sum()
            prof = []
            for j in range(len(self.cs)):
                bc = self._solve(P[j], S); imp = bc * P[j]['mabs'][S]; prof.append(imp / (np.abs(imp).sum() + 1e-12))
            inst.append(np.mean([0.5 * np.abs(prof[a] - prof[b]).sum() for a, b in self.pairs]))
        out = (float(np.sqrt(se / len(self.y))), float(np.mean(inst)), float(len(S) / self.n))
        self.cache[key] = out; return out

    def enumerate_size(self, size, chunk=20000):
        combs = np.array(list(combinations(range(self.n), size)), dtype=np.int32)
        f1 = np.empty(len(combs)); f2 = np.empty(len(combs)); I = np.eye(size) * ALPHA
        for s in range(0, len(combs), chunk):
            C = combs[s:s + chunk]; se = np.zeros(len(C)); inst = np.zeros(len(C))
            for P in self.parts:
                Q = P['pool']; G = Q['G'][C[:, :, None], C[:, None, :]] + I
                b = np.linalg.solve(G, Q['c'][C][..., None])[..., 0]
                pred = Q['ym'] + np.einsum('tmk,mk->tm', Q['Zt'][:, C], b); se += ((Q['yt'][:, None] - pred) ** 2).sum(0)
                prof = []
                for j in range(len(self.cs)):
                    R = P[j]; G = R['G'][C[:, :, None], C[:, None, :]] + I
                    bc = np.linalg.solve(G, R['c'][C][..., None])[..., 0]; imp = bc * R['mabs'][C]
                    prof.append(imp / (np.abs(imp).sum(1, keepdims=True) + 1e-12))
                inst += np.mean([0.5 * np.abs(prof[a] - prof[b]).sum(1) for a, b in self.pairs], axis=0)
            f1[s:s + chunk] = np.sqrt(se / len(self.y)); f2[s:s + chunk] = inst / self.k
        return combs, f1, f2


def exact_front(P):
    """Non-dominated subsets over (f1, f2, size): staircase per size, then a full check. Returns (masks, F)."""
    cand_M, cand_F = [], []
    for size in range(1, P.n + 1):
        C, f1, f2 = P.enumerate_size(size)
        o = np.lexsort((f2, f1)); best = np.inf
        for j in o:
            if f2[j] < best - 1e-15:
                m = np.zeros(P.n, bool); m[C[j]] = True; cand_M.append(m); cand_F.append((f1[j], f2[j], size / P.n)); best = f2[j]
    M = np.array(cand_M); F = np.array(cand_F)
    nd = np.array([not np.any(np.all(F <= F[i], 1) & np.any(F < F[i], 1)) for i in range(len(F))])
    return M[nd], F[nd]


def knee(F):
    lo, hi = F.min(0), F.max(0); hi = np.where(hi > lo, hi, lo + 1)
    return int(np.argmin((((F - lo) / (hi - lo)) ** 2).sum(1)))
