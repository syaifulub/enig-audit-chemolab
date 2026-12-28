"""Explanation stability of a variable subset across two campaigns (or instruments).

For a subset S, ridge models (alpha = 1, variables standardised within each training set) are fitted separately to
the training units of each campaign in every cross-validation fold. The signed linear-SHAP importance of variable j
is beta_j * mean|z_j|; normalised to unit L1 norm it gives a profile per campaign. The instability f2 is the mean
over folds of the mean pairwise total-variation distance between the profiles of the campaigns, in [0, 1]; with two
campaigns this is the total-variation distance between the two profiles. The accuracy objective f1 is the
cross-validated RMSE of a ridge model on both campaigns pooled, and f3 = |S| / p.

``SubsetProblem`` precomputes Gram matrices per fold so that a subset is evaluated in O(|S|^3) per fold, and
``enumerate_size`` evaluates all subsets of one size in vectorised batches.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np


def _prep(X, y, Xt=None, yt=None):
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd; ym = y.mean()
    out = dict(G=Z.T @ Z, c=Z.T @ (y - ym), ym=ym, mabs=np.abs(Z).mean(0))
    if Xt is not None:
        out["Zt"] = (Xt - mu) / sd; out["yt"] = yt
    return out


class SubsetProblem:
    """Three-objective subset problem (f1, f2, f3).

    Parameters
    ----------
    X : (n, p) variables; y : (n,) target; campaign : (n,) labels of two or more campaigns or instruments;
    groups : (n,) fold groups (for example, sensor design or sample, so that linked units stay in one fold);
    k : folds; alpha : ridge penalty; centred : centre the variables on their own campaign's mean before computing
    f1 (label-free; the accuracy after target centring at deployment). f2 does not depend on centring.
    """

    def __init__(self, X, y, campaign, groups=None, k=5, alpha=1.0, seed=0, centred=False):
        self.X = np.asarray(X, float); self.y = np.asarray(y, float)
        labels, self.camp = np.unique(np.asarray(campaign), return_inverse=True); self.C = len(labels)
        if self.C < 2:
            raise ValueError("at least two campaigns are needed")
        self.pairs = [(a, b) for a in range(self.C) for b in range(a + 1, self.C)]
        Xp = self.X.copy()
        if centred:
            for c in range(self.C):
                Xp[self.camp == c] -= self.X[self.camp == c].mean(0)
        groups = np.arange(len(self.y)) if groups is None else np.asarray(groups)
        rng = np.random.default_rng(seed); ug = np.unique(groups); f = dict(zip(ug, rng.permutation(len(ug)) % k))
        self.fold = np.array([f[g] for g in groups]); self.k = k; self.alpha = alpha; self.p = self.X.shape[1]
        self.parts = []
        for i in range(k):
            tr = self.fold != i
            P = {"pool": _prep(Xp[tr], self.y[tr], Xp[~tr], self.y[~tr])}
            for c in range(self.C):
                t = tr & (self.camp == c); P[c] = _prep(self.X[t], self.y[t])
            self.parts.append(P)

    def _solve(self, P, S):
        return np.linalg.solve(P["G"][np.ix_(S, S)] + self.alpha * np.eye(len(S)), P["c"][S])

    def importance_profiles(self, mask):
        """Normalised signed importance profiles (folds x campaigns x |S|)."""
        S = np.where(np.asarray(mask, bool))[0]; out = []
        for P in self.parts:
            prof = []
            for c in range(self.C):
                b = self._solve(P[c], S); imp = b * P[c]["mabs"][S]; prof.append(imp / (np.abs(imp).sum() + 1e-12))
            out.append(prof)
        return np.array(out)

    def evaluate(self, mask):
        mask = np.asarray(mask, bool)
        if not mask.any():
            raise ValueError("empty subset")
        S = np.where(mask)[0]; se = 0.0
        for P in self.parts:
            b = self._solve(P["pool"], S); r = P["pool"]["yt"] - (P["pool"]["ym"] + P["pool"]["Zt"][:, S] @ b); se += (r ** 2).sum()
        prof = self.importance_profiles(mask)
        f2 = np.mean([0.5 * np.abs(prof[:, a] - prof[:, b]).sum(1) for a, b in self.pairs], axis=0).mean()
        return float(np.sqrt(se / len(self.y))), float(f2), len(S) / self.p

    def enumerate_size(self, size, chunk=20000):
        """All subsets of one size: (index array, f1, f2)."""
        combs = np.array(list(combinations(range(self.p), size)), dtype=np.int32)
        f1 = np.empty(len(combs)); f2 = np.empty(len(combs)); I = np.eye(size) * self.alpha
        for s in range(0, len(combs), chunk):
            C = combs[s:s + chunk]; se = np.zeros(len(C)); inst = np.zeros(len(C))
            for P in self.parts:
                Q = P["pool"]; G = Q["G"][C[:, :, None], C[:, None, :]] + I
                b = np.linalg.solve(G, Q["c"][C][..., None])[..., 0]
                pred = Q["ym"] + np.einsum("tmk,mk->tm", Q["Zt"][:, C], b); se += ((Q["yt"][:, None] - pred) ** 2).sum(0)
                prof = []
                for c in range(self.C):
                    R = P[c]; G = R["G"][C[:, :, None], C[:, None, :]] + I
                    bc = np.linalg.solve(G, R["c"][C][..., None])[..., 0]; imp = bc * R["mabs"][C]
                    prof.append(imp / (np.abs(imp).sum(1, keepdims=True) + 1e-12))
                inst += np.mean([0.5 * np.abs(prof[a] - prof[b]).sum(1) for a, b in self.pairs], axis=0)
            f1[s:s + chunk] = np.sqrt(se / len(self.y)); f2[s:s + chunk] = inst / self.k
        return combs, f1, f2
