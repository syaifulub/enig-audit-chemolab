"""Does the instability f2, computed on the selection half A (both campaigns labelled), predict the transfer error
of a subset on new designs/samples (half B) beyond what f1 and the subset size predict?

For each split (same halves as the nested transfer design: rng(500+split) for the sensor data, rng(700+s) for corn),
random subsets are drawn, stratified by size (up to N_PER_K per size). For each subset: f1, f2 on half A (fast
evaluator of the article) and the RMSE of a ridge model (alpha = 1, standardised on the source) trained on the source
campaign of half A and tested on the other campaign in half B, in both directions, without correction and after the
oracle bias correction (median test residual removed).
"""
import numpy as np, pandas as pd
from itertools import combinations
from math import comb
import msfs_problem as mp, msfs_fast as mf, corn_problem as CP

N_PER_K = 300


def sample_masks(p, rng, n_per_k=N_PER_K):
    out = []
    for k in range(1, p + 1):
        if comb(p, k) <= n_per_k:
            for c in combinations(range(p), k):
                m = np.zeros(p, bool); m[list(c)] = True; out.append(m)
        else:
            seen = set()
            while len(seen) < n_per_k:
                c = tuple(sorted(rng.choice(p, k, replace=False)))
                if c in seen: continue
                seen.add(c); m = np.zeros(p, bool); m[list(c)] = True; out.append(m)
    return np.array(out)


def ridge_pred(Xs, ys, Xt):
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-12; Z = (Xs - mu) / sd; ym = ys.mean()
    b = np.linalg.solve(Z.T @ Z + mp.ALPHA * np.eye(Z.shape[1]), Z.T @ (ys - ym)); return ym + ((Xt - mu) / sd) @ b


def evaluate_split(P, masks, F, y, src_test_pairs):
    rows = []
    for m in masks:
        f1, f2, f3 = P.evaluate(m)
        r = dict(k=int(m.sum()), f1=f1, f2=f2)
        for name, (tr, te) in src_test_pairs.items():
            res = y[te] - ridge_pred(F[tr][:, m], y[tr], F[te][:, m])
            r[f'rmse_{name}'] = float(np.sqrt((res ** 2).mean()))
            r[f'rmse_oracle_{name}'] = float(np.sqrt(((res - np.median(res)) ** 2).mean()))
        rows.append(r)
    return pd.DataFrame(rows)


def sensor(splits=range(10)):
    out = []
    for t in ['ln_ca_end', 'ln_dpv_max']:
        full = mp.Problem('tabel_fitur.csv', t); D = full.d; des = np.unique(D.desain)
        for s in splits:
            rng = np.random.default_rng(500 + s); A = set(rng.choice(des, len(des) // 2, replace=False)); inA = D.desain.isin(A).values; B = ~inA
            P = mf.FastProblem('tabel_fitur.csv', t, keep=lambda d: d.desain.isin(A).values, fold_seed=s)
            pairs = {'c1->c2': (inA & (full.camp == 0), B & (full.camp == 1)), 'c2->c1': (inA & (full.camp == 1), B & (full.camp == 0))}
            masks = sample_masks(full.n, np.random.default_rng(1000 + s))
            df = evaluate_split(P, masks, full.F, full.y, pairs); df['data'] = 'sensor'; df['target'] = t; df['split'] = s
            out.append(df); print(t, s, len(df), flush=True)
    return pd.concat(out, ignore_index=True)


def corn(Dc, splits=range(10)):
    import corn_data as CD
    out = []; W = Dc['W']; Y = Dc['Y']; samp = np.arange(80)
    F = np.vstack([W['m5'], W['mp6']]); camp = np.r_[np.zeros(80, int), np.ones(80, int)]
    for j in range(4):
        y2 = np.tile(Y[:, j], 2)
        for s in splits:
            rng = np.random.default_rng(700 + s); A = np.zeros(80, bool); A[rng.choice(80, 40, replace=False)] = True
            A2 = np.tile(A, 2); B2 = ~A2
            P = CP.ArrayProblem(F[A2], y2[A2], camp[A2], np.tile(samp, 2)[A2], seed=s)
            pairs = {'m5->mp6': (A2 & (camp == 0), B2 & (camp == 1)), 'mp6->m5': (A2 & (camp == 1), B2 & (camp == 0))}
            masks = sample_masks(20, np.random.default_rng(1000 + s))
            df = evaluate_split(P, masks, F, y2, pairs); df['data'] = 'corn'; df['target'] = CD.PROPS[j]; df['split'] = s
            out.append(df); print(CD.PROPS[j], s, len(df), flush=True)
    return pd.concat(out, ignore_index=True)
