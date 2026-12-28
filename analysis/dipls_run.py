"""Drivers for di-PLS on the sensor data (nested design of Table 6) and on the corn benchmark."""
import numpy as np, pandas as pd
import msfs_problem as mp, msfs_algos as ma, msfs_fast as mf, corn_data as CD, chemo_transfer as CT
import dipls_transfer as DT


def ridge_fit_pred(Xtr, ytr, Xte):
    mu, sd, ym, b = mp.Problem.ridge(Xtr, ytr); return ym + ((Xte - mu) / sd) @ b


def knee_of(P, seed):
    ma.run_hybrid(P, 3000, np.random.default_rng(seed))
    K = list(P.cache); X = np.array([np.frombuffer(k, dtype=bool) for k in K]); F = np.array([P.cache[k] for k in K]); NX, NF = ma.nondom(X, F)
    lo, hi = NF.min(0), NF.max(0); hi = np.where(hi > lo, hi, lo + 1)
    return NX[np.argmin((((NF - lo) / (hi - lo)) ** 2).sum(1))]


def sensor(splits=range(10)):
    rows = []
    for t in ['ln_ca_end', 'ln_dpv_max']:
        full = mp.Problem('tabel_fitur.csv', t); D = full.d.copy(); des = np.unique(D.desain); n = full.n
        for split in splits:
            rng = np.random.default_rng(500 + split); A = set(rng.choice(des, len(des) // 2, replace=False)); inA = D.desain.isin(A).values; B = ~inA
            P = mf.FastProblem('tabel_fitur.csv', t, keep=lambda d: d.desain.isin(A).values, fold_seed=split)
            kn = knee_of(P, split)
            for tr_c, te_c, arah in [(0, 1, 'c1->c2'), (1, 0, 'c2->c1')]:
                tr = inA & (full.camp == tr_c); te = B & (full.camp == te_c); ta = inA & (full.camp == te_c)
                base = dict(data='sensor', target=t, split=split, direction=arah)
                rows.append(dict(base, method='Knee, ridge (source only)', k=int(kn.sum()), **DT.metr(full.y[te], ridge_fit_pred(full.F[tr][:, kn], full.y[tr], full.F[te][:, kn]))))
                for name, m in [('all variables', np.ones(n, bool)), ('knee', kn)]:
                    for r in DT.run_dipls(full.F[tr][:, m], full.y[tr], D.desain.values[tr], full.F[ta][:, m], full.F[te][:, m], full.y[te], [1, 2, 3, 4, 5], dict(base, k=int(m.sum()))):
                        r['method'] = r['method'] + ', ' + name; rows.append(r)
            print(t, split, flush=True)
    return pd.DataFrame(rows)


def corn(Dc, props=range(4), splits=range(10)):
    """di-PLS on the 20 window variables (full grid, m5<->mp6 and m5->mp5) and on the full spectrum
    (reduced grid: 2 component numbers, 2 lambdas, 3-fold CV; m5->mp6 only, for time)."""
    rows = []; S = Dc['spec']; W = Dc['W']; Y = Dc['Y']; samp = np.arange(80)
    for j in props:
        y = Y[:, j]
        for s in splits:
            rng = np.random.default_rng(700 + s); A = np.zeros(80, bool); A[rng.choice(80, 40, replace=False)] = True; B = ~A
            for src, tgt in [('m5', 'mp6'), ('mp6', 'm5'), ('m5', 'mp5')]:
                base = dict(data='corn', prop=CD.PROPS[j], split=s, direction=f'{src}->{tgt}')
                for r in DT.run_dipls(W[src][A], y[A], samp[A], W[tgt][A], W[tgt][B], y[B], [1, 2, 3, 4, 5], dict(base, k=20)):
                    r['method'] += ', all windows'; rows.append(r)
                if (src, tgt) == ('m5', 'mp6'):
                    for r in DT.run_dipls(S[src][A], y[A], samp[A], S[tgt][A], S[tgt][B], y[B], [5, 8], dict(base, k=700), lams=[0.0, 1e3], nfold=3, grid=False):
                        r['method'] += ', full spectrum'; rows.append(r)
            print(CD.PROPS[j], s, flush=True)
    return pd.DataFrame(rows)
