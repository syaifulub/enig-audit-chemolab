"""Target-mean centring as a transfer correction on the corn benchmark (fair comparator for di-PLS).

Same splits (rng 700+s), knees (hybrid, budget 3000, seed s) and PLS settings as corn_transfer.py.
'Target centring' uses only unlabelled spectra: the test spectra of the target instrument are shifted by
mean(source spectra, half A) - mean(target spectra, half A) before prediction. This is what di-PLS's
rescale='Target' does, without the domain-invariance penalty. di-PLS (CV lambda) is also fitted on the knee windows.
"""
import numpy as np, pandas as pd
import corn_data as CD, corn_problem as CP, chemo_transfer as CT, dipls_transfer as DT


def metr(y, p):
    return DT.metr(y, p)


def run(Dc, props=range(4), splits=range(10), budget=3000):
    rows, sizes = [], []
    Wm = Dc['W']; Sf = Dc['spec']; Y = Dc['Y']; samp = np.arange(80)
    for j in props:
        y = Y[:, j]
        for s in splits:
            rng = np.random.default_rng(700 + s); A = np.zeros(80, bool); A[rng.choice(80, 40, replace=False)] = True; B = ~A
            F = np.vstack([Wm['m5'][A], Wm['mp6'][A]]); yy = np.tile(y[A], 2); camp = np.r_[np.zeros(A.sum(), int), np.ones(A.sum(), int)]
            g = np.tile(samp[A], 2)
            P = CP.ArrayProblem(F, yy, camp, g, seed=s)
            knee, acc = CT.knee_and_acc(P, s, budget=budget)
            vip = CT.plsvip_select(F, yy, g)
            subsets = {'Knee (hybrid)': knee, 'Accuracy only': acc, 'PLS-VIP': vip, 'All variables': np.ones(20, bool)}
            sizes.append(dict(prop=CD.PROPS[j], split=s, **{k: int(v.sum()) for k, v in subsets.items()}))
            for src, tgt in [('m5', 'mp6'), ('mp6', 'm5'), ('m5', 'mp5')]:
                base = dict(prop=CD.PROPS[j], split=s, direction=f'{src}->{tgt}')
                for sname, m in subsets.items():
                    S = np.where(m)[0]; Xs, Xt, Xte = Wm[src][A][:, S], Wm[tgt][A][:, S], Wm[tgt][B][:, S]
                    f, a = CT.pls_fit(Xs, y[A], samp[A], maxc=min(5, len(S)))
                    shift = Xs.mean(0) - Xt.mean(0)
                    rows.append(dict(base, subset=sname, k=len(S), method='PLS, no correction', **metr(y[B], f(Xte))))
                    rows.append(dict(base, subset=sname, k=len(S), method='PLS, target centring', **metr(y[B], f(Xte + shift))))
                    if sname == 'Knee (hybrid)':
                        r = DT.run_dipls(Xs, y[A], samp[A], Xt, Xte, y[B], [1, 2, 3, 4, 5], dict(base, subset=sname, k=len(S)), grid=False)[0]
                        r['method'] = 'di-PLS (CV lambda)'; rows.append(r)
                Xs, Xt, Xte = Sf[src][A], Sf[tgt][A], Sf[tgt][B]
                f, a = CT.pls_fit(Xs, y[A], samp[A], maxc=10)
                rows.append(dict(base, subset='Full spectrum (700 channels)', k=700, method='PLS, target centring', **metr(y[B], f(Xte + Xs.mean(0) - Xt.mean(0)))))
            print(CD.PROPS[j], s, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(sizes)
