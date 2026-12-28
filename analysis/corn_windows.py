"""Sensitivitas jumlah jendela (Corn NIR): 10, 15, 20 dan 35 jendela berurutan pada absorbansi mentah.

Front eksak (p <= 20) untuk m5 vs mp6; transfer bersarang dengan seleksi oleh optimiser hibrida (berlaku
untuk p berapa pun), pembagian dan standar sama dengan corn_transfer.py. Koreksi: tanpa koreksi, oracle,
bias correction dari 6 atau 12 standar.
"""
import numpy as np, pandas as pd
import chemo_transfer as CT, corn_data as CD, corn_problem as CP, select_rules as SR

NW = [10, 15, 20, 35]


def win(spec, nw):
    w = spec.shape[1] // nw
    return np.stack([spec[:, i * w:(i + 1) * w].mean(1) for i in range(nw)], 1)


def run(Dc, nws=NW, splits=range(10), budget=3000):
    rows, fronts, sizes = [], [], []
    Y = Dc['Y']; samp = np.arange(80)
    for nw in nws:
        Wm = {i: win(Dc['spec'][i], nw) for i in CD.INSTR}
        for j, prop in enumerate(CD.PROPS):
            y = Y[:, j]
            if nw <= 20:
                F = np.vstack([Wm['m5'], Wm['mp6']]); yy = np.tile(y, 2); camp = np.r_[np.zeros(80, int), np.ones(80, int)]; g = np.tile(samp, 2)
                P = CP.ArrayProblem(F, yy, camp, g); M, Fall, fr = CP.exact_front(P); Ff = Fall[fr]; kn = fr[CP.knee(Ff)]
                fa = P.evaluate(np.ones(nw, bool))
                fronts.append(dict(nw=nw, prop=prop, front_points=len(fr), k_knee=int(M[kn].sum()), f1_knee=Fall[kn, 0], f2_knee=Fall[kn, 1],
                                   f1_best=Ff[:, 0].min(), f1_all=fa[0], f2_all=fa[1]))
            for s in splits:
                rng = np.random.default_rng(700 + s); A = np.zeros(80, bool); A[rng.choice(80, 40, replace=False)] = True
                F = np.vstack([Wm['m5'][A], Wm['mp6'][A]]); yy = np.tile(y[A], 2); camp = np.r_[np.zeros(40, int), np.ones(40, int)]; g = np.tile(samp[A], 2)
                P = CP.ArrayProblem(F, yy, camp, g, seed=s); NX, NF = SR.archive(P, s, budget); knee, acc, eps = SR.pick(NX, NF)
                vip = CT.plsvip_select(F, yy, g)
                subs = {'Knee (hybrid)': knee, 'Accuracy only': acc, 'PLS-VIP': vip, 'All variables': np.ones(nw, bool)}
                sizes.append(dict(nw=nw, prop=prop, split=s, **{k: int(v.sum()) for k, v in subs.items()},
                                  **{'f2_' + k: P.evaluate(v)[1] for k, v in subs.items()}))
                perm = np.random.default_rng(900 + s).permutation(np.where(A)[0]); B = ~A
                for src, tgt in [('m5', 'mp6'), ('mp6', 'm5')]:
                    for sn, m in subs.items():
                        S = np.where(m)[0]
                        for model in ['Ridge', 'PLS']:
                            if model == 'Ridge': f = CT.ridge_fit(Wm[src][A][:, S], y[A])
                            else: f, _ = CT.pls_fit(Wm[src][A][:, S], y[A], samp[A], maxc=min(5, len(S)))
                            praw = f(Wm[tgt][B][:, S]); r = y[B] - praw
                            base = dict(nw=nw, prop=prop, split=s, direction=f'{src}->{tgt}', subset=sn, k=len(S), model=model)
                            rows.append(dict(base, method='No correction', n_std=0, **CT.metrics(y[B], praw)))
                            rows.append(dict(base, method='Oracle bias (test median)', n_std=0, **CT.metrics(y[B], praw + np.median(r))))
                            for ns in [6, 12]:
                                st = perm[:ns]
                                rows.append(dict(base, method='Bias correction (standards)', n_std=ns, **CT.metrics(y[B], praw + np.mean(y[st] - f(Wm[tgt][st][:, S])))))
            print(nw, prop, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(fronts), pd.DataFrame(sizes)
