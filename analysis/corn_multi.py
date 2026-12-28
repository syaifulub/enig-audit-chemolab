"""Corn: (A) exact fronts with the three-instrument instability f2 (m5, mp5, mp6); (B) nested transfer of knees
selected with two instruments (m5, mp6; as in the article), with all three instruments, and with the
correction-aware accuracy f1 (variables centred per instrument, label-free), tested in all six directions
between the three instruments without correction and after target centring. Same splits (rng 700+s) and PLS
settings as corn_transfer.py."""
import numpy as np, pandas as pd
import corn_data as CD, corn_problem as CP, chemo_transfer as CT, msfs_multi as MM
import dipls_transfer as DT

INS = ['m5', 'mp5', 'mp6']


def exact_fronts(Dc):
    W = Dc['W']; Y = Dc['Y']; rows = []
    F = np.vstack([W[i] for i in INS]); camp = np.repeat([0, 1, 2], 80); g = np.tile(np.arange(80), 3)
    for j in range(4):
        y = np.tile(Y[:, j], 3)
        P3 = MM.MultiProblem(F, y, camp, g, seed=0)
        M, Fr = MM.exact_front(P3); kn = MM.knee(Fr)
        P2 = CP.ArrayProblem(np.vstack([W['m5'], W['mp6']]), np.tile(Y[:, j], 2), np.repeat([0, 1], 80), np.tile(np.arange(80), 2), seed=0)
        all20 = np.ones(20, bool)
        rows.append(dict(prop=CD.PROPS[j], front_size=len(M), knee_k=int(M[kn].sum()), knee_f1=Fr[kn, 0], knee_f2_three=Fr[kn, 1],
                         knee_f2_two=P2.evaluate(M[kn])[1], all_f2_three=P3.evaluate(all20)[1], all_f2_two=P2.evaluate(all20)[1],
                         knee_windows=';'.join(np.array(CD.window_labels())[M[kn]])))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def nested_one(Dc, j, s):
    W = Dc['W']; Y = Dc['Y']; S_ = Dc['spec']; samp = np.arange(80); y = Y[:, j]
    rng = np.random.default_rng(700 + s); A = np.zeros(80, bool); A[rng.choice(80, 40, replace=False)] = True; B = ~A
    F2 = np.vstack([W['m5'][A], W['mp6'][A]]); c2 = np.repeat([0, 1], A.sum()); g2 = np.tile(samp[A], 2)
    F3 = np.vstack([W[i][A] for i in INS]); c3 = np.repeat([0, 1, 2], A.sum()); g3 = np.tile(samp[A], 3)
    y2, y3 = np.tile(y[A], 2), np.tile(y[A], 3)
    knees = {}
    knees['Knee, two instruments'] = CT.knee_and_acc(CP.ArrayProblem(F2, y2, c2, g2, seed=s), s)[0]
    knees['Knee, three instruments'] = CT.knee_and_acc(MM.MultiProblem(F3, y3, c3, g3, seed=s), s)[0]
    knees['Knee, correction-aware'] = CT.knee_and_acc(MM.MultiProblem(F2, y2, c2, g2, seed=s, centred=True), s)[0]
    knees['All windows'] = np.ones(20, bool)
    rows = []
    for src in INS:
        for tgt in INS:
            if src == tgt: continue
            for name, m in knees.items():
                Sx = np.where(m)[0]; Xs, Xt, Xte = W[src][A][:, Sx], W[tgt][A][:, Sx], W[tgt][B][:, Sx]
                f, a = CT.pls_fit(Xs, y[A], samp[A], maxc=min(5, len(Sx)))
                base = dict(prop=CD.PROPS[j], split=s, direction=f'{src}->{tgt}', subset=name, k=len(Sx))
                rows.append(dict(base, method='No correction', **DT.metr(y[B], f(Xte))))
                rows.append(dict(base, method='Target centring', **DT.metr(y[B], f(Xte + Xs.mean(0) - Xt.mean(0)))))
    return rows
