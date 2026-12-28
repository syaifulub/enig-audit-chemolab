"""Transfer bersarang antarinstrumen pada Corn NIR.

Per sifat dan pembagian: sampel dibagi separuh A/B (40/40). Seleksi (knee dan akurasi-saja dari optimiser
hibrida, PLS-VIP) memakai unit m5 dan mp6 separuh A. Model dilatih pada instrumen sumber separuh A dan
diuji pada instrumen target separuh B. Arah: m5->mp6, mp6->m5, dan m5->mp5 (mp5 tidak dipakai saat seleksi).
Standar transfer: n_std sampel dari separuh A yang diukur di kedua instrumen.
Pembanding spektrum penuh: PLS pada 700 kanal absorbansi mentah, dengan koreksi bias dan PDS (piecewise direct
standardization, jendela 7 kanal) dari standar yang sama.
"""
import numpy as np, pandas as pd
import chemo_transfer as CT, chemo_transfer_reg as CR, corn_data as CD, corn_problem as CP


def pds_transform(Xs_std, Xt_std, hw=3, ridge=1e-6):
    """Memetakan spektrum instrumen target ke ruang instrumen sumber, kanal per kanal."""
    n, p = Xs_std.shape; ms, mt = Xs_std.mean(0), Xt_std.mean(0); A = Xt_std - mt; Bm = Xs_std - ms
    Fm = np.zeros((p, p))
    for j in range(p):
        lo, hi = max(0, j - hw), min(p, j + hw + 1); Aj = A[:, lo:hi]
        b = np.linalg.solve(Aj.T @ Aj + ridge * np.eye(hi - lo), Aj.T @ Bm[:, j]); Fm[lo:hi, j] = b
    return lambda X: ms + (X - mt) @ Fm


def run(Dc, props=range(4), splits=range(10), budget=3000):
    rows = []; sizes = []
    Wm = Dc['W']; Sfull = {i: Dc['spec'][i] for i in CD.INSTR}; Y = Dc['Y']; samp = np.arange(80)
    for j in props:
        y = Y[:, j]
        for s in splits:
            rng = np.random.default_rng(700 + s); A = np.zeros(80, bool); A[rng.choice(80, 40, replace=False)] = True
            F = np.vstack([Wm['m5'][A], Wm['mp6'][A]]); yy = np.tile(y[A], 2); camp = np.r_[np.zeros(A.sum(), int), np.ones(A.sum(), int)]
            g = np.tile(samp[A], 2)
            P = CP.ArrayProblem(F, yy, camp, g, seed=s)
            knee, acc = CT.knee_and_acc(P, s, budget=budget)
            vip = CT.plsvip_select(F, yy, g)
            subsets = {'Knee (hybrid)': knee, 'Accuracy only': acc, 'PLS-VIP': vip, 'All variables': np.ones(20, bool)}
            sizes.append(dict(prop=CD.PROPS[j], split=s, **{k: int(v.sum()) for k, v in subsets.items()},
                              f2_knee=P.evaluate(knee)[1], f2_acc=P.evaluate(acc)[1], f2_vip=P.evaluate(vip)[1], f2_all=P.evaluate(subsets['All variables'])[1]))
            perm = np.random.default_rng(900 + s).permutation(np.where(A)[0])
            for src, tgt in [('m5', 'mp6'), ('mp6', 'm5'), ('m5', 'mp5')]:
                B = ~A
                # variable subsets
                for sname, m in subsets.items():
                    S = np.where(m)[0]; Xtr, Xte = Wm[src][A][:, S], Wm[tgt][B][:, S]
                    for model in ['Ridge', 'PLS']:
                        if model == 'Ridge': f = CT.ridge_fit(Xtr, y[A]); a = None
                        else: f, a = CT.pls_fit(Xtr, y[A], samp[A], maxc=min(5, len(S)))
                        rows += _corrections(f, Wm[src][:, S], Wm[tgt][:, S], y, B, perm, dict(prop=CD.PROPS[j], split=s, direction=f'{src}->{tgt}', subset=sname, k=len(S), model=model, ncomp=a),
                                             ds_methods=True)
                # full spectrum reference
                f, a = CT.pls_fit(Sfull[src][A], y[A], samp[A], maxc=10)
                rows += _corrections(f, Sfull[src], Sfull[tgt], y, B, perm, dict(prop=CD.PROPS[j], split=s, direction=f'{src}->{tgt}', subset='Full spectrum (700 channels)', k=700, model='PLS', ncomp=a),
                                     ds_methods=False)
            print(CD.PROPS[j], s, sizes[-1], flush=True)
    return pd.DataFrame(rows), pd.DataFrame(sizes)


def _corrections(f, Xsrc_all, Xtgt_all, y, B, perm, base, ds_methods=True):
    out = []; praw = f(Xtgt_all[B]); r = y[B] - praw
    out.append(dict(base, method='No correction', n_std=0, **CT.metrics(y[B], praw)))
    out.append(dict(base, method='Oracle bias (test median)', n_std=0, **CT.metrics(y[B], praw + np.median(r))))
    for ns in [6, 12]:
        st = perm[:ns]; Xs, Xt, yt = Xsrc_all[st], Xtgt_all[st], y[st]
        out.append(dict(base, method='Bias correction (standards)', n_std=ns, **CT.metrics(y[B], praw + np.mean(yt - f(Xt)))))
        if ds_methods:
            for nm, maker in [('DS', lambda: CT.ds_transform(Xs, Xt)), ('PCA-DS', lambda: CR.pcads_transform(Xs, Xt)[0])]:
                T = maker(); p = f(T(Xtgt_all[B])); b2 = np.mean(yt - f(T(Xt)))
                out.append(dict(base, method=nm + ' + bias correction', n_std=ns, **CT.metrics(y[B], p + b2)))
        else:
            T = pds_transform(Xs, Xt); p = f(T(Xtgt_all[B])); b2 = np.mean(yt - f(T(Xt)))
            out.append(dict(base, method='PDS + bias correction', n_std=ns, **CT.metrics(y[B], p + b2)))
    return out
