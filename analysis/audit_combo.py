"""Audit with a robust calibration-direction score. A third score at alpha/3 is not possible with 48 reference
units (a conformal limit needs (n+1)a >= 1), so the robust score replaces the residual distance: counterfactual
score + robust score, each at alpha/2, with split-conformal limits, on exactly the replicates of the article (same random-number order as
audit_dua_tingkat.one_rep for the sensor data and corn_audit2.one_rep, inverse direction, Mondrian, for corn).

Third score (robust, transductive): PRM (Serneels et al. 2005), one robust PLS model per metadata response,
fitted to all units of the replicate (reference and audit) with the measured variables as predictors and the
recorded metadata as responses; the score of a unit is its largest absolute robust standardised residual. The fit
treats all units symmetrically, so a clean audit unit is exchangeable with the reference units, and the limit is
the conformal quantile of the reference units' scores (per instrument for corn).

Also: predicted detection rates of the residual score under Proposition 2 with the non-central chi-square law
(known covariance) and with the non-central F law of Hotelling's T^2 for a covariance estimated from n residuals.
"""
import numpy as np
from scipy import stats
import audit_dua_tingkat as AU, corn_audit as CA, corn_audit2 as CA2
import audit_compare as AC


def ctau(s, a):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n else np.sort(s)[k - 1]


def prm_scores(X, Y, A):
    return np.abs(np.column_stack([AC.prm(X, Y[:, j], A) for j in range(Y.shape[1])])).max(1)


def pred_power(delta2, tau, q, n):
    chi = stats.ncx2.sf(tau ** 2, q, delta2).mean()
    c = q * (n - 1) / (n - q)
    F = stats.ncf.sf(tau ** 2 / c, q, n - q, delta2).mean()
    return float(chi), float(F)


def sensor_rep(df, kind, frac, rep, Xcols, A=7, alpha=0.05):
    rng = np.random.default_rng(10_000 * rep + int(frac * 1000) + sum(map(ord, kind)))
    des = np.unique(df.desain); ref = df.desain.isin(rng.choice(des, len(des) // 2, replace=False)).values
    Gall = df[['AWE', 'ACE', 'ARE', 'g']].values.astype(float); Y = df[AU.RESP].values
    Gr, Yr = Gall[ref], Y[ref]; Ga0, Ya = Gall[~ref], Y[~ref]
    m = 0 if frac == 0 else max(1, int(round(frac * len(Ga0)))); bad = np.zeros(len(Ga0), bool); bad[rng.choice(len(Ga0), m, replace=False)] = True
    Ga = AU.corrupt(Ga0, kind, np.where(bad)[0], rng, Gall)
    Xr, Xa = AU.design(Gr), AU.design(Ga)
    Rr, Rr_sw = AU.oof_resid(Xr, Yr, df.desain.values[ref], seed=rep); S = np.cov(Rr, rowvar=False); br = AU.fit(Xr, Yr)
    d_r, d_r_sw = AU.mahal_loo(Rr, Rr_sw); sw_r = d_r - d_r_sw
    Ra = Ya - Xa @ br; Xa_sw = Xa.copy(); Xa_sw[:, [2, 3]] = Xa[:, [3, 2]]
    d_a = AU.mahal(Ra, S); sw_a = d_a - AU.mahal(Ya - Xa_sw @ br, S)
    # robust calibration-direction score on all units
    Xm = df[Xcols].values; Xall = np.vstack([Xm[ref], Xm[~ref]]); Mall = np.log(np.vstack([Gr, Ga]))
    c_all = prm_scores(Xall, Mall, A); c_r, c_a = c_all[:len(Gr)], c_all[len(Gr):]
    f2 = (d_a > ctau(d_r, alpha / 2)) | (sw_a > ctau(sw_r, alpha / 2))
    fsc = (sw_a > ctau(sw_r, alpha / 2)) | (c_a > ctau(c_r, alpha / 2)); fc_alone = c_a > ctau(c_r, alpha)
    out = dict(jenis=kind, p=frac, rep=rep)
    for nm, f in [('two', f2), ('sc', fsc), ('prmconf', fc_alone)]:
        out[f'fpr_{nm}'] = f[~bad].mean(); out[f'sens_{nm}'] = f[bad].mean() if bad.any() else np.nan
    out['auc_prmconf'] = AC._auc(bad, c_a)
    if bad.any():
        Dmu = (AU.design(Ga0[bad]) - Xa[bad]) @ br; dl = np.einsum('ij,jk,ik->i', Dmu, np.linalg.inv(S), Dmu)
        out['pred_chi2'], out['pred_F'] = pred_power(dl, ctau(d_r, alpha / 2), Y.shape[1], len(Rr))
        out['obs'] = float((d_a > ctau(d_r, alpha / 2))[bad].mean())
    return out


def corn_rep(W, Ymeta, inst, sample, kind, frac, rep, alpha=0.05, k=5, ncomp=8, npc=4):
    rng = np.random.default_rng(10_000 * rep + int(frac * 1000) + sum(map(ord, kind)))
    us = np.unique(sample); ref = np.isin(sample, rng.choice(us, len(us) // 2, replace=False))
    Ymr, ir = Ymeta[ref], inst[ref]; Yma0, ia0 = Ymeta[~ref], inst[~ref]
    na = (~ref).sum(); m = 0 if frac == 0 else max(1, int(round(frac * na)))
    bad = np.zeros(na, bool); bad[rng.choice(na, m, replace=False)] = True
    Yma, ia = CA.corrupt(Yma0, ia0, kind, np.where(bad)[0], rng)
    Wr, Wa = W[ref], W[~ref]
    g = sample[ref]; r2 = np.random.default_rng(rep); ug = np.unique(g); f = dict(zip(ug, r2.permutation(len(ug)) % k)); fid = np.array([f[x] for x in g])
    # calibration-direction scores of the article (PLS2, reference-trained)
    Zr = np.c_[Wr, ir]; Zrs = np.c_[Wr, 1 - ir]; R = np.zeros_like(Ymr); Rs = np.zeros_like(Ymr)
    for i in range(k):
        tr = fid != i; fm = CA2._pls(Zr[tr], Ymr[tr], ncomp); R[~tr] = Ymr[~tr] - fm(Zr[~tr]); Rs[~tr] = Ymr[~tr] - fm(Zrs[~tr])
    fm = CA2._pls(Zr, Ymr, ncomp); Ea = Yma - fm(np.c_[Wa, ia]); Eas = Yma - fm(np.c_[Wa, 1 - ia])
    S = np.cov(R, rowvar=False); d_r, d_rs = CA.mahal_loo(R, Rs); sw_r = d_r - d_rs
    d_a = CA.mahal(Ea, S); sw_a = d_a - CA.mahal(Eas, S)
    # robust pooled score
    Xall = np.vstack([np.c_[Wr, ir], np.c_[Wa, ia]]); Mall = np.vstack([Ymr, Yma])
    c_all = prm_scores(Xall, Mall, ncomp); c_r, c_a = c_all[:ref.sum()], c_all[ref.sum():]
    flags = {nm: np.zeros(na, bool) for nm in ['two', 'sc', 'prmconf']}
    for c in (0, 1):
        gr, ga = ir == c, ia == c
        flags['two'][ga] = (d_a[ga] > ctau(d_r[gr], alpha / 2)) | (sw_a[ga] > ctau(sw_r[gr], alpha / 2))
        flags['sc'][ga] = (sw_a[ga] > ctau(sw_r[gr], alpha / 2)) | (c_a[ga] > ctau(c_r[gr], alpha / 2))
        flags['prmconf'][ga] = c_a[ga] > ctau(c_r[gr], alpha)
    out = dict(jenis=kind, p=frac, rep=rep)
    for nm, fl in flags.items():
        out[f'fpr_{nm}'] = fl[~bad].mean(); out[f'sens_{nm}'] = fl[bad].mean() if bad.any() else np.nan
    out['auc_prmconf'] = AC._auc(bad, c_a)
    if bad.any():
        # forward direction (metadata -> 4 PC scores) and calibration direction, chi2 and F predictions
        mu = Wr.mean(0); V = np.linalg.svd(Wr - mu, full_matrices=False)[2][:npc].T; Pr, Pa = (Wr - mu) @ V, (Wa - mu) @ V
        Xr, Xa = CA.design(Ymr, ir), CA.design(Yma, ia); Rf = np.zeros_like(Pr)
        for i in range(k):
            tr = fid != i; b = CA.fit(Xr[tr], Pr[tr]); Rf[~tr] = Pr[~tr] - Xr[~tr] @ b
        bf = CA.fit(Xr, Pr); Sf = np.cov(Rf, rowvar=False); Ef = Pa - Xa @ bf
        df_, _ = CA.mahal_loo(Rf, Rf); tf = ctau(df_, alpha / 2)
        Dmu = (CA.design(Yma0[bad], ia0[bad]) - Xa[bad]) @ bf; dl = np.einsum('ij,jk,ik->i', Dmu, np.linalg.inv(Sf), Dmu)
        out['fwd_pred_chi2'], out['fwd_pred_F'] = pred_power(dl, tf, npc, len(Rf)); out['fwd_obs'] = float((CA.mahal(Ef, Sf) > tf)[bad].mean())
        ti = ctau(d_r, alpha / 2); Ei_true = Yma0 - fm(np.c_[Wa, ia0]); Dm2 = (Ea - Ei_true)[bad]
        dl2 = np.einsum('ij,jk,ik->i', Dm2, np.linalg.inv(S), Dm2)
        out['cal_pred_chi2'], out['cal_pred_F'] = pred_power(dl2, ti, Ymeta.shape[1], len(R)); out['cal_obs'] = float((d_a > ti)[bad].mean())
    return out
