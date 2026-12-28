"""Three additions to the audit evaluation, computed on exactly the replicates of the article
(same random-number order as audit_dua_tingkat.one_rep for the sensor data and corn_audit2.one_rep for corn):

1. Classical chemometric outlier diagnostics in the calibration direction (measured variables -> recorded metadata),
   applied, as in practice, to all units of a replicate (clean reference half + possibly corrupted audit half):
   (a) leave-one-out (sensor) or leave-one-sample-out (corn) PLS2 residuals, standardised per response by the RMSECV,
       flagged when max_j |t_ij| exceeds the t quantile 1 - alpha/(2q) (Bonferroni over q responses);
   (b) partial robust M-regression (PRM, Serneels et al. 2005), one robust PLS model per metadata response, flagged
       when any robust standardised residual exceeds sqrt(chi2_{1, 1 - alpha/q}) (vertical outliers of the outlier map).
2. Reconstruction-based contributions (RBC, Alcala & Qin 2009) of each metadata covariate to the forward residual
   distance, as an MSPC-style attribution of a batch-level shift, compared with the per-covariate SHAP shift.
3. Detectability: for each corrupted unit, the non-centrality delta^2 = Dmu' S^-1 Dmu of its residual under the
   Gaussian model, and the predicted probability that the residual score exceeds its conformal threshold,
   P(chi2_q(delta^2) > tau^2), compared with the observed flag.
"""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
import audit_dua_tingkat as AU, corn_audit as CA, corn_audit2 as CA2


# ----------------------------------------------------------------------------- PLS and PRM
def simpls(X, Y, A):
    """SIMPLS on centred X (n x p) and centred Y (n x q); returns coefficient matrix (p x q)."""
    Y = Y.reshape(len(Y), -1); S = X.T @ Y; p = X.shape[1]; R = np.zeros((p, A)); Q = np.zeros((Y.shape[1], A)); V = np.zeros((p, A))
    for a in range(A):
        if Y.shape[1] == 1: r = S[:, 0].copy()
        else:
            w, U = np.linalg.eigh(S.T @ S); r = S @ U[:, -1]
        t = X @ r; nt = np.linalg.norm(t)
        if nt < 1e-12: R = R[:, :a]; Q = Q[:, :a]; break
        t /= nt; r /= nt; pa = X.T @ t; Q[:, a] = Y.T @ t
        v = pa - V[:, :a] @ (V[:, :a].T @ pa); v /= np.linalg.norm(v) + 1e-15; V[:, a] = v
        S = S - np.outer(v, v @ S); R[:, a] = r
    return R @ Q.T, R


def pls_fit(X, Y, A):
    mu, sd = X.mean(0), X.std(0) + 1e-12; my = Y.mean(0)
    B, _ = simpls((X - mu) / sd, Y - my, A)
    return lambda Z: my + ((Z - mu) / sd) @ B


def _fair(z, c=4.0):
    return 1.0 / (1.0 + np.abs(z / c)) ** 2


def _l1median(X, it=200):
    m = np.median(X, 0)
    for _ in range(it):
        d = np.linalg.norm(X - m, axis=1); d = np.where(d < 1e-10, 1e-10, d); w = 1 / d
        m2 = (w[:, None] * X).sum(0) / w.sum()
        if np.linalg.norm(m2 - m) < 1e-8: break
        m = m2
    return m


def _mad(r):
    return 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12


def prm(X, y, A, it=100, tol=1e-3):
    """Partial robust M-regression (Serneels, Croux, Filzmoser, Van Espen, Chemom. Intell. Lab. Syst. 79 (2005) 55-64).
    Returns robust standardised residuals of the fitted units."""
    med = np.median(X, 0); s = np.array([_mad(c) for c in X.T])
    sd = X.std(0) + 1e-12; s = np.where(s < 1e-6 * sd + 1e-10, sd, s)   # binary or near-constant columns: MAD is 0
    Z = (X - med) / s
    mz = _l1median(Z); dz = np.linalg.norm(Z - mz, axis=1)
    my = np.median(y); r = y - my; sig = _mad(r)
    w = _fair(r / sig) * _fair(dz / np.median(dz))
    beta_old = None
    for _ in range(it):
        sw = np.sqrt(w); mxw = (w[:, None] * Z).sum(0) / w.sum(); myw = (w * y).sum() / w.sum()
        Xw = sw[:, None] * (Z - mxw); yw = sw * (y - myw)
        B, R = simpls(Xw, yw, A)
        T = (Z - mxw) @ R; beta = B[:, 0]
        r = y - myw - (Z - mxw) @ beta; sig = _mad(r)
        mt = _l1median(T); dt = np.linalg.norm(T - mt, axis=1)
        w = _fair(r / sig) * _fair(dt / (np.median(dt) + 1e-12))
        if beta_old is not None and np.linalg.norm(beta - beta_old) / (np.linalg.norm(beta_old) + 1e-12) < tol: break
        beta_old = beta
    return r / sig


def classical(X, Y, groups, A, alpha=0.05):
    """Returns (flag_loo, score_loo, flag_prm, score_prm) for all units."""
    q = Y.shape[1]; n = len(Y); E = np.zeros_like(Y); ug = np.unique(groups)
    for g in ug:
        te = groups == g; f = pls_fit(X[~te], Y[~te], A); E[te] = Y[te] - f(X[te])
    T = E / np.sqrt((E ** 2).mean(0)); sc_loo = np.abs(T).max(1)
    flag_loo = sc_loo > stats.t.ppf(1 - alpha / (2 * q), n - A - 1)
    Rr = np.column_stack([prm(X, Y[:, j], A) for j in range(q)]); sc_prm = np.abs(Rr).max(1)
    flag_prm = sc_prm > np.sqrt(stats.chi2.ppf(1 - alpha / q, 1))
    return flag_loo, sc_loo, flag_prm, sc_prm


# ----------------------------------------------------------------------------- attribution
def rbc(E, Bcov, S):
    """Reconstruction-based contribution of each covariate j (row j of Bcov: its effect on the responses) to the
    squared Mahalanobis residual distance: (b_j' S^-1 e)^2 / (b_j' S^-1 b_j)."""
    Si = np.linalg.inv(S); num = (E @ Si @ Bcov.T) ** 2; den = np.einsum('jk,kl,jl->j', Bcov, Si, Bcov)
    return num / den


def shap_shift_per_cov(a, b):
    return 0.5 * np.abs(a - b).mean(1)


def _auc(bad, s):
    return roc_auc_score(bad, s) if 0 < bad.sum() < len(bad) else np.nan


# ----------------------------------------------------------------------------- sensor
SENSOR_COVS = ['A_WE', 'A_CE', 'A_RE', 'gap']


def sensor_rep(df, kind, frac, rep, Xcols, A, alpha=0.05):
    rng = np.random.default_rng(10_000 * rep + int(frac * 1000) + sum(map(ord, kind)))
    des = np.unique(df.desain); ref = df.desain.isin(rng.choice(des, len(des) // 2, replace=False)).values
    Gall = df[['AWE', 'ACE', 'ARE', 'g']].values.astype(float); Y = df[AU.RESP].values
    Gr, Yr = Gall[ref], Y[ref]; Ga0, Ya = Gall[~ref], Y[~ref]
    m = 0 if frac == 0 else max(1, int(round(frac * len(Ga0)))); bad = np.zeros(len(Ga0), bool); bad[rng.choice(len(Ga0), m, replace=False)] = True
    Ga = AU.corrupt(Ga0, kind, np.where(bad)[0], rng, Gall)
    out = dict(jenis=kind, p=frac, rep=rep)
    # 1. classical diagnostics on all units (calibration direction)
    Xm = df[Xcols].values; Xall = np.vstack([Xm[ref], Xm[~ref]]); Mall = np.log(np.vstack([Gr, Ga]))
    gid = np.r_[df.desain.values[ref], df.desain.values[~ref]]
    fl, sl, fp, sp = classical(Xall, Mall, gid, A, alpha); na = len(Ga); ia = slice(len(Gr), None)
    for nm, f, s in [('loo', fl, sl), ('prm', fp, sp)]:
        out[f'fpr_{nm}'] = f[ia][~bad].mean(); out[f'sens_{nm}'] = f[ia][bad].mean() if bad.any() else np.nan; out[f'auc_{nm}'] = _auc(bad, s[ia])
    # forward model of the audit (as in one_rep)
    Xr, Xa = AU.design(Gr), AU.design(Ga)
    Rr, _ = AU.oof_resid(Xr, Yr, df.desain.values[ref], seed=rep); S = np.cov(Rr, rowvar=False); br = AU.fit(Xr, Yr)
    Ea = Ya - Xa @ br
    # 2. attribution
    Bc = br[1:]; rb = rbc(Ea, Bc, S).mean(0) - rbc(Rr, Bc, S).mean(0)
    sh = shap_shift_per_cov(AU.shap_vec(Xr, Yr), AU.shap_vec(Xa, Ya))
    for j, c in enumerate(SENSOR_COVS): out[f'rbc_{c}'] = rb[j]; out[f'shap_{c}'] = sh[j]
    # 3. detectability of the residual score
    d_r, _ = AU.mahal_loo(Rr); k = min(len(d_r), int(np.ceil((len(d_r) + 1) * (1 - alpha / 2)))); tau = np.sort(d_r)[k - 1]
    if bad.any():
        Dmu = (AU.design(Ga0[bad]) - Xa[bad]) @ br          # expected response of truth minus that of the record
        Si = np.linalg.inv(S); delta2 = np.einsum('ij,jk,ik->i', Dmu, Si, Dmu)
        out['delta2_median'] = float(np.median(delta2))
        out['power_pred'] = float(stats.ncx2.sf(tau ** 2, Y.shape[1], delta2).mean())
        out['power_obs'] = float((AU.mahal(Ea, S) > tau)[bad].mean())
    return out


# ----------------------------------------------------------------------------- corn
CORN_COVS = ['Moisture', 'Oil', 'Protein', 'Starch', 'Instrument']


def corn_rep(W, Ymeta, inst, sample, kind, frac, rep, alpha=0.05, k=5, ncomp=8, npc=4):
    rng = np.random.default_rng(10_000 * rep + int(frac * 1000) + sum(map(ord, kind)))
    us = np.unique(sample); ref = np.isin(sample, rng.choice(us, len(us) // 2, replace=False))
    Ymr, ir = Ymeta[ref], inst[ref]; Yma0, ia0 = Ymeta[~ref], inst[~ref]
    na = (~ref).sum(); m = 0 if frac == 0 else max(1, int(round(frac * na)))
    bad = np.zeros(na, bool); bad[rng.choice(na, m, replace=False)] = True
    Yma, ia = CA.corrupt(Yma0, ia0, kind, np.where(bad)[0], rng)
    Wr, Wa = W[ref], W[~ref]
    out = dict(jenis=kind, p=frac, rep=rep)
    # 1. classical diagnostics, calibration direction, all units, leave-one-sample-out
    Xall = np.vstack([np.c_[Wr, ir], np.c_[Wa, ia]]); Mall = np.vstack([Ymr, Yma]); gid = np.r_[sample[ref], sample[~ref]]
    fl, sl, fp, sp = classical(Xall, Mall, gid, ncomp, alpha); iaa = slice(ref.sum(), None)
    for nm, f, s in [('loo', fl, sl), ('prm', fp, sp)]:
        out[f'fpr_{nm}'] = f[iaa][~bad].mean(); out[f'sens_{nm}'] = f[iaa][bad].mean() if bad.any() else np.nan; out[f'auc_{nm}'] = _auc(bad, s[iaa])
    # forward model (as for the batch tests): metadata -> 4 PCA scores of the window variables
    g = sample[ref]; r2 = np.random.default_rng(rep); ug = np.unique(g); f = dict(zip(ug, r2.permutation(len(ug)) % k)); fid = np.array([f[x] for x in g])
    mu = Wr.mean(0); V = np.linalg.svd(Wr - mu, full_matrices=False)[2][:npc].T
    Pr, Pa = (Wr - mu) @ V, (Wa - mu) @ V
    Xr, Xa = CA.design(Ymr, ir), CA.design(Yma, ia)
    Rf = np.zeros_like(Pr)
    for i in range(k):
        tr = fid != i; b = CA.fit(Xr[tr], Pr[tr]); Rf[~tr] = Pr[~tr] - Xr[~tr] @ b
    bf = CA.fit(Xr, Pr); Sf = np.cov(Rf, rowvar=False); Ef = Pa - Xa @ bf
    # 2. attribution (forward model)
    Bc = bf[1:]; rb = rbc(Ef, Bc, Sf).mean(0) - rbc(Rf, Bc, Sf).mean(0)
    sh = shap_shift_per_cov(CA.shap_vec(Xr, Pr), CA.shap_vec(Xa, Pa))
    for j, c in enumerate(CORN_COVS): out[f'rbc_{c}'] = rb[j]; out[f'shap_{c}'] = sh[j]
    # 3. detectability: forward (metadata -> spectra) and calibration (spectra -> metadata) residuals
    if bad.any():
        d_r, _ = CA.mahal_loo(Rf, Rf); kk = min(len(d_r), int(np.ceil((len(d_r) + 1) * (1 - alpha / 2)))); tau = np.sort(d_r)[kk - 1]
        Dmu = (CA.design(Yma0[bad], ia0[bad]) - Xa[bad]) @ bf; Si = np.linalg.inv(Sf)
        dl = np.einsum('ij,jk,ik->i', Dmu, Si, Dmu)
        out['fwd_delta2_median'] = float(np.median(dl)); out['fwd_power_pred'] = float(stats.ncx2.sf(tau ** 2, npc, dl).mean())
        out['fwd_power_obs'] = float((CA.mahal(Ef, Sf) > tau)[bad].mean())
        # calibration direction (as corn_audit2, inverse)
        Zr = np.c_[Wr, ir]; Ri = np.zeros_like(Ymr)
        for i in range(k):
            tr = fid != i; fm = CA2._pls(Zr[tr], Ymr[tr], ncomp); Ri[~tr] = Ymr[~tr] - fm(Zr[~tr])
        fm = CA2._pls(Zr, Ymr, ncomp); Si2 = np.cov(Ri, rowvar=False)
        d_ri, _ = CA.mahal_loo(Ri, Ri); tau2 = np.sort(d_ri)[min(len(d_ri), int(np.ceil((len(d_ri) + 1) * (1 - alpha / 2)))) - 1]
        Ei = Yma - fm(np.c_[Wa, ia]); Ei_true = Yma0 - fm(np.c_[Wa, ia0])
        Dm2 = (Ei - Ei_true)[bad]; dl2 = np.einsum('ij,jk,ik->i', Dm2, np.linalg.inv(Si2), Dm2)
        out['cal_delta2_median'] = float(np.median(dl2)); out['cal_power_pred'] = float(stats.ncx2.sf(tau2 ** 2, Ymeta.shape[1], dl2).mean())
        out['cal_power_obs'] = float((CA.mahal(Ei, Si2) > tau2)[bad].mean())
    return out
