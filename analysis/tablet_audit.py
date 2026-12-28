"""Audit of the IDRC 2002 shootout tablets (two NIR spectrometers, recorded weight, hardness and assay).

The recorded metadata of a tablet are its three reference values and the pairing of its two spectra (the claim that
both rows belong to one tablet). Following rule (ii) of the article, residuals are formed in the calibration direction:
a PLS2 model per instrument predicts the three standardised reference values from the spectra (SNV, Savitzky-Golay
first derivative, 15 points, order 2). Two scores per tablet, each thresholded at its split-conformal limit at alpha/2:
  reference score  d_ref  = Mahalanobis norm of the mean residual (r1 + r2)/2  -> a recorded reference value that
                            disagrees with the spectra of both instruments;
  pairing score    d_pair = Mahalanobis norm of the prediction difference (yhat1 - yhat2) -> the two spectra
                            recorded for the tablet disagree, as after an identifier mix-up between instruments;
and the counterfactual pairing score s_pair = d_pair - min_j d_pair(i with j), j over the other tablets of the same set,
which exceeds zero when re-pairing with another tablet fits better (a candidate correction).
Spectral novelty check: for each instrument, Hotelling T^2 of k principal components and the Q residual of the
preprocessed spectrum, relative to the reference tablets (reference scores out of fold); each of the four statistics is
thresholded at its split-conformal limit at alpha/4, and a tablet passes when none exceeds its limit. Pairing flags are
reported for tablets that pass, because a tablet outside the reference population disagrees between instruments for
reasons other than its metadata.
The 155 calibration tablets are the reference set (scores out of fold, five folds); validation and test tablets are
audited. Calibration tablets are audited by leave-one-out against the remaining calibration scores."""
import numpy as np
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

PROPS = ['weight', 'hardness', 'assay']


def prep(X):
    Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    return savgol_filter(Z, 15, 2, deriv=1, axis=1)


def choose_ncomp(X, Y, maxc=15, seed=0):
    kf = KFold(5, shuffle=True, random_state=seed); press = []
    for a in range(1, maxc + 1):
        e = 0.0
        for tr, te in kf.split(X):
            p = PLSRegression(a, scale=False).fit(X[tr], Y[tr]); e += ((Y[te] - p.predict(X[te])) ** 2).sum()
        press.append(e)
    press = np.array(press); best = press.min()
    return int(np.argmax(press <= 1.02 * best)) + 1      # smallest a within 2% of the minimum PRESS


def oof_pred(X, Y, a, seed=0):
    out = np.zeros_like(Y); kf = KFold(5, shuffle=True, random_state=seed)
    for tr, te in kf.split(X):
        out[te] = PLSRegression(a, scale=False).fit(X[tr], Y[tr]).predict(X[te])
    return out


def mahal(R, S):
    return np.sqrt(np.einsum('ij,jk,ik->i', R, np.linalg.inv(S), R))


def conformal_limit(cal, alpha):
    n = len(cal); k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else np.sort(cal)[k - 1]


def novelty(Xr, Xa, k=8, seed=0):
    """Out-of-fold T^2 and Q for the reference spectra, and T^2 and Q of the audited spectra under the full PCA."""
    def fit(X):
        c = X.mean(0); U, S, Vt = np.linalg.svd(X - c, full_matrices=False); V = Vt[:k].T
        var = ((X - c) @ V).var(0, ddof=1); return c, V, var
    def score(model, X):
        c, V, var = model; T = (X - c) @ V; E = (X - c) - T @ V.T
        return (T ** 2 / var).sum(1), (E ** 2).sum(1)
    t2r, qr = np.zeros(len(Xr)), np.zeros(len(Xr)); kf = KFold(5, shuffle=True, random_state=seed)
    for tr, te in kf.split(Xr):
        t2r[te], qr[te] = score(fit(Xr[tr]), Xr[te])
    t2a, qa = score(fit(Xr), Xa)
    return t2r, qr, t2a, qa


def run(m, alpha=0.05, exclude=()):
    get = lambda k: np.asarray(m[k][0, 0].data, float)
    sets = ['calibrate', 'validate', 'test']
    X1 = {s: prep(get(s + '_1')) for s in sets}; X2 = {s: prep(get(s + '_2')) for s in sets}; Y = {s: get(s + '_Y') for s in sets}
    if exclude:                                   # drop listed calibration tablets (1-based) from the reference set
        keep = np.setdiff1d(np.arange(len(Y['calibrate'])), np.asarray(exclude) - 1)
        X1['calibrate'], X2['calibrate'], Y['calibrate'] = X1['calibrate'][keep], X2['calibrate'][keep], Y['calibrate'][keep]
    cal_ids = (np.setdiff1d(np.arange(len(get('calibrate_Y'))), np.asarray(exclude, int) - 1) + 1) if exclude else np.arange(1, len(Y['calibrate']) + 1)
    mu, sd = Y['calibrate'].mean(0), Y['calibrate'].std(0); Z = {s: (Y[s] - mu) / sd for s in sets}
    a1 = choose_ncomp(X1['calibrate'], Z['calibrate']); a2 = choose_ncomp(X2['calibrate'], Z['calibrate'])
    # reference (calibration) residuals out of fold
    p1c = oof_pred(X1['calibrate'], Z['calibrate'], a1); p2c = oof_pred(X2['calibrate'], Z['calibrate'], a2)
    r1c, r2c = Z['calibrate'] - p1c, Z['calibrate'] - p2c
    Uc, Vc = (r1c + r2c) / 2, p1c - p2c
    Su, Sv = np.cov(Uc, rowvar=False), np.cov(Vc, rowvar=False)
    dref_c, dpair_c = mahal(Uc, Su), mahal(Vc, Sv)
    lim_ref, lim_pair = conformal_limit(dref_c, alpha / 2), conformal_limit(dpair_c, alpha / 2)
    M1 = PLSRegression(a1, scale=False).fit(X1['calibrate'], Z['calibrate']); M2 = PLSRegression(a2, scale=False).fit(X2['calibrate'], Z['calibrate'])
    nov = {}
    for s in sets:
        if s == 'calibrate':
            continue
        nov[s] = [novelty(X1['calibrate'], X1[s]), novelty(X2['calibrate'], X2[s])]
    ref_nov = [novelty(X1['calibrate'], X1['calibrate'][:1]), novelty(X2['calibrate'], X2['calibrate'][:1])]
    cal_stats = [ref_nov[0][0], ref_nov[0][1], ref_nov[1][0], ref_nov[1][1]]
    nov_lims = [conformal_limit(c, alpha / 4) for c in cal_stats]
    rows = []
    for s in sets:
        if s == 'calibrate':
            p1, p2 = p1c, p2c
        else:
            p1, p2 = M1.predict(X1[s]), M2.predict(X2[s])
        U = (2 * Z[s] - p1 - p2) / 2; V = p1 - p2
        dref, dpair = mahal(U, Su), mahal(V, Sv)
        # counterfactual re-pairing within the set
        D = np.sqrt(np.einsum('ijk,kl,ijl->ij', p1[:, None, :] - p2[None, :, :], np.linalg.inv(Sv), p1[:, None, :] - p2[None, :, :]))
        np.fill_diagonal(D, np.inf); jbest = D.argmin(1); dbest = D.min(1)
        if s == 'calibrate':
            stats_s = cal_stats
        else:
            stats_s = [nov[s][0][2], nov[s][0][3], nov[s][1][2], nov[s][1][3]]
        for i in range(len(dref)):
            if s == 'calibrate':
                lims_i = [conformal_limit(np.delete(c, i), alpha / 4) for c in cal_stats]
            else:
                lims_i = nov_lims
            novel = any(st[i] > l for st, l in zip(stats_s, lims_i))
            if s == 'calibrate':        # leave-one-out limits for the reference tablets themselves
                lr = conformal_limit(np.delete(dref_c, i), alpha / 2); lp = conformal_limit(np.delete(dpair_c, i), alpha / 2)
            else:
                lr, lp = lim_ref, lim_pair
            stdres = U[i] * sd / 1.0
            rows.append(dict(set=s, tablet=int(cal_ids[i]) if s == 'calibrate' else i + 1, novel=novel,
                             T2_1=stats_s[0][i], Q_1=stats_s[1][i], T2_2=stats_s[2][i], Q_2=stats_s[3][i], weight=Y[s][i, 0], hardness=Y[s][i, 1], assay=Y[s][i, 2],
                             d_ref=dref[i], lim_ref=lr, flag_ref=dref[i] > lr, d_pair=dpair[i], lim_pair=lp, flag_pair=dpair[i] > lp,
                             s_pair=dpair[i] - dbest[i], best_partner=int(jbest[i]) + 1, mutual=bool(jbest[jbest[i]] == i),
                             res_weight=U[i, 0] * sd[0], res_hardness=U[i, 1] * sd[1], res_assay=U[i, 2] * sd[2],
                             pred1_assay=p1[i, 2] * sd[2] + mu[2], pred2_assay=p2[i, 2] * sd[2] + mu[2]))
    import pandas as pd
    return pd.DataFrame(rows), dict(a1=a1, a2=a2, lim_ref=lim_ref, lim_pair=lim_pair,
                                    rmsecv1=np.sqrt((r1c ** 2).mean(0)) * sd, rmsecv2=np.sqrt((r2c ** 2).mean(0)) * sd)
