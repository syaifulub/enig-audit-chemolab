"""di-PLS (domain-invariant PLS; Nikzad-Langerodi et al. 2018, diPLSlib) as a transfer comparator.

Setting 'source campaign plus unlabelled target variables', as for CORAL: di-PLS is fitted on the labelled source
units of half A with the unlabelled target-campaign variables of half A, and tested on the target campaign in half B.
The penalty lambda and the number of components are chosen by grouped 5-fold cross-validation on the labelled source
data (no target labels). The package's heuristic lambda fails with current NumPy and is not used; instead the
error at every lambda of the grid is stored, which bounds what a better choice of lambda could achieve.
"""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from diPLSlib.models import DIPLS
import diPLSlib.models as _M, diPLSlib.functions as _F
from sklearn.utils import check_array as _ca, check_X_y as _cxy


def _drop(fn):
    def g(*a, **k):
        k.pop('force_all_finite', None); return fn(*a, **k)
    return g


# diPLSlib 2.5.0 passes an argument that scikit-learn 1.9 renamed; drop it (the checks themselves still run)
_M.check_array = _drop(_ca); _M.check_X_y = _drop(_cxy); _F.check_array = _drop(_ca)

LAMS = [0.0, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5]


def _fit_pred(Xs, ys, Xt_unl, Xte, A, lam, heuristic=False, rescale='Target'):
    """rescale='Target' centres test data with the target mean (test on the target campaign);
    'Source' centres with the source mean (cross-validation within the source)."""
    m = DIPLS(A=A, l=lam, heuristic=heuristic, rescale=rescale).fit(Xs, ys.reshape(-1, 1), xs=Xs, xt=Xt_unl)
    return np.ravel(m.predict(Xte))


def select(Xs, ys, gs, Xt_unl, comps, lams=None, nfold=5):
    """(A, lambda) with the smallest grouped CV RMSE on the labelled source data."""
    best = None
    lams = LAMS if lams is None else lams
    folds = list(GroupKFold(nfold).split(Xs, ys, gs))
    for A in comps:
        for lam in lams:
            se = 0.0
            for tr, te in folds:
                p = _fit_pred(Xs[tr], ys[tr], Xt_unl, Xs[te], A, lam, rescale='Source'); se += ((ys[te] - p) ** 2).sum()
            r = np.sqrt(se / len(ys))
            if best is None or r < best[0]: best = (r, A, lam)
    return best[1], best[2]


def metr(y, p):
    r = y - p; off = np.median(r)
    return dict(rmse=float(np.sqrt((r ** 2).mean())), rmse_offset=float(np.sqrt(((r - off) ** 2).mean())))


def run_dipls(Xs, ys, gs, Xt_unl, Xte, yte, comps, base, lams=None, nfold=5, grid=True):
    """Standardise with source statistics, select (A, lambda), fit, test; also the heuristic-lambda rule."""
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-12; Z = lambda X: (X - mu) / sd
    comps = [a for a in comps if a <= Xs.shape[1]] or [1]
    A, lam = select(Z(Xs), ys, gs, Z(Xt_unl), comps, lams, nfold)
    out = [dict(base, method='di-PLS (CV lambda)', A=A, lam=lam, **metr(yte, _fit_pred(Z(Xs), ys, Z(Xt_unl), Z(Xte), A, lam)))]
    # sensitivity: every lambda of the grid at the selected number of components (for a best-in-hindsight bound)
    for l2 in (LAMS if grid else []):
        out.append(dict(base, method='di-PLS (fixed lambda)', A=A, lam=l2, **metr(yte, _fit_pred(Z(Xs), ys, Z(Xt_unl), Z(Xte), A, l2))))
    return out
