"""f2 computed from TreeSHAP attributions of gradient-boosting models instead of linear SHAP of ridge models.

Same data, campaigns and design-grouped folds as msfs_fast.FastProblem. In each fold a gradient-boosting model
(100 trees of depth 2, learning rate 0.1) is fitted on the training units of each campaign; exact TreeSHAP values
on those training units give, for variable j, the signed importance sign(corr(phi_j, x_j)) * mean|phi_j|.
The normalised profiles of the two campaigns are compared by total-variation distance, averaged over folds.
"""
import numpy as np
import shap
from sklearn.ensemble import GradientBoostingRegressor


def signed_tree_importance(X, y, seed=0):
    m = GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.1, random_state=seed).fit(X, y)
    phi = shap.TreeExplainer(m).shap_values(X)
    imp = np.abs(phi).mean(0)
    sgn = np.array([np.sign(np.corrcoef(phi[:, j], X[:, j])[0, 1]) if phi[:, j].std() > 0 and X[:, j].std() > 0 else 0.0 for j in range(X.shape[1])])
    return sgn * imp


def f2_gbm(P, mask):
    S = np.where(np.asarray(mask, bool))[0]; inst = []
    for i in range(P.k):
        tr = P.fold != i; Sv = []
        for c in (0, 1):
            t = tr & (P.camp == c); I = signed_tree_importance(P.F[t][:, S], P.y[t], seed=i)
            Sv.append(I / (np.abs(I).sum() + 1e-12))
        inst.append(0.5 * np.abs(Sv[0] - Sv[1]).sum())
    return float(np.mean(inst))
