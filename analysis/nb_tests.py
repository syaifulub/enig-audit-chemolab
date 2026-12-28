"""Repeat every paired comparison of the transfer analyses with the split as the unit of replication.

Each split of the nested design contributes one value per method: the mean over the transfer directions that share
the split's halves. Two methods are compared by the corrected resampled t-test of Nadeau and Bengio (2003),
t = mean(d) / sqrt((1/J + n_test/n_train) var(d)), with J = 10 splits, J - 1 degrees of freedom and
n_test/n_train = 1 (half A trains, half B tests). Holm correction is applied within the same families as in the
article; each family is recovered from the original Holm-adjusted p-values. The means of every series are checked
against the stored means of the original tests."""
import itertools
import numpy as np, pandas as pd
from scipy import stats

PAIR = ['m5->mp6', 'mp6->m5']


def nb_test(a, b, ratio=1.0):
    d = (a - b).dropna(); J = len(d); m = d.mean(); v = d.var(ddof=1)
    if v == 0:
        return m, J, (0.0 if m != 0 else 1.0), np.inf * np.sign(m)
    t = m / np.sqrt((1 / J + ratio) * v)
    return m, J, float(2 * stats.t.sf(abs(t), J - 1)), t


def holm(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = ~np.isnan(p)
    q = p[ok]; o = np.argsort(q); m = len(q); h = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * q[i]); h[i] = min(1, run)
    out[ok] = h; return out


def infer_family(T, pcol='p', hcol='p_holm'):
    """Smallest grouping of categorical columns whose Holm correction of p reproduces the stored adjusted p."""
    cats = [c for c in T.select_dtypes(exclude='number').columns]
    ok = T[hcol].notna()
    for r in range(0, len(cats) + 1):
        for g in itertools.combinations(cats, r):
            h = pd.Series(np.nan, index=T.index)
            if r == 0:
                h[ok] = holm(T.loc[ok, pcol])
            else:
                for _, idx in T[ok].groupby(list(g)).groups.items():
                    h[idx] = holm(T.loc[idx, pcol])
            if np.allclose(h[ok], T.loc[ok, hcol], atol=1e-9):
                return list(g)
    return None


def apply_family(T, fam, pcol='p_nb'):
    T = T.copy(); T['p_nb_holm'] = np.nan; ok = T[pcol].notna() & T['_in_family']
    if fam == []:
        T.loc[ok, 'p_nb_holm'] = holm(T.loc[ok, pcol])
    else:
        for _, idx in T[ok].groupby(fam).groups.items():
            T.loc[idx, 'p_nb_holm'] = holm(T.loc[idx, pcol])
    return T


def series(R, metric, dirs=None, dircol=None, **filt):
    s = R
    for k, v in filt.items():
        s = s[s[k] == v]
    if dirs is not None:
        s = s[s[dircol].isin(dirs)]
    g = s.groupby('split')[metric]
    if len(g) == 0:
        raise ValueError(f'empty series {filt} {dirs}')
    return g.mean()
