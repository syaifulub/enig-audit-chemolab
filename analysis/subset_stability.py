"""Stability of the selected subsets across the ten splits (Supplementary S20, Table S15) and the knee of the
exact front on all units (Section 6 of the article).

Inputs: results/rq4d_subsets.csv (subsets selected on half A of each split), data/tabel_fitur.csv,
exact_fronts/exact_front_sensor_*.csv.gz. Run from the repository root:  python analysis/subset_stability.py
"""
import itertools
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def nogueira(sets, names):
    """Nogueira et al. (2018) stability index of a list of selected sets."""
    M, d = len(sets), len(names)
    Z = np.array([[v in S for v in names] for S in sets], float)
    p, kbar = Z.mean(0), Z.sum(1).mean()
    s2 = M / (M - 1) * p * (1 - p)
    return 1 - s2.mean() / ((kbar / d) * (1 - kbar / d)), kbar


def main(root='.'):
    s = pd.read_csv(f'{root}/results/rq4d_subsets.csv')
    s['set'] = s.vars.str.split(';').apply(frozenset)
    names = sorted(set().union(*s.loc[s.subset == 'All variables', 'set']))

    # groups of strongly correlated variables (|Spearman rho| >= 0.9, average linkage, all units)
    f = pd.read_csv(f'{root}/data/tabel_fitur.csv')
    R = f[names].corr(method='spearman').abs()
    D = 1 - R.values
    np.fill_diagonal(D, 0)
    cl = fcluster(linkage(squareform(D, checks=False), 'average'), t=0.1, criterion='distance')
    group = dict(zip(R.columns, cl))

    rng = np.random.default_rng(1)
    rows = []
    for (t, m), g in s[s.subset != 'All variables'].groupby(['target', 'subset']):
        sets = list(g.sort_values('split').set)
        phi, kbar = nogueira(sets, names)
        boot = []
        for _ in range(2000):
            ss = [sets[i] for i in rng.integers(0, len(sets), len(sets))]
            boot.append(1.0 if len(set(ss)) == 1 else nogueira(ss, names)[0])
        modal = pd.Series([tuple(sorted(x)) for x in sets]).value_counts()
        gsets = [frozenset(group[v] for v in S) for S in sets]
        gnames = sorted(set(cl))
        phig, kg = nogueira(gsets, gnames)
        gmodal = pd.Series([tuple(sorted(x)) for x in gsets]).value_counts()
        rows.append(dict(target=t, method=m, phi=phi, lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5),
                         mean_size=kbar,
                         jaccard=np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]),
                         n_distinct=len(modal), modal_count=int(modal.iloc[0]), modal_subset=';'.join(modal.index[0]),
                         phi_groups=phig, groups_mean=kg, n_distinct_groupsets=len(gmodal),
                         modal_groupset_count=int(gmodal.iloc[0])))
    pd.DataFrame(rows).to_csv(f'{root}/results/subset_stability_sensor.csv', index=False)

    # knee of the exact front on all units: closest point to the ideal in normalised (f1, f2, k/p)
    vnames = pd.read_csv(f'{root}/exact_fronts/variables_sensor.csv').variable.tolist()
    out = []
    for t in ['ln_ca_end', 'ln_dpv_max']:
        d = pd.read_csv(f'{root}/exact_fronts/exact_front_sensor_{t}.csv.gz')
        fr = d[d.on_front == 1].copy()
        F = np.c_[fr.f1, fr.f2, fr.k / len(vnames)]
        lo, hi = F.min(0), F.max(0)
        hi = np.where(hi > lo, hi, lo + 1)
        fr['dist'] = np.sqrt((((F - lo) / (hi - lo)) ** 2).sum(1))
        fr = fr.sort_values('dist').head(5)
        for r, (_, x) in enumerate(fr.iterrows()):
            out.append(dict(target=t, rank=r + 1, k=x.k, f1=x.f1, f2=x.f2, dist=x.dist,
                            vars=';'.join(vnames[j] for j in range(len(vnames)) if int(x['mask']) >> j & 1),
                            min_f1=d.f1.min(), all_f1=d.loc[d.k == len(vnames), 'f1'].iloc[0]))
    pd.DataFrame(out).to_csv(f'{root}/results/knee_all_data_sensor.csv', index=False)


if __name__ == '__main__':
    main()
