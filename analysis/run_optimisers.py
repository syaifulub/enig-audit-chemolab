"""The two optimiser studies (Sections 4.4 and 5.4; Supplementary S4).

Usage, from the repository root:  python analysis/run_optimisers.py [output_dir]

Study 1 (160 runs) writes rq3_metrik_per_run.csv and rq3_uji_vs_hibrida.csv.
Study 2 (540 runs) writes rq3b_eg_per_run.csv. About 15 minutes on two cores.
"""
import os
import pickle
import shutil
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _rundir import ROOT, prepare

TARGETS = ['ln_ca_end', 'ln_dpv_max']


def hv2(P, ref):
    P = P[np.argsort(P[:, 0])]
    h, best = 0, ref[1]
    for x, y in P:
        if y < best:
            h += (ref[0] - x) * (best - y)
            best = y
    return h


def hv3(F, ref=(1.1, 1.1, 1.1)):
    F = F[(F < np.array(ref)).all(1)]
    levels = np.unique(F[:, 2])
    h = 0
    for i, level in enumerate(levels):
        top = levels[i + 1] if i + 1 < len(levels) else ref[2]
        h += hv2(F[F[:, 2] <= level][:, :2], ref[:2]) * (top - level)
    return h


def study1(workers):
    import msfs_algos as ma
    jobs = [(a, t, s, 3000) for t in TARGETS for a in ma.ALGS for s in range(10)]
    with Pool(workers) as pool:
        res = pool.map(ma.one_run, jobs, chunksize=2)
    rows, norm = [], {}
    for t in TARGETS:
        R = [r for r in res if r['target'] == t]
        U = np.vstack([r['F'] for r in R])
        lo, hi = U.min(0), U.max(0)
        hi[2], lo[2] = 1, 0
        norm[t] = (lo, hi)
        UN = (U - lo) / (hi - lo)
        _, front = ma.nondom(np.zeros((len(UN), 1)), UN)
        front = np.unique(front, axis=0)
        for r in R:
            FN = (r['F'] - lo) / (hi - lo)
            d = np.sqrt(((front[:, None, :] - FN[None, :, :]) ** 2).sum(2)).min(1)
            rows.append(dict(target=t, alg=r['alg'], seed=r['seed'], HV=hv3(FN), IGD=d.mean(),
                             ukuran_front=len(FN), min_rmse=r['F'][:, 0].min(), nevals=r['nevals']))
    M = pd.DataFrame(rows)
    M.to_csv('rq3_metrik_per_run.csv', index=False)
    tests = []
    for t in TARGETS:
        h = M[(M.target == t) & (M.alg == 'Hibrida')]
        for a in list(ma.ALGS)[1:]:
            o = M[(M.target == t) & (M.alg == a)]
            for metric in ['HV', 'IGD']:
                p = stats.mannwhitneyu(h[metric], o[metric], alternative='two-sided').pvalue
                tests.append(dict(target=t, pembanding=a, metrik=metric, median_hibrida=h[metric].median(),
                                  median_pembanding=o[metric].median(), p=p))
    T = pd.DataFrame(tests)
    T['p_holm'] = multipletests(T.p, method='holm')[1]
    T.to_csv('rq3_uji_vs_hibrida.csv', index=False)
    return norm


def study2(norm, workers):
    os.makedirs('.cache', exist_ok=True)
    pickle.dump(dict(norm=norm), open('.cache/msfs_norm.pkl', 'wb'))
    os.environ['CS_WORKDIR'] = os.getcwd()
    import msfs_algos_eg as M
    import msfs_jobs_eg as J          # reads the files written above on import
    jobs = [(a, t, s, 3000) for t in TARGETS for a in M.ALGS2 for s in range(30)]
    with Pool(workers) as pool:
        out = pool.map(J.job, jobs, chunksize=4)
    rows = []
    for r in out:
        trace = {c: (hv, found, igd) for c, hv, found, igd in r['trace']}
        hv, found, igd = trace[3000]
        rows.append(dict(alg=r['alg'], target=r['target'], seed=r['seed'], evals=3000, HVrasio=hv,
                         front_ditemukan=found, IGD=igd,
                         evals_50pct_front=next((c for c, v in trace.items() if v[1] >= 0.5), np.nan),
                         evals_HV999=next((c for c, v in trace.items() if v[0] >= 0.999), np.nan),
                         repair_diterima=r['info'].get('repair_diterima', np.nan)))
    pd.DataFrame(rows).to_csv('rq3b_eg_per_run.csv', index=False)


if __name__ == '__main__':
    prepare()
    shutil.copy(ROOT / 'results' / 'front_pareto_eksak.csv', '.')
    n = os.cpu_count() or 2
    norm = study1(n)
    print('study 1 done', flush=True)
    study2(norm, n)
    print('study 2 done; files are in', os.getcwd())
