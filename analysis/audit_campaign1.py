"""Calibrated audit of campaign 1 (exchanged CE/RE leads) against campaign 2: numbers of Section 5.1 and Fig. 2.

Reference: the first copies of campaign 2. Audited: the 100 first copies of campaign 1. The metadata model, scores and
split-conformal limits are those of the article (alpha/2 = 0.025 per score, five-fold out-of-fold calibration).
Usage, from the repository root:  python analysis/audit_campaign1.py
Writes three tables to results/: audit_campaign1_partitions.csv (200 fold partitions), audit_campaign1_disjoint.csv
(300 random splits with disjoint designs in the reference and audited sets) and audit_campaign1_units.csv (median
scores per sensor, plotted in Fig. 2). Code written with the help of Claude (Anthropic)."""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESP = ['ln_ca_end', 'ln_Cdl', 'ln_Z1', 'ln_dpv_max']; META = ['AWE', 'ACE', 'ARE', 'g']; CONTRAST = 0.4


def design(d): return np.c_[np.ones(len(d)), np.log(d[META].values.astype(float))]
def swap(A): return A[:, [0, 1, 3, 2, 4]]                       # exchange the CE and RE areas
def fit(A, Y): return np.linalg.lstsq(A, Y, rcond=None)[0]
def mahal(R, S): return np.sqrt(np.einsum('ij,jk,ik->i', R, np.linalg.inv(S), R))


def calibrate(A, Y, seed, alpha=0.05, k=5):
    """Residual covariance and the conformal limits of the residual distance and of the swap score."""
    f = np.random.default_rng(seed).permutation(len(A)) % k; R, Rs = np.zeros_like(Y), np.zeros_like(Y)
    for i in range(k):
        t = f != i; b = fit(A[t], Y[t]); R[~t] = Y[~t] - A[~t] @ b; Rs[~t] = Y[~t] - swap(A)[~t] @ b
    d, s = np.empty(len(Y)), np.empty(len(Y))
    for i in range(len(Y)):
        S = np.cov(np.delete(R, i, 0), rowvar=False); d[i] = mahal(R[i:i + 1], S)[0]; s[i] = d[i] - mahal(Rs[i:i + 1], S)[0]
    q = int(np.ceil((len(Y) + 1) * (1 - alpha / 2))) - 1
    return np.cov(R, rowvar=False), np.sort(d)[q], np.sort(s)[q]


def load():
    X = pd.read_csv(ROOT / 'data' / 'tabel_fitur.csv'); X = X[X.jenis == 'c1']
    return X[X.kampanye == 'baru'].reset_index(drop=True), X[X.kampanye == 'lama'].reset_index(drop=True)


def main(n_part=200, n_split=300):
    new, old = load(); A, Y, B, Yo = design(new), new[RESP].values, design(old), old[RESP].values
    b = fit(A, Y); contrast = np.abs(np.log(old.ACE / old.ARE)).values; big = contrast > CONTRAST
    y = Yo[:, 0]; r2 = lambda e: 1 - ((e - np.median(e)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print('CA current of campaign 1, model of campaign 2, R2 after oracle bias correction: roles as recorded %.2f, exchanged %.2f'
          % (r2(y - B @ b[:, 0]), r2(y - swap(B) @ b[:, 0])))
    rows, score = [], []
    for seed in range(n_part):
        S, td, ts = calibrate(A, Y, seed); d, dc = mahal(Yo - B @ b, S), mahal(Yo - swap(B) @ b, S); s = d - dc; score.append(s)
        rows.append(dict(partition=seed, limit_distance=td, limit_score=ts, score_high_contrast=(s > ts)[big].sum(),
                         score_low_contrast=(s > ts)[~big].sum(), distance_all=(d > td).sum(),
                         corrected_score_high_contrast=(-s > ts)[big].sum(), corrected_score_all=(-s > ts).sum(),
                         corrected_distance_all=(dc > td).sum()))
    P = pd.DataFrame(rows); m, lim = np.median(score, 0), P.limit_score.median()
    U = pd.DataFrame(dict(unit=old.unit, design=old.desain, contrast=contrast, score_recorded=m, score_corrected=-m, limit=lim,
                          flagged_recorded=(m > lim).astype(int), flagged_corrected=(-m > lim).astype(int)))
    rows = []
    for seed in range(n_split):
        D = np.array(sorted(set(new.desain) | set(old.desain))); h = set(np.random.default_rng(1000 + seed).permutation(D)[:50])
        ref = new.desain.isin(h).values; aud = ~old.desain.isin(h).values
        if ref.sum() < 39: continue
        S, _, ts = calibrate(A[ref], Y[ref], seed); bb = fit(A[ref], Y[ref])
        s = mahal(Yo - B @ bb, S) - mahal(Yo - swap(B) @ bb, S)
        rows.append(dict(split=seed, n_ref=ref.sum(), n_audited=aud.sum(), flagged_high_contrast=(s > ts)[aud & big].mean(),
                         flagged_low_contrast=(s > ts)[aud & ~big].mean(), flagged_corrected=(-s > ts)[aud].mean()))
    J = pd.DataFrame(rows); out = ROOT / 'results'
    P.to_csv(out / 'audit_campaign1_partitions.csv', index=False); U.to_csv(out / 'audit_campaign1_units.csv', index=False)
    J.to_csv(out / 'audit_campaign1_disjoint.csv', index=False)
    print('sensors %d, contrast > %.1f: %d' % (len(old), CONTRAST, big.sum()))
    print(P.drop(columns='partition').agg(['min', 'median', 'max']).T.round(2).to_string())
    print('disjoint designs: high contrast flagged %.3f (95%% range %.2f-%.2f), corrected %.3f' % (J.flagged_high_contrast.mean(),
          *np.percentile(J.flagged_high_contrast, [2.5, 97.5]), J.flagged_corrected.mean()))


if __name__ == '__main__':
    main()
