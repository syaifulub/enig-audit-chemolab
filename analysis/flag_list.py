"""Units that the calibrated audit flags in the real data, for checking against laboratory records.

Within each campaign (first copies), the designs are split at random into two halves 200 times; each half serves once
as the reference set for the other (model, out-of-fold calibration and split-conformal limits at alpha/2 per score, as
in the article). Campaign-1 electrode roles are corrected (CE and RE areas exchanged) before the audit, so that a flag
points to an error other than the documented swap. Reported per unit: how often it was flagged when audited, the
median residual distance and counterfactual score, and the median residual distance divided by its limit."""
import numpy as np, pandas as pd
import audit_dua_tingkat as AU


def audit_half(df, ref, alpha=0.05, seed=0):
    G = df[['AWE', 'ACE', 'ARE', 'g']].values.astype(float); Y = df[AU.RESP].values
    Xr, Xa = AU.design(G[ref]), AU.design(G[~ref])
    Rr, Rr_sw = AU.oof_resid(Xr, Y[ref], df.desain.values[ref], seed=seed); S = np.cov(Rr, rowvar=False); b = AU.fit(Xr, Y[ref])
    d_r, d_rs = AU.mahal_loo(Rr, Rr_sw); s_r = d_r - d_rs
    n = len(d_r); k = min(n, int(np.ceil((n + 1) * (1 - alpha / 2)))); td, ts = np.sort(d_r)[k - 1], np.sort(s_r)[k - 1]
    Xa_sw = Xa.copy(); Xa_sw[:, [2, 3]] = Xa[:, [3, 2]]
    d = AU.mahal(Y[~ref] - Xa @ b, S); s = d - AU.mahal(Y[~ref] - Xa_sw @ b, S)
    return d, s, d / td, s / ts, (d > td) | (s > ts)


def run(X, n_split=200):
    out = []
    for camp in ['lama', 'baru']:
        df = X[(X.kampanye == camp) & (X.jenis == 'c1')].dropna(subset=AU.RESP).reset_index(drop=True).copy()
        if camp == 'lama':
            df[['ACE', 'ARE']] = df[['ARE', 'ACE']].values          # documented swap corrected
        des = np.unique(df.desain); rec = {i: [] for i in range(len(df))}
        for sp in range(n_split):
            rng = np.random.default_rng(5000 + sp); half = set(rng.choice(des, len(des) // 2, replace=False))
            inA = df.desain.isin(half).values
            for ref in (inA, ~inA):
                d, s, dr, sr, f = audit_half(df, ref, seed=sp)
                for idx, a, b_, c, e in zip(np.where(~ref)[0], d, s, dr, f):
                    rec[idx].append((a, b_, c, e))
        for i, r in rec.items():
            r = np.array(r)
            out.append(dict(campaign='1 (roles corrected)' if camp == 'lama' else '2', unit=df.unit[i], code=df.kode[i], design=df.desain[i],
                            board=df.papan[i], n_audits=len(r), flag_rate=r[:, 3].mean(), median_d=np.median(r[:, 0]),
                            median_s=np.median(r[:, 1]), median_d_over_limit=np.median(r[:, 2])))
    return pd.DataFrame(out)
