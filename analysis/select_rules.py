"""Aturan pemilihan satu solusi dari arsip non-dominasi optimiser hibrida.

knee : titik terdekat ke titik ideal pada ruang (f1, f2, f3) ternormalisasi (aturan utama naskah);
acc  : f1 terkecil (akurasi saja);
eps  : aturan berbatas akurasi: f2 terkecil di antara solusi dengan f1 <= (1 + tau) * f1 terkecil
       (seri: f3 lebih kecil, lalu f1 lebih kecil). tau ditetapkan di muka (0,05).
"""
import numpy as np
import msfs_algos as ma


def archive(P, seed, budget=3000):
    ma.run_hybrid(P, budget, np.random.default_rng(seed))
    K = list(P.cache); Xm = np.array([np.frombuffer(k, dtype=bool) for k in K]); F = np.array([P.cache[k] for k in K])
    return ma.nondom(Xm, F)


def pick(NX, NF, tau=0.05):
    lo, hi = NF.min(0), NF.max(0); hi = np.where(hi > lo, hi, lo + 1)
    knee = NX[np.argmin((((NF - lo) / (hi - lo)) ** 2).sum(1))]
    acc = NX[np.argmin(NF[:, 0])]
    ok = np.where(NF[:, 0] <= (1 + tau) * NF[:, 0].min())[0]
    o = ok[np.lexsort((NF[ok, 0], NF[ok, 2], NF[ok, 1]))[0]]
    return knee, acc, NX[o]
