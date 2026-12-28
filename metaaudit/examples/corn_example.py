"""Example on the public corn NIR benchmark (80 samples measured on the m5, mp5 and mp6 spectrometers).

Download corn.mat from Eigenvector Research (https://eigenvector.com/resources/data-sets/) and run
    python corn_example.py path/to/corn.mat

1. Audit: instrument labels of 10% of the audit spectra are swapped; the audit is fitted on a clean reference half
   (forward model: reference values + instrument -> 4 principal-component scores of 20 spectral windows), with
   per-instrument (Mondrian) conformal limits and the instrument flip as the candidate correction.
2. Batch test and attribution: residual permutation test and reconstruction-based contributions.
3. Explanation-stable selection: exact Pareto front of the 20 windows for moisture, and its knee.
"""
import sys
import numpy as np
import scipy.io as sio
from metaaudit import (CalibrationAudit, ConformalAudit, SubsetProblem, conformal_flags, exact_front, knee, mask_to_indices,
                       residual_permutation_test, robust_pooled_scores)

m = sio.loadmat(sys.argv[1] if len(sys.argv) > 1 else "corn.mat", squeeze_me=False, struct_as_record=False)
get = lambda k: np.asarray(m[k][0, 0].data, float)
spec = {i: get(i + "spec") for i in ["m5", "mp6"]}
Y = get("propvals")                                     # moisture, oil, protein, starch


def windows(S, nwin=20):
    return np.column_stack([w.mean(1) for w in np.array_split(S, nwin, axis=1)])


W = np.vstack([windows(spec["m5"]), windows(spec["mp6"])])
inst = np.r_[np.zeros(80), np.ones(80)]; sample = np.tile(np.arange(80), 2); meta = np.c_[np.vstack([Y, Y]), inst]

rng = np.random.default_rng(0)
ref = np.isin(sample, rng.choice(80, 40, replace=False)); aud = ~ref
mu = W[ref].mean(0); V = np.linalg.svd(W[ref] - mu, full_matrices=False)[2][:4].T
resp = (W - mu) @ V                                     # responses of the forward model

meta_rec = meta.copy(); ia = np.where(aud)[0]; bad = rng.choice(ia, int(0.1 * len(ia)), replace=False)
meta_rec[bad, 4] = 1 - meta_rec[bad, 4]                 # instrument-label swaps


def flip(Z):
    Z = Z.copy(); Z[:, 4] = 1 - Z[:, 4]; return Z


audit = ConformalAudit(corrections=[flip]).fit(meta[ref], resp[ref], groups=sample[ref], mondrian=inst[ref])
flags = audit.flag(meta_rec[aud], resp[aud], mondrian=meta_rec[aud, 4])
is_bad = np.isin(ia, bad)
print(f"1. per-spectrum audit: sensitivity {flags[is_bad].mean():.2f}, false alarms {flags[~is_bad].mean():.3f}")

stat, p = residual_permutation_test(meta[ref], resp[ref], meta_rec[aud], resp[aud], n_perm=199,
                                          groups=np.r_[sample[ref], sample[aud]])
contrib = audit.contributions(meta_rec[aud], resp[aud])
names = ["moisture", "oil", "protein", "starch", "instrument"]
print(f"2. batch test p = {p:.3f}; largest contribution: {names[int(np.argmax(contrib))]}")

# calibration direction: sample mix-ups among 10% of the audit spectra
meta_mx = meta.copy()
aud_samples = np.unique(sample[aud]); pick = rng.choice(aud_samples, int(0.1 * len(ia)), replace=False)   # distinct samples
mx = np.array([np.where((sample == g) & aud)[0][rng.integers(2)] for g in pick])                   # one spectrum each
meta_mx[mx, :4] = meta[np.roll(mx, 1), :4]                                                          # cyclic mix-up
cal = CalibrationAudit(model="pls", n_components=8, predictor_cols=[4], corrections=[flip])
cal.fit(W[ref], meta[ref], groups=sample[ref], mondrian=inst[ref])
f_cal = cal.flag(W[aud], meta_mx[aud], mondrian=meta_mx[aud, 4]); is_mx = np.isin(ia, mx)
sc = robust_pooled_scores(np.vstack([W[ref], W[aud]]), np.vstack([meta[ref], meta_mx[aud]]), n_components=8, predictor_cols=[4])
f_rob = conformal_flags(sc[:ref.sum()], sc[ref.sum():], alpha=0.05, mondrian_ref=inst[ref], mondrian_aud=meta_mx[aud, 4])
print(f"1b. mix-ups, calibration direction: sensitivity {f_cal[is_mx].mean():.2f} (false alarms {f_cal[~is_mx].mean():.3f}); "
      f"robust pooled score: {f_rob[is_mx].mean():.2f} ({f_rob[~is_mx].mean():.3f})")

P = SubsetProblem(W, np.r_[Y[:, 0], Y[:, 0]], inst, groups=sample)
D = exact_front(P); front = D[D.on_front == 1]; kn = knee(front)
print(f"3. moisture: {len(D):,} subsets, {len(front)} on the exact front; knee windows {mask_to_indices(kn['mask'], 20)}, "
      f"f1 = {kn.f1:.3f}, f2 = {kn.f2:.3f}")
