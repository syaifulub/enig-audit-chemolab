"""Reproduce the tablet audit (Section 5.8; Supplementary S16).

Usage, from the repository root:
    python analysis/run_tablet_audit.py [path/to/nir_shootout_2002.mat] [output_dir]

Writes tablet_audit_scores.csv, tablet_audit_scores_refclean.csv (calibration tablets 113, 126 and 136
removed from the reference set) and tablet_audit_sensitivity.csv (three smoothing windows by three model sizes).
"""
import sys
from pathlib import Path

import pandas as pd
import scipy.io as sio
from scipy.signal import savgol_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tablet_audit as TA

ROOT = Path(__file__).resolve().parents[1]
mat = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'data' / 'external' / 'nir_shootout_2002.mat'
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'results'
out.mkdir(parents=True, exist_ok=True)
m = sio.loadmat(mat, squeeze_me=False, struct_as_record=False)

TA.run(m)[0].to_csv(out / 'tablet_audit_scores.csv', index=False)
TA.run(m, exclude=(113, 126, 136))[0].to_csv(out / 'tablet_audit_scores_refclean.csv', index=False)

prep0, ncomp0, rows = TA.prep, TA.choose_ncomp, []
for window in (11, 15, 21):
    TA.prep = lambda X, w=window: savgol_filter((X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True),
                                                w, 2, deriv=1, axis=1)
    for label, shift in (('cv', 0), ('minus2', -2), ('plus2', 2)):
        TA.choose_ncomp = lambda X, Y, d=shift: ncomp0(X, Y) + d
        R, info = TA.run(m)
        flags = [f'{s[0] if s != "test" else "t"}{t}' for s in ('calibrate', 'validate', 'test')
                 for t in R[(R.set == s) & R.flag_ref].tablet]
        rows.append(dict(sg=window, ncomp=label, a=str((info['a1'], info['a2'])), ref_flags=';'.join(flags),
                         n_pair_test=int(R[R.set == 'test'].flag_pair.sum())))
TA.prep, TA.choose_ncomp = prep0, ncomp0
pd.DataFrame(rows).to_csv(out / 'tablet_audit_sensitivity.csv', index=False)
print('Wrote three tablet_audit_*.csv files to', out)
