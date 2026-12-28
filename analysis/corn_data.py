"""Corn NIR (Eigenvector/Cargill): 80 sampel x 3 instrumen (m5, mp5, mp6), 1100-2498 nm, 700 kanal.

Pra-pemrosesan: absorbansi mentah, rata-rata 20 jendela berurutan @ 35 kanal (70 nm) -> 20 variabel.
SNV tidak dipakai: SNV menghapus informasi moisture (RMSE CV PLS dalam m5: 0,156 dengan SNV vs 0,009 mentah).
"""
import numpy as np, scipy.io as sio

PROPS = ['Moisture', 'Oil', 'Protein', 'Starch']
INSTR = ['m5', 'mp5', 'mp6']
WL = np.arange(1100, 2500, 2)
NWIN = 20


def snv(X):
    return (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)


def windows(Xs, nwin=NWIN):
    w = Xs.shape[1] // nwin
    return np.stack([Xs[:, i * w:(i + 1) * w].mean(1) for i in range(nwin)], 1)


def window_labels(nwin=NWIN):
    w = len(WL) // nwin
    return [f'{WL[i*w]}-{WL[(i+1)*w-1]}' for i in range(nwin)]


def load(path):
    m = sio.loadmat(path, squeeze_me=False, struct_as_record=False)
    get = lambda k: np.asarray(m[k][0, 0].data, float)
    spec = {i: get(i + 'spec') for i in INSTR}
    nbs = {i: get(i + 'nbs') for i in INSTR}
    Y = get('propvals')
    W = {i: windows(spec[i]) for i in INSTR}
    return dict(spec=spec, nbs=nbs, Y=Y, W=W)
