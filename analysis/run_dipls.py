"""di-PLS comparator on the sensor data and the corn benchmark.
Writes dipls_sensor.csv and dipls_corn.csv. Needs data/external/corn.mat.

Usage, from the repository root:  python analysis/run_dipls.py [output_dir]
"""
import importlib
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _rundir import ROOT, prepare

prepare()
warnings.filterwarnings('ignore')
if not (ROOT / 'data' / 'external' / 'corn.mat').exists():
    sys.exit('data/external/corn.mat is missing; see data/external/README.md')

# --- di-PLS ---
import sys, os, time, numpy as np, pandas as pd; sys.path.insert(0, '.')
import dipls_run as DR, corn_data as CD
t0 = time.time()
Rs = DR.sensor(); Rs.to_csv('dipls_sensor.csv', index=False); print(f'sensor {time.time()-t0:.0f}s', flush=True)
Dc = CD.load(str(ROOT / 'data' / 'external' / 'corn.mat'))
Rc = DR.corn(Dc); Rc.to_csv('dipls_corn.csv', index=False); print(f'total {time.time()-t0:.0f}s')
m = Rs[Rs.method != 'di-PLS (fixed lambda)'].groupby(['target', 'method'])[['rmse', 'rmse_offset']].mean().round(3); print(m.to_string())
m = Rc[~Rc.method.str.startswith('di-PLS (fixed')].groupby(['prop', 'direction', 'method'])[['rmse', 'rmse_offset']].mean().round(3); print(m.to_string())
