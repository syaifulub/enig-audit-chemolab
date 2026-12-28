"""Shared set-up of the run_*.py scripts.

The analysis modules open `tabel_fitur.csv` in the current folder. prepare() makes an output folder
(default: rerun/ in the repository root, or the first command-line argument), copies the variable table
into it and changes into it, so that the files in results/ are never overwritten.
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare():
    out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'rerun'
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / 'data' / 'tabel_fitur.csv', out)
    sys.path.insert(0, str(ROOT / 'analysis'))
    os.chdir(out)
    return out
