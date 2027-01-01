"""Notebook D. Compare detected events within cells, keeping release identity unresolved."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import ast
import hashlib
import json
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from dmd_source import OUT, ROOT, source
from sites import CELL, LEVEL
from hotspot_dynamics import holm
import retained

D = OUT / 'mini_D'
MAPS = OUT / 'maps'
SEED = 666367
SIGNS = ('negative', 'positive')
NAMES = {'negative': 'Inward', 'positive': 'Outward'}
COLORS = {'negative': '#bd552d', 'positive': '#00796e'}
INK, GRAY, BLUE = '#23384a', '#80929e', '#596cba'


def noise_path(key):
    return MAPS / key[0] / f'noise_cell{key[2]}.mat'


def baseline(key):
    """Return actual baselineData values, before filtering or median subtraction."""
    with h5py.File(noise_path(key), 'r') as f:
        return np.asarray(f['baselineData'], float).ravel()


def fingerprint(sites):
    """Invalidate extracted events after edits to detector, source defaults, QC or maps."""
    digest = hashlib.sha256()
    for file in (Path(__file__), ROOT/'pyNeuroDAP/minis.py', ROOT/'notebooks/Shun_dmd_analysis.ipynb',
                 retained.SITES, retained.CACHE):
        info = file.stat()
        digest.update(str((file.name, info.st_size, info.st_mtime_ns)).encode())
    for key in sites.groupby(CELL).groups:
        file = noise_path(key)
        info = file.stat()
        digest.update(str((key, info.st_size, info.st_mtime_ns)).encode())
    return digest.hexdigest()


def source_events(sites, refresh=False):
    """Run the original notebook's mini cells by stable ID, preserving spot and sweep indices."""
    D.mkdir(parents=True, exist_ok=True)
    stamp = fingerprint(sites)
    cache_file = D/'source.pkl'
    if not refresh and cache_file.exists():
        obj = pd.read_pickle(cache_file)
        if obj['stamp'] == stamp:
            return obj
    ns, run = source()
    # Hotspot windows are the retained sweeps of each retained site.
    ns.update(hotspot_metrics_df=sites, qc_hotspot_trace_cache=retained.cache(),
              display=lambda *args: None)
    with redirect_stdout(StringIO()):
        pools, log = ns['load_rc_baseline_mini_data'](sites, MAPS)
        if not log.status.eq('loaded').all():
            raise ValueError(log.loc[log.status != 'loaded'].to_string(index=False))
        ns['rc_baseline_mini_cache'] = pools
        # The shared detector validates finite thresholds. No physiological upper cut in D.
        run(65, outward_max_pa=np.finfo(float).max)
        run(67)
    tables = {}
    for name, records in [('baseline', 'rc_baseline_trace_records'), ('response', 'hotspot_mini_records')]:
        frames = []
        if set(ns[records]) != set(pools):
            raise ValueError(f'Incomplete {name} event extraction')
        for key, record in ns[records].items():
            ev = record['events'].assign(**dict(zip(CELL, key)))
            frames.append(ev)
        tables[name] = pd.concat(frames, ignore_index=True)
    info = ns['hotspot_mini_comparison_df'].copy()
    info['fs'] = [pools[key]['sample_rate_hz'] for key in info[CELL].itertuples(index=False, name=None)]
    assert info.n_hotspots.sum() == len(sites)
    assert info.n_hotspot_windows.sum() == sites.n_sweeps.sum()
    obj = dict(stamp=stamp, info=info, config=ns['RC_BASELINE_MINI_CONFIG'], **tables)
    pd.to_pickle(obj, cache_file)
    return obj
