"""Matched pseudo-stimulus and stimulus windows for notebook D."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal
from pyNeuroDAP.minis import find_monotonic_decay_starts, find_peaks_near_decay
from mini_events import OUT, D, CELL, LEVEL, SIGNS, baseline, SEED
from switching import trace
import retained as retained_sites


def filter_windows(windows, fs, cfg):
    """Filter independent padded traces, then reference the local pre-stimulus median."""
    sos = signal.butter(cfg.filter_order, [cfg.lowcut_hz, cfg.highcut_hz],
                        btype='bandpass', fs=fs, output='sos')
    y = signal.sosfiltfilt(sos, windows, axis=1)
    pre = y[:, :round(.019*fs)+1]
    return y - np.median(pre, axis=1, keepdims=True)


def score(y, fs, cfg, polarity, threshold):
    """One largest accepted peak per polarity in 1–30 ms. Require real decay samples."""
    neg = polarity == 'negative'
    prefix = 'epsc' if neg else 'ipsc'
    def samples(name):
        return round(fs * getattr(cfg, prefix + '_' + name + '_ms') / 1000)
    decay, step, interval = [samples(k) for k in ('decay_window', 'decay_step', 'peak_interval')]
    lower = max(abs(threshold), getattr(cfg, prefix + '_min_amplitude_pa'))
    upper = np.inf if neg else cfg.ipsc_max_amplitude_pa
    start, end = round(.020*fs), round(.030*fs)
    if y.shape[1] < start + end + decay:
        raise ValueError('The decay check would leave the sweep')
    result = np.full((len(y), 2), np.nan)
    for i, row in enumerate(y[:, start:start+end+decay]):
        starts = find_monotonic_decay_starts(row, window_samples=decay,
                                             step_samples=step, polarity=polarity)
        ix = find_peaks_near_decay(row, starts, interval_samples=interval, polarity=polarity)
        amp = row[ix] * (-1 if neg else 1)
        keep = (ix >= round(.001*fs)) & (ix <= end) & (amp > lower) & (amp < upper)
        if keep.any():
            peak = ix[keep][np.argmax(amp[keep])]
            result[i] = [row[peak], 1000*peak/fs]
    return result


def score_cell(key, tested, cache, kept, ref, cfg):
    fs = ref.fs
    size = round(.120*fs)+1
    raw = baseline(key)
    # Consecutive non-overlapping windows. Original pool boundaries are unavailable.
    base = raw[:len(raw)//size*size].reshape(-1, size)
    base = base[np.isfinite(base).all(1)]
    sweeps, records = [], []
    for r in tested.itertuples():
        # Retained sites contribute their retained sweeps. Other tested spots keep every QC sweep.
        rec = trace(kept if r.retained else cache, r)
        x, t = rec['traces'], rec['time_ms']
        ix = np.flatnonzero((t >= -20-1e-6) & (t <= 100+1e-6))
        np.testing.assert_allclose(t[ix], np.arange(size)*1000/fs-20, atol=1e-5)
        if len(x) != (r.n_kept if r.retained else r.n_sweeps) or not np.isfinite(x[:, ix]).all():
            raise ValueError(f'Check retained sweeps for {key}')
        sweeps.append(x[:, ix])
        records.extend([(r.spot_idx, j, 'hotspot' if r.retained else 'other')
                        for j in range(len(x))])
    records.extend([(-1, j, 'baseline') for j in range(len(base))])
    meta = pd.DataFrame(records, columns=['spot_idx', 'sweep', 'kind'])
    y = filter_windows(np.vstack([*sweeps, base]), fs, cfg)
    for sign in SIGNS:
        vals = score(y, fs, cfg, sign, getattr(ref, sign+'_noise_threshold_pa'))
        meta[sign], meta[sign+'_ms'] = vals.T
    return meta.assign(**dict(zip(CELL, key)))


def matched_windows(sites, src, refresh=False):
    """Retained sweeps of retained sites are the hotspot windows. Other tested spots keep all sweeps."""
    fname = OUT/'all_hotspot_pretype_df.csv'
    stamp = (src['stamp'], fname.stat().st_mtime_ns, hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    cfg = src['config']
    path = D/'windows.pkl'
    if path.exists() and not refresh:
        old_stamp, events = pd.read_pickle(path)
        if old_stamp == stamp:
            return events
    cache = pd.read_pickle(OUT/'qc_hotspot_trace_cache.pkl')
    cols = LEVEL + ['spot_idx']
    tested = pd.read_csv(fname).merge(sites[LEVEL].drop_duplicates(), on=LEVEL, validate='m:1')
    tested = tested.merge(sites[cols].assign(retained=True, n_kept=sites.n_sweeps), on=cols, how='left', validate='1:1')
    kept = retained_sites.cache()
    tested['retained'] = tested.retained.notna()
    assert tested.retained.sum() == len(sites)
    if tested[LEVEL].drop_duplicates().duplicated(CELL).any():
        raise ValueError('Multiple maps per cell require level-specific spot IDs')
    cells = {key: g for key, g in tested.groupby(CELL)}
    rows = []
    for r in src['info'].itertuples():
        key = (r.animal, r.results_folder, r.cell)
        rows.append(score_cell(key, cells[key], cache, kept, r, cfg))
    events = pd.concat(rows, ignore_index=True)
    assert events.kind.eq('hotspot').sum() == sites.n_sweeps.sum()
    events.to_csv(D/'D_windows.csv', index=False)
    pd.to_pickle((stamp, events), path)
    return events
