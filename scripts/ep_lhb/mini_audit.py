"""Inspect conspicuous deflections without changing the mini event calls."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from pyNeuroDAP.minis import bandpass_filter, find_monotonic_decay_starts
from mini_events import baseline, COLORS, SIGNS, NAMES, INK, GRAY


def settings(cfg, fs, sign):
    prefix = 'epsc' if sign == 'negative' else 'ipsc'
    return tuple(round(getattr(cfg, prefix + '_' + name + '_ms') * fs / 1000)
                 for name in ('decay_window', 'decay_step', 'peak_interval'))


def candidate_reason(signal, peak, width, step, length, selected):
    """Orient peaks upward. Check every start whose local search could include peak."""
    starts = np.arange(max(0, peak-length+1), min(peak, len(signal)-width)+1)
    if not len(starts):
        return 'Trace boundary', peak
    checks = starts[:, None] + np.arange(0, width, step)
    good = starts[np.all(np.diff(signal[checks], axis=1) < 0, axis=1)]
    if not len(good):
        return 'Recovery reversed', peak
    chosen = good[np.argmax(signal[good[:, None] + np.arange(length)], axis=1) + good == peak]
    if not len(chosen):
        return 'Another peak selected', peak
    accepted = chosen[np.isin(chosen, selected)]
    if not len(accepted):
        return 'Earlier window occupied', chosen[0]
    return 'Selected', accepted[0]


def inspect_peaks(src, animal, cell, start=0., seconds=4.):
    """Independent visual candidates. Match to calls within the detector's peak interval."""
    r = src['info'].query('animal == @animal and cell == @cell').iloc[0]
    fs, cfg = r.fs, src['config']
    raw = baseline((animal, r.results_folder, cell))
    y = bandpass_filter(raw-np.nanmedian(raw), fs, cfg)
    events = src['baseline'].query('animal == @animal and cell == @cell')
    first, last = round(start*fs), round((start+seconds)*fs)
    rows = []
    for sign in SIGNS:
        direction = -1 if sign == 'negative' else 1
        width, step, length = settings(cfg, fs, sign)
        # Start at time zero to preserve the original greedy window choices.
        selection = find_monotonic_decay_starts(y[:last+2*width], window_samples=width,
                                                 step_samples=step, polarity=sign)
        a = direction*y
        calls = events.loc[events.polarity == sign, 'sample'].to_numpy()
        floor = cfg.epsc_min_amplitude_pa if direction < 0 else cfg.ipsc_min_amplitude_pa
        gate = max(floor, direction*r[sign+'_noise_threshold_pa'])
        candidates = find_peaks(a[:last+2*width], prominence=5, distance=round(.005*fs))[0]
        for p in candidates[(candidates >= first) & (candidates < last)]:
            if a[p] <= gate or (direction > 0 and a[p] >= cfg.ipsc_max_amplitude_pa):
                continue
            reason, check_start = candidate_reason(a, p, width, step, length, selection)
            if reason == 'Selected' and p not in calls:
                raise AssertionError('Candidate replay disagrees with detector')
            if np.any(abs(calls-p) <= length):
                reason = 'Nearby detection'
            rows.append(dict(animal=animal, cell=cell, polarity=sign, sample=p, check_start=check_start, time_s=p/fs,
                             raw_pa=raw[p], filtered_pa=y[p], threshold_pa=direction*gate,
                             reason=reason))
    return pd.DataFrame(rows), y, fs


def audit_figure(audit, y, fs, cfg):
    """Show recovery samples for the two largest unmarked peaks in each direction."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.6), layout='constrained')
    for row, sign in zip(axes, SIGNS):
        missed = audit[(audit.polarity == sign) & (audit.reason != 'Nearby detection')]
        missed = missed.loc[missed.filtered_pa.abs().nlargest(2).index]
        width, step, _ = settings(cfg, fs, sign)
        for i, ax in enumerate(row):
            if i >= len(missed):
                ax.axis('off')
                continue
            event = missed.iloc[i]
            p = int(event['sample'])
            k = np.arange(max(0, p-round(.006*fs)), min(len(y), p+width+round(.003*fs)))
            origin = int(event.check_start)
            ix = np.arange(origin, min(len(y), origin+width), step)
            ax.scatter(0, y[p], marker="D", color=INK, s=28, zorder=5)
            t = 1000*(ix-p)/fs
            ax.plot(1000*(k-p)/fs, y[k], lw=.9, color=GRAY)
            ax.axhline(event.threshold_pa, color=INK, ls=':', lw=1.1)
            ax.plot(t, y[ix], 'o-', color=COLORS[sign], ms=5, lw=1.4)
            bad = np.diff(y[ix]) * (1 if sign == 'negative' else -1) <= 0
            for j in np.flatnonzero(bad):
                ax.plot(t[j:j+2], y[ix[j:j+2]], color='#a22a69', lw=2.2, marker='x', ms=8)
            ax.set(title=f'{NAMES[sign]}   {event.time_s:.4f} s   ·   {event.filtered_pa:+.1f} pA'
                         f'   ·   {event.reason}', xlabel='Time from candidate peak (ms)',
                   ylabel='Filtered current (pA)')
            ax.set_title(ax.get_title(loc='left') or ax.get_title(), fontsize=10, loc=plt.rcParams['axes.titlelocation'])
            ax.margins(y=.12)
    return fig
