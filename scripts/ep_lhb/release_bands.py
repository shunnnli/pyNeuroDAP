"""H5c. Cross-fit hotspot rank and event measurements on complementary repeats."""
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from analysis import OUT
from dmd_source import source
from hotspot_dynamics import RANGES
from sites import CELL, LEVEL
import switch_stats as ss
import switching as sw

BANDS = tuple(RANGES)
METRICS = ('out_evoked', 'in_evoked', 'out_mean_peak', 'in_mean_peak')


def partitions(n):
    """Each unordered bipartition appears once in each direction."""
    if n < 2:
        raise ValueError('A disjoint split needs at least two retained sweeps')
    for selected in combinations(range(n), n // 2):
        if n % 2 == 0 and selected[0] != 0:
            continue
        left = np.zeros(n, bool)
        left[list(selected)] = True
        yield left, ~left
        yield ~left, left


def weights(net):
    """Rows sum to one. A site straddling a percentile boundary contributes fractionally."""
    net = np.asarray(net, float)
    if not np.isfinite(net).all() or not np.any(net):
        raise ValueError('Missing or unrankable training peaks')
    order = np.argsort(np.abs(net), kind='stable')
    edges = np.linspace(0, 1, len(order)+1)
    w = np.empty((len(RANGES), len(order)))
    for i, (lo, hi) in enumerate(RANGES.values()):
        w[i, order] = np.diff(np.clip(edges, lo, hi)) / (hi-lo)
    return w


def held_out(peaks, test, sd=2., min_success=3):
    """Learn H5 thresholds only from the scoring half's no-stimulus windows."""
    h, e, hn, en = peaks[:, :, test]
    def detect(a, background):
        cutoff = np.median(background) + sd * sw.robust_sd(background)
        hit = a > cutoff
        return hit, hit.mean(1) - (background > cutoff).mean(1)
    out_hit, outward = detect(h, hn)
    in_hit, inward = detect(e, en)
    ok = (out_hit | in_hit).sum(1) >= min_success

    def mean_hit(a, hit):
        count = hit.sum(1)
        return np.divide((a*hit).sum(1), count, out=np.full(len(a), np.nan),
                         where=ok & (count > 0))
    return np.column_stack([outward, inward, mean_hit(h, out_hit), mean_hit(e, in_hit)])


def training_peaks(rec, masks, ns):
    """Vectorized source net peak for every training half, checked against Shun_dmd_analysis."""
    y, t = rec['traces'], rec['time_ms']
    peak = ns['get_synaptic_peak']
    traces = ns['baseline_corrected_sweeps'](y, t)
    if not np.isfinite(traces).all():
        return np.array([peak(y[m], t) for m in masks])
    lo, hi = ns['HOTSPOT_AUC_WINDOW_MS']
    half = ns['PEAK_AVERAGE_MS'] / 2
    keep = (t >= lo-half) & (t <= hi+half)
    time = t[keep]
    mean = np.einsum('ij,jk->ik', masks.astype(float), traces[:, keep]) / masks.sum(1)[:, None]
    window = np.flatnonzero((time >= lo) & (time <= hi))
    sums = np.column_stack([np.zeros(len(mean)), mean.cumsum(axis=1)])
    def average(indices):
        left = np.searchsorted(time, time[indices] - half)
        right = np.searchsorted(time, time[indices] + half, side='right')
        row = np.arange(len(mean))
        return (sums[row, right] - sums[row, left]) / (right-left)
    part = mean[:, window]
    net = average(window[part.argmax(1)]) + average(window[part.argmin(1)])
    for i in (0, 1):
        np.testing.assert_allclose(net[i], peak(y[masks[i]], t), atol=1e-8)
    return net


def map_scores(records, ns):
    """Rank only on training sweeps. Share each partition across the entire map."""
    n = len(records[0]['traces'])
    if any(len(rec['traces']) != n for rec in records):
        raise ValueError('Repeat IDs must match within a map')
    peaks = np.stack([sw.sweep_peaks(rec)[2:] for rec in records], axis=1)
    # Include an all-site reference processed with the identical held-out detector.
    num = np.zeros((len(BANDS)+1, len(METRICS)))
    den = np.zeros_like(num)
    masks = np.array([train for train, _ in partitions(n)])
    train_peaks = np.column_stack([training_peaks(rec, masks, ns) for rec in records])
    folds = len(masks)
    for net, test in zip(train_peaks, ~masks):
        w = np.vstack([np.full(len(records), 1/len(records)), weights(net)])
        y = held_out(peaks, test)
        num += w @ np.nan_to_num(y)
        den += w @ np.isfinite(y)
    np.testing.assert_allclose(den[:, :2], folds)
    # For amplitude, each qualifying site and split receives its rank weight.
    values = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    return values, den / folds, folds


def summarize(sites, da):
    """Equal-weight maps inside cells, cells inside mice. No held-out sign filter on rates."""
    cache = pd.read_pickle(OUT / 'qc_hotspot_trace_cache.pkl')
    ns, _ = source()
    rows = []
    eligible = sites[sites.animal.isin(da.dropna(subset=['slope']).animal)]
    for key, g in eligible.groupby(LEVEL):
        records = [sw.trace(cache, r) for r in g.itertuples()]
        values, support, folds = map_scores(records, ns)
        for band, y, avail in zip(('all', *BANDS), values, support):
            rows.append(dict(zip(LEVEL, key), band=band, sites=len(g), folds=folds,
                             sweeps=len(records[0]['traces']), **dict(zip(METRICS, y)),
                             out_peak_support=avail[2], in_peak_support=avail[3]))
    maps = pd.DataFrame(rows)
    cells = maps.groupby(CELL+['band'])[list(METRICS)].mean()
    mice = cells.groupby(level=['animal', 'band']).mean().reset_index()
    mice = mice.merge(da[['animal', 'slope']], validate='m:1')
    maps.to_csv(OUT/'C_release_band_maps.csv', index=False)
    mice.to_csv(OUT/'C_release_band_mice.csv', index=False)
    return mice


def rate_comparisons(mice):
    """Paired within-mouse rate differences and re-normalized rates after omissions."""
    wide = mice.pivot(index=['animal', 'slope'], columns='band', values='out_evoked')
    if wide.isna().any().any():
        raise ValueError('All inhibitory-rate comparisons require matched mice')
    for left, right in combinations(BANDS, 2):
        wide[f'{left} − {right}'] = wide[left] - wide[right]
    for band, (lo, hi) in RANGES.items():
        width = hi - lo
        wide[f'omit {band}'] = (wide['all'] - width*wide[band]) / (1-width)
    return wide.reset_index()


def associations(mice):
    rows = []
    for band in BANDS:
        d = mice[mice.band == band]
        for metric in METRICS:
            name = 'inhibitory rate' if metric == 'out_evoked' else 'secondary'
            rows.append(dict(family=name, band=band, metric=metric, **ss.infer(d, 'slope', metric)))
    wide = rate_comparisons(mice)
    for label in wide.columns:
        if label in ('animal', 'slope', *BANDS):
            continue
        name = 'paired differences' if ' − ' in label else 'omission sensitivity'
        rows.append(dict(family=name, band=label, metric='out_evoked', **ss.infer(wide, 'slope', label)))
    tests = ss.adjust(pd.DataFrame(rows))
    # Influence check for the rate columns, keeping every remaining mouse paired.
    influence = []
    for mouse in wide.animal:
        z = wide[wide.animal != mouse]
        influence.append(dict(omitted=mouse, **{
            b: z.slope.corr(z[b], method='spearman') for b in BANDS
        }))
    pd.DataFrame(influence).to_csv(OUT/'C_release_band_influence.csv', index=False)
    tests.to_csv(OUT/'C_release_band_tests.csv', index=False)
    wide.to_csv(OUT/'C_release_band_comparisons.csv', index=False)
    return tests


def _panel(ax, d, y, test, color):
    sw.scatter(ax, d, 'slope', y, color, adjusted=test.holm)
    ax.text(.035, .885, f'Holm p {test.holm:.3f}   ·   n = {test.n}', transform=ax.transAxes,
            va='top', color='#405568', fontsize=8)
    ax.locator_params(axis='x', nbins=5)


def band_plot(mice, tests):
    titles = ['Inhibitory event rate', 'Excitatory event rate',
              'Inhibitory mean peak', 'Excitatory mean peak']
    labels = ['Strong · top 20%', 'Intermediate · 40–60%', 'Weak · bottom 20%']
    fig, axes = plt.subplots(3, 4, figsize=(15.5, 10), sharex=True, layout='constrained')
    table = tests.set_index(['band', 'metric'])
    for i, band in enumerate(BANDS):
        d = mice[mice.band == band]
        for j, metric in enumerate(METRICS):
            ax = axes[i, j]
            _panel(ax, d, metric, table.loc[(band, metric)], [sw.TEAL, sw.ORANGE][j % 2])
            if j == 0:
                for row in d[d.animal.isin(['SL454','SL456'])].itertuples():
                    dx = -4 if row.animal == 'SL456' else 4
                    ax.annotate(row.animal, (row.slope, row.out_evoked),
                                xytext=(dx, 6), textcoords='offset points', fontsize=8,
                                ha='right' if dx < 0 else 'left', color='#304256')
            if j < 2:
                ax.axhline(0, color=sw.GRAY, lw=.75, ls=':', zorder=0)
            if i == 0:
                ax.set_title(titles[j])
            if i == 2:
                ax.set_xlabel('DA slope per EP-only trial')
            if j == 0:
                ax.set_ylabel(labels[i]+'\nExcess fraction of sweeps')
            if j == 2:
                ax.set_ylabel('Successful peak (pA)')
    # Match y ranges within each column so that flatter fits remain visible as such.
    for col in axes.T:
        lo = min(ax.get_ylim()[0] for ax in col)
        hi = max(ax.get_ylim()[1] for ax in col)
        for ax in col:
            ax.set_ylim(lo, hi+.10*(hi-lo))
    return fig


def contrast_plot(mice, tests):
    wide = rate_comparisons(mice)
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.2), layout='constrained')
    paired = tests[tests.family == 'paired differences']
    for ax, (_, t) in zip(axes, paired.iterrows()):
        _panel(ax, wide, t.band, t, sw.PURPLE)
        ax.axhline(0, color=sw.GRAY, ls=':', lw=.9)
        ax.set(title=t.band.capitalize(), xlabel='DA slope per EP-only trial')
    axes[0].set_ylabel('Inhibitory event rate difference')
    lo = min(ax.get_ylim()[0] for ax in axes[:3])
    hi = max(ax.get_ylim()[1] for ax in axes[:3])
    for ax in axes[:3]:
        ax.set_ylim(lo, hi+.10*(hi-lo))
    ax = axes[3]
    summary = tests[tests.family == 'omission sensitivity']
    for i, row in enumerate(summary.itertuples()):
        color = sw.TEAL if i == 0 else sw.PURPLE
        ax.plot([row.lo, row.hi], [i, i], color=color, lw=2)
        ax.scatter(row.rho, i, color=color, zorder=3)
        ax.text(1.08, i, f'{row.rho:+.2f}', fontsize=9, va='center')
    ax.axvline(0, color=sw.GRAY, ls=':', lw=.9)
    ax.set(yticks=range(4), yticklabels=['All sites', 'Omit strong', 'Omit intermediate', 'Omit weak'],
           title='Leave one band out', xlim=(-1.05, 1.55), xticks=[-1,-.5,0,.5,1],
           xlabel='ρ with DA slope  ·  95% bootstrap interval')
    ax.invert_yaxis()
    return fig
