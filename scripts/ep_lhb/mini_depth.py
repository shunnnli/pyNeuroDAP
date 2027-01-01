"""Search depth, repeated-site extrema and single-event distributions for notebook D."""
from itertools import combinations, product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

from hotspot_dynamics import holm, RANGES
from mini_events import CELL, COLORS, GRAY, INK, NAMES, SEED, SIGNS

DEPTH = 'final_depth'
METRICS = {'min_current_pa': 'Minimum current (pA)',
           'max_current_pa': 'Maximum current (pA)',
           'synaptic_charge_pc': 'Net charge (pC)'}
LABELS = ['Sweep mean', 'Hotspot events', 'Spontaneous']
PURPLE = '#7862ad'


def cell_depth(sites):
    if sites.groupby(CELL)[DEPTH].nunique().ne(1).any():
        raise ValueError('Depth comparisons require one final depth per cell')
    return sites.groupby(CELL+[DEPTH], as_index=False)[list(METRICS)].median()


def mouse_fits(cells, metric):
    """One fit per mouse across its cell medians. Drop mice with only one depth."""
    rows = []
    for animal, g in cells.dropna(subset=[metric]).groupby('animal'):
        if g[DEPTH].nunique() < 2:
            continue
        slope, intercept = np.polyfit(g[DEPTH], g[metric], 1)
        rows.append(dict(animal=animal, metric=metric, slope=slope, intercept=intercept,
                         cells=len(g)))
    return pd.DataFrame(rows)


def depth_tests(cells):
    fits = pd.concat([mouse_fits(cells, k) for k in METRICS], ignore_index=True)
    rows = []
    for metric, g in fits.groupby('metric', sort=False):
        slopes = g.slope.to_numpy()
        signs = np.array(list(product([-1., 1.], repeat=len(slopes))))
        null = np.abs(signs @ slopes / len(slopes))
        rows.append(dict(metric=metric, n_mice=len(slopes), n_cells=g.cells.sum(),
                         slope=slopes.mean(), sem=g.slope.sem(),
                         p=np.mean(null >= abs(slopes.mean())-1e-12)))
    tests = pd.DataFrame(rows)
    tests['holm'] = holm(tests.p)
    return fits, tests


def original_depth_pairs(sites):
    """Retain the original site-level rank comparisons as descriptive checks."""
    rows = []
    for metric in METRICS:
        for a, b in combinations(sorted(sites[DEPTH].unique()), 2):
            x, y = [sites.loc[sites[DEPTH] == v, metric].dropna() for v in (a, b)]
            rows.append(dict(metric=metric, a=a, b=b, sites_a=len(x), sites_b=len(y),
                             p_sites=mannwhitneyu(x, y, alternative="two-sided").pvalue))
    return pd.DataFrame(rows)


def depth_figure(sites, cells, fits, tests):
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7), layout='constrained')
    depths = np.sort(sites[DEPTH].unique())
    grid = np.linspace(depths.min(), depths.max(), 80)
    ticklabels = [f'{v}\n{sum(cells[DEPTH]==v)} cells\n{sum(sites[DEPTH]==v)} sites' for v in depths]
    offsets = np.random.default_rng(SEED).uniform(-.12, .12, len(cells))
    for ax, (metric, label), color in zip(axes, METRICS.items(), [*COLORS.values(), PURPLE]):
        f = fits[fits.metric == metric]
        test = tests[tests.metric == metric].iloc[0]
        included = cells.animal.isin(f.animal)
        predictions = f.intercept.to_numpy()[:,None] + f.slope.to_numpy()[:,None]*grid
        mean = predictions.mean(0)
        sem = predictions.std(0, ddof=1)/np.sqrt(len(f))
        ax.axhline(0, color=GRAY, lw=.8, ls=':')
        ax.fill_between(grid, mean-sem, mean+sem, color=color, alpha=.19, lw=0)
        ax.plot(grid, mean, color=color, lw=2)
        for keep, fill in [(included, color), (~included, 'none')]:
            ax.scatter((cells[DEPTH]+offsets)[keep], cells.loc[keep, metric], facecolor=fill,
                       edgecolor=color, lw=1.1, s=32, alpha=.8)
        ax.set(xticks=depths, xticklabels=ticklabels, xlabel='Final search depth',
               ylabel=label, title=f'{label}   ·   slope {test.slope:+.3g}\n'
               f'p = {test.p:.3f}   ·   Holm p = {test.holm:.3f}')
        ax.tick_params(axis='x', labelsize=8)
        if test.holm < .05:
            ax.set_facecolor('#e3f4ed')
    return fig


def paired_source(info):
    """Same complete cases and cell-level signed-rank contrasts as the original figure."""
    blocks, tests = [], []
    for sign, suffix in zip(SIGNS, ('min', 'max')):
        columns = [f'{prefix}{suffix}_pa' for prefix in ('hotspot_', 'hotspot_mini_', 'mini_')]
        d = info[CELL+columns].dropna().rename(columns=dict(zip(columns, LABELS)))
        blocks.append(d.assign(polarity=sign))
        for i, j in combinations(LABELS, 2):
            delta = d[i] - d[j]
            p = 1. if np.allclose(delta, 0) else wilcoxon(delta).pvalue
            tests.append(dict(polarity=sign, left=i, right=j, cells=len(d), p_cells=p))
    return pd.concat(blocks, ignore_index=True), pd.DataFrame(tests)


def paired_figure(pairs, stats):
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 5.2), layout='constrained')
    for ax, sign in zip(axes, SIGNS):
        d = pairs[pairs.polarity == sign]
        values = d[LABELS].to_numpy()
        x = np.arange(3)
        ax.plot(x, values.T, color=GRAY, alpha=.24, lw=.8)
        ax.bar(x, values.mean(0), color=[PURPLE, COLORS[sign], GRAY], width=.55, alpha=.33)
        for i, color in enumerate((PURPLE, COLORS[sign], GRAY)):
            ax.scatter(np.full(len(d), i), values[:, i], color=color, s=15, alpha=.6)
        ax.axhline(0, color=INK, lw=.8)
        ax.set(xticks=x, xticklabels=LABELS, ylabel='Cell median (pA)',
               title=f'{NAMES[sign]}   ·   {len(d)} paired cells')
        ax.set_yscale('symlog', linthresh=5)
        ticks = [0, 2, 5, 10, 20, 50, 100] if sign == 'negative' else [0, 2, 5, 10, 20, 50]
        ax.set_yticks(np.array(ticks)*(-1 if sign=='negative' else 1))
        ax.yaxis.set_major_formatter('{x:g}')
        ax.set_xlim(-.45, 2.45)
        p = stats[stats.polarity == sign].p_cells.max()
        ax.set_xlabel(f'All three paired comparisons   ·   cell p ≤ {p:.3g}')
    return fig


def band_weights(sites, ranges=RANGES):
    """Fractional band membership by within-cell rank of I + E on retained sweeps.

    Ranks and scores use the same sweeps. Both parities carry the same weights, so callers that
    merge on sweep parity keep working.
    """
    rows = []
    for train in (0, 1):
        values = sites['total_peak']
        if not np.isfinite(values).all():
            raise ValueError('Missing I + E')
        w = sites[CELL+['spot_idx']].copy()
        w['parity'] = 1-train
        by_cell = w.assign(value=values).groupby(CELL).value
        size = by_cell.transform('size')
        # Split any tied rank interval evenly, including fractional edge sites.
        low = (by_cell.rank(method='min')-1)/size
        high = by_cell.rank(method='max')/size
        for name, (a, b) in ranges.items():
            w[name] = (high.clip(a,b)-low.clip(a,b))/(high-low)
        rows.append(w)
    return pd.concat(rows, ignore_index=True)


# Exactly 2 pA per interior bin. Fold the high tail into the terminal bar.
EDGES = np.arange(-2, 54, 2)


def hist(v, weight=None):
    h = np.histogram(np.clip(v, EDGES[0], EDGES[-1]), EDGES, weights=weight)[0]
    if h.sum() <= 0:
        raise ValueError('No observations in this histogram')
    return h/h.sum()


def distribution_cells(sites, src, windows):
    """Same-cell baselines for each comparison, with one normalized histogram per cell."""
    records = []
    def add(key, sign, label, values, baseline, weights=None):
        direction = -1 if sign == 'negative' else 1
        h = hist(direction*np.asarray(values), weights)
        b = hist(direction*np.asarray(baseline))
        records.append(dict(zip(CELL, key), polarity=sign, panel=label, hotspot=h,
                            event_values=direction*np.asarray(values) if label in DETECTORS else None,
                            base_values=direction*np.asarray(baseline) if label in DETECTORS else None,
                            reference=b, hotspot_n=len(values) if weights is None else weights.sum(),
                            reference_n=len(baseline)))
    events = {name: g.groupby(CELL+['polarity'])['amplitude_pa'].apply(np.asarray).to_dict()
              for name, g in src.items() if name in ('baseline','response')}
    selected = windows[windows.kind=='hotspot'].copy()
    selected['parity'] = selected.sweep % 2
    keyed = selected.merge(band_weights(sites), on=CELL+['spot_idx','parity'],
                           how='left', validate='many_to_one')
    if keyed[list(RANGES)].isna().any().any():
        raise ValueError('Missing repeat assignment')
    by_cell = dict(list(keyed.groupby(CELL)))
    controls = dict(list(windows[windows.kind=='baseline'].groupby(CELL)))
    for key, g in sites.groupby(CELL):
        for sign in SIGNS:
            ident = key + (sign,)
            if ident in events['response'] and ident in events['baseline']:
                base = events['baseline'][ident]
                add(key, sign, 'Source detector', events['response'][ident], base)
            d = by_cell[key].dropna(subset=[sign])
            base = controls[key][sign].dropna()
            if len(d)<5 or len(base)<20:
                continue
            add(key, sign, 'Matched detector', d[sign], base)
            add(key, sign, f"Depth {g[DEPTH].iloc[0]}", d[sign], base)
            if (d[list(RANGES)].sum() > 0).all():
                for band in RANGES:
                    add(key, sign, band.title(), d[sign], base, d[band].values)
    return pd.DataFrame(records)


def mean_histograms(records):
    """Compute overlap on the displayed mouse-balanced distributions."""
    frames = []
    for (sign, label), g in records.groupby(['polarity','panel']):
        def average(name):
            cells = pd.DataFrame(np.stack(g[name]), index=g.animal)
            return cells.groupby(level=0).mean().mean().to_numpy()
        h, b = average('hotspot'), average('reference')
        frames.append(pd.DataFrame(dict(polarity=sign, panel=label, cells=len(g),
                                       mice=g.animal.nunique(), lower=EDGES[:-1],
                                       hotspot_n=g.hotspot_n.sum(), reference_n=g.reference_n.sum(),
                                       hotspot=h, reference=b, overlap=np.minimum(h,b).sum())))
    return pd.concat(frames, ignore_index=True)



DETECTORS = ('Source detector', 'Matched detector')


def paired_cdf_test(g):
    """Mouse-paired Cramér–von Mises statistic, integrated over balanced pooled mass."""
    grid = np.unique(np.concatenate([*g.event_values, *g.base_values]))
    differences, mass = [], np.zeros(len(grid))
    for _, block in g.groupby('animal'):
        def mean_mass(column):
            result = np.zeros(len(grid))
            for row in block.itertuples():
                values = getattr(row, column)
                weight = (getattr(row, 'event_weights', 1 / len(values))
                          if column == 'event_values' else 1 / len(values))
                np.add.at(result, np.searchsorted(grid, values), weight)
            return result / len(block)
        h, b = mean_mass('event_values'), mean_mass('base_values')
        differences.append(np.cumsum(h-b))
        mass += (h+b)/2
    n = len(differences)
    # A simultaneous reversal leaves the statistic unchanged. Fix the first sign.
    signs = np.array([(1., *rest) for rest in product((-1., 1.), repeat=n-1)])
    curves = np.stack(differences)
    gram = (curves * (mass/n)) @ curves.T
    null = ((signs @ gram)*signs).sum(axis=1)/n**2
    return dict(mice=n, cells=len(g), statistic=null[-1],
                p=np.mean(null >= null[-1]-1e-14))


def detector_tests(records):
    groups = records[records.panel.isin(DETECTORS)].groupby(['polarity', 'panel'])
    tests = pd.DataFrame([dict(polarity=sign, panel=label, **paired_cdf_test(g))
                          for (sign, label), g in groups])
    tests['holm'] = holm(tests.p)
    return tests


def hist_figure(summary, panels, tests=None):
    if tests is None:
        fig, axes = plt.subplots(2, len(panels), figsize=(4.35*len(panels), 6.6),
                                 layout='constrained', sharey='row', squeeze=False)
    else:
        fig, row = plt.subplots(1, 2*len(panels), figsize=(16.8, 3.95),
                                layout='constrained', sharey=True)
        axes = row.reshape(2, len(panels))
    for row, sign in zip(axes, SIGNS):
        for ax, label in zip(row, panels):
            g = summary[(summary.polarity==sign) & (summary.panel==label)].sort_values('lower')
            if g.empty:
                ax.set_title(label+'   ·   no eligible cells')
                continue
            r = g.iloc[0]
            for name, tone, desc in [('reference', GRAY, 'Spontaneous'),
                                     ('hotspot', COLORS[sign], NAMES[sign]+' hotspot')]:
                ax.stairs(100*g[name].values, EDGES, color=tone, fill=True, alpha=.28)
                ax.stairs(100*g[name].values, EDGES, color=tone, lw=1.5, label=desc)
            ax.set(xlim=(-2,52), xticks=[0,10,20,30,40,51], xticklabels=[0,10,20,30,40,'50+'],
                   xlabel=NAMES[sign]+' amplitude (pA)',
                   title=f'{label}   ·   overlap {r.overlap:.0%}\n{r.cells} cells   ·   {r.mice} mice')
            if tests is not None:
                test = tests[(tests.polarity == sign) & (tests.panel == label)].iloc[0]
                ax.set_title(f'{NAMES[sign]} · {label}\n'
                             f'{r.cells} cells · {r.mice} mice · {r.overlap:.0%} overlap\n'
                             f'p = {test.p:.3g}   ·   Holm p = {test.holm:.3g}', fontsize=10)
                if test.holm < .05:
                    ax.set_facecolor('#e3f4ed')
            if ax is row[0] and (tests is None or sign == SIGNS[0]):
                ax.set_ylabel('Fraction per bin (%)')
            ax.legend(frameon=False, fontsize=8, loc='upper right')
            ax.margins(y=.13)
    return fig
