"""Pairwise distances and tail fractions for the site-weighted task CDFs in A6d."""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hotspot_dynamics import holm

PAIRS = [('reward','random'), ('punish','random'), ('punish','reward')]
METRICS = ('W1', 'Negative', 'Positive')


def _statistics(x, first, cutoff):
    """Sorted pooled x, one boolean membership row per allocation. Ties span zero width."""
    a = first.sum(axis=1)[:, None]
    b = len(x) - a
    counts = first.cumsum(axis=1)
    gap = counts / a - (np.arange(1, len(x)+1) - counts) / b
    w = (np.abs(gap[:, :-1]) * np.diff(x)).sum(axis=1)
    tails = []
    for mask in (x < -cutoff, x > cutoff):
        hits = first[:, mask].sum(axis=1)
        tails.append(100 * (hits / a[:, 0] - (mask.sum()-hits) / b[:, 0]))
    return np.column_stack([w, *tails])


def compare(sites, cutoff=.05, draws=10000, seed=2026, *, pairs=PAIRS, include_mice=False, tails=True):
    """Keep the pooled site estimator identical under both randomization schemes."""
    if cutoff <= 0 or not np.isfinite(cutoff) or draws < 1:
        raise ValueError('Use a positive cutoff and at least one permutation')
    d = sites[['group','animal','peak_contribution']].dropna().sort_values('peak_contribution')
    if not d.groupby('animal').group.nunique().eq(1).all():
        raise ValueError('A mouse must belong to a single task')
    rng = np.random.default_rng(seed)
    rows, nulls = [], {}
    for left, right in pairs:
        pair = d[d.group.isin([left, right])]
        x = pair.peak_contribution.to_numpy()
        first = pair.group.eq(left).to_numpy()
        if not first.any() or first.all():
            raise ValueError(f'Missing contributions for {left} or {right}')
        observed = _statistics(x, first[None], cutoff)[0]
        samples = {}
        if include_mice:
            ids, mice = pd.factorize(pair.animal)
            k = pair.loc[first, 'animal'].nunique()
            subsets = np.array(list(combinations(range(len(mice)), k)))
            membership = np.zeros((len(subsets), len(mice)), dtype=bool)
            membership[np.arange(len(subsets))[:,None], subsets] = True
            samples['Mice'] = _statistics(x, membership[:, ids], cutoff)
        # Preserve the actual group site counts, drawing without replacement per shuffle.
        batches = []
        for start in range(0, draws, 256):
            shape = (min(draws-start, 256),len(x))
            shuffled = rng.permuted(np.broadcast_to(first, shape), axis=1)
            batches.append(_statistics(x, shuffled, cutoff))
        samples['Hotspots'] = np.vstack(batches)
        for unit, null in samples.items():
            correction = int(unit == 'Hotspots')
            # W1 is nonnegative. Tail differences are tested in both directions.
            extreme = (np.abs(null) >= np.abs(observed)-1e-12).sum(axis=0)
            p = (extreme+correction) / (len(null)+correction)
            for j, metric in enumerate(METRICS if tails else METRICS[:1]):
                nulls[left,right,metric,unit] = null[:,j]
                rows.append(dict(first=left, second=right, metric=metric, shuffle=unit,
                                 cutoff=cutoff, observed=observed[j], p=p[j],
                                 extreme=extreme[j], allocations=len(null)))
    result = pd.DataFrame(rows)
    result['holm'] = result.groupby('shuffle').p.transform(holm)
    return result, nulls



NAMES = dict(random='Random', reward='Reward', punish='Punish', stable='Stable DA',
             down='Decrease DA', up='Increase DA')


def draw_null(ax, row, nulls):
    v = nulls[row.first, row.second, row.metric, 'Hotspots']
    obs = row.observed
    lim = max(abs(obs), np.max(abs(v)), 1e-5)*1.06
    distance = row.metric == 'W1'
    edges = np.linspace(0 if distance else -lim, lim, 48)
    ax.hist(v, bins=edges, weights=np.full(len(v), 100/len(v)), color='#8461ad', alpha=.8)
    ax.axvline(obs, color='#c6561c', lw=2)
    name = f'{NAMES[row.first]} − {NAMES[row.second]}'
    if distance:
        label = f'W₁ = {obs:.4f}'
        name = name.replace(' − ', ' vs ')
    else:
        edge = f'< −{row.cutoff:g}' if row.metric == 'Negative' else f'> +{row.cutoff:g}'
        label = f'Fraction {edge}   ·   {obs:+.1f} pp'
    separator = '   ·   ' if distance else '\n'
    ax.set_title(name + separator + label, fontsize=10)
    ax.set(xlim=(edges[0], edges[-1]), ylim=(0, ax.get_ylim()[1]*1.35))
    ax.locator_params(axis='both', nbins=4)
    ax.tick_params(labelsize=8)
    def fmt(p):
        return '< .001' if p < .001 else f'= {p:.3f}'
    ax.text(.5, .95, f'p {fmt(row.p)}     Holm p {fmt(row.holm)}', ha='center',
            va='top', transform=ax.transAxes, fontsize=9,
            weight='bold' if row.holm < .05 else 'normal',
            bbox=dict(facecolor='white', edgecolor='none', pad=1))


def plot(result, nulls):
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.8), layout='constrained')
    for axs, metric in zip(axes, METRICS[1:]):
        rows = result[(result.metric == metric) & (result.shuffle == 'Hotspots')]
        for ax, row in zip(axs, rows.itertuples()):
            draw_null(ax, row, nulls)
            ax.set_xlabel('Difference (percentage points)')
        axs[0].set_ylabel('Shuffles (%)')
    fig.suptitle('Task tails   ·   purple = shuffled hotspots   ·   orange line = observed')
    return fig
