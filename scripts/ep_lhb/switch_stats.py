"""Inference for notebook C. Inputs are complete mouse summaries, never site counts."""
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from hotspot_dynamics import exact_rank_p, holm
from analysis import OUT

SEED = 666367


@lru_cache(maxsize=256)
def _rank_test(x, y):
    n = len(x)
    if n < 3 or min(len(set(x)), len(set(y))) < 2:
        return n, np.nan, np.nan, 'undefined', np.nan, np.nan, 0
    a, b = rankdata([x, y], axis=1)
    a -= a.mean()
    b -= b.mean()
    rho = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    rng = np.random.default_rng(SEED)
    if n <= 10:
        p = exact_rank_p(x, y)
        method = 'exact'
    else:
        draw = rng.random((49999, n)).argsort(axis=1)
        p = (1 + np.sum(abs(a[draw] @ b) >= abs(a @ b) - 1e-10)) / 50000
        method = '49999 shuffles'
    idx = rng.integers(0, n, size=(10000, n))
    u, v = rankdata(np.array([x, y])[:, idx], axis=2)
    u -= u.mean(axis=1, keepdims=True)
    v -= v.mean(axis=1, keepdims=True)
    scale = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    valid = scale > 0
    boot = (u * v).sum(axis=1)[valid] / scale[valid]
    lo, hi = np.quantile(boot, [.025, .975])
    return n, rho, p, method, lo, hi, len(boot)


def infer(d, x, y):
    v = d[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    ids = d.loc[v.index, 'animal'] if 'animal' in d else v.index
    if not ids.is_unique:
        raise ValueError('Aggregate to one pair per animal before inference')
    result = _rank_test(tuple(v[x]), tuple(v[y]))
    return dict(zip(['n', 'rho', 'p', 'method', 'lo', 'hi', 'valid_boot'], result))


def label(r):
    if not np.isfinite(r['p']):
        return 'ρ undefined'
    p = '<.001' if r['p'] < .001 else f"{r['p']:.3f}"
    return f"ρ {r['rho']:+.2f}   p {p}"


def adjust(t):
    t = t.copy()
    for _, g in t.dropna(subset=['p']).groupby('family'):
        t.loc[g.index, 'holm'] = holm(g.p)
    return t


def export(conditional, tr, polar, spatial, release, retention, peaks, pairs, quality=None):
    """Define non-overlapping test families for the unique panels outside H1a."""
    rows = []

    def add(family, data, x, y, subset='all'):
        rows.append(dict(family=family, subset=subset, x=x, y=y, **infer(data, x, y)))

    for sign, g in conditional.groupby('positive'):
        for y in ['abs_q', 'abs_charge', 'absolute_contribution']:
            add('H1b', g, 'slope', y, 'positive' if sign else 'negative')
    for y in ['near2', 'repeated']:
        for x in ['slope', 'absolute', 'level', 'n']:
            add('H2 timing', tr, x, y)
    for y in ['near1', 'near3', 'positive_tail', 'negative_tail', 'variance']:
        add('H2 sensitivity', tr, 'absolute' if y.startswith('near') else 'slope', y)
    for y in POLAR:
        add('H2 polarization', polar, 'absolute', y)
    for x, y in pairs:
        add('H2d', peaks, x, y)
    for y in ['d0', 'd1']:
        add('H3', spatial, 'slope', y)
    add('H5b', release.dropna(subset=['positive']), 'slope', 'positive')
    for y in ['out_evoked', 'in_evoked', 'out_mean_peak', 'in_mean_peak']:
        add('H5c', release.dropna(subset=[y]), 'slope', y)
    for y in ['out_rate', 'in_rate', 'detected']:
        add('H5d', retention, 'slope', y)
    if quality is not None:
        for x in ['final_depth', 'n', 'Rs', 'Ibaseline_std']:
            add('H5d quality', quality, x, 'rate')
    tests = adjust(pd.DataFrame(rows))
    tests.to_csv(OUT / 'C_inference.csv', index=False)
    return tests


POLAR = {'mean_abs': 'Mean |SI|', 'tails': 'Fraction |SI| > 0.7',
         'direction': '|Cell mean SI|', 'cancel': 'Cancellation', 'sd': 'Within-cell SI SD'}


def polarization_data(z, da, cell):
    v = z.assign(mean_abs=z.peak_SI.abs(), tails=z.peak_SI.abs() > .7)
    for h in (0, 1):
        a, b = v[f'out{h}'], v[f'in{h}']
        v[f'si{h}'] = (a-b)/(a+b)
    g = v.groupby(cell)
    c = g[['peak_SI', 'mean_abs', 'tails', 'si0', 'si1']].mean()
    c['size'] = g.size()
    c['direction'] = c.peak_SI.abs()
    c['cancel'] = c.mean_abs - c.direction
    c['sd'] = g.peak_SI.std(ddof=0)
    c['sample_sd'] = g.peak_SI.std(ddof=1)
    c['shared'] = (v.si0*v.si1).groupby([v[k] for k in cell]).mean() - c.si0*c.si1
    c['large_sd'] = c.sd.where(c['size'] >= 5)
    m = c.groupby(level='animal').mean().join(da.set_index('animal')[['slope', 'original']])
    m['absolute'] = m.slope.abs()
    m['smoothed'] = m.original.abs()
    m.to_csv(OUT/'C_polarization.csv')
    checks = [
        ('All mice', 'absolute', 'sd', m),
        ('Omit SL456', 'absolute', 'sd', m.drop('SL456', errors='ignore')),
        ('≥5 sites per cell', 'absolute', 'large_sd', m),
        ('Sample SD', 'absolute', 'sample_sd', m),
        ('Split-half covariance', 'absolute', 'shared', m),
        ('15–40 slope', 'smoothed', 'sd', m),
    ]
    tests = pd.DataFrame([dict(check=name, **infer(d, x, y)) for name, x, y, d in checks])
    tests.to_csv(OUT/'C_dispersion_checks.csv', index=False)
    return m, tests


def calibration(n=10, sims=4000, boots=2000, seed=SEED):
    """Simulated rejection rates at alpha = .05 for the permutation test and a bootstrap test.

    Pairs are bivariate normal with the stated correlation. The bootstrap p value is twice
    the smaller share of resampled rho on either side of zero. Resamples in which either
    variable has a single distinct value are dropped.
    """
    rng = np.random.default_rng(seed)

    def rho(x, y):
        a, b = rankdata(x, axis=-1), rankdata(y, axis=-1)
        a -= a.mean(-1, keepdims=True)
        b -= b.mean(-1, keepdims=True)
        scale = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        return np.divide((a * b).sum(-1), scale, out=np.full(scale.shape, np.nan), where=scale > 0)

    base = np.arange(n, dtype=float)
    null = np.abs(rho(base, rng.random((200000, n)).argsort(axis=1).astype(float)))
    rows = []
    for true in [0., .5, .8]:
        x = rng.standard_normal((sims, n))
        y = true * x + np.sqrt(1 - true**2) * rng.standard_normal((sims, n))
        observed = rho(x, y)
        perm = (1 + (null[None, :] >= np.abs(observed)[:, None] - 1e-10).sum(1)) / (len(null) + 1)
        boot_p = np.empty(sims)
        for k in range(sims):
            idx = rng.integers(0, n, (boots, n))
            r = rho(x[k][idx], y[k][idx])
            r = r[np.isfinite(r)]
            boot_p[k] = min(1, 2 * min((r <= 0).mean(), (r >= 0).mean()))
        rows.append(dict(true_correlation=true, permutation=(perm < .05).mean(), bootstrap=(boot_p < .05).mean()))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'C_test_calibration.csv', index=False)
    return table
