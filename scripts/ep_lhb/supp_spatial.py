"""Supp 22 (dmdSpatial): spatial organisation of hotspots, on the retained-sweep site table.

A  Observed and shuffled polarity map of one cell          `switching.spatial_example` (notebook C H3b)
B  Local sign agreement across mice                        `switching.local_summary`   (notebook C H3c)
C  The same for close pairs of one strength band           `agreement("sign")`
D–F  A–C with every hotspot labelled strong, intermediate or weak (thirds of the I + E rank within
   the map) instead of inhibitory or excitatory
G  Absolute contribution, and where hotspots of each       port of Shun_dmd_analysis cell c80ebc5b,
   strength lie, against distance from the cell            with a within-map shuffle as chance
H  Share of drive across strength                          `trajectory_tests.drive_panel` (notebook B)
I  Formulas of the metrics of J
J  Concentration by task                                   port of Shun_dmd_analysis cell 9852e406
K  Share of hotspots whose sign differs from the net sign  `opposite()`, with the signs shuffled among the
   of their cell, for all hotspots and per strength third  hotspots of a cell as chance

Coordinates follow Shun_dmd_analysis cell 99a0129d: tile centres in DMD pixels, patched cell at
(326, 260). Strength is the within-map rank of I + E. The mouse is the unit throughout.

The artboard carries no numbers: sample sizes, tests, exact p values, thresholds and definitions are
the rows of `notes()`, which `export()` writes beside the figure as supp22_notes.pdf and .csv.

`python scripts/ep_lhb/supp_spatial.py` writes Results/ep_lhb/supp/supp22*.pdf and supp22.png.
"""

import io
import sys
from contextlib import contextmanager, redirect_stdout
from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from scipy.spatial.distance import pdist, squareform
from scipy.stats import mannwhitneyu, rankdata, wilcoxon

import organization as org
import retained
import sites as dm
import supp_style as ss
import switching as sw
import trajectory_tests as tt
from dmd_source import OUT
from hotspot_dynamics import holm
from sites import CELL, LEVEL

if str(ss.ROOT) not in sys.path:
    sys.path.insert(0, str(ss.ROOT))
with mpl.rc_context():  # importing the lab package applies a seaborn theme: keep the caller's settings
    from pyNeuroDAP.plots import plotScatterBar

TASKS = ["random", "reward", "punish"]
TABLES = ss.OUT / "tables"   # tables rewritten by the reused notebook functions land here
OBSERVED = ss.INK


@contextmanager
def _reused():
    """Call a notebook function without its prints, its figure or a rewrite of the notebook's exports."""
    TABLES.mkdir(parents=True, exist_ok=True)
    modules = [sw, tt, org]
    before = [m.OUT for m in modules]
    opened = set(plt.get_fignums())
    try:
        for m in modules:
            m.OUT = TABLES
        with redirect_stdout(io.StringIO()):
            yield
    finally:
        for m, out in zip(modules, before):
            m.OUT = out
        for number in set(plt.get_fignums()) - opened:
            plt.close(number)


@lru_cache(maxsize=None)
def context():
    """Site tables exactly as the first code cell of notebooks B and C builds them."""
    from trials import patch_da
    s = retained.sites()
    da, traces = patch_da(return_traces=True)
    paired = dm.mice(dm.summarize(s)).merge(da, on="animal", validate="1:1")
    sites, _, _ = dm.strength_profiles(s, sign="hotspot_sign")
    labels = org.compare({mouse: traces[mouse] for mouse in paired.animal})
    with _reused():
        peak_sites, _, _ = org.organization(tt.dmd_sample(sites, labels), paired)
    return dict(s=s, sites=sites, labels=labels, peak_sites=peak_sites)


# ----------------------------------------------------------------------------- A–C numbers

def _tiles(g):
    """Tile-centre coordinates in tile widths, as `switching` computes them."""
    return np.array([((g[f"spot_{k}1_px"] + g[f"spot_{k}2_px"]) / 2) /
                     (g[f"spot_{k}2_px"] - g[f"spot_{k}1_px"] + 1).median() for k in "xy"]).T


@lru_cache(maxsize=None)
def example():
    """`switching.spatial_example`: its cell, its seed, its first shuffle and its 999 shuffles.

    The function returns only a figure, so the same draws are repeated here and checked against
    the points, the observed line and the histogram of that figure.
    """
    z = context()["peak_sites"]
    key, g = max(z[z.trajectory != "random"].groupby(LEVEL), key=lambda pair: len(pair[1]))
    xy = _tiles(g)
    rng = np.random.default_rng(sw.SEED)
    sign = g.q.values > 0
    shuffled = rng.permutation(sign)
    i, j = np.triu_indices(len(g), 1)
    use = pdist(xy) <= 1.51

    def score(a):
        return (a[i[use]] == a[j[use]]).mean()

    null = np.array([score(rng.permutation(sign)) for _ in range(999)])
    with _reused():
        fig = sw.spatial_example(z)
        drawn = [np.asarray(c.get_offsets()) for ax in fig.axes[:2] for c in ax.collections]
        line = fig.axes[2].lines[0].get_xdata()[0]
        heights = [p.get_height() for p in fig.axes[2].patches]
    for got, mask in zip(drawn, [sign, ~sign, shuffled, ~shuffled]):
        np.testing.assert_allclose(got, xy[mask])
    np.testing.assert_allclose(line, score(sign))
    np.testing.assert_array_equal(heights, np.histogram(null, bins=18)[0])
    return dict(key=key, xy=xy, sign=sign, shuffled=shuffled, pairs=int(use.sum()), observed=score(sign),
                shown=score(shuffled), null=null, p=(1 + (null >= score(sign)).sum()) / (len(null) + 1),
                group=g.group.iloc[0])


@lru_cache(maxsize=None)
def local():
    """`switching.local_summary` on notebook C's shuffle table: per-mouse rows, null and p."""
    table = pd.read_csv(OUT / "C_local_shuffles.csv", index_col=0)
    with _reused():
        fig, out = sw.local_summary(table)
        title = fig.axes[1].get_title() or fig.axes[1].get_title(loc="left")  # notebooks set titles left
    m = table.drop(columns="pairs").loc[out.index]
    null = m.drop(columns=["observed", "expected"]).to_numpy()
    excess = 100 * (m.observed - m.expected).to_numpy()
    draws = 100 * (null.mean(0) - m.expected.mean())
    p = (1 + (np.abs(draws) >= abs(excess.mean()) - 1e-8).sum()) / (len(draws) + 1)
    assert f"shuffle p = {p:.3f}" in title and title.startswith(f"{len(m)} mice")
    np.testing.assert_allclose(out.excess_pp, excess)
    ci = np.quantile(np.random.default_rng(sw.SEED).choice(excess, (10000, len(m))).mean(1), [.025, .975])
    return dict(mice=len(m), left_out=sorted(set(table.index) - set(m.index)), pairs=table.pairs,
                observed=100 * m.observed.mean(), expected=100 * m.expected.mean(), excess=excess.mean(),
                draws=draws, p=p, ci=ci, table=out)


LOCAL_BANDS = {"weak": (0, .2), "intermediate": (.4, .6), "strong": (.8, 1.)}  # I + E rank within the map
LOCAL_DRAWS, LOCAL_RADIUS, LOCAL_MIN_PAIRS = 999, 1.51, 5


KINDS = {"sign": ("inhibitory", "excitatory"), "strength": ("strong", "intermediate", "weak")}   # labels of a hotspot
THIRDS = {"weak": (0, 1 / 3), "intermediate": (1 / 3, 2 / 3), "strong": (2 / 3, 1.)}   # I + E rank within the map
BANDS_OF = {"sign": LOCAL_BANDS, "strength": THIRDS}   # bands of C and of F


def _labels(g, kind):
    """Label per hotspot of a map: its sign (+1 / −1), or its third of the I + E rank (0 weak, 1, 2 strong)."""
    if kind == "sign":
        return np.sign(g.q.values)
    rank = np.argsort(np.argsort(g.total_peak.values, kind="stable"), kind="stable")
    return np.minimum(3 * rank // len(g), 2)


@lru_cache(maxsize=None)
def agreement(kind="sign"):
    """The statistic of `local()` for a label of the hotspots, for all close pairs and per strength band.

    Same construction as `switching.spatial` and `switching.local_summary`: maps with at least 4
    hotspots, close pairs at most 1.5 tile widths apart, chance = share of like-labelled pairs among all
    pairs of the map, shuffles permute the labels over all hotspots of the map, maps averaged within
    cell, cells within mouse, mice with fewer than 5 pairs left out, two-sided p on the mean across
    mice. A pair counts for a band when at least one of its two hotspots lies in it. The label is the
    sign ("sign"; bands of 20% of the I + E rank) or the third of the I + E rank ("strength"; the bands
    are the thirds themselves); both kinds use the same permutations. For the strength label within
    a band, label and band move together in a shuffle (see the loop). For
    the sign, "all" repeats `local()` with new shuffles; its observed and chance values must equal
    notebook C's table.
    """
    z = context()["peak_sites"]
    rng = np.random.default_rng(sw.SEED)
    bands = BANDS_OF[kind]
    rows = {band: [] for band in ["all", *bands]}
    for key, g in z.groupby(LEVEL):
        n = len(g)
        if n < 4:
            continue
        xy = np.array([((g[f"spot_{k}1_px"] + g[f"spot_{k}2_px"]) / 2)
                       / (g[f"spot_{k}2_px"] - g[f"spot_{k}1_px"] + 1).median() for k in ["x", "y"]]).T
        i, j = np.triu_indices(n, 1)
        close = pdist(xy) <= LOCAL_RADIUS
        signs = _labels(g, kind)
        expected = np.mean(signs[i] == signs[j])
        rank = np.argsort(np.argsort(g.total_peak.values, kind="stable"), kind="stable") / n
        order = rng.random((LOCAL_DRAWS, n)).argsort(axis=1)
        shuffled = signs[order]
        ci, cj = i[close], j[close]
        for band in rows:
            inside = np.ones(n, bool) if band == "all" else (rank >= bands[band][0]) & (rank < bands[band][1])
            sel = np.flatnonzero(close & (inside[i] | inside[j]))
            if not len(sel):
                continue
            left, right = i[sel], j[sel]
            if kind == "strength" and band != "all":
                # The band is a function of the label, so a hotspot keeps its band when it is moved: the
                # pairs of the band are found again in every shuffle, and chance is their mean agreement.
                moved = inside[order]
                counted = moved[:, ci] | moved[:, cj]
                agree = (shuffled[:, ci] == shuffled[:, cj]) & counted
                null = np.divide(agree.sum(1), counted.sum(1), out=np.full(LOCAL_DRAWS, np.nan), where=counted.sum(1) > 0)
                null = np.where(np.isfinite(null), null, np.nanmean(null))
                rows[band].append([*key, len(sel), np.mean(signs[left] == signs[right]), null.mean(), *null])
                continue
            rows[band].append([*key, len(sel), np.mean(signs[left] == signs[right]), expected,
                               *(shuffled[:, left] == shuffled[:, right]).mean(1)])
    out = {}
    columns = ["observed", "expected", *range(LOCAL_DRAWS)]
    for band, records in rows.items():
        table = pd.DataFrame(records, columns=LEVEL + ["pairs", *columns])
        m = sw.mouse_average(table, columns)
        pairs = table.groupby("animal").pairs.sum()
        m = m[pairs.loc[m.index] >= LOCAL_MIN_PAIRS]
        null = m[list(range(LOCAL_DRAWS))].to_numpy()
        excess = 100 * (m.observed - m.expected)
        draws = 100 * (null.mean(0) - m.expected.mean())
        out[band] = dict(mice=len(m), pairs=int(pairs.loc[m.index].sum()), left_out=sorted(set(pairs.index) - set(m.index)),
                         observed=100 * m.observed.mean(), expected=100 * m.expected.mean(), excess=excess.mean(),
                         sem=excess.sem(), draws=draws, per_mouse=excess,
                         p=(1 + (np.abs(draws) >= abs(excess.mean()) - 1e-8).sum()) / (len(draws) + 1), table=m)
    if kind == "sign":
        reference = pd.read_csv(OUT / "C_local_shuffles.csv", index_col=0).loc[out["all"]["table"].index]
        np.testing.assert_allclose(out["all"]["table"][["observed", "expected"]], reference[["observed", "expected"]])
        assert out["all"]["mice"] == local()["mice"]
    out["holm"] = dict(zip(bands, holm([out[band]["p"] for band in bands])))
    return out


def local_bands():
    return agreement("sign")


@lru_cache(maxsize=None)
def example_strength():
    """The map of `example()` with the strength label: same seed, so the same permutations."""
    e = example()
    z = context()["peak_sites"]
    g = z[(z[LEVEL] == pd.Series(e["key"], index=LEVEL)).all(axis=1)]
    label = _labels(g, "strength")
    rng = np.random.default_rng(sw.SEED)
    shuffled = rng.permutation(label)
    i, j = np.triu_indices(len(g), 1)
    use = pdist(e["xy"]) <= 1.51
    score = lambda a: (a[i[use]] == a[j[use]]).mean()
    null = np.array([score(rng.permutation(label)) for _ in range(999)])
    return dict(key=e["key"], xy=e["xy"], sign=label, shuffled=shuffled, pairs=int(use.sum()), observed=score(label),
                shown=score(shuffled), null=null, p=(1 + (null >= score(label)).sum()) / (len(null) + 1), group=e["group"])


@lru_cache(maxsize=None)
def sign_vs_strength():
    """Per-mouse excess of like-labelled close pairs for the two labels, paired within mouse."""
    a, b = agreement("sign")["all"]["per_mouse"], agreement("strength")["all"]["per_mouse"]
    both = pd.concat({"sign": a, "strength": b}, axis=1).dropna()
    return dict(table=both, p=float(wilcoxon(both.sign, both.strength).pvalue))


@lru_cache(maxsize=None)
def neighbours():
    """`switching.neighbor_strength`: observed and chance per mouse and strength decile."""
    with _reused():
        _, m = sw.neighbor_strength(context()["peak_sites"])
    deciles = np.arange(1, 11)
    wide = {k: 100 * m[k].unstack().reindex(columns=deciles) for k in ["observed", "chance", "excess"]}
    # Observed against chance, paired within mouse: Wilcoxon signed-rank on observed minus chance.
    from scipy.stats import wilcoxon
    from hotspot_dynamics import holm
    p = np.array([wilcoxon(wide["excess"][d].dropna()).pvalue for d in deciles])
    overall = wide["excess"].mean(1)
    return dict(deciles=deciles, percent=10 * deciles - 5, mice=wide["observed"].notna().sum(),
                n=len(wide["observed"]), p=p, holm=np.asarray(holm(p)),
                overall=dict(n=len(overall), mean=overall.mean(), sem=overall.sem(), p=wilcoxon(overall).pvalue),
                **{k: (v.mean(), v.sem()) for k, v in wide.items()}, wide=wide)


# ----------------------------------------------------------------------------- shared coordinates
# Shun_dmd_analysis cell 99a0129d.

CELL_PX = (326., 260.)    # Options.cellLocation, identical for every cell of the dataset
MAP_KEYS = ["group", *LEVEL]


def located(frame):
    """Tile centre and distance from the patched cell, in DMD pixels."""
    d = frame.copy()
    d["x"] = .5 * (d.spot_x1_px + d.spot_x2_px)
    d["y"] = .5 * (d.spot_y1_px + d.spot_y2_px)
    d["distance"] = np.hypot(d.x - CELL_PX[0], d.y - CELL_PX[1])
    # Tiles without a stored pixel box are dropped, as in the source (4 tested tiles, no hotspot).
    return d[np.isfinite(d[["x", "y"]]).all(axis=1)]


def search_key(values):
    animal, folder, cell, search, depth = values
    return str(animal), str(folder), int(cell), int(search), int(depth)


# ----------------------------------------------------------------------------- D numbers
# Port of Shun_dmd_analysis cell c80ebc5b (binned_profile and the per-map Spearman rho), with the
# hotspot values shuffled among the hotspot positions of each map as chance.

DISTANCE_BINS = 8
MIN_SPOTS_PER_BIN = 8     # per task; a thinner bin is not drawn
MIN_SPOTS_FOR_RHO = 6     # a map needs this many hotspots for its own correlation
SHUFFLES = 1000
MIN_BAND_HOTSPOTS = 5     # a map needs this many hotspots for its strength bands
DGROUPS = TASKS           # columns of D
DA_COLOR = ss.TASK
MEASURES = {"absolute": ("abs_contribution", 100., "absolute\ncontribution (%)"),
            "total": ("total_peak", 1., "I + E (pA)")}


def _occurrence(s, maps, which, order):
    """Where the hotspots of each strength band lie along the distance from the patched cell.

    Per task and band: the share of the hotspots of a distance bin that belong to the band, per mouse
    (hotspots of a mouse pooled), against the share expected when strength is unrelated to position
    (each hotspot carries the band share of its own map). Test: mean distance of the band's hotspots
    minus the mean distance of all hotspots of the map, maps within mouse, then mice, against the same
    statistic with the strengths shuffled among the hotspot positions of each map (`order`).
    """
    dist = s.distance.to_numpy()
    total = s.total_peak.to_numpy()
    rank = np.full(len(s), np.nan)
    for rows in maps:
        if len(rows) >= MIN_BAND_HOTSPOTS:
            rank[rows] = np.argsort(np.argsort(total[rows], kind="stable"), kind="stable") / len(rows)
    out = {}
    for task in DGROUPS:
        g = s[(s.split == task) & np.isfinite(rank)]
        drawn = [b for b in range(DISTANCE_BINS)
                 if (which[g.index] == b).sum() >= MIN_SPOTS_PER_BIN and g.animal[which[g.index] == b].nunique() >= 2]
        task_maps = [rows for rows in maps if s.split[rows[0]] == task and len(rows) >= MIN_BAND_HOTSPOTS]
        result = dict(bins=np.array(drawn), sites=len(g), mice=g.animal.nunique(), maps=len(task_maps),
                      counts=np.bincount(which[g.index], minlength=DISTANCE_BINS)[:DISTANCE_BINS])
        p_values = []
        for band, (lo, hi) in LOCAL_BANDS.items():
            inside = (rank >= lo) & (rank < hi)
            expected = np.zeros(len(s))
            for rows in task_maps:
                expected[rows] = inside[rows].mean()
            mean, sem, chance = [], [], []
            for b in drawn:
                rows = g[which[g.index] == b]
                share = pd.Series({a: 100 * inside[m.index].mean() for a, m in rows.groupby("animal")})
                mean.append(share.mean())
                sem.append(share.sem())
                chance.append(100 * np.mean([expected[m.index].mean() for _, m in rows.groupby("animal")]))
            shift, null, mice = [], [], []
            for rows in task_maps:
                member = inside[rows]
                if not member.any():
                    continue
                d = dist[rows]
                shift.append(d[member].mean() - d.mean())
                null.append(inside[order[:, rows]] @ d / member.sum() - d.mean())
                mice.append(s.animal[rows[0]])
            shift = pd.Series(shift, index=mice).groupby(level=0).mean()
            sims = pd.DataFrame(np.array(null), index=mice).groupby(level=0).mean().mean().to_numpy()
            p = (1 + (np.abs(sims - sims.mean()) >= abs(shift.mean() - sims.mean()) - 1e-10).sum()) / (len(sims) + 1)
            p_values.append(p)
            result[band] = dict(mean=np.array(mean), sem=np.array(sem), chance=np.array(chance), n=int(inside[g.index].sum()),
                                shift=shift.mean(), shift_sem=shift.sem(), shift_mice=len(shift), null_mean=sims.mean(), p=p)
        for band, q in zip(LOCAL_BANDS, holm(p_values)):
            result[band]["holm"] = q
        out[task] = result
    return out


def _rank_correlation(x, y):
    """Pearson correlation of ranks. `y` may hold one row per shuffle."""
    x = x - x.mean()
    y = y - y.mean(-1, keepdims=True)
    den = np.sqrt((x @ x) * (y * y).sum(-1))
    return np.divide(y @ x, den, out=np.full(np.shape(den), np.nan), where=den > 0)


@lru_cache(maxsize=None)
def distance():
    s = located(retained.sites()).reset_index(drop=True)
    s["abs_contribution"] = s.peak_contribution.abs()
    s["split"] = s.group
    old = located(pd.read_csv(OUT / "hotspot_metrics_df.csv"))
    edges = np.linspace(0., s.distance.max() * 1.001, DISTANCE_BINS + 1)
    # The farthest hotspot survives the retained-sweep rule, so these are the source's own bins.
    assert s.distance.max() == old.distance.max()
    centres = .5 * (edges[:-1] + edges[1:])
    which = np.digitize(s.distance.to_numpy(), edges) - 1
    maps = [g.index.to_numpy() for _, g in s.groupby(LEVEL)]
    rng = np.random.default_rng(sw.SEED)
    # One set of within-map permutations serves both measures, so they stay paired.
    order = np.tile(np.arange(len(s)), (SHUFFLES, 1))
    for rows in maps:
        order[:, rows] = rows[rng.random((SHUFFLES, len(rows))).argsort(1)]
    out = {"edges": edges, "centres": centres, "n": dict(sites=len(s), maps=len(maps), mice=s.animal.nunique())}
    for name, (column, scale, _) in MEASURES.items():
        v = s[column].to_numpy() * scale
        draws = v[order]
        map_mean = s.groupby(LEVEL)[column].transform("mean").to_numpy() * scale
        result = {}
        for task in DGROUPS:
            g = s[s.split == task]
            # Animal-balanced profile as a linear map of the site values: sites within a cell,
            # cells within a mouse. Rows are (bin, mouse).
            weights, bins, counts = [], [], np.zeros(DISTANCE_BINS, int)
            for b in range(DISTANCE_BINS):
                rows = g[which[g.index] == b]
                counts[b] = len(rows)
                if len(rows) < MIN_SPOTS_PER_BIN or rows.animal.nunique() < 2:
                    continue
                for _, mouse in rows.groupby("animal"):
                    w = np.zeros(len(s))
                    cells = mouse.groupby(CELL)
                    for _, cell in cells:
                        w[cell.index] = 1 / len(cell) / cells.ngroups
                    weights.append(w)
                    bins.append(b)
            weights, bins = np.array(weights), np.array(bins)
            drawn = np.unique(bins)

            def profile(per_mouse):
                """Mean and SEM across the mice of each drawn bin."""
                return (np.array([per_mouse[bins == b].mean() for b in drawn]),
                        np.array([per_mouse[bins == b].std(ddof=1) / np.sqrt((bins == b).sum()) for b in drawn]))

            mean, sem = profile(weights @ v)
            # Chance of a mouse in a bin: its value averaged over the shuffles.
            chance, chance_sem = profile((draws @ weights.T).mean(0))
            # A shuffled site is expected to carry the mean of its map; this is the limit of `chance`.
            analytic = profile(weights @ map_mean)[0]
            # Distance dependence: Spearman rho inside each map, maps within a mouse, then mice.
            rho, null, mice = [], [], []
            for rows in maps:
                if s.split[rows[0]] != task or len(rows) < MIN_SPOTS_FOR_RHO:
                    continue
                x = rankdata(s.distance.to_numpy()[rows])
                rho.append(_rank_correlation(x, rankdata(v[rows])))
                null.append(_rank_correlation(x, rankdata(draws[:, rows], axis=1)))
                mice.append(s.animal[rows[0]])
            rho = pd.Series(np.asarray(rho, float), index=mice)
            null = pd.DataFrame(np.array(null), index=mice)
            observed = rho.groupby(level=0).mean().mean()
            sims = null.groupby(level=0).mean().mean().to_numpy()
            p = (1 + (np.abs(sims - sims.mean()) >= abs(observed - sims.mean()) - 1e-10).sum()) / (len(sims) + 1)
            result[task] = dict(bins=drawn, x=centres[drawn], mean=mean, sem=sem, chance=chance,
                                chance_sem=chance_sem, analytic=analytic, counts=counts,
                                mice_per_bin=np.array([(bins == b).sum() for b in drawn]),
                                rho=observed, rho_maps=len(rho), rho_mice=rho.index.nunique(),
                                null_mean=sims.mean(), p=p, sites=len(g), mice=g.animal.nunique(),
                                maps=g.groupby(LEVEL).ngroups)
        out[name] = result
    out["occurrence"] = _occurrence(s, maps, which, order)
    return out


# ----------------------------------------------------------------------------- E numbers

@lru_cache(maxsize=None)
def drive():
    """`trajectory_tests.drive_panel`: share of absolute drive per I + E bin, one row per mouse."""
    c = context()
    table = tt.dmd_sample(c["sites"], c["labels"][["animal", "trajectory"]])
    with _reused():
        _, mice = tt.drive_panel(table)
    total = mice.cumsum(axis=1)
    total.insert(0, 0, 0)
    label = table.groupby("animal")[["group", "trajectory"]].first()
    groups = {"task": [(k, k, ss.TASK[k], label.index[label.group == k]) for k in TASKS],
              "trajectory": [(k, name if name.startswith("DA") else name.lower(), org.PALETTE[k],
                              label.index[label.trajectory == k]) for k, name in zip(tt.ORDER, tt.NAMES)]}
    return dict(per_bin=mice, cumulative=total, x_bin=mice.columns.to_numpy(float),
                x_cumulative=np.r_[0, mice.columns.to_numpy(float) + 5], groups=groups, label=label)


# ----------------------------------------------------------------------------- shared by the tests

BAND_ORDER = ["strong", "intermediate", "weak"]


def by_mouse(frame, column, extra=()):
    """Maps (one per cell) within a mouse. Returns one value per (task, mouse[, extra])."""
    keys = ["group", "animal", *extra]
    return frame.dropna(subset=[column]).groupby([*keys[:2], *CELL[1:], *extra])[column].mean().groupby(level=keys).mean()


def task_tests(values, pairs=None):
    """Two-sided Mann–Whitney U on mouse values, as `ndap.plotStats(test="ranksum")` in the source."""
    rows = []
    for a, b in pairs or combinations(TASKS, 2):
        x, y = values[a], values[b]
        rows.append(dict(first=a, second=b, n_first=len(x), n_second=len(y),
                         p=float(mannwhitneyu(x, y, alternative="two-sided").pvalue) if min(len(x), len(y)) >= 2 else np.nan))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- J numbers
# ----------------------------------------------------------------------------- H numbers
# Port of Shun_dmd_analysis cell 9852e406.

TOP_K = 5
MIN_HOTSPOTS_CONCENTRATION = 4
SHARES = {"total": ("total_peak", "I + E"), "contribution": ("peak_contribution", "|contribution|")}


@lru_cache(maxsize=None)
def concentration(basis="total"):
    """Effective spots and top-5 share per cell, from shares of I + E or of |contribution|."""
    column = SHARES[basis][0]
    rows = []
    for key, g in retained.sites().groupby(["group", *CELL]):
        magnitude = g[column].abs().to_numpy(float)
        if magnitude.sum() <= 0:
            continue
        p = np.sort(magnitude / magnitude.sum())[::-1]
        rows.append(dict(zip(["group", *CELL], key), n_hotspots=len(p), n_eff=1 / (p ** 2).sum(),
                         top_share=100 * p[:TOP_K].sum() if len(p) >= TOP_K else np.nan))
    cells = pd.DataFrame(rows)
    cells = cells[cells.n_hotspots >= MIN_HOTSPOTS_CONCENTRATION]
    out = {"cells": cells}
    for name in ["n_eff", "top_share"]:
        mouse = by_mouse(cells, name)
        values = {t: mouse[t].to_numpy() for t in TASKS}
        out[name] = dict(values=values, tests=task_tests(values),
                         cells=cells.dropna(subset=[name]).groupby("group").size().reindex(TASKS))
    return out


# ----------------------------------------------------------------------------- K numbers

OPPOSITE_GROUPS = ["all", "strong", "intermediate", "weak"]
OPPOSITE_DRAWS = 999


@lru_cache(maxsize=None)
def opposite():
    """Share of the hotspots of a cell whose sign differs from the net sign of the cell.

    Net sign of a cell: sign of the sum of the signed peaks of its hotspots. Groups: all hotspots, and
    the thirds of the I + E rank within the cell (`THIRDS`). Cells with at least `MIN_BAND_HOTSPOTS`
    hotspots; cells averaged within mouse. Chance: the signs are shuffled among the hotspots of the
    cell (each hotspot keeps its size), the net sign is recomputed, and the shares are taken again, so
    a strong hotspot agreeing with the net sign it dominates is part of chance.
    """
    z = context()["peak_sites"]
    rng = np.random.default_rng(sw.SEED)
    rows, nulls = [], []
    for key, g in z.groupby(["group", *CELL]):
        n = len(g)
        if n < MIN_BAND_HOTSPOTS:
            continue
        q = g.q.to_numpy(float)
        third = np.minimum(3 * np.argsort(np.argsort(g.total_peak.to_numpy(), kind="stable"), kind="stable") // n, 2)
        masks = [np.ones(n, bool), third == 2, third == 1, third == 0]

        def shares(signed):
            """`signed`: (draws, hotspots). Share of hotspots against the net sign, per group."""
            against = np.sign(signed) != np.sign(signed.sum(1, keepdims=True))
            return np.array([against[:, m].mean(1) for m in masks]).T

        drawn = np.abs(q) * np.sign(q)[rng.random((OPPOSITE_DRAWS, n)).argsort(1)]
        rows.append([*key, n, *100 * shares(q[None])[0]])
        nulls.append(100 * shares(drawn))
    cells = pd.DataFrame(rows, columns=["group", *CELL, "n_hotspots", *OPPOSITE_GROUPS])
    mouse = cells.groupby(["group", "animal"])[OPPOSITE_GROUPS].mean()
    index = pd.MultiIndex.from_frame(cells[["group", "animal"]])
    null = np.stack([pd.DataFrame(np.array(nulls)[:, :, k], index=index).groupby(level=[0, 1]).mean().loc[mouse.index].to_numpy()
                     for k in range(len(OPPOSITE_GROUPS))], axis=1)      # mice, groups, draws
    sims = null.mean(0)                                                  # groups, draws
    observed = mouse.mean().to_numpy()
    p = (1 + (np.abs(sims - sims.mean(1, keepdims=True)) >= np.abs(observed - sims.mean(1))[:, None] - 1e-10).sum(1)) / (OPPOSITE_DRAWS + 1)
    corrected = np.r_[p[0], holm(p[1:])]
    chance = pd.DataFrame(null.mean(2), index=mouse.index, columns=OPPOSITE_GROUPS)
    tasks = {}
    for task in TASKS:   # the same test on the mice of one task
        rows = mouse.index.get_level_values("group") == task
        sim, obs = null[rows].mean(0), mouse[rows].mean().to_numpy()
        q = (1 + (np.abs(sim - sim.mean(1, keepdims=True)) >= np.abs(obs - sim.mean(1))[:, None] - 1e-10).sum(1)) / (OPPOSITE_DRAWS + 1)
        tasks[task] = dict(observed=dict(zip(OPPOSITE_GROUPS, obs)), expected=dict(zip(OPPOSITE_GROUPS, sim.mean(1))),
                           p=dict(zip(OPPOSITE_GROUPS, q)), holm=dict(zip(OPPOSITE_GROUPS, np.r_[q[0], holm(q[1:])])), mice=int(rows.sum()))
    return dict(cells=cells, mouse=mouse, chance=chance, tasks=tasks, observed=dict(zip(OPPOSITE_GROUPS, observed)),
                expected=dict(zip(OPPOSITE_GROUPS, sims.mean(1))), p=dict(zip(OPPOSITE_GROUPS, p)),
                holm=dict(zip(OPPOSITE_GROUPS, corrected)))


# ----------------------------------------------------------------------------- drawing
# Rows of panels: A B C / D E F / G H / I J. Lengths are points from the top-left of the artboard.
# The artboard carries titles, axis labels, short keys and significance marks only; every number
# and definition is in `notes()`.

ROW = [2., 113., 224., 363.]   # top of each row of panels
MAP = 68.                      # side of a map of A, height of the axes of B and C
PAIR = 39.                     # height of one axes of D and E, two rows each
STACK = 19.                    # gap between the two rows of D and E
MARK = 6.                      # significance marks
WORD = 5.5                     # words of a key
DOT = 2.7                      # one mouse, points
DASH = (0, (3, 1.5))


def _line(ax, x, mean, sem, color, ls="-", marker=True, lw=1., zorder=2):
    x, mean, sem = (np.asarray(v, float) for v in (x, mean, sem))
    ok = np.isfinite(mean)
    band = ok & np.isfinite(sem)
    ax.fill_between(x[band], (mean - sem)[band], (mean + sem)[band], color=color, alpha=.18, lw=0, zorder=zorder - 1)
    ax.plot(x[ok], mean[ok], color=color, lw=lw, ls=ls, zorder=zorder, solid_capstyle="butt",
            marker="o" if marker else None, ms=2., mew=0)


def _zero(ax):
    ax.axhline(0, color=ss.INK, lw=.4, ls=(0, (3, 2)), zorder=0)


def _pad(ax, low=.06, high=.06):
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - low * (hi - lo), hi + high * (hi - lo))


def _mark(ax, p, x=.98, y=1., ha="right"):
    """Significance mark of the test that belongs to an axes, in its upper corner."""
    ax.text(x, y, ss.stars(p), transform=ax.transAxes, ha=ha, va="top", fontsize=MARK)


def _key(fig, x, y, entries, sample=9., gap=8.):
    """Line samples with one word each, in a row that starts at (x, y)."""
    renderer = fig.canvas.get_renderer()
    for label, color, ls in entries:
        fig.add_artist(Line2D([x / ss.W, (x + sample) / ss.W], [1 - (y + .56 * WORD) / ss.H] * 2, transform=fig.transFigure,
                              color=color, lw=1., ls=ls, solid_capstyle="butt"))
        word = ss.text(fig, x + sample + 2, y, label, size=WORD, color=color)
        x += sample + 2 + word.get_window_extent(renderer).width * 72 / fig.dpi + gap


def _draw_map(fig, row, letter, e, classes, what):
    """`classes`: (value of the label, colour, word) from the top of the key to its bottom."""
    top = ROW[row]
    ss.letter(fig, 4, top + 1 + ss.LETTER_DROP, letter)
    ss.title_bar(fig, 4, 192, top + 1, "Synapse:", f"observed vs shuffled {what} map")
    for k, (left, signs, name) in enumerate([(28, e["sign"], "observed"), (112, e["shuffled"], "shuffled")]):
        ax = ss.axes(fig, left, top + 23, MAP, MAP)
        for value, color, _ in classes:
            ax.scatter(*e["xy"][signs == value].T, s=(.88 * MAP / 32) ** 2, marker="s", color=color, linewidths=0)
        ax.set(xlim=(0, 32), ylim=(32, 0), xticks=[0, 16, 32], yticks=[0, 16, 32])
        ax.set_aspect("equal")
        ax.set_xlabel("horizontal tiles")
        if k == 0:
            ax.set_ylabel("vertical tiles")
        else:
            ax.set_yticklabels([])
        ss.text(fig, left + MAP / 2, top + 12.5, name, size=6.5, weight="bold", ha="center")
    for k, (_, color, word) in enumerate(classes):
        y = top + 23 + MAP * k / (len(classes) - 1)
        ss.text(fig, 184, y, word, size=WORD, color=color, weight="bold", rotation=90,
                va=["top", "center", "bottom"][round(2 * k / (len(classes) - 1))])


def draw_A(fig):
    _draw_map(fig, 0, "A", example(), [(True, ss.OUTWARD, "inhibitory"), (False, ss.INWARD, "excitatory")], "polarity")


def draw_D(fig):
    _draw_map(fig, 1, "D", example_strength(), [(2, ss.BANDS["strong"], "strong"), (1, ss.BANDS["intermediate"], "inter."),
                                                (0, ss.BANDS["weak"], "weak")], "strength")


HIST = dict(lefts=(228., 324., 390., 456.), width=50.)   # the four shuffle histograms of B and C


def _shuffle_histogram(ax, v, p, words=False, color=None):
    """Shuffle histogram and observed line; `color` tints both (the band colour in C)."""
    counts, edges = np.histogram(v["draws"], bins=25)
    ax.stairs(counts, edges, fill=True, color=ss.NULL if color is None else to_rgba(color, .4), lw=0)
    ax.axvline(v["excess"], color=OBSERVED if color is None else color, lw=1)
    ax.locator_params(axis="x", nbins=4)
    across = ax.get_xaxis_transform()
    right = v["excess"] < np.mean(ax.get_xlim())    # mark on the side with more room
    ax.text(v["excess"], 1., (" " if right else "") + ss.stars(p) + ("" if right else " "), transform=across,
            ha="left" if right else "right", va="top", fontsize=MARK)
    if words:
        ax.text(v["excess"], .86, " observed" if right else "observed ", transform=across,
                ha="left" if right else "right", va="top", fontsize=5, color=OBSERVED)
        ax.text(.03 if not right else .97, .72, "shuffled", transform=ax.transAxes, ha="right" if right else "left",
                va="top", fontsize=5, color=ss.GRAY)


def _draw_all(fig, row, letter, v, p, what):
    top = ROW[row]
    ss.letter(fig, 198, top + 1 + ss.LETTER_DROP, letter)
    ss.title_bar(fig, 198, 284, top + 1, "Synapse:", "sign agreement" if what == "sign" else "strength")
    ax = ss.axes(fig, HIST["lefts"][0], top + 23, HIST["width"], MAP)
    ax.set_ylim(0, HIST_TOP)
    _shuffle_histogram(ax, v, p, words=True)
    ax.set_ylabel("shuffles")
    ss.text(fig, HIST["lefts"][0] + HIST["width"] / 2, top + 13, "all hotspots", size=6.5, weight="bold", ha="center")
    ss.text(fig, HIST["lefts"][0] + HIST["width"] / 2, top + 23 + MAP + 12.5,
            f"excess like-{'signed' if what == 'sign' else 'strength'} pairs (pp)", size=6, ha="center")


def draw_B(fig):
    v = local()
    _draw_all(fig, 0, "B", v, v["p"], "sign")


def draw_E(fig):
    v = agreement("strength")["all"]
    _draw_all(fig, 1, "E", v, v["p"], "strength")


HIST_TOP = 130.   # shuffles per bin, shared y limit of the four histograms


def _draw_bands(fig, row, letter, bands, what):
    top = ROW[row]
    ss.letter(fig, 290, top + 1 + ss.LETTER_DROP, letter)
    ss.title_bar(fig, 290, 506, top + 1, "Synapse:", f"local {what} agreement by hotspot strength")
    order = list(LOCAL_BANDS)[::-1]   # strong, intermediate, weak from left to right
    for left, band in zip(HIST["lefts"][1:], order):
        ax = ss.axes(fig, left, top + 23, HIST["width"], MAP)
        ax.set_ylim(0, HIST_TOP)
        _shuffle_histogram(ax, bands[band], bands["holm"][band], color=ss.BANDS[band])
        ax.tick_params(axis="y", pad=1.5)
        if band == order[0]:
            ax.set_ylabel("shuffles")
        ss.text(fig, left + HIST["width"] / 2, top + 13, band, size=6.5, weight="bold", ha="center",
                color=ss.BANDS[band])
    ss.text(fig, (HIST["lefts"][1] + HIST["lefts"][-1] + HIST["width"]) / 2, top + 23 + MAP + 12.5,
            f"excess like-{'signed' if what == 'sign' else 'strength'} close pairs (pp)", size=6, ha="center")


def draw_C(fig):
    _draw_bands(fig, 0, "C", agreement("sign"), "sign")


def draw_F(fig):
    _draw_bands(fig, 1, "F", agreement("strength"), "strength")


def draw_G(fig):
    v = distance()
    top = ROW[2]
    ss.letter(fig, 4, top + 1 + ss.LETTER_DROP, "G")                 # contribution against distance
    strip = top + 23 + PAIR + 4                                      # title bar of H, in the gap between the rows
    ss.letter(fig, 4, strip + ss.LETTER_DROP, "H")                   # share of each strength against distance
    ss.title_bar(fig, 4, 292, top + 1, "Synapse:", "contribution vs distance from the patched cell")
    ss.title_bar(fig, 4, 292, strip, "Synapse:", "hotspot strength vs distance from the patched cell")
    width, gap = 78, 9
    for r in range(2):
        axes = []
        for c, task in enumerate(DGROUPS):
            ax = ss.axes(fig, 36 + c * (width + gap), top + 23 + r * (PAIR + STACK), width, PAIR)
            axes.append(ax)
            if r == 0:
                d = v["absolute"][task]
                _line(ax, d["x"], d["chance"], d["chance_sem"], ss.GRAY, ls=DASH)
                _line(ax, d["x"], d["mean"], d["sem"], DA_COLOR[task], zorder=4)
                _mark(ax, d["p"])
                ax.set_xticklabels([])
                ss.text(fig, 36 + c * (width + gap) + width / 2, top + 12.5, task, size=6.5, color=DA_COLOR[task],
                        weight="bold", ha="center")
            else:
                d = v["occurrence"][task]
                x = v["centres"][d["bins"]]
                chance = np.mean([d[band]["chance"] for band in BAND_ORDER], axis=0)
                ax.plot(x, chance, color=ss.GRAY, lw=1., ls=DASH, zorder=1)
                for k, band in enumerate(BAND_ORDER):
                    _line(ax, x, d[band]["mean"], d[band]["sem"], ss.BANDS[band], zorder=4)
                    ax.text(.58 + .2 * k, 1., ss.stars(d[band]["holm"]), transform=ax.transAxes, ha="right", va="top",
                            fontsize=MARK, color=ss.BANDS[band])
            ax.set(xlim=(0, v["edges"][-1]), xticks=[0, 250, 500])
            if c == 0:
                ax.set_ylabel(MEASURES["absolute"][2] if r == 0 else "share of\nhotspots (%)")
        low = 0.
        high = max(a.get_ylim()[1] for a in axes)
        for c, ax in enumerate(axes):
            ax.set_ylim(low, high + .3 * (high - low))
            if c:
                ax.set_yticklabels([])
        if r == 0:
            axes[0].legend(handles=[Line2D([], [], color=OBSERVED, lw=1., label="observed"),
                                    Line2D([], [], color=ss.GRAY, lw=1., ls=DASH, label="chance")],
                           loc="upper left", fontsize=WORD, handlelength=1.7, borderpad=0, borderaxespad=.15,
                           labelspacing=.15)
    below = top + 23 + 2 * PAIR + STACK + 8.5
    _key(fig, 20, below, [(band, ss.BANDS[band], "-") for band in BAND_ORDER], sample=7., gap=5.)
    ss.text(fig, 36 + 2 * width + 1.5 * gap, below, "distance from patched cell (px)", size=6, ha="center")


def draw_H(fig):
    v = drive()
    top = ROW[2]
    ss.letter(fig, 300, top + 1 + ss.LETTER_DROP, "I")               # drive per bin
    ss.letter(fig, 410, top + 1 + ss.LETTER_DROP, "J")               # cumulative drive
    ss.title_bar(fig, 300, 404, top + 1, "Synapse:", "drive by strength")
    ss.title_bar(fig, 410, 506, top + 1, "Synapse:", "cumulative drive")
    width = 68
    lefts = [334, 432]
    for r, (kind, groups) in enumerate(v["groups"].items()):
        for c, (frame, x) in enumerate([(v["per_bin"], v["x_bin"]), (v["cumulative"], v["x_cumulative"])]):
            ax = ss.axes(fig, lefts[c], top + 23 + r * (PAIR + STACK), width, PAIR)
            for _, _, color, animals in groups:
                g = frame.loc[animals]
                _line(ax, x, g.mean().to_numpy(), g.sem().to_numpy(), color, marker=False)
            ax.set(xlim=(0, 100), xticks=[0, 50, 100])
            if c:
                ax.set(ylim=(0, 104), yticks=[0, 50, 100])
            else:
                ax.set_ylim(0, None)
            if r == 0:
                ax.set_xticklabels([])
                ss.text(fig, lefts[c] + width / 2, top + 12.5, ["drive per bin", "cumulative from weakest"][c], size=6,
                        weight="bold", ha="center")
            if c == 0:
                for k, (_, label, color, _) in enumerate(groups):
                    ax.text(.04, 1. - .15 * k, label, transform=ax.transAxes, fontsize=WORD, color=color, va="top",
                            fontweight="bold")
    ss.text(fig, 318, top + 23 + PAIR + STACK / 2, "share of absolute drive (%)", size=6, rotation=90, ha="center", va="center")
    ss.text(fig, (lefts[0] + lefts[1] + width) / 2, top + 23 + 2 * PAIR + STACK + 8.5, "I + E (% of cell maximum)", size=6, ha="center")


# Each formula is the computation of `concentration`.
FORMULA_PT = 6.5
FORMULAS = [
    ("effective spots", r"N_{\mathrm{eff}} = 1 \,/\, \sum_i \, p_i^{2}\ ,\quad p_i = (I+E)_i \,/\, \sum_j \, (I+E)_j"),
    ("top-5 share", r"T_5 = p_{(1)} + p_{(2)} + \ldots + p_{(5)}\ ,\quad p_{(1)} \geq p_{(2)} \geq \ldots"),
]


@lru_cache(maxsize=None)
def _formula_size(tex, size):
    """(width, height) of a formula in points, measured on a throwaway figure."""
    scratch = plt.figure()
    try:
        return ss.formula(scratch, 0, 0, tex, size)
    finally:
        plt.close(scratch)


def draw_I(fig):
    top = ROW[3]
    ss.letter(fig, 4, top + 1 + ss.LETTER_DROP, "K")
    ss.title_bar(fig, 4, 146, top + 1, "Methods:", "concentration")
    y = top + 24
    for name, tex in FORMULAS:
        height = _formula_size(tex, FORMULA_PT)[1]
        ss.text(fig, 6, y, name, size=6, weight="bold")
        ss.formula(fig, 8, y + 10, tex, FORMULA_PT)
        y += height + 24


PAIRS = [("random", "reward"), ("reward", "punish"), ("random", "punish")]
BAR_W = 62.


def _bars(fig, left, top, height, values, tests, ylabel, null=None, floor=None, width=BAR_W):
    """Mean ± SEM bar per task with one dot per mouse (`plotScatterBar`) and a bracket per pair of tasks."""
    ax = ss.axes(fig, left, top, width, height)
    groups = [np.asarray(values[t], float) for t in TASKS]
    assert all(len(g) and np.isfinite(g).all() for g in groups)
    state = np.random.get_state()
    np.random.seed(0)   # `plotScatterBar` scatters the dots with numpy's global generator
    try:
        plotScatterBar(groups, style="bar", ax=ax, colors=[to_rgba(ss.TASK[t]) for t in TASKS], width=.62,
                       scatter_alpha=1., scatter_size=DOT ** 2, error_bar_width=.6)
    finally:
        np.random.set_state(state)
    # Fig. 5 look: pale bar without outline, so the dots of the same colour stay visible; short caps.
    for bar in ax.patches:
        bar.set(alpha=.45, linewidth=0)
    for cloud in ax.collections:
        cloud.set_clip_on(False)
    for container in ax.containers:
        if hasattr(container, "lines"):
            for cap in container.lines[1]:
                cap.set_markersize(3.)
    if null is not None:
        ax.axhline(null, color=ss.INK, lw=.4, ls=(0, (3, 2)), zorder=0)
    ax.set_xticks(range(len(TASKS)), TASKS)
    ax.tick_params(axis="x", length=0)
    for label, t in zip(ax.get_xticklabels(), TASKS):
        label.set_color(ss.TASK[t])
    ax.set(xlim=(-.6, 2.6), ylabel=ylabel)
    lo, hi = ax.get_ylim()
    lo = lo if floor is None else floor
    ax.set_ylim(lo, lo + (hi - lo) / .76)   # the data keep the lower 76%, the brackets take the rest
    p = tests.set_index(["first", "second"]).p
    for (a, b), y in zip(PAIRS, [.81, .81, .91]):
        i, j = TASKS.index(a), TASKS.index(b)
        ss.bracket(ax, i + .08, j - .08, y, ss.stars(p[a, b]), size=MARK, pad=0)
    return ax


def draw_J(fig):
    v = concentration("total")
    top = ROW[3]
    ss.letter(fig, 152, top + 1 + ss.LETTER_DROP, "L")               # effective spots
    ss.letter(fig, 249, top + 1 + ss.LETTER_DROP, "M")               # top-5 share
    ss.title_bar(fig, 152, 243, top + 1, "Synapse:", "effective spots")
    ss.title_bar(fig, 249, 334, top + 1, "Synapse:", "top-5 share of I + E")
    for left, name, label in [(186, "n_eff", "effective spots (1 / Σp²)"), (274, "top_share", "top-5 share of I + E (%)")]:
        _bars(fig, left, top + 15, 86, v[name]["values"], v[name]["tests"], label, floor=0, width=60)


OPPOSITE_COLOR = dict(zip(OPPOSITE_GROUPS, [ss.INK, *(ss.BANDS[b] for b in BAND_ORDER)]))
OFFSET = dict(zip(OPPOSITE_GROUPS, [-.3, -.1, .1, .3]))


def draw_K(fig):
    """Share of hotspots against the net sign of their cell: tasks on x, a bar per strength group, chance dashed."""
    v = opposite()
    top = ROW[3]
    ss.letter(fig, 338, top + 1 + ss.LETTER_DROP, "N")
    ss.title_bar(fig, 338, 506, top + 1, "Synapse:", "hotspots opposite to the cell's net sign")
    ax = ss.axes(fig, 378, top + 23, 126, 78)
    rng = np.random.default_rng(0)
    for k, task in enumerate(TASKS):
        for group in OPPOSITE_GROUPS:
            y = v["mouse"].loc[task, group].to_numpy()
            x, color = k + OFFSET[group], OPPOSITE_COLOR[group]
            ax.bar(x, y.mean(), width=.18, color=color, alpha=.45, linewidth=0, zorder=1)
            ax.errorbar(x, y.mean(), y.std(ddof=1) / np.sqrt(len(y)), color=color, lw=.6, capsize=1.2, capthick=.6, zorder=3)
            ax.scatter(x + rng.uniform(-.05, .05, len(y)), y, s=(.8 * DOT) ** 2, color=color, linewidths=0, zorder=2, clip_on=False)
            ax.plot([x - .09, x + .09], [v["tasks"][task]["expected"][group]] * 2, color=ss.INK, lw=.7, zorder=4)
    ax.set_xticks(range(len(TASKS)), TASKS)
    ax.tick_params(axis="x", length=0)
    for tick, task in zip(ax.get_xticklabels(), TASKS):
        tick.set_color(ss.TASK[task])
    ax.set(xlim=(-.5, 2.5), ylim=(0, None), ylabel="hotspots against\nnet sign (%)")
    ax.set_ylim(0, ax.get_ylim()[1] / .8)
    for k, task in enumerate(TASKS):
        for j, group in enumerate(OPPOSITE_GROUPS):   # two heights, so neighbouring marks do not touch
            ax.text(k + OFFSET[group], .99 - .08 * (j % 2), ss.stars(v["tasks"][task]["holm"][group]),
                    transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=MARK - 1, color=OPPOSITE_COLOR[group])
    x = 372.
    renderer = fig.canvas.get_renderer()
    for group, word in zip(OPPOSITE_GROUPS, ["all", "strong", "inter.", "weak"]):
        label = ss.text(fig, x, top + 12.5, word, size=WORD, color=OPPOSITE_COLOR[group], weight="bold")
        x += label.get_window_extent(renderer).width * 72 / fig.dpi + 5
    _key(fig, x + 2, top + 12.5, [("chance", ss.INK, "-")], sample=7.)


PANELS = {"A": draw_A, "B": draw_B, "C": draw_C, "D": draw_D, "E": draw_E, "F": draw_F, "G-H": draw_G,
          "I-J": draw_H, "K": draw_I, "L-M": draw_J, "N": draw_K}
LETTERS = {"G": "G-H", "H": "I-J", "I": "K", "J": "L-M", "K": "N"}   # group letter used in the code and notes -> letters on the figure


def figure():
    with ss.style():
        return ss.build(PANELS)


def export():
    return ss.export("supp22", PANELS, notes=notes())


def supp22():
    return export()


# ----------------------------------------------------------------------------- report

def numbers():
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.4f}".format)
    s = retained.sites()
    print(f"Site table: {len(s)} hotspots, {s.groupby(CELL).ngroups} cells, {s.groupby(LEVEL).ngroups} maps, {s.animal.nunique()} mice")
    e = example()
    print(f"\nA · {e['key'][0]} cell {e['key'][2]} depth {e['key'][-1]} ({e['group']}): {len(e['sign'])} sites, "
          f"{int(e['sign'].sum())} inhibitory, {int((~e['sign']).sum())} excitatory, {e['pairs']} pairs within 1.5 tiles. "
          f"Like-signed: observed {e['observed']:.4f}, shown shuffle {e['shown']:.4f}, mean of 999 shuffles {e['null'].mean():.4f}, "
          f"shuffles ≥ observed {(e['null'] >= e['observed']).sum()}, one-sided p = {e['p']:.3f}")
    v = local()
    print(f"\nB · {v['mice']} mice with ≥5 close pairs (left out: {v['left_out']}). Observed {v['observed']:.2f}%, "
          f"expected {v['expected']:.2f}%, excess {v['excess']:+.2f} pp, shuffle p = {v['p']:.3f} ({len(v['draws'])} shuffles), "
          f"mouse bootstrap 95% interval {v['ci'][0]:+.1f} to {v['ci'][1]:+.1f} pp. Close pairs in total {int(v['pairs'].sum())}")
    v = neighbours()
    print("\nC · close neighbours with the same sign (%), mean and SEM across mice, per decile")
    print(pd.DataFrame({"observed": v["observed"][0], "sem": v["observed"][1], "chance": v["chance"][0],
                        "chance_sem": v["chance"][1], "excess": v["excess"][0], "mice": v["mice"]}).round(2))
    print(f"mice in the table {v['n']}")
    v = distance()
    print(f"\nG · {v['n']}; bin edges (px) {np.round(v['edges'], 1)}; {SHUFFLES} within-map shuffles, seed {sw.SEED}")
    for name in MEASURES:
        for task in DGROUPS:
            d = v[name][task]
            print(f"  {name:6s} {task:6s} sites {d['sites']}, maps {d['maps']}, mice {d['mice']} · spots per bin {d['counts']} · "
                  f"bins drawn {d['bins']} (mice {d['mice_per_bin']})")
            print(f"         observed {np.round(d['mean'], 3)}\n         sem      {np.round(d['sem'], 3)}\n"
                  f"         chance   {np.round(d['chance'], 3)}\n         analytic {np.round(d['analytic'], 3)}")
            print(f"         Spearman rho {d['rho']:+.4f} ({d['rho_maps']} maps with ≥{MIN_SPOTS_FOR_RHO} hotspots, {d['rho_mice']} mice), "
                  f"shuffle mean {d['null_mean']:+.4f}, p = {d['p']:.4f}")
    for task in DGROUPS:
        d = v["occurrence"][task]
        print(f"  occurrence {task:6s} hotspots {d['sites']}, maps {d['maps']}, mice {d['mice']}, bins drawn {d['bins']}")
        for band in BAND_ORDER:
            b = d[band]
            print(f"         {band:12s} n {b['n']} · share {np.round(b['mean'], 1)} · chance {np.round(b['chance'], 1)} · "
                  f"distance shift {b['shift']:+.1f} ± {b['shift_sem']:.1f} px ({b['shift_mice']} mice), p = {b['p']:.4f}, Holm {b['holm']:.4f}")
    v = drive()
    print("\nH · share of absolute drive per I + E bin (%), mean across mice")
    for kind, groups in v["groups"].items():
        print(pd.DataFrame({f"{label} ({len(animals)})": v["per_bin"].loc[animals].mean() for _, label, _, animals in groups}).T.round(2))
        print(pd.DataFrame({f"{label} cumulative": v["cumulative"].loc[animals].mean() for _, label, _, animals in groups}).T.round(2))
    print(v["label"].T)
    for basis in SHARES:
        v = concentration(basis)
        print(f"\nJ · shares from {SHARES[basis][1]}: {len(v['cells'])} cells with ≥{MIN_HOTSPOTS_CONCENTRATION} hotspots")
        for name in ["n_eff", "top_share"]:
            d = v[name]
            print(f"  {name}: cells {d['cells'].to_dict()}, mouse values "
                  + "; ".join(f"{t} {np.round(d['values'][t], 2)} mean {np.mean(d['values'][t]):.3f}" for t in TASKS))
            print(d["tests"].to_string(index=False))
    o = opposite()
    print(f"\nK · hotspots against the net sign of their cell (%), {len(o['cells'])} cells, {len(o['mouse'])} mice")
    print(o["mouse"].round(1))
    for group in OPPOSITE_GROUPS:
        print(f"  {group:12s} observed {o['observed'][group]:.1f}, chance {o['expected'][group]:.1f}, p = {o['p'][group]:.3f}, Holm {o['holm'][group]:.3f}")
    print("\nD–F · like-labelled close pairs, sign against strength (same permutations)")
    for kind in KINDS:
        a = agreement(kind)
        for band in ["all", *BAND_ORDER]:
            d = a[band]
            print(f"  {kind:8s} {band:12s} {d['mice']} mice, {d['pairs']} pairs · observed {d['observed']:.2f}%, chance {d['expected']:.2f}%, "
                  f"excess {d['excess']:+.2f} ± {d['sem']:.2f} pp, p = {d['p']:.3f}" + (f", Holm {a['holm'][band]:.3f}" if band != "all" else ""))
    c = sign_vs_strength()
    print(c["table"].round(2).T, f"\n  sign vs strength, Wilcoxon signed-rank p = {c['p']:.3f}")


# ----------------------------------------------------------------------------- parameter table

def _num(value, fmt=".2f"):
    """A number with a typographic minus sign."""
    return format(value, fmt).replace("-", "−")


def _list(values, fmt=".1f"):
    return ", ".join(_num(v, fmt) for v in values)


def _group(values, fmt=".3f", unit=""):
    """'random −0.006 ± 0.036 (n = 5); …' for a dict of one array of mouse values per task."""
    return "; ".join(f"{t} {_num(np.mean(values[t]), fmt)} ± {_num(ss.mean_sem(values[t])[1], fmt)}{unit} (n = {len(values[t])})"
                     for t in TASKS)


def _pairwise(tests):
    """Uncorrected and Holm-corrected p of the three pairs of tasks, with the mark drawn."""
    t = tests.set_index(["first", "second"]).loc[PAIRS]
    corrected = holm(t.p.to_numpy())
    return "; ".join(f"{a} vs {b} {ss.p_text(p)} ({ss.stars(p)}), Holm {ss.p_text(q)}"
                     for (a, b), p, q in zip(PAIRS, t.p, corrected))


def notes():
    """Rows of (panel, item, value) for the parameter table beside the artboard. Every value is computed."""
    rows = []

    def add(panel, item, value):
        rows.append((panel, item, value))

    s = retained.sites()
    per_task = s.groupby("group").agg(sites=("animal", "size"), mice=("animal", "nunique")).reindex(TASKS)
    add("all", "site table", f"Retained-sweep site table: {len(s):,} hotspots, {s.groupby(CELL).ngroups} cells, "
        f"{s.groupby(LEVEL).ngroups} maps, {s.animal.nunique()} mice ("
        + ", ".join(f"{t} {per_task.mice[t]} mice, {per_task.sites[t]} hotspots" for t in TASKS) + "). The mouse is the unit of every test.")
    add("all", "terms", "I and E: outward and inward peak of a hotspot's mean retained trace (pA); I + E: their sum, the strength "
        "of a hotspot. Signed contribution: signed peak of a hotspot divided by the summed absolute peaks of the hotspots of its "
        "cell; positive is inhibitory (outward), negative excitatory (inward).")
    add("all", "marks", "n.s. p ≥ .05, * p < .05, ** p < .01, *** p < .001.")

    e = example()
    add("A", "plot", f"One map, mouse {e['key'][0]}, cell {e['key'][2]}, depth {e['key'][-1]} ({e['group']} task): the map with the most "
        f"hotspots among the reward and punish mice. One square per hotspot at its tile position; colour is the sign of its peak. "
        f"Left: observed signs. Right: one shuffle of the signs among the hotspots of the map (first draw of seed {sw.SEED}).")
    add("A", "n", f"{len(e['sign'])} hotspots ({int(e['sign'].sum())} inhibitory, {int((~e['sign']).sum())} excitatory), "
        f"{e['pairs']} close pairs.")
    add("A", "close pairs", "Pairs of hotspots whose tile centres are ≤1.5 tile widths apart (cutoff 1.51), each pair counted once.")
    add("A", "like-signed close pairs", f"Observed {100 * e['observed']:.1f}%; the shuffle shown {100 * e['shown']:.1f}%; mean of "
        f"{len(e['null'])} shuffles {100 * e['null'].mean():.1f}%.")
    add("A", "test (not marked)", f"{(e['null'] >= e['observed']).sum()} of {len(e['null'])} shuffles reach the observed share; "
        f"one-sided {ss.p_text(e['p'])}. A single map, shown as an example.")

    v = local()
    tested = v["pairs"].loc[v["table"].index]
    add("B", "plot", f"Histogram: mean across mice of the excess of like-signed close pairs (observed minus chance, percentage points) "
        f"in each of {len(v['draws'])} shuffles; a shuffle permutes the signs within every map. Vertical line: observed.")
    add("B", "n", f"{v['mice']} mice with ≥5 close pairs ({int(tested.sum()):,} close pairs); left out: "
        + (", ".join(f"{m} (close pairs: {int(v['pairs'][m])})" for m in v["left_out"]) or "none")
        + ". Maps with ≥4 hotspots; maps averaged within cell, cells within mouse.")
    add("B", "values", f"Like-signed close pairs: observed {v['observed']:.1f}%, chance {v['expected']:.1f}% (share of like-signed pairs "
        f"among all pairs of the map); excess {_num(v['excess'], '+.1f')} pp; bootstrap over mice, 95% interval "
        f"{_num(v['ci'][0], '+.1f')} to {_num(v['ci'][1], '+.1f')} pp.")
    add("B", "test", f"Two-sided shuffle test of the mean excess across mice, {len(v['draws'])} shuffles: {ss.p_text(v['p'])} "
        f"({ss.stars(v['p'])}, the mark beside the observed line).")

    bands = local_bands()
    add("C", "plot", "The histogram of B for the close pairs that involve a hotspot of one strength band: a pair counts when at "
        "least one of its two hotspots lies in the band. Bands by I + E rank within the map: "
        + "; ".join(f"{band} {100 * lo:g}–{100 * hi:g}%" for band, (lo, hi) in LOCAL_BANDS.items())
        + f". Everything else as in B: close = tile centres ≤1.5 tile widths apart, chance = share of like-signed pairs among all "
        f"pairs of the map, {LOCAL_DRAWS} shuffles of the signs over all hotspots of the map, mice with ≥{LOCAL_MIN_PAIRS} such pairs.")
    for band in LOCAL_BANDS:
        v = bands[band]
        add("C", band, f"{v['mice']} mice ({v['pairs']:,} close pairs; left out: {', '.join(v['left_out']) or 'none'}); observed "
            f"{v['observed']:.1f}%, chance {v['expected']:.1f}%, excess {_num(v['excess'], '+.1f')} ± {_num(v['sem'], '.1f')} pp; "
            f"two-sided shuffle {ss.p_text(v['p'])}; Holm over the three bands p = {_num(bands['holm'][band], '.3f')} "
            f"({ss.stars(bands['holm'][band])}, the mark shown).")
    v = bands["all"]
    add("C", "check", f"The same code on all close pairs gives the observed and chance values of B exactly (excess "
        f"{_num(v['excess'], '+.1f')} pp); with its own shuffles p = {_num(v['p'], '.3f')}.")

    s_all = agreement("strength")
    es = example_strength()
    add("D", "plot", "The map of A with a second label: every hotspot is strong, intermediate or weak, the thirds of the I + E rank "
        "within its map (" + "; ".join(f"{band} {100 * lo:.0f}–{100 * hi:.0f}%" for band, (lo, hi) in THIRDS.items())
        + "). Right: the same shuffle as in A. Three classes of equal size, so chance is lower than for the sign in A–C and the "
        "two rows are read separately.")
    add("D", "n", f"{len(es['sign'])} hotspots (" + ", ".join(f"{int((es['sign'] == k).sum())} {name}" for k, name in [(2, "strong"), (1, "intermediate"), (0, "weak")])
        + f"), {es['pairs']} close pairs. Like-labelled close pairs: observed {100 * es['observed']:.1f}%; the shuffle shown "
        f"{100 * es['shown']:.1f}%; mean of {len(es['null'])} shuffles {100 * es['null'].mean():.1f}%; one-sided {ss.p_text(es['p'])} (not marked).")
    v = s_all["all"]
    add("E", "plot", "As B, for the strength label of D: excess of close pairs whose two hotspots lie in the same third over chance, "
        f"mean across mice, in {LOCAL_DRAWS} shuffles of the label within every map (the same permutations as for the sign in C); "
        "vertical line: observed.")
    add("E", "values", f"{v['mice']} mice with ≥{LOCAL_MIN_PAIRS} close pairs ({v['pairs']:,} close pairs; left out: "
        f"{', '.join(v['left_out']) or 'none'}); observed {v['observed']:.1f}%, chance {v['expected']:.1f}%, excess "
        f"{_num(v['excess'], '+.1f')} ± {_num(v['sem'], '.1f')} pp; two-sided shuffle {ss.p_text(v['p'])} ({ss.stars(v['p'])}).")
    add("F", "plot", "As C, for the strength label of D: close pairs that involve a hotspot of one third; the question is whether "
        "its neighbour lies in the same third. The band of a hotspot is its label, so a shuffle moves each hotspot with its label "
        "to another hotspot position of the map; chance is the mean agreement of the band's close pairs over the shuffles. "
        "Marks: Holm over the three thirds.")
    for band in ["strong", "intermediate", "weak"]:
        v = s_all[band]
        add("F", band, f"{v['mice']} mice ({v['pairs']:,} close pairs; left out: {', '.join(v['left_out']) or 'none'}); observed "
            f"{v['observed']:.1f}%, chance {v['expected']:.1f}%, excess {_num(v['excess'], '+.1f')} ± {_num(v['sem'], '.1f')} pp; "
            f"two-sided shuffle {ss.p_text(v['p'])}; Holm p = {_num(s_all['holm'][band], '.3f')} ({ss.stars(s_all['holm'][band])}, the mark shown).")

    v = distance()
    add("G", "plot", "Top: absolute contribution (%), the absolute signed peak of a hotspot over the summed absolute peaks of its cell. Solid: observed. Dashed: chance. Lines and bands: mean ± SEM across mice; "
        "hotspots averaged within cell, cells within mouse. Bottom: where hotspots of each strength lie: of the hotspots of a "
        "mouse in a distance bin, the share that is strong, intermediate or weak (mean ± SEM across mice). One column per task.")
    add("G", "distance", f"From the tile centre to the patched cell at ({CELL_PX[0]:g}, {CELL_PX[1]:g}) in DMD pixels; all distances "
        f"are in DMD pixels. {DISTANCE_BINS} equal bins from 0 to {v['edges'][-1]:.1f} px (edges {_list(v['edges'], '.0f')}). "
        f"A bin is drawn for a group with ≥{MIN_SPOTS_PER_BIN} hotspots from ≥2 mice in it.")
    add("G", "n", "; ".join(f"{t} {v['absolute'][t]['sites']} hotspots, {v['absolute'][t]['maps']} maps, {v['absolute'][t]['mice']} mice, "
                            f"{len(v['absolute'][t]['bins'])} bins drawn ({v['absolute'][t]['mice_per_bin'].min()}–"
                            f"{v['absolute'][t]['mice_per_bin'].max()} mice per bin)" for t in DGROUPS) + ".")
    add("G", "chance", f"Values shuffled among the hotspot positions of each map, {SHUFFLES:,} shuffles (seed {sw.SEED}), the same "
        "shuffles for both measures; the dashed line is the mean over shuffles of each mouse, then mean ± SEM across mice.")
    add("G", "test", f"ρ: Spearman correlation of the value with distance inside each map with ≥{MIN_SPOTS_FOR_RHO} hotspots, averaged "
        f"within mouse, then across mice. p: two-sided, from the same statistic in the {SHUFFLES:,} within-map shuffles. "
        "The mark in the upper right of each top axes is this p; not corrected across axes.")
    o = v["occurrence"]
    every = np.concatenate([o[t][band]["chance"] for t in DGROUPS for band in BAND_ORDER])
    add("G", "strength bands (bottom)", "Bands by I + E rank within the map, as in C: "
        + "; ".join(f"{band} {100 * lo:g}–{100 * hi:g}%" for band, (lo, hi) in LOCAL_BANDS.items())
        + f". Maps with ≥{MIN_BAND_HOTSPOTS} hotspots: "
        + "; ".join(f"{t} {o[t]['sites']} hotspots, {o[t]['maps']} maps, {o[t]['mice']} mice ("
                    + ", ".join(f"{band} {o[t][band]['n']}" for band in BAND_ORDER) + ")" for t in DGROUPS)
        + f". Dashed: the share expected when strength is unrelated to position (each hotspot carries the band share of its own "
        f"map; mean of the three bands, {every.min():.1f}–{every.max():.1f}% over all bins and bands).")
    add("G", "test (bottom)", f"Mean distance of the hotspots of a band minus the mean distance of all hotspots of the map, maps "
        f"averaged within mouse, then across mice; two-sided p from the same statistic in the {SHUFFLES:,} within-map shuffles. "
        "The three marks of an axes are the Holm-corrected p over its three bands, in the colour of the band, ordered strong, "
        "intermediate, weak.")
    for t in DGROUPS:
        add("G", f"distance shift, {t}", "; ".join(
            f"{band} {_num(o[t][band]['shift'], '+.1f')} ± {_num(o[t][band]['shift_sem'], '.1f')} px ({o[t][band]['shift_mice']} mice), "
            f"{ss.p_text(o[t][band]['p'])}, Holm p = {_num(o[t][band]['holm'], '.3f')} ({ss.stars(o[t][band]['holm'])})"
            for band in BAND_ORDER) + ".")
    for name, title in [("absolute", "ρ, absolute contribution"), ("total", "ρ, I + E (not drawn)")]:
        add("G", title, "; ".join(f"{t} ρ = {_num(v[name][t]['rho'], '+.2f')}, {ss.p_text(v[name][t]['p'])} ({ss.stars(v[name][t]['p'])}; "
                                  f"{v[name][t]['rho_maps']} maps, {v[name][t]['rho_mice']} mice)" for t in DGROUPS) + ".")

    v = drive()
    top_bin = v["per_bin"].columns[-1]
    ranked = v["label"].group[v["label"].trajectory != "random"]   # task of each mouse that got a DA trajectory
    add("H", "plot", f"Share of the absolute drive of a cell (sum of |signed contribution|, 100% per cell) carried by the hotspots of "
        f"each I + E bin; {v['per_bin'].shape[1]} bins of I + E as a percentage of the largest I + E of the cell (0–10 … 90–100%). "
        "Left: per bin. Right: cumulative from the weakest bin. Cells averaged within mouse; mean ± SEM across mice.")
    for kind, title in [("task", "n, top row (task)"), ("trajectory", "n, bottom row (DA trajectory)")]:
        add("H", title, ", ".join(f"{label} {len(animals)}" for _, label, _, animals in v["groups"][kind]) + " mice."
            + (f" Stable, DA decrease, DA increase: thirds of the slope of the DA response over the last 20 trials, ranked across "
               f"the {len(ranked)} {' and '.join(t for t in TASKS if t in ranked.values)} mice with DA recordings; the random-task "
               f"mice form their own group." if kind == "trajectory" else ""))
    for kind, title in [("task", "drive in the top bin, task"), ("trajectory", "drive in the top bin, DA trajectory")]:
        add("H", title, f"I + E {top_bin - 5:g}–{top_bin + 5:g}% of the cell maximum: "
            + "; ".join(f"{label} {v['per_bin'].loc[animals, top_bin].mean():.1f} ± {v['per_bin'].loc[animals, top_bin].sem():.1f}%"
                        for _, label, _, animals in v["groups"][kind]) + " (mean ± SEM across mice).")
    add("H", "test", "None.")

    add("I", "effective spots", f"p_i: share of hotspot i in the summed I + E of the hotspots of its cell. N_eff equals the number of "
        f"hotspots when all are equal and 1 when one dominates. One value per cell with ≥{MIN_HOTSPOTS_CONCENTRATION} hotspots.")
    add("I", "top-5 share", f"Sum of the {TOP_K} largest p_i of the cell, in percent. Cells with ≥{TOP_K} hotspots.")

    h = concentration("total")
    add("J", "plot", "Bars: mean ± SEM across mice; dots: mice (cells averaged within mouse). Shares p_i from I + E.")
    add("J", "n", f"{len(h['cells'])} cells with ≥{MIN_HOTSPOTS_CONCENTRATION} hotspots. Effective spots: "
        + ", ".join(f"{t} {len(h['n_eff']['values'][t])} mice ({h['n_eff']['cells'][t]} cells)" for t in TASKS)
        + f". Top-{TOP_K} share (cells with ≥{TOP_K} hotspots): "
        + ", ".join(f"{t} {len(h['top_share']['values'][t])} mice ({h['top_share']['cells'][t]} cells)" for t in TASKS) + ".")
    add("J", "test", "Two-sided Mann–Whitney U on mouse means for each pair of tasks. The marks on the brackets are the uncorrected p. "
        "Holm: corrected over the three pairs of one metric.")
    add("J", "effective spots", f"{_group(h['n_eff']['values'], '.1f')}. {_pairwise(h['n_eff']['tests'])}.")
    add("J", f"top-{TOP_K} share of I + E", f"{_group(h['top_share']['values'], '.1f', '%')}. {_pairwise(h['top_share']['tests'])}.")

    o = opposite()
    per_task = o["cells"].groupby("group").agg(cells=("cell", "size"), mice=("animal", "nunique")).reindex(TASKS)
    add("K", "plot", "Share of the hotspots of a cell whose sign differs from the net sign of the cell (sign of the sum of the signed "
        "peaks of its hotspots). One group of bars per task; within it, all hotspots and the thirds of the I + E rank within the "
        "cell (as in D). Bars: mean ± SEM across mice; dots: mice (cells averaged within mouse). Black line on a bar: chance.")
    add("K", "n", f"{len(o['cells'])} cells with ≥{MIN_BAND_HOTSPOTS} hotspots, {len(o['mouse'])} mice ("
        + ", ".join(f"{t} {per_task.mice[t]} mice, {per_task.cells[t]} cells" for t in TASKS) + ").")
    add("K", "chance and test", f"The signs are shuffled among the hotspots of the cell, each hotspot keeping its size; the net sign "
        f"is recomputed and the shares taken again ({OPPOSITE_DRAWS} shuffles). A strong hotspot agreeing with a net sign it "
        "dominates is therefore part of chance. Marks: two-sided shuffle p on the mean across the mice of the task; Holm over the "
        "three thirds of a task.")
    for task in TASKS:
        d = o["tasks"][task]
        add("K", task, "; ".join(f"{group} {d['observed'][group]:.1f}% (chance {d['expected'][group]:.1f}%), {ss.p_text(d['p'][group])}"
                                 + (f", Holm p = {_num(d['holm'][group], '.3f')}" if group != "all" else "") + f" ({ss.stars(d['holm'][group])})"
                                 for group in OPPOSITE_GROUPS) + ".")
    add("K", "all mice (not drawn)", "; ".join(f"{group} {o['observed'][group]:.1f}% (chance {o['expected'][group]:.1f}%), {ss.p_text(o['p'][group])}"
                                               + (f", Holm p = {_num(o['holm'][group], '.3f')}" if group != "all" else "")
                                               for group in OPPOSITE_GROUPS) + ".")
    return ss.reletter(rows, LETTERS)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    files = export()
    numbers()
    print(*files, sep="\n")
    print("\nParameter table")
    for row in notes():
        print(" | ".join(row))
