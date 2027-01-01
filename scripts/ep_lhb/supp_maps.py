"""Supp 20 (dmdAvgMaps): hotspot contribution by task, as a distribution and as an average map.

A  Wasserstein-distance shuffle test beside the cumulative distribution of hotspot contribution.
   Numbers come from `task_tails.compare`, called on the same table as notebook A cell 6d.
   The stars are the hotspot-level test; `mouse_tests` repeats it with whole mice permuted.
B  Mouse-balanced average contribution per tile of the finest DMD grid, and its coverage.
   Port of the "Average synaptic contribution on one common grid" cell of Shun_dmd_analysis
   (cells 99a0129d and e465cfc6), fed with the retained-sweep site table.

The artboard carries only titles, axes, keys and significance marks. `notes()` holds the sample
sizes, statistics and parameters for the legend; `export()` writes them to supp20_notes.pdf / .csv.

`python scripts/ep_lhb/supp_maps.py` writes Results/ep_lhb/supp/supp20*.pdf and supp20.png.
"""

import inspect
from functools import lru_cache

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FuncFormatter

import retained
import supp_style as ss
import task_tails as tt

# ----------------------------------------------------------------------------- panel A numbers

CUTOFF = .05           # tail cutoff of notebook A 6f; it sets the Holm family, not the distances
CDF_XLIM = (-.1, .1)   # displayed range of notebook A 6d; sites beyond it stay in the denominator
CDF_ORDER = ["random", "reward", "punish"]


@lru_cache(maxsize=None)
def task_tests():
    """Sites, pairwise tests and shuffle nulls, exactly as `organization.cdf_panel(key="group")`."""
    sites = retained.sites()
    groups = sites[["animal", "group"]].drop_duplicates()
    d = sites[["animal", "peak_contribution"]].merge(groups, validate="m:1").dropna()
    tests, nulls = tt.compare(d, cutoff=CUTOFF, pairs=tt.PAIRS, tails=True)
    return d, tests, nulls


@lru_cache(maxsize=None)
def mouse_tests():
    """The tests of panel A with whole mice as the permuted unit.

    Same pooled statistics as `task_tests`; the task labels of a pair are reassigned to whole mice.
    Five and five mice give 252 assignments, so `task_tails.compare(include_mice=True)` enumerates
    them all and no random draw is involved: p = assignments at least as extreme / 252, the
    observed one included. Holm runs over the mouse-level family of the same nine tests.
    """
    d, tests, _ = task_tests()
    both, _ = tt.compare(d, cutoff=CUTOFF, pairs=tt.PAIRS, tails=True, include_mice=True)
    again = both[both["shuffle"] == "Hotspots"].reset_index(drop=True)
    if not again.equals(tests.reset_index(drop=True)):  # the enumeration must not disturb the seeded shuffles
        raise ValueError("Hotspot-level tests changed when the mouse-level enumeration was added")
    return both[both["shuffle"] == "Mice"].reset_index(drop=True)


def null_histogram(row, nulls):
    """Percent of shuffles per bin, on the bins of `task_tails.draw_null`."""
    v = nulls[row.first, row.second, row.metric, "Hotspots"]
    lim = max(abs(row.observed), np.max(np.abs(v)), 1e-5) * 1.06
    edges = np.linspace(0, lim, 48)
    return np.histogram(v, edges)[0] * 100 / len(v), edges


# ----------------------------------------------------------------------------- panel B numbers
# Ported from Shun_dmd_analysis cells 99a0129d (coordinates) and e465cfc6 (average maps).

REFERENCE_DEPTH = 5       # finest search depth: 32 x 32 tiles
MIN_MAPS_PER_TILE = 2     # tiles with a hotspot in fewer maps are left blank
CLIP_PERCENTILE = 99      # symmetric colour limits
FIELD_PX = (608., 684.)   # DMD field, x and y
CELL_PX = (326., 260.)    # patched cell, identical for every cell of the dataset
# name: (column of the site table, value, colour). The DA groups are the trajectory thirds of notebooks B and C
# (`organization.compare`: slope of the last 20 DA trials, thirds across the paired mice), without the random mice.
MAP_GROUPS = {"random": ("group", "random", ss.TASK["random"]), "punish": ("group", "punish", ss.TASK["punish"]),
              "reward": ("group", "reward", ss.TASK["reward"]), "stable": ("trajectory", "stable", "#c69c6d"),
              "DA increase": ("trajectory", "up", "#009e73"), "DA decrease": ("trajectory", "down", "#8768f7")}
MAP_ORDER = list(MAP_GROUPS)
MAP_KEYS = ["group", "animal", "results_folder", "cell", "search_idx", "final_depth"]
BOX = ["spot_x1_px", "spot_x2_px", "spot_y1_px", "spot_y2_px"]


def tile_starts(total_px, depth):
    """1-based start of every tile after `depth` rounds of halving one axis."""
    lengths = np.array([float(total_px)])
    for _ in range(int(depth)):
        left = np.floor(lengths / 2.)
        lengths = np.stack([left, lengths - left], axis=1).ravel()
    return np.concatenate([[1.], np.cumsum(lengths[:-1]) + 1.])


def tile_edges(total_px, depth=REFERENCE_DEPTH):
    """Tile boundaries in pixels from the field corner: a tile spanning x1..x2 fills [x1 - 1, x2]."""
    return np.r_[tile_starts(total_px, depth) - 1., total_px]


def spot_frame(sites):
    """Grid position of every hotspot from its stored pixel box, nearest tile boundary wins."""
    data = sites.copy()
    depth = data.final_depth.astype(int)
    for name, column, total in [("grid_col", "spot_x1_px", FIELD_PX[0]), ("grid_row", "spot_y1_px", FIELD_PX[1])]:
        index = np.full(len(data), -1)
        for value in np.unique(depth):
            at = (depth == value).to_numpy()
            starts = data.loc[at, column].to_numpy(float)
            index[at] = np.abs(starts[:, None] - tile_starts(total, value)[None]).argmin(axis=1)
        data[name] = index
    data["value"] = data.peak_contribution.astype(float)
    if not np.isfinite(data[BOX + ["value"]]).all().all():
        raise ValueError("A hotspot lacks a pixel box or a contribution")
    return data


def spot_map(frame):
    """One map on the reference grid. A coarse hotspot is divided evenly over the tiles it covers."""
    side = 2 ** REFERENCE_DEPTH
    totals, covered = np.zeros((side, side)), np.zeros((side, side), bool)
    for row, col, depth, value in zip(frame.grid_row, frame.grid_col, frame.final_depth.astype(int), frame.value):
        if depth > REFERENCE_DEPTH:
            raise ValueError("A search is finer than the reference grid")
        factor = 2 ** (REFERENCE_DEPTH - depth)
        rows, cols = slice(row * factor, (row + 1) * factor), slice(col * factor, (col + 1) * factor)
        totals[rows, cols] += value / factor ** 2
        covered[rows, cols] = True
    return np.where(covered, totals, np.nan)


def nan_mean(stack):
    stack = np.stack(stack)
    finite = np.isfinite(stack)
    counts = finite.sum(axis=0)
    return np.where(counts > 0, np.where(finite, stack, 0.).sum(axis=0) / np.maximum(counts, 1), np.nan), counts


@lru_cache(maxsize=None)
def map_sites():
    """Retained sites with their grid position and the DA trajectory of their mouse (random mice: "random")."""
    import organization as org
    import sites as dm
    from trials import patch_da
    sites = retained.sites()
    da, traces = patch_da(return_traces=True)
    paired = dm.mice(dm.summarize(sites)).merge(da, on="animal", validate="1:1")
    labels = org.compare({mouse: traces[mouse] for mouse in paired.animal}).set_index("animal").trajectory
    frame = spot_frame(sites)
    frame["trajectory"] = frame.animal.map(labels).where(frame.group != "random", "random")
    return frame


@lru_cache(maxsize=None)
def average_maps():
    """Per task and per DA group: mouse-balanced mean map, maps per tile, and the cohort counts."""
    frame = map_sites()
    out = {}
    for group in MAP_ORDER:
        column, value, _ = MAP_GROUPS[group]
        rows = frame[frame[column] == value]
        every, mice = [], []
        for _, animal in rows.groupby("animal"):
            maps = [spot_map(m) for _, m in animal.groupby(MAP_KEYS)]
            every += maps
            mice.append(nan_mean(maps)[0])
        counts = nan_mean(every)[1]
        mean = np.where(counts >= MIN_MAPS_PER_TILE, nan_mean(mice)[0], np.nan)
        out[group] = dict(mean=mean, counts=counts, maps=len(every), mice=len(mice), sites=len(rows),
                          cells=rows.groupby(["animal", "results_folder", "cell"]).ngroups)
    finite = np.concatenate([v["mean"][np.isfinite(v["mean"])] for v in out.values()])
    limit = float(np.percentile(np.abs(finite), CLIP_PERCENTILE))
    return out, limit


# ----------------------------------------------------------------------------- drawing

CONTRIBUTION = LinearSegmentedColormap.from_list("contribution", [ss.EPSC, "#ffffff", ss.IPSC])  # orange excitatory, blue inhibitory, as in Fig. 5
COVERAGE = LinearSegmentedColormap.from_list("coverage", ["#ffffff", ss.INK])
BLANK = "#dcdcdc"
MESH = dict(edgecolors="face", linewidth=.15, rasterized=False)
_bare = FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else f"{v:g}".replace("0.", "."))


def _words(fig, centre, y, parts, size=6, gap=.3):
    """One centred line of differently coloured words. `parts` = (text, colour, weight)."""
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    texts = [ss.text(fig, 0, y, s, size=size, color=c, weight=w) for s, c, w in parts]
    widths = [to_fig.transform_bbox(t.get_window_extent(renderer)).width * ss.W for t in texts]
    x = centre - (sum(widths) + gap * size * (len(parts) - 1)) / 2
    for t, w in zip(texts, widths):
        t.set_x(x / ss.W)
        x += w + gap * size


# Layout, points from the top-left of the artboard. A is the top strip, B the six maps below it.
HIST = dict(left=30, top=27, width=80, height=56, step=92)
CDF = dict(left=330, top=20, width=168, height=63)  # left edge on the third column of maps
MAP = dict(left=138, top=124, height=76, step_x=76, step_y=80, block=182)   # three across at the true field ratio, centred; task rows, then DA-trend rows
BAR = dict(width=5, height=50, gap=12)


def draw_A(fig):
    d, tests, nulls = task_tests()
    ss.letter(fig, 2, 3 + ss.LETTER_DROP, "A")
    ss.title_bar(fig, 2, 294, 3, "Synapse:", "hotspot contribution differs between tasks")
    ss.title_bar(fig, 300, 506, 3, "Synapse:", "distribution of hotspot contribution")

    rows = list(tests[tests.metric == "W1"].itertuples())
    hist = [null_histogram(r, nulls) for r in rows]
    top = max(h.max() for h, _ in hist)
    for i, (r, (h, edges)) in enumerate(zip(rows, hist)):
        left = HIST["left"] + HIST["step"] * i
        ax = ss.axes(fig, left, HIST["top"], HIST["width"], HIST["height"])
        ax.stairs(h, edges, fill=True, color=ss.NULL, lw=0)
        ax.plot([r.observed] * 2, [0, top * 1.02], color=ss.INK, lw=1, solid_capstyle="butt")
        ax.text(r.observed, top * 1.03, ss.stars(r.holm), ha="center", va="bottom", fontsize=6)
        ax.set(xlim=(0, edges[-1]), ylim=(0, top * 1.22), yticks=[0, 5, 10])
        ax.set_xticks([0, .01, .02] if edges[-1] > .02 else [0, .01])
        ax.xaxis.set_major_formatter(_bare)
        if i:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("shuffles (%)")
        if i == 1:
            ax.text(edges[np.argmax(h)], h.max() * 1.03, "shuffled", color=ss.GRAY, fontsize=5.5, ha="center", va="bottom")
            ax.text(r.observed - edges[-1] * .03, top * .6, "observed", fontsize=5.5, ha="right", va="center")
        _words(fig, left + HIST["width"] / 2, 14.5, [(r.first, ss.TASK[r.first], "bold"), ("vs", ss.INK, "normal"),
                                                     (r.second, ss.TASK[r.second], "bold")], size=6.5)
    ss.text(fig, HIST["left"] + HIST["step"] + HIST["width"] / 2, HIST["top"] + HIST["height"] + 9.5,
            "Wasserstein distance $W_1$", size=6, ha="center")

    ax = ss.axes(fig, CDF["left"], CDF["top"], CDF["width"], CDF["height"])
    ss.letter_ax(fig, ax, "B", dx=30, y=3 + ss.LETTER_DROP)
    ax.axvline(0, color=ss.INK, lw=.4, ls=(0, (3, 2)))
    for j, group in enumerate(CDF_ORDER):
        x = np.sort(d.loc[d.group == group, "peak_contribution"].to_numpy())
        xx = np.r_[min(CDF_XLIM[0], x[0]), x, max(CDF_XLIM[1], x[-1])]
        ax.step(xx, np.r_[0, np.arange(1, len(x) + 1) / len(x), 1], where="post", lw=.9,
                color=ss.TASK[group], solid_joinstyle="miter")
        ax.text(.04, .97 - .135 * j, group, color=ss.TASK[group], fontsize=6.5, fontweight="bold",
                transform=ax.transAxes, va="top")
    ax.set(xlim=CDF_XLIM, ylim=(0, 1.02), xticks=np.linspace(-.1, .1, 5), yticks=[0, .5, 1],
           xlabel="hotspot contribution (fraction of the cell's total)", ylabel="cumulative fraction")
    ax.xaxis.set_major_formatter(_bare)
    ax.yaxis.set_major_formatter(_bare)


def _colour_bar(fig, left, top, height, cmap, norm, ticks, label, levels=64, width=5):
    ax = ss.axes(fig, left, top, width, height)
    edges = np.linspace(norm.vmin, norm.vmax, levels + 1)
    ax.pcolormesh([0, 1], edges, ((edges[:-1] + edges[1:]) / 2)[:, None], cmap=cmap, norm=norm, **MESH)
    ax.set(xticks=[], yticks=ticks, ylim=(norm.vmin, norm.vmax))
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_ylabel(label, labelpad=2)
    for side in ax.spines.values():
        side.set_visible(False)
    return ax


def draw_B(fig):
    data, limit = average_maps()
    ss.title_bar(fig, 2, 506, MAP["top"] - 23, "Synapse:", "average hotspot contribution map and coverage by task")
    ss.title_bar(fig, 2, 506, MAP["top"] + MAP["block"] - 23, "Synapse:", "average hotspot contribution map and coverage by DA trend")

    x, y = tile_edges(FIELD_PX[0]), tile_edges(FIELD_PX[1])
    height = MAP["height"]
    width = height * FIELD_PX[0] / FIELD_PX[1]   # x and y on the same scale
    most = max(int(v["counts"].max()) for v in data.values())
    norms = Normalize(-limit, limit), Normalize(0, most)
    contribution = CONTRIBUTION.copy()
    contribution.set_bad(BLANK)
    for k, group in enumerate(MAP_ORDER):
        block, i = divmod(k, 3)                      # block 0 = tasks, block 1 = DA trend
        v, left = data[group], MAP["left"] + MAP["step_x"] * i
        top = MAP["top"] + MAP["block"] * block
        ss.text(fig, left + width / 2, top - 10.5, group, size=6.5, color=MAP_GROUPS[group][2], weight="bold", ha="center")
        for j, (values, cmap, norm) in enumerate([(np.ma.masked_invalid(v["mean"]), contribution, norms[0]),
                                                  (v["counts"], COVERAGE, norms[1])]):
            ax = ss.axes(fig, left, top + MAP["step_y"] * j, width, height)
            if i == 0:   # one letter per row: contribution and coverage, by task and by DA trend
                ss.letter_ax(fig, ax, "CDEF"[2 * block + j], dx=34, dy=4)
            ax.pcolormesh(x, y, values, cmap=cmap, norm=norm, **MESH)
            ax.plot(*CELL_PX, marker="+", ms=3.5, mew=.6, color="black")
            ax.set(xlim=(0, FIELD_PX[0]), ylim=(FIELD_PX[1], 0), xticks=[0, 300, 600], yticks=[0, 300, 600])
            if block == 1 and j == 1:
                ax.set_xlabel("DMD x (px)")
            else:
                ax.set_xticklabels([])
            if i:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("DMD y (px)")
    tops = MAP["top"], MAP["top"] + MAP["step_y"]
    bar = MAP["left"] + MAP["step_x"] * 2 + width + BAR["gap"]
    inset = (height - BAR["height"]) / 2
    step = .01 if limit < .035 else .02
    ticks = np.arange(-np.floor(limit / step), np.floor(limit / step) + 1) * step
    ax = _colour_bar(fig, bar, tops[0] + inset, BAR["height"], CONTRIBUTION, norms[0], ticks, "mean contribution",
                     width=BAR["width"])
    ax.yaxis.set_major_formatter(_bare)
    ss.text(fig, bar, tops[0] + inset - 3, "inhibitory", size=5.5, color=ss.IPSC, va="bottom")
    ss.text(fig, bar, tops[0] + inset + BAR["height"] + 3, "excitatory", size=5.5, color=ss.EPSC)
    _colour_bar(fig, bar, tops[1] + inset, BAR["height"], COVERAGE, norms[1], np.arange(0, most + 1, 3),
                "maps per tile", levels=most + 1, width=BAR["width"])


PANELS = {"A-B": draw_A, "C-F": draw_B}
LETTERS = {"A": "A-B", "B": "C-F"}   # group letter used in the code and notes -> letters on the figure


def figure():
    with ss.style():
        return ss.build(PANELS)


def export():
    return ss.export("supp20", PANELS, notes=notes())


def numbers():
    d, tests, _ = task_tests()
    data, limit = average_maps()
    counts = d.groupby("group").agg(mice=("animal", "nunique"), hotspots=("animal", "size")).loc[CDF_ORDER]
    maps = pd.DataFrame({g: {k: v[k] for k in ["maps", "cells", "mice", "sites"]} |
                         {"tiles shown": int(np.isfinite(v["mean"]).sum()), "tiles with a hotspot": int((v["counts"] > 0).sum()),
                          "max maps per tile": int(v["counts"].max()), "tiles beyond limit": int((np.abs(v["mean"]) > limit).sum()),
                          "min": np.nanmin(v["mean"]), "max": np.nanmax(v["mean"])}
                         for g, v in data.items()}).T
    return counts, tests, maps, limit


def _p(p, digits=4):
    """Exact p for the parameter table, without the leading zero."""
    text = f"{p:.{digits}f}"
    return "1" if float(text) == 1 else text.replace("0.", ".", 1)


def _signed(v, spec="g"):
    """Number with a typographic sign: '−0.1', '+0.1'."""
    return ("−" if v < 0 else "+") + format(abs(v), spec)


def _mark(p):
    mark = ss.stars(p)
    return "not significant" if mark == "n.s." else mark


def _each(values, order):
    """'random 843, reward 503, punish 307' from a mapping."""
    return ", ".join(f"{g} {values[g]}" for g in order)


def notes():
    """Rows (panel, item, value) of the parameter table: everything the artboard no longer states."""
    d, tests, nulls = task_tests()
    mice = mouse_tests()
    data, limit = average_maps()
    all_sites = retained.sites()
    cell = ["animal", "results_folder", "cell"]
    rows = []

    # ---- A
    w1 = tests[tests.metric == "W1"]
    w1_mice = mice[mice.metric == "W1"]
    draws = int(w1.allocations.iloc[0])
    bins = len(null_histogram(next(w1.itertuples()), nulls)[0])
    seed = inspect.signature(tt.compare).parameters["seed"].default
    family, family_mice = len(tests), len(mice)
    tail_tests = int((tests.metric != "W1").sum())
    per_mouse = d.groupby(["group", "animal"]).size()
    cells = {g: v.groupby(cell).ngroups for g, v in all_sites.dropna(subset=["peak_contribution"]).groupby("group")}
    beyond = {g: (int((v < CDF_XLIM[0]).sum()), int((v > CDF_XLIM[1]).sum()))
              for g, v in d.groupby("group").peak_contribution}
    rows += [
        ("A", "left: what is plotted",
         f"For each pair of tasks, grey histogram = W1 between the two groups in each of {draws:,} label shuffles "
         f"(percent of shuffles per bin, {bins} bins from 0 to 1.06 × the largest value). Vertical line = observed W1. "
         "Mark above the line = significance of the hotspot-level shuffle test after Holm correction "
         "(n.s. p ≥ .05, * p < .05, ** p < .01, *** p < .001)."),
        ("A", "right: what is plotted",
         "Cumulative distribution of signed hotspot contribution, all hotspots of a task pooled, one step per hotspot. "
         "Dashed line = zero. Positive = net outward current (inhibitory), negative = net inward (excitatory)."),
        ("A", "hotspot contribution",
         "Signed net peak of a hotspot divided by the summed absolute net peaks of all hotspots of its cell "
         "(absolute contributions of a cell sum to 1). Values are means of the retained sweeps of a hotspot."),
        ("A", "n",
         "; ".join(f"{g}: {int((d.group == g).sum()):,} hotspots, {d.loc[d.group == g, 'animal'].nunique()} mice, "
                   f"{cells[g]} cells"
                   for g in CDF_ORDER) + f". Total {len(d):,} hotspots, {d.animal.nunique()} mice."),
        ("A", "hotspots per mouse",
         "; ".join(f"{g}: {', '.join(str(n) for n in sorted(per_mouse[g], reverse=True))}" for g in CDF_ORDER)
         + ". Mice contribute very unequal numbers of hotspots to the pooled curves."),
        ("A", "statistic",
         "W1 = Wasserstein (earth mover's) distance = area between the two cumulative curves over the whole range of "
         "contribution, in units of contribution."),
        ("A", "hotspot-level test (the stars)",
         f"Task labels permuted across the pooled hotspots of the two groups, group sizes kept; {draws:,} shuffles, "
         f"seed {seed}. The permuted unit is the hotspot, not the mouse. One-sided p = (shuffles with W1 ≥ observed + 1) "
         f"/ ({draws:,} + 1)."),
        ("A", "Holm correction",
         f"{family} tests in the family: the {len(w1)} distances shown and {tail_tests} tail-fraction tests that are not "
         f"drawn (difference between the two groups in the fraction of hotspots below −{CUTOFF:g} and above +{CUTOFF:g}, "
         "two-sided, same shuffles). The stars show the Holm-corrected p."),
    ]
    for r, m in zip(w1.itertuples(), w1_mice.itertuples()):
        assert (r.first, r.second) == (m.first, m.second) and np.isclose(r.observed, m.observed, rtol=0, atol=1e-12)
        rows.append(("A", f"{r.first} vs {r.second}",
                     f"W1 = {r.observed:.4f}. Hotspot level: p = {_p(r.p)} ({int(r.extreme)} of {int(r.allocations):,} "
                     f"shuffles ≥ observed), Holm p = {_p(r.holm)}, {_mark(r.holm)} on the panel. Mouse level: p = {_p(m.p, 3)} "
                     f"({int(m.extreme)} of {int(m.allocations)} assignments ≥ observed), Holm p = {_p(m.holm, 3)}, "
                     f"{_mark(m.holm)}."))
    rows += [
        ("A", "mouse-level test (not drawn)",
         "Same W1 statistic on the same pooled hotspots, with the task labels permuted across whole mice: every hotspot "
         f"of a mouse moves together. Exact enumeration of all {int(w1_mice.allocations.iloc[0])} assignments of the "
         f"{' + '.join(str(d.loc[d.group == g, 'animal'].nunique()) for g in tt.PAIRS[0])} mice of a pair to the two "
         "groups, observed assignment included, so no random draw and no seed; p = fraction of assignments with W1 ≥ "
         f"observed. Holm over the {family_mice} mouse-level tests (same family as above). "
         + "; ".join(f"{m.first} vs {m.second} p = {_p(m.p, 3)}" for m in w1_mice.itertuples()) + "."),
        ("A", "which test the stars show",
         "The stars on the panel come from the hotspot-level test, which treats every hotspot as independent. With the "
         f"mouse as the permuted unit, {int((w1_mice.p < .05).sum())} of the {len(w1_mice)} comparisons reach p < .05 "
         f"before correction (smallest p = {_p(w1_mice.p.min(), 3)})."),
        ("A", "x axis",
         f"Drawn from {_signed(CDF_XLIM[0])} to {_signed(CDF_XLIM[1])}. Hotspots beyond it (below, above): "
         + "; ".join(f"{g} {beyond[g][0]}, {beyond[g][1]}" for g in CDF_ORDER)
         + ". They still count in the cumulative fraction and in every test."),
        ("A", "data",
         f"Retained-sweep site table: {len(all_sites):,} hotspots, {all_sites.groupby(cell).ngroups} cells, "
         f"{all_sites.animal.nunique()} mice. Same table and same call as the task-tail test of notebook A "
         "(Results/ep_lhb/A_task_tails.csv)."),
    ]

    # ---- B
    side = 2 ** REFERENCE_DEPTH
    tile_x, tile_y = np.diff(tile_edges(FIELD_PX[0])), np.diff(tile_edges(FIELD_PX[1]))
    span = lambda v: f"{v.min():g}" if v.min() == v.max() else f"{v.min():g}–{v.max():g}"
    frame = map_sites()
    depths = {g: frame[frame[column] == value].drop_duplicates(MAP_KEYS).groupby("final_depth").size()
              for g, (column, value, _) in MAP_GROUPS.items()}
    shown = {g: int(np.isfinite(v["mean"]).sum()) for g, v in data.items()}
    empty = {g: int((v["counts"] == 0).sum()) for g, v in data.items()}
    few = {g: int(((v["counts"] > 0) & (v["counts"] < MIN_MAPS_PER_TILE)).sum()) for g, v in data.items()}
    clipped = {g: int((np.abs(v["mean"]) > limit).sum()) for g, v in data.items()}
    most = {g: int(v["counts"].max()) for g, v in data.items()}
    assert all(shown[g] + empty[g] + few[g] == side ** 2 for g in data)
    rows += [
        ("B", "top row: what is plotted",
         "Average map of signed hotspot contribution on one common grid, per task (random, punish, reward) and per DA "
         "group (stable, DA increase, DA decrease). Each mouse's maps are averaged first, then the mice are averaged, "
         "so every mouse has the same weight. Blue = net outward (inhibitory), orange = net inward (excitatory), "
         "white = 0, grey = too few maps."),
        ("B", "DA groups",
         "The punish and reward mice with a DA recording, split into thirds by the slope of DA over the last 20 "
         "EP-only trials (`organization.compare`, the trajectory groups of notebooks B and C): DA decrease, stable, "
         "DA increase. Random mice are not in the DA groups, so a punish or reward mouse appears in one task map and "
         "one DA map."),
        ("B", "bottom row: what is plotted",
         "Number of maps with a hotspot in each tile, white = 0. Largest value: "
         + _each(most, MAP_ORDER) + f"; the grey scale ends at {max(most.values())}."),
        ("B", "n",
         "; ".join(f"{g}: {v['maps']} maps, {v['cells']} cells, {v['mice']} mice, {v['sites']:,} hotspots"
                   for g, v in data.items()) + ". One map = one DMD search of one cell."),
        ("B", "search depth of the maps",
         "Maps per final search depth. "
         + "; ".join(f"{g}: " + ", ".join(f"{n} at depth {k}" for k, n in depths[g].items()) for g in MAP_ORDER)
         + ". A search of depth k has 2^k × 2^k tiles."),
        ("B", "grid",
         f"{side} × {side} tiles of the finest search (depth {REFERENCE_DEPTH}) over the DMD field of "
         f"{FIELD_PX[0]:g} × {FIELD_PX[1]:g} px; one tile = {span(tile_x)} × {span(tile_y)} px. A hotspot is placed "
         "from its stored pixel box."),
        ("B", "coarse-search hotspots",
         f"A hotspot found in a search coarser than depth {REFERENCE_DEPTH} covers several tiles of the grid; its "
         "contribution is divided evenly over the tiles it covers, so the sum over a map is unchanged."),
        ("B", "averaging",
         "A map counts for a tile only where it has a hotspot (tiles without a hotspot are missing, not zero). Mouse "
         "map = mean over that mouse's maps with a hotspot in the tile; group map = mean over the mice with a value."),
        ("B", "grey tiles",
         f"Tiles with a hotspot in fewer than {MIN_MAPS_PER_TILE} maps of the group are left grey. Of {side ** 2:,} tiles, "
         + "; ".join(f"{g}: {shown[g]} coloured, {empty[g] + few[g]} grey ({empty[g]} with no hotspot, {few[g]} with "
                     f"{'one map' if MIN_MAPS_PER_TILE == 2 else f'fewer than {MIN_MAPS_PER_TILE} maps'})" for g in MAP_ORDER)
         + "."),
        ("B", "colour limits",
         f"±{limit:.4f}, the {CLIP_PERCENTILE}th percentile of |tile mean| over the coloured tiles of the six maps "
         f"together. {sum(clipped.values())} tiles beyond the limits are drawn at the limit ({_each(clipped, MAP_ORDER)}). "
         "Range of tile means: "
         + "; ".join(f"{g} {_signed(np.nanmin(v['mean']), '.3f')} to {_signed(np.nanmax(v['mean']), '.3f')}"
                     for g, v in data.items()) + "."),
        ("B", "+",
         f"Patched cell at x = {CELL_PX[0]:g}, y = {CELL_PX[1]:g} px, the same position for every cell of the dataset."),
        ("B", "test", "None. The maps are descriptive."),
        ("B", "data",
         "Retained-sweep site table, same hotspots and same contribution as panel A. Computation ported from the "
         "average-map cell of the source DMD notebook."),
    ]
    return ss.reletter(rows, LETTERS)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    files = export()
    counts, tests, maps, limit = numbers()
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("A · hotspots per task\n", counts)
    print("A · hotspot-label shuffles (Holm over all rows)\n",
          tests[["first", "second", "metric", "observed", "p", "extreme", "allocations", "holm"]])
    print("A · mouse-label enumeration (Holm over all rows)\n",
          mouse_tests()[["first", "second", "metric", "observed", "p", "extreme", "allocations", "holm"]])
    print("B · average maps\n", maps)
    print(f"B · colour limit ±{limit:.6f} ({CLIP_PERCENTILE}th percentile of |tile mean|), tiles need ≥{MIN_MAPS_PER_TILE} maps")
    print(*files, sep="\n")
