"""Supp 21 (dmdOtherRanking): Fig. 5 E–H when strength is ranked by absolute contribution instead of I + E.

A  Do the two rankings put a hotspot in the same strength band? Quintile matrix, three-band matrix
   and signed contribution against I + E (`sweep_audit.transitions`, retained sweeps, control P90).
B  Fig. 5 E–H with hotspots ranked by absolute net contribution (`sweep_ranking.run`, rule
   `net_hits`, drawn after `intermediate_maps.panels`).
C  The three associations of Fig. 5 F–H across control-percentile cutoffs, ranked by I + E.
D  The same, ranked by absolute net contribution (`sweep_audit.audit(method="percentile")`).

Every value follows the default pipeline (`unified.py`): one preprocessing, kept sweeps at a control
percentile on 5–25 ms, values from the kept-sweep mean. The artboard carries titles, axes, keys and
significance marks; `notes()` holds sample sizes, statistics and parameters.

`python scripts/ep_lhb/supp_ranking.py` writes Results/ep_lhb/supp/supp21*.pdf and supp21.png.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

import intermediate_maps as im
import supp_style as ss
import sweep_audit as audit
import sweep_ranking as sr

LEVEL = 90.                       # default control percentile
SHOWN = (87.5, 95.)                # range of control percentiles drawn in C and D (the audit also runs 97.5)
BAND_NAMES = ["Strong", "Intermediate", "Weak"]          # keys of im.BANDS
COLOR = dict(zip(BAND_NAMES, ss.BANDS.values()))
SHORT = dict(zip(BAND_NAMES, ["strong", "inter.", "weak"]))
ROWS = {"F": ("signed contribution (%)", "DA slope", "signed contribution"),
        "G": ("inhibitory hotspots (%)", "DA slope", "inhibitory fraction"),
        "H": ("SD of sign index within cell", "|DA slope|", "sign-index spread")}
RANK = {"sum": "I + E", "net": "absolute contribution"}
RANK_TITLE = {"sum": "I + E rank", "net": "contribution rank"}
LINTHRESH = .005

SHARE = LinearSegmentedColormap.from_list("share", ["#ffffff", ss.INK])
RHO = LinearSegmentedColormap.from_list("rho", ["#8768f7", "#ffffff", "#009e73"], N=257)


# ----------------------------------------------------------------------------- numbers

@lru_cache(maxsize=None)
def cutoffs():
    """Site table and band statistics at every control percentile of `sweep_audit.GRID`."""
    import matplotlib.pyplot as plt
    _, sites, stats = audit.audit(LEVEL, method="percentile")
    plt.close("all")
    return sites, stats[stats["rank"].isin(RANK) & stats.sd.between(*SHOWN)].copy()


@lru_cache(maxsize=None)
def ranked():
    """Mouse values, tests and decile heat map of Fig. 5 E–H on kept sweeps, for both rankings."""
    sites, traces = im.inputs()
    mice, tests, heat, _ = sr.run(sites, traces, percentile=LEVEL, select_ms=audit.SELECT_MS, minimum=1)
    return mice, tests, heat


@lru_cache(maxsize=None)
def concordance():
    """Hotspots with ≥1 kept sweep, with their within-cell fifth under each ranking (5 = strongest)."""
    sites, _ = cutoffs()
    g = sites[(sites.sd == LEVEL) & (sites.hits > 0)].copy()
    cell = [g.animal, g.cell]
    for var in ["q_hit", "total_hit"]:
        ranks = g[var].abs().groupby(cell)
        g[var + "_bin"] = 1 + ((ranks.rank(method="first") - .5) * 5 / ranks.transform("size")).astype(int)
    g["contribution"] = g.q_hit / g.q_hit.abs().groupby(cell).transform("sum")
    # rows = absolute-contribution fifth, columns = I + E fifth, both strongest first
    order = [5, 4, 3, 2, 1]
    counts = pd.crosstab(g.q_hit_bin, g.total_hit_bin).reindex(index=order, columns=order, fill_value=0)
    share = 100 * counts / counts.sum(axis=1).to_numpy()[:, None]
    return g, counts, share


# ----------------------------------------------------------------------------- drawing

def _matrix(fig, left, top, size, share, labels, numbers):
    ax = ss.axes(fig, left, top, size, size)
    n = len(labels)
    edges = np.arange(n + 1) - .5
    ax.pcolormesh(edges, edges, share, cmap=SHARE, norm=Normalize(0, 100), edgecolors="face", linewidth=.15)  # vector tiles
    ax.set(xlim=(-.5, n - .5), ylim=(n - .5, -.5))
    if numbers:
        for (r, c), v in np.ndenumerate(share):
            ax.text(c, r, f"{v:.0f}%", ha="center", va="center", fontsize=6, color="white" if v > 50 else ss.INK)
    ax.set(xticks=range(n), yticks=range(n), xticklabels=labels, yticklabels=labels, xlabel="I + E rank")
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    return ax


def draw_A(fig):
    g, counts, share = concordance()
    for s, x in zip("ABC", (2, 184, 348)):   # fifths matrix, three-band matrix, scatter
        ss.letter(fig, x, 3 + ss.LETTER_DROP, s)
    ss.title_bar(fig, 2, 178, 3, "Synapse:", "I + E rank vs contribution rank, fifths")
    ss.title_bar(fig, 184, 342, 3, "Synapse:", "the same in three strength bands")
    ss.title_bar(fig, 348, 506, 3, "Synapse:", "signed contribution against I + E")
    top, size = 22, 104
    ax = _matrix(fig, 44, top, size, share.to_numpy(), ["strong", "Q4", "inter.", "Q2", "weak"], False)
    ax.set_ylabel("absolute contribution rank")
    three = [0, 2, 4]
    ax = _matrix(fig, 208, top, size, share.to_numpy()[np.ix_(three, three)], ["strong", "inter.", "weak"], True)
    # colour bar between the two matrices
    edges = np.linspace(0, 100, 65)
    for left in (154, 318):   # one colour bar per matrix
        bar = ss.axes(fig, left, top + 20, 5, size - 40)
        bar.pcolormesh([0, 1], edges, ((edges[:-1] + edges[1:]) / 2)[:, None], cmap=SHARE, norm=Normalize(0, 100),
                       edgecolors="face", linewidth=.15)
        bar.set(xticks=[], yticks=[0, 50, 100])
        bar.yaxis.tick_right()
        bar.yaxis.set_label_position("right")
        bar.set_ylabel("share of row (%)", labelpad=2)
        for side in bar.spines.values():
            side.set_visible(False)

    ax = ss.axes(fig, 376, top, 124, size)
    x, y = g.total_hit, g.contribution
    other = ~g.total_hit_bin.isin([1, 3, 5])
    ss.dots(ax, x[other], y[other], ss.NULL, size=1.6, alpha=.6)
    for name, q in im.BANDS.items():
        sel = g.total_hit_bin == q + 1
        agree = sel & (g.q_hit_bin == q + 1)
        ss.dots(ax, x[sel & ~agree], y[sel & ~agree], COLOR[name], size=2., alpha=.3)
        ss.dots(ax, x[agree], y[agree], COLOR[name], size=2.2, zorder=3)
    ax.axhline(0, color=ss.GRAY, lw=.4, ls=(0, (1, 1.5)), zorder=0)
    ax.set_yscale("symlog", linthresh=LINTHRESH)
    ax.set_yticks([-.5, -.05, -.005, 0, .005, .05, .5], ["−.5", "−.05", "−.005", "0", ".005", ".05", ".5"])
    ax.minorticks_off()
    ax.set(xlim=(0, None), xlabel="I + E (pA)", ylabel="signed contribution")
    handles = [Line2D([], [], ls="", marker="o", ms=2.6, mew=0, color=ss.INK, label="same band in both"),
               Line2D([], [], ls="", marker="o", ms=2.6, mew=0, color=ss.INK, alpha=.3, label="I + E band only")]
    ax.legend(handles=handles, loc="center right", fontsize=5.5, handletextpad=.1, borderpad=0)
    for j, name in enumerate(BAND_NAMES):
        ax.text(.99, .98 - .085 * j, name.lower(), color=COLOR[name], fontsize=6, fontweight="bold",
                transform=ax.transAxes, ha="right", va="top")


B_RIGHT = 273.6                    # right end of the panel B title bar
HEAT = dict(left=30, top=170, width=206, height=48)
SCATTER = dict(left=32, width=44, height=37, step_x=58, bar_left=226, bar_width=44)
STRIPS = (237, 317, 397)          # top of the title bar of rows E, F and G; the axes start 24 pt lower, under the band names
ROW_TITLE = {"F": "intermediate hotspot contribution tracks DA update",
             "G": "intermediate inhibitory fraction tracks DA update",
             "H": "within-cell sign variability tracks magnitude of DA update"}   # the Fig. 5 F–H titles


def draw_B(fig):
    mice, tests, heat = ranked()
    rule = "net_hits"
    ss.letter(fig, 2, 152 + ss.LETTER_DROP, "D")
    ss.title_bar(fig, 2, B_RIGHT, 152, "Synapse:", "Fig. 5 E–H ranked by absolute contribution")

    h = heat[heat.rank_by == rule]
    grid = h.pivot(index="decile", columns="width", values="rho")
    ax = ss.axes(fig, HEAT["left"], HEAT["top"], HEAT["width"], HEAT["height"])
    ax.pcolormesh(np.r_[grid.columns - .5, grid.columns.max() + .5], np.r_[grid.index - .5, grid.index.max() + .5], grid.to_numpy(),
                  norm=Normalize(-1, 1), cmap=RHO, edgecolors="face", linewidth=.15)  # vector tiles
    ax.set(xlim=(grid.columns.min() - .5, grid.columns.max() + .5), ylim=(10.5, .5))
    for holm, marker, size in [(False, "o", 1.5), (True, "*", 3.4)]:
        z = h[(h.p < .05) & ((h.holm < .05) == holm)]
        ax.plot(z.width, z.decile, ls="", marker=marker, ms=size, mew=0, color="white")
    ax.set(xticks=range(10, 32, 3), yticks=[1, 4, 7, 10], xlabel="last EP-only trials in the DA slope",
           ylabel="strength decile")
    bar = ss.axes(fig, HEAT["left"] + HEAT["width"] + 8, HEAT["top"], 5, HEAT["height"])
    edges = np.linspace(-1, 1, 65)
    bar.pcolormesh([0, 1], edges, ((edges[:-1] + edges[1:]) / 2)[:, None], cmap=RHO, norm=Normalize(-1, 1),
                   edgecolors="face", linewidth=.15)
    bar.set(xticks=[], yticks=[-1, 0, 1])
    bar.yaxis.tick_right()
    bar.yaxis.set_label_position("right")
    bar.set_ylabel("Spearman ρ", labelpad=2)
    for side in bar.spines.values():
        side.set_visible(False)

    for row, (panel, (xlabel, ylabel, _)) in enumerate(ROWS.items()):
        top = STRIPS[row] + 24
        bars = ss.axes(fig, SCATTER["bar_left"], top, SCATTER["bar_width"], SCATTER["height"])
        ss.letter(fig, 2, STRIPS[row] + ss.LETTER_DROP, "EFG"[row])
        ss.title_bar(fig, 2, B_RIGHT, STRIPS[row], "Synapse & Circuit:", ROW_TITLE[panel])
        marks = []
        for j, band in enumerate(BAND_NAMES):
            g = mice[(mice.rank_by == rule) & (mice.band == band)].dropna(subset=[panel])
            t = tests[(tests.rank_by == rule) & (tests.band == band) & (tests.panel == panel)].iloc[0]
            ax = ss.axes(fig, SCATTER["left"] + SCATTER["step_x"] * j, top, SCATTER["width"], SCATTER["height"])
            x, y = g[panel] * (100 if panel == "F" else 1), g.slope.abs() if panel == "H" else g.slope
            ss.fit(ax, x, y, COLOR[band])
            ss.dots(ax, x, y, COLOR[band], size=3.2, zorder=3)
            ax.margins(.12)
            ax.set(ylim=(0, .14) if panel == "H" else (-.1, .145), yticks=[0, .1] if panel == "H" else [-.1, 0, .1])
            ax.text(.5, 1.0, ss.stars(t.p), transform=ax.transAxes, ha="center", va="bottom", fontsize=6)
            if True:   # band names on every row
                ss.text(fig, SCATTER["left"] + SCATTER["step_x"] * j + SCATTER["width"] / 2, top - 14, band.lower(),
                        size=6.5, color=COLOR[band], weight="bold", ha="center")
            if j == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.set_yticklabels([])
            if j == 1:
                ax.set_xlabel(xlabel)
            marks.append((j, t.rho, ss.stars(t.p), COLOR[band]))
        # Fig. 5 style: bars start from zero at the bottom (positive ρ) or at the top (negative ρ)
        rho = np.array([m[1] for m in marks])
        down = (rho <= 0).all()
        assert down or (rho >= 0).all(), "bands differ in sign: draw this row on a −1 to 1 axis"
        for j, r, star, color in marks:
            bars.bar(j, r, color=color, width=.68)
            bars.text(j, r - .04 if down else r + .04, star, ha="center", va="top" if down else "bottom", fontsize=6)
        bars.set(xticks=range(3), xticklabels=[SHORT[b] for b in BAND_NAMES], xlim=(-.6, 2.6),
                 ylim=(-1.3, 0) if down else (0, 1.3), yticks=[-1, -.5, 0] if down else [0, .5, 1], ylabel="Spearman ρ")
        bars.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace("0.", "."))
        bars.tick_params(axis="x", length=0)
        if down:   # the zero line is the top edge
            bars.spines["bottom"].set_visible(False)
            bars.spines["top"].set_visible(True)


CURVE = dict(letter=278, bar=290, left=314, width=186, height=36, step=45)   # 9 pt between rows for the row name   # C and D fill the right of B, down to the artboard edge


def _curves(fig, letter, top, rank, xlabel=True):
    _, stats = cutoffs()
    ss.letter(fig, CURVE["letter"], top + ss.LETTER_DROP, letter)
    ss.title_bar(fig, CURVE["letter"], 506, top, "Synapse:", f"cutoff sensitivity, {RANK_TITLE[rank]}")
    levels = sorted(stats.sd.unique())
    first = top + 22
    for k, (panel, (_, _, name)) in enumerate(ROWS.items()):
        ax = ss.axes(fig, CURVE["left"], first + CURVE["step"] * k, CURVE["width"], CURVE["height"])
        ax.axhline(0, color=ss.GRAY, lw=.4)
        ax.axvline(LEVEL, color=ss.GRAY, lw=.4, ls=(0, (1, 1.5)))
        for band in BAND_NAMES:
            z = stats[(stats["rank"] == rank) & (stats.band == band) & (stats.panel == panel)].sort_values("sd")
            ax.plot(z.sd, z.rho, color=COLOR[band], lw=.75, zorder=2)
            hit = z.p < .05
            ax.plot(z.sd[~hit], z.rho[~hit], ls="", marker="o", ms=2.8, mew=.6, mfc="white", mec=COLOR[band], zorder=3)
            ax.plot(z.sd[hit], z.rho[hit], ls="", marker="o", ms=3.2, mew=0, color=COLOR[band], zorder=4)
        rho = stats[(stats["rank"] == rank) & (stats.panel == panel)].rho
        lo, hi = min(rho.min(), 0), max(rho.max(), 0)          # each row on its own range, zero always shown
        pad = .1 * (hi - lo)
        ax.set(xlim=(levels[0] - .9, levels[-1] + .9), ylim=(lo - pad, hi + pad), xticks=levels)
        ax.set_yticks([v for v in (-1, -.5, 0, .5, 1) if lo - pad <= v <= hi + pad])
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace("0.", "."))
        ax.set_xticklabels([f"{v:g}" for v in levels] if k == 2 else [])
        ss.text(fig, CURVE["left"] + CURVE["width"], first + CURVE["step"] * k - 1.5, name, size=5.5, ha="right", va="bottom")
        if k == 1:
            ax.set_ylabel("Spearman ρ with DA slope")
        if k == 2 and xlabel:
            ax.set_xlabel("control percentile cutoff")
    # key: band colours, then filled = p < .05
    x = CURVE["left"]
    for band in BAND_NAMES:
        t = ss.text(fig, x, top + 10, SHORT[band], size=5.5, color=COLOR[band], weight="bold")
        x += 5.5 * .55 * len(SHORT[band]) + 5
    key = ss.axes(fig, x + 4, top + 9, CURVE["left"] + CURVE["width"] - x - 4, 8)
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.set_axis_off()
    key.plot(.06, .5, marker="o", ms=3.2, mew=0, color=ss.INK)
    key.text(.11, .5, "p < .05", va="center", fontsize=5.5)
    key.plot(.36, .5, marker="o", ms=2.8, mew=.6, mfc="white", mec=ss.INK)
    key.text(.41, .5, "n.s.", va="center", fontsize=5.5)


def draw_C(fig):
    _curves(fig, "H", 152, "sum", xlabel=False)   # the x label is under D


def draw_D(fig):
    _curves(fig, "I", 311, "net")


PANELS = {"A-C": draw_A, "D-G": draw_B, "H": draw_C, "I": draw_D}
LETTERS = {"A": "A-C", "B": "D-G", "C": "H", "D": "I"}   # group letter used in the code and notes -> letters on the figure


def figure():
    with ss.style():
        return ss.build(PANELS)


def export():
    return ss.export("supp21", PANELS, notes=notes())


# ----------------------------------------------------------------------------- notes

def _p(p):
    return "n/a" if not np.isfinite(p) else "<.001" if p < .001 else f"{p:.3f}".replace("0.", ".")


def _tests(t):
    """'band ρ, p' for the three bands of one panel row."""
    return "; ".join(f"{r.band.lower()} ρ = {r.rho:+.2f}, p = {_p(r.p)}" + (f", Holm p = {_p(r.holm)}" if hasattr(r, "holm") else "")
                     + f" ({int(r.mice)} mice)" for r in t.itertuples())


def notes():
    """Rows (panel, item, value) of the parameter table: everything the artboard does not state."""
    g, counts, share = concordance()
    mice, tests, heat = ranked()
    _, stats = cutoffs()
    lo, hi = audit.SELECT_MS
    rule = (f"Kept sweeps only: a sweep is kept when its outward or inward peak in {lo:g}–{hi:g} ms exceeds the "
            f"{LEVEL:g}th percentile of the map's no-stimulus peaks, per direction (default pipeline). Hotspots need ≥1 kept sweep.")
    strong = g.total_hit_bin == 5
    both = strong & (g.q_hit_bin == 1)
    diagonal = {name: (int(counts.loc[q + 1, q + 1]), float(share.loc[q + 1, q + 1])) for name, q in im.BANDS.items()}
    rows = [
        ("A", "data", f"{len(g)} hotspots in {g.groupby(['animal', 'cell']).ngroups} cells of {g.animal.nunique()} mice "
                      "(the mice with paired DA recordings). " + rule),
        ("A", "ranks", "Within each cell, hotspots are split into fifths by I + E (columns) and by absolute net contribution "
                       "(rows), both on the kept-sweep mean. Strong = top fifth, inter. = middle fifth, weak = bottom fifth."),
        ("A", "matrices", "Colour (and number, right matrix) = percent of the hotspots of a contribution fifth that fall in each "
                          "I + E fifth; rows of the left matrix sum to 100%. The right matrix shows three of the five fifths "
                          "with the same denominators. Same band in both rankings: "
                          + "; ".join(f"{n.lower()} {c} hotspots ({v:.1f}%)" for n, (c, v) in diagonal.items()) + "."),
        ("A", "scatter", "One dot per hotspot: signed contribution (net peak over the summed absolute net peaks of the cell) "
                         f"against I + E. Y axis linear within ±{LINTHRESH:g}, logarithmic beyond. Colour = I + E band; solid = the "
                         "contribution ranking gives the same band, pale = it does not; grey = second and fourth I + E fifths. "
                         f"{int(both.sum())} of {int(strong.sum())} strong I + E hotspots are weak by contribution "
                         f"({100 * both.sum() / max(1, strong.sum()):.1f}%)."),
        ("A", "test", "None. Descriptive."),
    ]
    t = tests[tests.rank_by == "net_hits"]
    h = heat[heat.rank_by == "net_hits"]
    rows += [
        ("B", "data", "Same analysis as Fig. 5 E–H, with strength ranked by absolute net contribution instead of I + E. "
                      + rule + " Rank and score use the same sweeps. One value per mouse (cells averaged within mouse)."),
        ("B", "top: heat map", "Spearman ρ across mice between the signed contribution carried by each strength decile "
                               "(10 = strongest) and the DA slope over the last 10 to 31 EP-only trials. White dot = p < .05 "
                               f"(exact rank test, {int((h.p < .05).sum())} of {len(h)} tiles), white star = Holm p < .05 over "
                               f"all {len(h)} tiles ({int((h.holm < .05).sum())} tiles)."),
        ("B", "rows", "Strong, intermediate, weak = top, middle and bottom fifth by rank. X: summed signed contribution of the "
                      "band, percent of inhibitory hotspots in the band, and SD of the sign index within the band (cells with "
                      "≥10 hotspots). Y: DA slope over the last 20 EP-only trials (absolute value in the bottom row). "
                      "Line and band = least-squares fit ± 1 SEM. Bars = Spearman ρ."),
        ("B", "marks", "Two-sided exact rank test on Spearman ρ, not corrected (n.s. p ≥ .05, * p < .05, ** p < .01, *** p < .001). "
                       "Holm values are over the nine tests of the panel."),
    ]
    for panel, (_, _, name) in ROWS.items():
        rows.append(("B", name, _tests(t[t.panel == panel].set_index("band").loc[BAND_NAMES].reset_index())))
    for letter, rank in (("C", "sum"), ("D", "net")):
        s = stats[stats["rank"] == rank]
        levels = sorted(s.sd.unique())
        rows += [
            (letter, "data", f"The three associations of Fig. 5 F–H, hotspots ranked by {RANK[rank]}, with the kept-sweep "
                             f"cutoff set at the {', '.join(f'{v:g}' for v in levels)}th percentile of the control peaks. "
                             f"Dotted line = the default ({LEVEL:g}). Hotspots need ≥1 kept sweep at that cutoff; rank and score "
                             "use the same sweeps."),
            (letter, "marks", "Filled marker = p < .05, open = n.s. (two-sided exact rank test on Spearman ρ across mice, "
                              "not corrected). Sign-index spread is tested against |DA slope|."),
        ]
        for panel, (_, _, name) in ROWS.items():
            z = s[s.panel == panel]
            rows.append((letter, name, " | ".join(
                f"P{level:g}: " + ", ".join(
                    f"{b.lower()} {r.rho:+.2f} (p {_p(r.p)}, n {int(r.mice)})"
                    for b in BAND_NAMES for r in z[(z.sd == level) & (z.band == b)].itertuples())
                for level in levels)))
    return ss.reletter(rows, LETTERS)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    files = export()
    pd.set_option("display.width", 200, "display.max_columns", 30)
    _, counts, share = concordance()
    print("A · counts (rows = contribution fifth, columns = I + E fifth, strongest first)\n", counts)
    print("B · tests\n", ranked()[1].query("rank_by == 'net_hits'"))
    print("C, D · p by cutoff\n", cutoffs()[1].pivot_table(index=["rank", "panel", "band"], columns="sd", values="p").round(3))
    print(*files, sep="\n")
