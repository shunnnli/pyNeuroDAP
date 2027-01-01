"""Supp 18 · dmdSpotSelection: how hotspots are called and how their sweeps are selected.

A  schematic, step 1: spot mean, control mean and the charge z that calls a hotspot.
B  example null spots and hotspots of three maps, drawn like Fig. 5C.
C  schematic, step 2: kept and rejected sweeps of one hotspot.
D  ten example hotspots of SL455 cell 2 with kept and rejected sweeps, out to the control window.
E  control window against stimulation window, one dot per mouse.

Step 1 reruns `detect_evoked_hotspots` of `Shun_dmd_analysis.ipynb` on every QC'd final-depth spot,
because the cached hotspot table holds hotspots only. Step 2 uses `retained.py` and
`switching.sweep_peaks`. D and E port the `kept_rank`, `kept_examples` and `all_thresholds` cells
of notebook B. The artboard carries no parameters: `notes()` holds them, computed.
"""

import ast
import contextlib
import functools
import io
import json
import re
import sys

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy.stats import wilcoxon

import retained
import supp_style as ss
import switching as sw
import unified as un
from dmd_source import OUT, ROOT, source

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
with mpl.rc_context():  # importing the lab package applies a seaborn theme: keep the caller's settings
    from pyNeuroDAP.plots import plotScatterBar  # noqa: E402

NAME = "supp18"
HOT = ss.INK             # hotspot traces in B
NULL_MEAN = "#8f98a3"    # null-spot means in B, rejected marks in C
REJECTED = "#b4bcc5"     # rejected sweeps in C and D
CUT = "#5f6b76"          # cutoff lines in C and D
STIM = "#fbd5d2"         # 0–5 ms after stimulus onset, as in Fig. 5C
SELECT_TINT, CONTROL_TINT = "#dff3e4", "#e6e6e6"   # selection window in pastel green, control window in neutral grey
SELECT = "#7fcb95"       # the same green at full strength: stimulation bars and dots in E
SLATE = "#4a5a78"
FIG5_CELL = ("SL455", 2)
# Null spots at these quantiles of z among the null spots of a map, hotspots likewise.
NULL_Q, HOT_Q = (.1, .5, 1.), (0., .5, .9)
# Notebook B, cell `kept_examples`: one hotspot per I + E decile of SL455 cell 2.
EXAMPLE_IDS = [907, 908, 209, 472, 588, 567, 586, 817, 627, 721]
DECILE_COLORS = [ss.WEAK] * 2 + [ss.INTER] * 4 + [ss.STRONG] * 4
# A, right column: besides the example spot, spots of the cell at these quantiles of the largest
# deflection of their spot mean inside the control window (after removing a straight line, so that the
# tail of a response does not count), so that some carry a spontaneous event there.
CONTROL_Q = (.5, .99, .25, 1., .97)
CELL = ["animal", "results_folder", "cell"]
# E: (control column, stimulation column, y label, title, colour, number format, unit)
MEASURES = [
    ("ctrl_rate", "resp_rate", "sweeps above cutoff (%)", "success rate", SELECT, "{:.1f}", "%"),
    ("ctrl_charge", "resp_charge", "charge per sweep (pC)", "absolute charge", SELECT, "{:.3f}", " pC"),
    ("ctrl_amp", "resp_amp", "largest peak (pA)", "absolute amplitude", SELECT, "{:.2f}", " pA"),
    ("ctrl_epsc", "resp_epsc", "inward peak (pA)", "mean EPSC amplitude", ss.EPSC, "{:.2f}", " pA"),
    ("ctrl_ipsc", "resp_ipsc", "outward peak (pA)", "mean IPSC amplitude", ss.IPSC, "{:.2f}", " pA"),
]


# ---------------------------------------------------------------------------------- data

@functools.lru_cache(None)
def namespace():
    # The source cells set their own rcParams. Keep them out of the figure being drawn.
    with mpl.rc_context():
        return source()[0]


@functools.lru_cache(None)
def full_cache():
    """All QC'd sweeps of every final-depth spot, hotspot or not."""
    return pd.read_pickle(retained.FULL_CACHE)


@functools.lru_cache(None)
def setting(cell_id, name):
    """A literal assigned in a source notebook cell that `source()` does not run."""
    notebook = json.loads((ROOT / "notebooks/Shun_dmd_analysis.ipynb").read_text())
    code = next("".join(c["source"]) for c in notebook["cells"] if c.get("id") == cell_id)
    return ast.literal_eval(re.search(rf"(?m)^{name}\s*=\s*(.+?)\s*(?:#.*)?$", code).group(1))


def mean_null_trace(records):
    """Port of the source notebook's `mean_null_trace` (cell aad1b520)."""
    ns = namespace()
    return np.nanmean(np.stack([ns["baseline_corrected_mean"](r["traces"], r["time_ms"]) for r in records]), axis=0)


@functools.lru_cache(None)
def calls():
    """Every tested spot with its charge-excess z and hotspot call.

    `all_hotspot_pretype_df.csv` is the table the source notebook scores. The hotspots of the result
    must be the rows of `hotspot_metrics_df.csv`, with the same z.
    """
    ns = namespace()
    pre = pd.read_csv(OUT / "all_hotspot_pretype_df.csv")
    with contextlib.redirect_stdout(io.StringIO()):
        scored = ns["detect_evoked_hotspots"](pre, full_cache())
    group = {a: g for g in ("random", "reward", "punish") for a in ns[g + "_animals"]}
    assert setting("40bd604e", "HOTSPOT_TYPE") == "evoked" and setting("40bd604e", "EXCLUDE_ANIMALS")
    excluded = setting("40bd604e", "ANIMALS_TO_EXCLUDE")
    scored = scored[scored.final_depth.ge(ns["MIN_FINAL_DEPTH"]) & ~scored.animal.isin(excluded)].copy()
    scored["group"] = scored.animal.map(group)
    hot = pd.read_csv(OUT / "hotspot_metrics_df.csv")
    keys = retained.LEVEL + ["spot_order"]
    both = scored[scored.is_hotspot].merge(hot[keys + ["charge_excess_z"]], on=keys, validate="1:1",
                                           suffixes=("", "_table"))
    assert len(both) == len(hot) == scored.is_hotspot.sum()
    np.testing.assert_allclose(both.charge_excess_z, both.charge_excess_z_table, atol=1e-9)
    return scored.reset_index(drop=True)


def criteria():
    ns = namespace()
    return dict(response=ns["DETECTION_WINDOW_MS"], gap=ns["DETECTION_CONTROL_GAP_MS"],
                baseline=ns["HOTSPOT_CRITERIA"]["baseline_ms"], criterion=ns["DETECTION_CRITERION"],
                z=ns["DETECTION_MIN_CHARGE_Z"], vhold=ns["TARGET_VHOLD_MV"],
                min_sweeps=ns["MIN_SWEEPS_PER_HOTSPOT"], min_depth=ns["MIN_FINAL_DEPTH"],
                rs=setting("02670a2f", "SWEEP_QC_LIMITS")["Rs"], plot=ns["PLOT_WINDOW_MS"])


@functools.lru_cache(None)
def spot_examples():
    """B: three maps, three null spots and three hotspots each, picked by z quantile.

    Maps: the one with the most tested spots in each task group, without the Fig. 5 cell.
    Control mean: the control window of the baseline-corrected mean trace, averaged over every
    tested spot of the map and laid on the response window, as `plot_null` draws it in the source.
    """
    ns, z = namespace(), calls()
    response = tuple(ns["DETECTION_WINDOW_MS"])
    blocks = []
    for task in ("random", "reward", "punish"):
        g = z[z.group.eq(task) & ~(z.animal.eq(FIG5_CELL[0]) & z.cell.eq(FIG5_CELL[1]))]
        size = g.groupby(CELL).size()
        cell = g.set_index(CELL).loc[[size.idxmax()]].reset_index()
        records = [full_cache()[ns["hotspot_trace_key"](r)] for r in cell.to_dict("records")]
        time = np.asarray(records[0]["time_ms"], float)
        _, controls = ns["detection_windows"](time)
        assert len(controls) == 1
        null = mean_null_trace(records)
        mask = (time >= controls[0][0]) & (time <= controls[0][1])
        control = (time[mask] + response[0] - controls[0][0], null[mask])
        spots = []
        for hot, quantiles in ((False, NULL_Q), (True, HOT_Q)):
            pool = cell[cell.is_hotspot.eq(hot) & cell.charge_excess_z.notna()]
            pool = pool.sort_values("charge_excess_z", kind="stable").reset_index(drop=True)
            for q in quantiles:
                row = pool.iloc[int(round(q * (len(pool) - 1)))]
                rec = full_cache()[ns["hotspot_trace_key"](row.to_dict())]
                sweeps = ns["baseline_corrected_sweeps"](rec["traces"], rec["time_ms"])
                spots.append(dict(spot=int(row.spot_idx), z=float(row.charge_excess_z), hot=hot,
                                  quantile=q, time=np.asarray(rec["time_ms"], float), sweeps=sweeps))
        blocks.append(dict(animal=cell.animal[0], cell=int(cell.cell[0]), task=task, spots=spots,
                           control=control, tested=len(cell), hotspots=int(cell.is_hotspot.sum())))
    return blocks


@functools.lru_cache(None)
def step1_example():
    """A: the first cell of B, its strongest example hotspot, and the null distribution of the cell.

    Recomputes the criterion of `cell_control_reference` and `spot_detection_metrics` step by step:
    one control-window and one response-window charge density per spot, each from the spot's
    baseline-levelled sweep average. Both must reproduce the reference and the z of `calls()`.
    """
    ns, z = namespace(), calls()
    block = spot_examples()[0]
    spot = block["spots"][-1]
    cell = z[z.animal.eq(block["animal"]) & z.cell.eq(block["cell"])]
    assert len(cell) == block["tested"] and cell.groupby(retained.LEVEL).ngroups == 1
    records = [full_cache()[ns["hotspot_trace_key"](r)] for r in cell.to_dict("records")]
    time = np.asarray(records[0]["time_ms"], float)
    response, controls = ns["detection_windows"](time)
    assert len(controls) == 1
    means = np.stack([ns["baseline_corrected_mean"](r["traces"], r["time_ms"]) for r in records])
    control = np.array([ns["control_densities"](m, time, controls)["charge"] for m in means])
    density = np.array([ns["charge_density_pc_per_ms"](m, time, response) for m in means])
    level, spread = float(np.median(control)), ns["scaled_mad"](control)
    (reference,) = ns["cell_control_reference"](cell, full_cache()).values()
    assert np.isclose(level, reference["charge_centre"]) and np.isclose(spread, reference["charge_spread"])
    response_z = (density - level) / spread
    np.testing.assert_allclose(response_z, cell.charge_excess_z, atol=1e-9)
    assert np.array_equal(response_z > ns["DETECTION_MIN_CHARGE_Z"], cell.is_hotspot)
    null = mean_null_trace(records)
    mask = (time >= controls[0][0]) & (time <= controls[0][1])
    np.testing.assert_allclose(null[mask], block["control"][1])
    ids = cell.spot_idx.to_numpy()
    index = int(np.flatnonzero(ids == spot["spot"])[0])
    assert np.isclose(response_z[index], spot["z"])
    control_z = (control - level) / spread
    inside = means[:, mask]
    line = np.polynomial.polynomial.polyfit(time[mask], inside.T, 1)
    deflection = np.abs(inside - np.polynomial.polynomial.polyval(time[mask], line)).max(1)
    others = np.flatnonzero(ids != spot["spot"])
    order = others[np.argsort(deflection[others], kind="stable")]
    picks = [int(order[round(q * (len(order) - 1))]) for q in CONTROL_Q]
    assert len(set(picks)) == len(picks)
    stack = [dict(spot=int(ids[i]), mean=means[i], control_z=float(control_z[i]), z=float(response_z[i]),
                  deflection=float(deflection[i]),
                  hot=bool(cell.is_hotspot.to_numpy()[i])) for i in [index] + picks]
    return dict(animal=block["animal"], cell=block["cell"], task=block["task"], spot=spot, time=time,
                stack=stack, null=null, laid=block["control"],
                response=tuple(response), control=tuple(controls[0]), level=level, spread=spread,
                control_z=control_z, response_z=response_z,
                density=float(density[index]), hot=cell.is_hotspot.to_numpy())


def sweep_peaks(rec, response=None):
    """`switching.sweep_peaks` on the unified preprocessing of the default pipeline."""
    t, y = un.preprocess(rec)
    return (t, y, *un.window_peaks(t, y, response or sw.RESPONSE_MS), *un.window_peaks(t, y, sw.CONTROL_MS))


@functools.lru_cache(None)
def window_table():
    """E: one row per cell, control window against the equally long stimulation window.

    Ports `rank_kept` of notebook B (the `comparisons` rows of the percentile rule) and adds, over
    every sweep of every hotspot of the cell, the mean rectified charge and the mean inward and
    outward peak in the two windows. The peaks are those of `switching.sweep_peaks`.
    """
    ns = namespace()
    frame = pd.read_csv(OUT / "hotspot_metrics_df.csv")
    dt = None
    rows = []
    for key, g in frame.groupby(retained.LEVEL):
        peaks = [sweep_peaks(sw.trace(full_cache(), r)) for r in g.itertuples()]
        early = [sweep_peaks(sw.trace(full_cache(), r), response=retained.SELECT_MS)[2:4]
                 for r in g.itertuples()]
        # Columns: outward peak, inward peak. One row per sweep.
        response, control = [np.vstack([np.column_stack(p[j:j + 2]) for p in peaks]) for j in (2, 4)]
        select = np.vstack([np.column_stack(p) for p in early])
        cut = np.percentile(control, retained.PERCENTILE, axis=0)
        diagnostic = np.percentile(response, retained.PERCENTILE, axis=0)
        charge = {name: [] for name in ("ctrl", "resp", "ctrl_level", "resp_level")}
        for t, y, *_ in peaks:
            dt = float(np.median(np.diff(t)))
            for name, (lo, hi) in (("ctrl", sw.CONTROL_MS), ("resp", sw.RESPONSE_MS)):
                v = y[:, (t >= lo) & (t <= hi)]
                charge[name].append(abs(v).sum(1) * dt / 1000)
                # Each window around its own median, as the hotspot criterion measures charge.
                charge[name + "_level"].append(
                    ns["charge_density_pc_per_ms"](y, t, (lo, hi)) * (hi - lo))
        rows.append(dict(zip(retained.LEVEL, key)) | dict(
            hotspots=len(g), sweeps=len(control),
            ctrl_out=cut[0], ctrl_in=cut[1], resp_out=diagnostic[0], resp_in=diagnostic[1],
            ctrl_ipsc=control[:, 0].mean(), resp_ipsc=response[:, 0].mean(),
            ctrl_amp=control.max(1).mean(), resp_amp=response.max(1).mean(),
            ctrl_epsc=control[:, 1].mean(), resp_epsc=response[:, 1].mean(),
            ctrl_rate=100 * (control > cut).any(axis=1).mean(),
            resp_rate=100 * (response > cut).any(axis=1).mean(),
            select_rate=100 * (select > cut).any(axis=1).mean(),
            **{name + "_charge": np.concatenate(v).mean() for name, v in charge.items()}))
    table = pd.DataFrame(rows)
    assert not table.duplicated(CELL).any()
    return table


def paired(table, a, b):
    """Paired Wilcoxon signed-rank test of b against a on mouse means, and on cells."""
    mice = table.groupby("animal")[[a, b]].mean()
    return dict(mice=mice, n_mice=len(mice), n_cells=len(table),
                p_mice=wilcoxon(mice[b], mice[a]).pvalue, p_cells=wilcoxon(table[b], table[a]).pvalue,
                higher_mice=int((mice[b] > mice[a]).sum()), higher_cells=int((table[b] > table[a]).sum()))


@functools.lru_cache(None)
def cell_tables(animal, cell_id):
    """Hotspots of one cell with the kept-sweep mask and the cutoffs of `retained.detect`."""
    frame = pd.read_csv(OUT / "hotspot_metrics_df.csv")
    cell = frame[frame.animal.eq(animal) & frame.cell.eq(cell_id)]
    assert cell.groupby(retained.LEVEL).ngroups == 1
    masks, cuts = retained.detect(cell, full_cache())
    sites = retained.sites()
    sites = sites[sites.animal.eq(animal) & sites.cell.eq(cell_id)].copy()
    sites["decile"] = 1 + pd.qcut(sites.total_peak.rank(method="first"), 10, labels=False)
    return cell, masks, cuts, sites.set_index("spot_idx"), retained.cache()


def fig5_cell():
    return cell_tables(*FIG5_CELL)


def sweeps_of(spot, cell_key=FIG5_CELL):
    """Levelled, smoothed sweeps of one hotspot of a cell with the reason each is kept."""
    ns = namespace()
    cell, masks, cuts, sites, kept_cache = cell_tables(*cell_key)
    row = cell[cell.spot_idx.eq(spot)].iloc[0]
    t, y, out, inw, *_ = sweep_peaks(sw.trace(full_cache(), row), response=retained.SELECT_MS)
    hit = masks[row.name]
    assert np.array_equal(hit, kept_cache[ns["hotspot_trace_key"](row.to_dict())]["kept"]), spot
    inside = (t >= retained.SELECT_MS[0]) & (t <= retained.SELECT_MS[1])
    out_cut, in_cut = cuts[row.name]
    assert np.array_equal(out, y[:, inside].max(1)) and np.array_equal(inw, -y[:, inside].min(1))
    # A crossing counts unless it only continues a pre-stimulus crossing of the same cutoff.
    by_out = un.fresh_crossing(t, y, out_cut, retained.SELECT_MS)[2]
    by_in = un.fresh_crossing(t, -y, in_cut, retained.SELECT_MS)[2]
    assert np.array_equal(hit, by_out | by_in)
    s = sites.loc[spot]
    assert s.n_sweeps == hit.sum() and s.n_tested == len(hit)
    return dict(spot=spot, time=t, sweeps=y, kept=hit, decile=int(s.decile), total=float(s.total_peak),
                cuts=(out_cut, in_cut), out=out, inw=inw, by_out=by_out, by_in=by_in)


@functools.lru_cache(None)
def kept_examples():
    """D: the ten example hotspots of SL455 cell 2 under the default rule.

    Kept and rejected sweeps come from `retained.detect`. They must equal the retained trace cache.
    Deciles rank I + E of the retained table within the cell, as in notebook B.
    """
    cell, _, _, sites, _ = fig5_cell()
    spots = [sweeps_of(spot) for spot in EXAMPLE_IDS]
    assert [s["decile"] for s in spots] == list(range(1, 11))
    return spots, len(sites), len(cell)


@functools.lru_cache(None)
def step2_example():
    """C: the sweeps of the example spot of A under the selection rule.

    `late` marks rejected sweeps that cross a cutoff only after the selection window.
    """
    e = step1_example()
    s = sweeps_of(e["spot"]["spot"], (e["animal"], e["cell"]))
    s["animal"], s["cell"] = e["animal"], e["cell"]
    t, y = s["time"], s["sweeps"]
    after = (t > retained.SELECT_MS[1]) & (t <= sw.CONTROL_MS[1])
    out_cut, in_cut = s["cuts"]
    late_out, late_in = y[:, after].max(1), -y[:, after].min(1)
    s["late_out"], s["late_in"] = late_out, late_in
    s["late"] = ~s["kept"] & ((late_out > out_cut) | (late_in > in_cut))
    assert s["kept"].any() and (~s["kept"]).any()
    return s


def retention():
    s = retained.sites()
    dropped = pd.read_csv(OUT / "sites_unretained.csv")
    return dict(kept_sweeps=int(s.n_sweeps.sum()), sweeps=int(s.n_tested.sum() + dropped.n_tested.sum()),
                kept_sites=len(s), sites=len(s) + len(dropped), cells=s.groupby(CELL).ngroups,
                mice=s.animal.nunique())


# ---------------------------------------------------------------------------------- helpers

def num(v):
    return f"{v:g}".replace("-", "−")


def span(window):
    lo, hi = window
    return f"{num(lo)} to {num(hi)} ms" if lo < 0 else f"{num(lo)}–{num(hi)} ms"


def z_text(z, criterion):
    """Two decimals, or three when two would read as the criterion itself."""
    s = f"{z:+.2f}"
    return (f"{z:+.3f}" if float(s) == criterion else s).replace("-", "−")


def p_exact(p):
    return f"p = {p:.3f}" if p >= .01 else f"p = {p:.2g}" if p >= .0001 else f"p = {p:.1e}"


def at(x, y):
    """Figure fraction of a position in points from the top-left of the artboard."""
    return x / ss.W, 1 - y / ss.H


def key_line(fig, x, y, color, label, lw=1., width=9, size=5.5, **kw):
    fig.add_artist(Line2D([x / ss.W, (x + width) / ss.W], [1 - y / ss.H] * 2, color=color, lw=lw,
                          solid_capstyle="butt", transform=fig.transFigure, **kw))
    ss.text(fig, x + width + 2.5, y, label, size=size, va="center")


def arrow(fig, start, end, color=ss.INK, rad=0., lw=.6, head=5.):
    fig.add_artist(FancyArrowPatch(at(*start), at(*end), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=head, lw=lw, color=color, shrinkA=0, shrinkB=0,
                                   connectionstyle=f"arc3,rad={rad}", capstyle="butt", joinstyle="miter"))


def trace_axes(fig, left, top, width, xlim, ylim, scale):
    """Bare axes drawn at `scale` points per pA, so one scale bar serves every trace of a panel."""
    ax = ss.bare(ss.axes(fig, left, top, width, (ylim[1] - ylim[0]) * scale))
    ax.set(xlim=xlim, ylim=ylim)
    return ax


def scatter_bar(ax, groups, colors):
    """The lab's `plotScatterBar` (mean ± SEM bar, scattered dots) restyled for Fig. 5.

    Its jitter comes from the global NumPy generator, so that is seeded here and restored after.
    """
    state = np.random.get_state()
    np.random.seed(18)
    try:
        plotScatterBar([np.asarray(g, float) for g in groups], style="bar", ax=ax,
                       colors=[to_rgba(c) for c in colors], width=.62, scatter_alpha=1.,
                       scatter_size=2.8 ** 2, error_bar_width=.6)
    finally:
        np.random.set_state(state)
    for bar in ax.patches:
        bar.set(alpha=.4, linewidth=0, edgecolor="none", zorder=1)
    for dots in ax.collections:
        if hasattr(dots, "get_offsets") and len(dots.get_offsets()):
            dots.set(clip_on=False, zorder=3)
    for container in ax.containers:
        if hasattr(container, "lines"):                      # ErrorbarContainer
            _, caps, stems = container.lines
            for cap in caps:
                cap.set(markersize=3., markeredgewidth=.6, color=ss.INK, zorder=4)
            for stem in stems:
                stem.set(linewidth=.6, color=ss.INK, zorder=4)
    ax.tick_params(axis="x", length=0)


# ---------------------------------------------------------------------------------- panels

A_SCALE = .5      # points per pA, every trace of A
A_STEP = 12.      # pA between the stacked sweeps of A


def draw_A(fig):
    e = step1_example()
    t = e["time"]
    show = slice(None, None, 3)          # display only: every third sample
    xlim = (t[0], t[-1])
    response, control, baseline = e["response"], e["control"], criteria()["baseline"]
    ss.letter(fig, 2, 3 + ss.LETTER_DROP, "A")
    ss.title_bar(fig, 2, 166, 3, "Methods:", "step 1, hotspot or null spot")
    lefts, width, top = (18, 98), 66, 30
    per_ms = width / (xlim[1] - xlim[0])
    sweeps = e["spot"]["sweeps"]
    stacks = [(sweeps, [NULL_MEAN] * len(sweeps), .45),
              ([s["mean"] for s in e["stack"]],
               [HOT if s["spot"] == e["spot"]["spot"] else NULL_MEAN for s in e["stack"]], .8)]
    ylim = (-(len(sweeps) - 1) * A_STEP - 9, 18)
    # The spot means share the height of the sweeps, with one more row for the ellipsis.
    steps = (A_STEP, (len(sweeps) - 1) * A_STEP / len(e["stack"]))
    mean_top = top + (ylim[1] - ylim[0]) * A_SCALE + 11
    mean_ylim = (-6, 18)
    for k, (left, (traces, colors, lw)) in enumerate(zip(lefts, stacks)):
        ss.text(fig, left + width / 2, 13.5, ("spot mean", "control mean")[k], size=6.5, ha="center",
                weight="bold", color=(HOT, ss.CONTROL)[k])
        ax = trace_axes(fig, left, top, width, xlim, ylim, A_SCALE)
        mean = trace_axes(fig, left, mean_top, width, xlim, mean_ylim, A_SCALE)
        window, tint = ((response, SELECT_TINT), (control, CONTROL_TINT))[k]
        for a in (ax, mean):
            a.axvspan(*window, color=tint, lw=0, zorder=0)
        for i, (y, c) in enumerate(zip(traces, colors)):
            ax.plot(t[show], y[show] - i * steps[k], color=c, lw=lw, zorder=2 + (c == HOT))
        ss.text(fig, left + (np.mean(window) - xlim[0]) * per_ms, 22.5, ("response", "control")[k], size=5,
                ha="center")
        if k == 0:
            # The control window is the tail of the same sweeps.
            for a in (ax, mean):
                a.axvspan(*control, color=CONTROL_TINT, lw=0, zorder=0)
            ss.text(fig, left + (np.mean(control) - xlim[0]) * per_ms, 22.5, "control", size=5, ha="center")
            ax.plot(baseline, [ylim[1]] * 2, color=ss.INK, lw=.6, solid_capstyle="butt", clip_on=False)
            ss.text(fig, left + (np.mean(baseline) - xlim[0]) * per_ms, 22.5, "baseline", size=5, ha="center")
            mean.plot(t[show], sweeps.mean(0)[show], color=HOT, lw=1., zorder=3)
            mean.plot(*e["laid"], color=ss.CONTROL, lw=.7, zorder=4)
        else:
            inside = (t >= control[0]) & (t <= control[1])
            ax.text(np.mean(xlim), -len(traces) * steps[k], "⋮", ha="center", va="center", fontsize=7,
                    color=NULL_MEAN)
            # The control mean pools every tested spot of the cell, not only the spot on the left.
            ss.text(fig, left, 22.5, f"all {len(e['response_z'])} spots", size=5, weight="bold")
            mean.plot(t[show], e["null"][show], color=NULL_MEAN, lw=.8, zorder=3)
            mean.plot(t[inside], e["null"][inside], color=ss.CONTROL, lw=1.2, zorder=4)
        x = left + width / 2
        arrow(fig, (x, mean_top - 11), (x, mean_top - 2))
        ss.text(fig, x + 4, mean_top - 6.5, ("average", "average of all spots")[k], size=5, va="center")
    bottom = mean_top + (mean_ylim[1] - mean_ylim[0]) * A_SCALE
    # The control mean of the cell is laid on the response window of every spot (panel B).
    arrow(fig, (lefts[1] + (control[0] + 4 - xlim[0]) * per_ms, bottom - 1.5),
          (lefts[0] + (np.mean(response) - xlim[0]) * per_ms, bottom - 1.5), color=ss.CONTROL, rad=-.1)
    corner = (xlim[1] + 5, mean_ylim[0] - 2)
    mean.plot([corner[0] - 20, corner[0], corner[0]], [corner[1], corner[1], corner[1] + 10], color=ss.INK,
              lw=.5, clip_on=False, solid_capstyle="butt", solid_joinstyle="miter")
    mean.text(corner[0] - 10, corner[1] - 1, "20 ms", ha="center", va="top", fontsize=5)
    mean.text(corner[0] + 2, corner[1] + 5, "10 pA", ha="left", va="center", fontsize=5)

    # The call: response windows against the control windows of the same cell, on the z scale.
    hist = ss.axes(fig, 30, bottom + 27.5, 124, 16)
    ss.letter(fig, 2, bottom + 8.5 + ss.LETTER_DROP, "B")
    ss.title_bar(fig, 2, 166, bottom + 8.5, "Methods:", "response vs control charge z")
    lo, hi = np.floor(min(e["control_z"].min(), e["response_z"].min())), np.ceil(e["response_z"].max())
    assert e["control_z"].max() <= hi
    bins = np.arange(lo, hi + 1)
    hist.hist(e["control_z"], bins=bins, color="#c8c8c8", lw=0, zorder=1)
    hist.hist(e["response_z"], bins=bins, histtype="step", color=HOT, lw=.6, zorder=2)
    z = criteria()["z"]
    hist.axvline(z, color=ss.INK, lw=.5, ls=(0, (3, 2)), ymax=1.18, clip_on=False, zorder=3)
    upper = hist.get_xaxis_transform()
    hist.text(z - 1, 1.04, "null", ha="right", va="bottom", fontsize=5.5, color=NULL_MEAN, transform=upper)
    hist.text(z + 1, 1.04, "hotspot", ha="left", va="bottom", fontsize=5.5, color=HOT, weight="bold",
              transform=upper)
    hist.plot(e["spot"]["z"], .3, marker="v", ms=3.2, color=HOT, mew=0, transform=upper, clip_on=False)
    hist.text(e["spot"]["z"], .4, "this spot", ha="center", va="bottom", fontsize=5, transform=upper)
    hist.text(.99, .98, "control windows", ha="right", va="top", fontsize=5, color="#8c8c8c",
              transform=hist.transAxes)
    hist.text(.99, .6, "response windows", ha="right", va="top", fontsize=5, color=HOT,
              transform=hist.transAxes)
    hist.spines["left"].set_visible(False)
    hist.set(yticks=[], xlim=(lo, hi), xlabel="charge z")
    hist.locator_params(axis="x", nbins=5)


def draw_B(fig):
    ss.letter(fig, 172, 3 + ss.LETTER_DROP, "C")
    ss.title_bar(fig, 172, 506, 3, "Synapse:", "example null spots and hotspots of three cells")
    lo, hi = criteria()["plot"]
    pitch, scale = 22.5, 1.1         # points per row, points per pA
    step = pitch / scale             # pA between rows
    limit = .62 * step               # single sweeps are cut beyond this distance from their row
    for b, block in enumerate(spot_examples()):
        left = 220 + 108 * b
        ax = ss.bare(ss.axes(fig, left, 24, 70, 6 * pitch))
        ax.set(xlim=(lo, hi), ylim=(-5.5 * step, .5 * step))
        ss.text(fig, left + 35, 13.5, block["task"], size=6.5, ha="center", weight="bold",
                color=ss.TASK[block["task"]])
        ax.axvspan(0, 5, color=STIM, lw=0, zorder=0)
        for i, spot in enumerate(block["spots"]):
            t = spot["time"]
            show = (t >= lo) & (t <= hi)
            y = spot["sweeps"][:, show]
            color, faint = (HOT, HOT) if spot["hot"] else (NULL_MEAN, ss.NULL)
            single = np.where(abs(y) > limit, np.nan, y) - i * step
            ax.plot(t[show], single.T, color=faint, lw=.3, alpha=.22 if spot["hot"] else .6, zorder=1)
            ax.plot(t[show], y.mean(0) - i * step, color=color, lw=1., zorder=3)
            ax.plot(block["control"][0], block["control"][1] - i * step, color=ss.CONTROL, lw=.6, zorder=4)
            label = "Hotspot" if spot["hot"] else "Null spot"
            ax.text(lo - 3, -i * step + .17 * step, label, ha="right", va="center", fontsize=6, color=color)
            ax.text(lo - 3, -i * step - .2 * step, "z = " + z_text(spot["z"], criteria()["z"]),
                    ha="right", va="center", fontsize=5, color=color)
        if b == 2:
            ss.scale_bar(ax, hi - 12, -5.5 * step - 10, dx=10, dy=10, xlabel="10 ms", ylabel="10 pA")
    key_line(fig, 186, 166, HOT, "spot mean")
    key_line(fig, 186, 173, ss.CONTROL, "control mean", lw=.6)


C_SCALE = .345      # points per pA
C_STEP = 36.      # pA between stacked sweeps


def draw_C(fig):
    s = step2_example()
    t, y, kept = s["time"], s["sweeps"], s["kept"]
    out_cut, in_cut = s["cuts"]
    ss.letter(fig, 2, 181 + ss.LETTER_DROP, "D")
    ss.title_bar(fig, 2, 166, 181, "Methods:", "step 2, sweep selection")
    left, width, top = 18, 114, 202
    xlim = (-10., sw.CONTROL_MS[1])
    per_ms = width / (xlim[1] - xlim[0])
    show = np.flatnonzero((t >= xlim[0]) & (t <= xlim[1]))[::2]   # display only: every second sample
    inside = (t >= retained.SELECT_MS[0]) & (t <= retained.SELECT_MS[1])
    ylim = (-(len(y) - 1) * C_STEP - 14, 20)
    ax = trace_axes(fig, left, top, width, xlim, ylim, C_SCALE)
    mean_ylim = (-12, 26)
    mean_top = top + (ylim[1] - ylim[0]) * C_SCALE + 6
    mean = trace_axes(fig, left, mean_top, width, xlim, mean_ylim, C_SCALE)
    for a in (ax, mean):
        a.axvspan(*retained.SELECT_MS, color=SELECT_TINT, lw=0, zorder=0)
        a.axvspan(*sw.CONTROL_MS, color=CONTROL_TINT, lw=0, zorder=0)
    for window, label in ((retained.SELECT_MS, "selection"), (sw.CONTROL_MS, "control")):
        ss.text(fig, left + (np.mean(window) - xlim[0]) * per_ms, 194.5, label, size=5.5, ha="center")
    for i in range(len(y)):
        base = -i * C_STEP
        for cut in (out_cut, -in_cut):
            ax.plot(xlim, [base + cut] * 2, color=CUT, lw=.35, ls=(0, (3, 2)), zorder=1)
        color = REJECTED
        if kept[i]:
            # The peak that crosses its cutoff; the larger one, in cutoff units, when both do.
            outward = s["out"][i] / out_cut >= s["inw"][i] / in_cut
            color = ss.OUTWARD if outward else ss.INWARD
            where = np.flatnonzero(inside)[(y[i, inside].argmax() if outward else y[i, inside].argmin())]
            ax.plot(t[where], base + y[i, where], "o", ms=2.6, color=color, mew=0, zorder=4)
        ax.plot(t[show], base + y[i, show], color=color, lw=.6 if kept[i] else .5, zorder=3 if kept[i] else 2)
        ax.text(xlim[1] + 3, base, "kept" if kept[i] else "rejected", ha="left", va="center", fontsize=5.5,
                color=color if kept[i] else NULL_MEAN, weight="bold" if kept[i] else "normal")
    for cut in (out_cut, -in_cut):
        mean.plot(xlim, [cut] * 2, color=CUT, lw=.35, ls=(0, (3, 2)), zorder=1)
    mean.plot(t[show], y[kept][:, show].mean(0), color="black", lw=1., zorder=3)
    mean.text(xlim[1] + 3, 0, "mean of\nkept", ha="left", va="center", fontsize=5.5, linespacing=1.05)
    bottom = mean_top + (mean_ylim[1] - mean_ylim[0]) * C_SCALE
    key_line(fig, 18, bottom + 7, CUT, "cutoffs", lw=.5, ls=(0, (3, 2)))
    ss.scale_bar(mean, xlim[1] - 20, mean_ylim[0] - 26, dx=20, dy=20, xlabel="20 ms", ylabel="20 pA")


def draw_D(fig):
    spots, _, _ = kept_examples()
    ss.letter(fig, 172, 181 + ss.LETTER_DROP, "E")
    ss.title_bar(fig, 172, 506, 181, "Synapse:", "kept and rejected sweeps of ten example hotspots")
    for k, c in enumerate((ss.WEAK, ss.INTER, ss.STRONG)):
        fig.add_artist(Line2D([(186 + 4 * k) / ss.W, (189.4 + 4 * k) / ss.W], [1 - 194 / ss.H] * 2, color=c,
                              lw=.9, solid_capstyle="butt", transform=fig.transFigure))
    ss.text(fig, 200.5, 194, "kept", size=5.5, va="center")
    key_line(fig, 222, 194, REJECTED, "rejected", lw=.6)
    key_line(fig, 264, 194, "black", "mean of kept", lw=1.)
    lo, hi = -10., sw.CONTROL_MS[1]
    for n, spot in enumerate(spots):
        row, col = divmod(n, 5)
        ax = ss.axes(fig, 205 + 62 * col, 210 + 76 * row, 48, 51)
        t, y, kept = spot["time"], spot["sweeps"], spot["kept"]
        show = np.flatnonzero((t >= lo) & (t <= hi))[::2]   # display only: every second sample
        color = DECILE_COLORS[spot["decile"] - 1]
        ax.axvspan(*retained.SELECT_MS, color=SELECT_TINT, lw=0, zorder=0)
        ax.axvspan(*sw.CONTROL_MS, color=CONTROL_TINT, lw=0, zorder=0)
        for cut in (spot["cuts"][0], -spot["cuts"][1]):
            ax.axhline(cut, color=CUT, lw=.4, ls=(0, (3, 2)), zorder=1)
        ax.plot(t[show], y[~kept][:, show].T, color=REJECTED, lw=.35, zorder=2)
        ax.plot(t[show], y[kept][:, show].T, color=color, lw=.4, alpha=.8, zorder=3)
        ax.plot(t[show], y[kept][:, show].mean(0), color="black", lw=.9, zorder=4)
        ax.set(xlim=(lo, hi), xticks=[0, 50, 100])
        ax.locator_params(axis="y", nbins=4)
        ax.set_title(f"decile {spot['decile']}", color=color, fontsize=6, fontweight="bold")
        if col == 0:
            ax.set_ylabel("current (pA)")
    ss.text(fig, 205 + 62 * 2 + 24, 347.5, "time from stimulus onset (ms)", size=6, ha="center")


def draw_E(fig):
    table = window_table()
    ss.letter(fig, 2, 361 + ss.LETTER_DROP, "F")
    ss.title_bar(fig, 2, 506, 361, "Synapse:", "sweeps respond more in the stimulation window than in the control window")
    for i, (a, b, ylabel, title, color, _, _) in enumerate(MEASURES):
        left = 40 + 97.5 * i
        ax = ss.axes(fig, left, 393, 64, 72)
        test = paired(table, a, b)
        mice = test["mice"]
        scatter_bar(ax, [mice[a], mice[b]], [ss.GRAY, color])
        ax.set_xlim(-.6, 1.6)
        ax.set_ylim(0, 1.1 * mice.to_numpy().max())
        ax.set_xticks([0, 1], ["control", "stimulation"])
        ax.tick_params(axis="x", labelsize=6, pad=2)
        ax.locator_params(axis="y", nbins=4)
        ax.set_ylabel(ylabel)
        significant = test["p_mice"] < .05
        ss.bracket(ax, 0, 1, 1.03, ss.stars(test["p_mice"]), size=7 if significant else 6,
                   pad=-.03 if significant else .01)
        ss.text(fig, left + 32, 373, title, size=6.5, ha="center", weight="bold", color=color)


PANELS = {"A-B": draw_A, "C": draw_B, "D": draw_C, "E": draw_D, "F": draw_E}
LETTERS = {"A": "A-B", "B": "C", "C": "D", "D": "E", "E": "F"}   # group letter used in the code and notes -> letters on the figure


# ---------------------------------------------------------------------------------- notes

def compare(table, a, b, fmt, unit):
    """Mouse-level and cell-level text of one paired comparison, control window first."""
    t = paired(table, a, b)
    m = t["mice"]

    def pm(v):
        return f"{fmt.format(v.mean())} ± {fmt.format(v.sem())}{unit}"

    return (f"mice (n = {t['n_mice']}): control {pm(m[a])}, stimulation {pm(m[b])} (mean ± SEM of mouse "
            f"means), higher in {t['higher_mice']}/{t['n_mice']}, {p_exact(t['p_mice'])} "
            f"({ss.stars(t['p_mice'])}); cells (n = {t['n_cells']}): control {pm(table[a])}, stimulation "
            f"{pm(table[b])} (mean ± SEM of cells), higher in {t['higher_cells']}/{t['n_cells']}, "
            f"{p_exact(t['p_cells'])}")


def notes():
    """Parameter table for the pasteboard: (panel, item, value) rows, every value computed."""
    c, z, e, r, table = criteria(), calls(), step1_example(), retention(), window_table()
    hot = z[z.is_hotspot]
    s2 = step2_example()
    spots, ranked, hotspots = kept_examples()
    out_cut, in_cut = s2["cuts"]
    select, control, stim = span(retained.SELECT_MS), span(sw.CONTROL_MS), span(sw.RESPONSE_MS)
    blocks = spot_examples()
    limit = .62 * 22.5 / 1.1
    rows = [
        ("A", "what is drawn",
         f"Schematic from real traces of one cell: {e['animal']} cell {e['cell']} ({e['task']} mouse), the first "
         f"cell of B. Left column: the {len(e['spot']['sweeps'])} sweeps of spot {e['spot']['spot']} "
         f"(z = {z_text(e['spot']['z'], c['z'])}, the bottom row of that cell in B), each levelled on its "
         f"baseline, and below the arrow their average, the spot mean. Right column: the spot mean of that spot "
         f"(black) and of {len(e['stack']) - 1} other tested spots of the cell, taken at the "
         f"{', '.join(num(100 * q) for q in CONTROL_Q)}th percentiles of the largest deflection of the spot mean "
         f"from a straight line inside the control window, so that some carry a spontaneous event there (spots "
         f"{', '.join(str(s['spot']) + ' (' + format(s['deflection'], '.1f') + ' pA)' for s in e['stack'][1:])}); "
         f"below the arrow the average of the spot means of all {len(e['response_z'])} tested spots of the cell."),
        ("A", "control mean",
         f"The {span(e['control'])} section (red) of the average over all tested spots of the cell. Red arrow: "
         f"B lays this section on the response window of every spot of the cell, shifted by "
         f"{num(e['response'][0] - e['control'][0])} ms. It is drawn for comparison only; the call below uses "
         f"one control-window value per spot, not this trace."),
        ("A", "windows",
         f"baseline {span(c['baseline'])} (the median of each sweep over it is subtracted); response window "
         f"{span(e['response'])} after stimulus onset; control window {span(e['control'])} of the same sweeps, no "
         f"stimulus, {num(c['gap'])} ms after the response window and equally long"),
        ("A", "charge density",
         "summed |current − median of the window| of a spot mean, per ms of the window (pC/ms); measured in "
         "the response window and in the control window of every spot"),
        ("A", "charge z",
         f"z = (response density − null level) / null spread. Null level: median of the control-window densities "
         f"of all spots of the cell. Null spread: 1.4826 × their median absolute deviation. This cell: level "
         f"{e['level'] * 1000:.3f} fC/ms, spread {e['spread'] * 1000:.3f} fC/ms; spot {e['spot']['spot']}: "
         f"{e['density'] * 1000:.3f} fC/ms."),
        ("A", "criterion", f"hotspot: z > {num(c['z'])} (dashed line); null spot: z ≤ {num(c['z'])}. "
                           "Only the charge z decides."),
        ("A", "histogram",
         f"charge z of the {len(e['response_z'])} spots of the cell, bins of 1. Grey: control windows "
         f"(z from {num(round(e['control_z'].min(), 2))} to {num(round(e['control_z'].max(), 2))}). Outline: "
         f"response windows (z from {num(round(e['response_z'].min(), 2))} to "
         f"{num(round(e['response_z'].max(), 2))}; {int(e['hot'].sum())} hotspots, "
         f"{int((~e['hot']).sum())} null spots). Triangle: the spot of the left column."),
        ("A", "spots tested",
         f"every spot stimulated repeatedly in the final map (search depth ≥ {c['min_depth']}), sweeps at "
         f"{num(c['vhold'])} mV; sweeps with series resistance above {num(c['rs'])} MΩ dropped; at least "
         f"{c['min_sweeps']} sweeps per spot ({z.n_sweeps.min()}–{z.n_sweeps.max()} here)"),
        ("A", "n",
         f"{len(z):,} spots tested in {z.groupby(CELL).ngroups} cells of {z.animal.nunique()} mice: "
         f"{len(hot):,} hotspots in {hot.groupby(CELL).ngroups} cells and {len(z) - len(hot):,} null spots "
         f"({int(z.charge_excess_z.isna().sum())} of them without a z, in cells with fewer than 5 spots)"),
        ("A", "scale", f"every trace at the same gain; sweeps {num(A_STEP)} pA apart; every third sample drawn"),
        ("B", "what is drawn",
         f"six spots of one cell per task group, {span(c['plot'])} around stimulus onset. Thin lines: single "
         f"sweeps, levelled on {span(c['baseline'])}. Thick line: spot mean (dark: hotspot, grey: null spot). "
         f"Red: control mean of the cell (see A) laid on the response window. Pink band: 0–5 ms after stimulus "
         f"onset."),
        ("B", "cells",
         "the cell with the most tested spots in each group, without the Fig. 5 cell: " + "; ".join(
             f"{b['task']}: {b['animal']} cell {b['cell']}, {b['tested']} spots tested, {b['hotspots']} hotspots"
             for b in blocks)),
        ("B", "spots",
         "by z within the cell. Null spots: 10th percentile, median, highest. Hotspots: lowest, median, 90th "
         "percentile. Spot numbers, top to bottom: " + "; ".join(
             f"{b['task']}: " + ", ".join(f"{s['spot']} ({z_text(s['z'], c['z'])}, {len(s['sweeps'])} sweeps)"
                                           for s in b["spots"]) for b in blocks)),
        ("B", "z", f"charge z of A; hotspot when z > {num(c['z'])}. Two decimals, three where two would read "
                   f"as {num(c['z'])}0."),
        ("B", "display", f"single sweeps are not drawn where they are more than {limit:.1f} pA from their row"),
        ("C", "what is drawn",
         f"the {len(s2['kept'])} sweeps of the example spot of A ({s2['animal']} cell {s2['cell']}, spot {s2['spot']}, "
         f"I + E decile {s2['decile']} of its cell), in recording order, each levelled on its median over "
         f"{span(un.BASELINE_MS)} and smoothed with a {num(un.SMOOTH_MS)} ms running mean. Colour: kept (blue: outward peak above its cutoff; orange: inward "
         f"peak above its cutoff; dot: that peak). Grey: rejected. Bottom: mean of the "
         f"{int(s2['kept'].sum())} kept sweeps."),
        ("C", "windows", f"selection window {select} after stimulus onset; control window {control}, no stimulus"),
        ("C", "cutoffs",
         f"dashed lines: outward +{out_cut:.2f} pA and inward −{in_cut:.2f} pA for this map. For each map and "
         f"direction, the {num(retained.PERCENTILE)}th percentile of the control-window peaks of all sweeps of "
         f"all its hotspots (outward peak: maximum; inward peak: −minimum)."),
        ("C", "rule",
         f"a sweep is kept when its outward or its inward peak in {select} exceeds the cutoff. A crossing does "
         f"not count when the sweep already exceeds the same cutoff in {span(un.PRESTIM_MS)}, unless the peak "
         f"still exceeds it after the sweep is levelled on its median over {span(un.ONSET_MS)} (a separate "
         f"response, not the tail of an earlier event). A hotspot needs at least {retained.MIN_KEPT} kept "
         f"sweep. Hotspot calls (A) use all sweeps."),
        ("C", "sweeps of the example",
         "top to bottom, outward / inward peak in the selection window (pA): " + "; ".join(
             f"{i + 1}: {s2['out'][i]:.1f} / {s2['inw'][i]:.1f}, "
             + ("kept" if s2["kept"][i] else "rejected, crosses a cutoff after the selection window "
                f"({s2['late_out'][i]:.1f} / {s2['late_in'][i]:.1f})" if s2["late"][i] else "rejected")
             for i in range(len(s2["kept"])))),
        ("C", "site values",
         "from the mean of the kept sweeps, levelled and smoothed as drawn. I and E: its largest outward and inward current over 0–50 ms. "
         "Strength: rank of I + E within the map; weak 0–20%, intermediate 40–60%, strong 80–100%."),
        ("C", "n",
         f"{r['kept_sweeps']:,} of {r['sweeps']:,} sweeps and {r['kept_sites']:,} of {r['sites']:,} hotspots are "
         f"kept ({r['cells']} cells, {r['mice']} mice)"),
        ("C", "scale", f"rows {num(C_STEP)} pA apart; every second sample drawn"),
        ("D", "what is drawn",
         f"ten hotspots of {FIG5_CELL[0]} cell {FIG5_CELL[1]} (the Fig. 5 cell), one per decile of I + E among "
         f"the {ranked} kept hotspots of the cell ({hotspots} hotspots before sweep selection). Coloured: kept "
         f"sweeps (magenta deciles 1–2, blue 3–6, green 7–10); grey: rejected sweeps; black: mean of kept "
         f"sweeps. Bands and dashed lines as in C: selection window {select}, control window {control}, cutoffs "
         f"+{spots[0]['cuts'][0]:.2f} and −{spots[0]['cuts'][1]:.2f} pA."),
        ("D", "examples",
         "; ".join(f"decile {s['decile']}: spot {s['spot']}, {int(s['kept'].sum())}/{len(s['kept'])} sweeps kept, "
                   f"I + E {s['total']:.1f} pA" for s in spots)),
        ("D", "display", "sweeps levelled and smoothed as in C; every second sample drawn"),
        ("E", "what is drawn",
         f"one dot per mouse (n = {table.animal.nunique()}): the mean of its cells (n = {len(table)} cells; "
         f"{int(table.hotspots.sum()):,} hotspots, {int(table.sweeps.sum()):,} sweeps, all sweeps of all hotspots "
         f"before sweep selection). Bars: mean ± SEM across mice. Grey: control window {control}. Colour: "
         f"stimulation window {stim}, taken as long as the control window."),
        ("E", "test", "paired Wilcoxon signed-rank test, stimulation against control window, two-sided, on mouse "
                      "means (stars); the same on cells is given below. No correction across the five measures."),
    ]
    definitions = {
        "ctrl_rate": f"sweeps whose outward or inward peak in the window exceeds the control-window cutoff of the "
                     f"cell ({num(retained.PERCENTILE)}th percentile, as in C). The control rate is near "
                     f"{200 - 2 * retained.PERCENTILE:g}% by construction.",
        "ctrl_charge": "summed |current| of a levelled, smoothed sweep over the window, averaged over all sweeps "
                       "of the hotspots of a cell.",
        "ctrl_amp": "largest absolute current of a sweep in the window: the larger of its outward and its inward "
                    "peak (levelled, 1 ms smoothed sweep; `switching.sweep_peaks`), averaged over all sweeps of "
                    "the hotspots of a cell. Every sweep counts, so the value includes the noise floor.",
        "ctrl_epsc": "inward peak of a sweep in the window (−minimum of the levelled, 1 ms smoothed sweep; "
                     "`switching.sweep_peaks`), averaged over all sweeps of the hotspots of a cell. Every sweep "
                     "counts, with or without an event, so the value includes the noise floor.",
        "ctrl_ipsc": "outward peak of a sweep in the window (maximum of the levelled, 1 ms smoothed sweep; "
                     "`switching.sweep_peaks`), averaged over all sweeps of the hotspots of a cell. Every sweep "
                     "counts, with or without an event, so the value includes the noise floor.",
    }
    for a, b, _, title, _, fmt, unit in MEASURES:
        rows.append(("E", title, definitions[a] + " " + compare(table, a, b, fmt, unit)))
    rows += [
        ("E", "caveat: selection window",
         f"sweeps are selected on {select}, not on {stim}. On {select} the rate of sweeps above cutoff is not "
         f"above the control rate: " + compare(table, "ctrl_rate", "select_rate", "{:.1f}", "%")),
        ("E", "charge around the window median",
         "as the hotspot criterion measures it (|current − median of the window|): "
         + compare(table, "ctrl_level_charge", "resp_level_charge", "{:.3f}", " pC")),
        ("E", "cutoffs (not drawn)",
         f"{num(retained.PERCENTILE)}th percentile of the outward peaks of a cell: "
         + compare(table, "ctrl_out", "resp_out", "{:.1f}", " pA") + ". Inward peaks: "
         + compare(table, "ctrl_in", "resp_in", "{:.1f}", " pA")),
    ]
    return ss.reletter(rows, LETTERS)


def figure():
    with ss.style():
        return ss.build(PANELS)


def export():
    return ss.export(NAME, PANELS, notes=notes())


def report():
    c, z, table = criteria(), calls(), window_table()
    print("\nA · step 1")
    print({k: v for k, v in c.items()})
    hot = z[z.is_hotspot]
    print(f"tested {len(z):,} spots, {z.groupby(CELL).ngroups} cells, {z.animal.nunique()} mice · "
          f"{len(hot):,} hotspots in {hot.groupby(CELL).ngroups} cells · {len(z) - len(hot):,} null · "
          f"{int(z.charge_excess_z.isna().sum())} null spots without a z (cell with fewer than 5 spots)")
    e = step1_example()
    print(f"schematic: {e['animal']} cell {e['cell']}, spot {e['spot']['spot']} z = {e['spot']['z']:+.2f} · "
          f"null level {e['level']:.6f}, spread {e['spread']:.6f} pC/ms")
    print("\nB · example spots")
    for block in spot_examples():
        print(f"{block['animal']} cell {block['cell']} ({block['task']}): {block['tested']} tested, "
              f"{block['hotspots']} hotspots · "
              + ", ".join(f"#{s['spot']} z={s['z']:+.2f}{' hot' if s['hot'] else ''} n={len(s['sweeps'])}"
                          for s in block["spots"]))
    print("\nC · step 2")
    print(retained.RULE, retention())
    s2 = step2_example()
    print(f"schematic: spot {s2['spot']}, decile {s2['decile']}, {s2['kept'].sum()}/{len(s2['kept'])} kept · "
          f"by outward {np.flatnonzero(s2['by_out']) + 1}, by inward {np.flatnonzero(s2['by_in']) + 1}, "
          f"rejected with a late crossing {np.flatnonzero(s2['late']) + 1}")
    print("\nD · SL455 cell 2")
    spots, ranked, hotspots = kept_examples()
    print(f"{ranked} of {hotspots} hotspots ranked · cutoffs +{spots[0]['cuts'][0]:.2f} / −{spots[0]['cuts'][1]:.2f} pA")
    for s in spots:
        print(f"D{s['decile']} #{s['spot']} {s['kept'].sum()}/{len(s['kept'])} kept, I + E {s['total']:.3f} pA")
    print("\nE · control window against stimulation window")
    print(f"{len(table)} cells, {table.animal.nunique()} mice, {int(table.sweeps.sum()):,} sweeps")
    print("cell medians", table[["ctrl_rate", "resp_rate", "select_rate", "ctrl_charge", "resp_charge",
                                  "ctrl_level_charge", "resp_level_charge", "ctrl_epsc", "resp_epsc",
                                  "ctrl_ipsc", "resp_ipsc", "ctrl_out", "resp_out", "ctrl_in",
                                  "resp_in"]].median().round(4).to_dict())
    for a, b in (("ctrl_rate", "resp_rate"), ("ctrl_rate", "select_rate"), ("ctrl_charge", "resp_charge"),
                 ("ctrl_level_charge", "resp_level_charge"), ("ctrl_amp", "resp_amp"), ("ctrl_epsc", "resp_epsc"),
                 ("ctrl_ipsc", "resp_ipsc"), ("ctrl_out", "resp_out"), ("ctrl_in", "resp_in")):
        t = paired(table, a, b)
        m = t["mice"]
        print(f"{a} → {b}: mouse mean {m[a].mean():.4f} ± {m[a].sem():.4f} → {m[b].mean():.4f} ± {m[b].sem():.4f} · "
              f"higher in {t['higher_mice']}/{t['n_mice']} mice, Wilcoxon p = {t['p_mice']:.3g} · "
              f"cells {table[a].mean():.4f} → {table[b].mean():.4f}, higher in {t['higher_cells']}/{t['n_cells']}, "
              f"p = {t['p_cells']:.3g}")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    for path in export():
        print(path)
    report()
