"""Supp 17, "dmdQC": does recording quality explain the DMD hotspot signals?

A  Response size against series resistance. Port of `Shun_dmd_analysis.ipynb` cell `47032d05`:
   every loaded recording, read from the tables saved before sweep QC, because it checks the Rs
   cutoff itself. Left: absolute amplitude; right: absolute charge. Recordings above `RS_MAX` are
   left out of the plot, the fit and the test.
B  The Supp 10 checks on a retained hotspot table rebuilt with the Rs limit of sweep QC raised from
   30 MΩ to `RS_MAX`, like panel A (`relaxed`): Rs against |hotspot contribution| (peak- and
   charge-based, excitatory and inhibitory hotspots apart).
   Cells are the unit of every fit.

The artboard carries only titles, axes, two-word keys and significance marks. `notes()` holds the
sample sizes, statistics, definitions and caveats; `export()` writes them to supp17_notes.pdf / .csv.

`python supp_qc.py` writes `Results/ep_lhb/supp/supp17_{A,B}.pdf`, `supp17.pdf` and `supp17.png`.
"""

import ast
import json
from functools import lru_cache

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import linregress, spearmanr

import retained
import supp_style as ss
from dmd_source import OUT, ROOT, source

CELL = ["animal", "results_folder", "cell"]
LEVEL = CELL + ["search_idx", "final_depth"]
QC_CELL_ID = "02670a2f"  # the notebook cell that sets the sweep QC limits
RS_MAX = 50.             # recordings (A) and sweeps (B) above this Rs (MΩ) are left out
PEAK_WINDOW_MS = (0., 50.)  # window of the outward and inward peak in the retained table
SPOT, CELL_DOT, FIT = "#b4bac2", "#6f7885", ss.INK

# column, y label, top of the y axis, y ticks
DRIVE = [("abs_amplitude_pa", "absolute amplitude (pA)", 25., [0, 10, 20]),
         ("abs_charge_pc", "absolute charge (pC)", .5, [0, .2, .4])]
DRIVE_NAME = {"abs_amplitude_pa": "absolute amplitude", "abs_charge_pc": "absolute charge"}
# Other amplitude measures of the same spots, reported in notes() next to the plotted one.
ALTERNATIVES = {
    "alt_table_peak": "larger of |max| and |min| of the mean trace, table columns (pA)",
    "alt_sum_peaks": "|max| + |min| of the mean trace, table columns (pA)",
    "alt_net_peak": "|net peak amplitude|, the numerator of the peak contribution (pA)",
    "alt_contribution": "|hotspot contribution|, the axis of the previous version (fraction)",
}

CONTRIBUTION = {"peak": "peak_contribution", "charge": "charge_contribution"}
EXC, INH = "excitatory", "inhibitory"
# axis key: x column, x label, y label, [(column, colour, key word)], y limits, y ticks
CHECKS = {
    "peak": ("Rs", "Rs (MΩ)", "absolute hotspot contribution,\npeak (%)",
             [("peak_exc", ss.EPSC, EXC), ("peak_inh", ss.IPSC, INH)], (0, 100), [0, 25, 50, 75, 100]),
    "charge": ("Rs", "Rs (MΩ)", "absolute hotspot contribution,\ncharge (%)",
               [("charge_exc", ss.EPSC, EXC), ("charge_inh", ss.IPSC, INH)], (0, 100), [0, 25, 50, 75, 100]),
}
TITLES = {"peak": "Rs vs peak contribution", "charge": "Rs vs charge contribution"}


# ----------------------------------------------------------------------------- data

@lru_cache(None)
def _ns():
    # The source notebook's setup cells change matplotlib's rcParams; keep the caller's.
    with mpl.rc_context():
        return source()[0]


@lru_cache(None)
def qc_settings():
    """Sweep QC limits and the Rs estimate they judge, read from the notebook's QC cell.

    The cell cannot be executed here because it also reloads the raw recordings, so its two
    literal assignments are parsed instead.
    """
    notebook = json.loads((ROOT / "notebooks/Shun_dmd_analysis.ipynb").read_text())
    code = next("".join(c["source"]) for c in notebook["cells"] if c.get("id") == QC_CELL_ID)
    found = {}
    for node in ast.parse(code).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("SWEEP_QC_LIMITS", "QC_METRIC_CHOICE"):
                found[node.targets[0].id] = ast.literal_eval(node.value)
    return found["SWEEP_QC_LIMITS"], found["QC_METRIC_CHOICE"]


@lru_cache(None)
def relaxed():
    """The default pipeline with the Rs limit of sweep QC at `RS_MAX`: retained sites and their kept sweeps.

    The source cells are run on the tables saved before sweep QC: sweep filter with the raised limit,
    hotspot metrics, hotspot versus null, depth and group filters, then `retained.compute`. With the
    notebook's own limit the same steps return `sites_retained.csv` exactly (`check_relaxed`).
    """
    return _rebuild(RS_MAX)


def _rebuild(limit):
    import io
    from contextlib import redirect_stdout
    with mpl.rc_context(), redirect_stdout(io.StringIO()):
        ns, run = source()
        _, choice = qc_settings()
        base = pd.read_pickle(OUT / "all_hotspot_base_df.pkl")
        cache = pd.read_pickle(OUT / "all_hotspot_trace_cache.pkl")
        ns.update(all_hotspot_base_df=base, all_hotspot_trace_cache=cache,
                  all_analysis_base_log_df=pd.read_pickle(OUT / "all_analysis_base_log_df.pkl"),
                  SWEEP_QC_LIMITS={"Rs": float(limit)}, QC_METRIC_CHOICE=choice)
        passed, traces, log = ns["filter_sweeps_by_qc"](
            base, cache, ns["SWEEP_QC_LIMITS"], min_sweeps=ns["MIN_SWEEPS_PER_HOTSPOT"],
            qc_df=pd.read_pickle(OUT / "sweep_qc_df.pkl"))
        ns.update(qc_hotspot_base_df=passed, qc_hotspot_trace_cache=traces, sweep_qc_log_df=log)
        for cell in (38, 39, 40):
            run(cell)
        sites, _, kept = retained.compute(ns["hotspot_metrics_df"].reset_index(drop=True), traces, ns)
    return sites, kept


def check_relaxed():
    """The rebuild with the notebook's own Rs limit must return the default retained table."""
    limits, _ = qc_settings()
    sites, _ = _rebuild(limits["Rs"])
    reference = retained.sites()
    assert len(sites) == len(reference)
    for column in ("q", "outward", "inward", "peak_contribution", "charge_contribution", "hotspot_sign"):
        np.testing.assert_allclose(sites[column], reference[column], atol=1e-8)


@lru_cache(None)
def resolved_qc(rs_max=None):
    """One row per sweep with the Rs, Rm and Cm the limits judge, and whether the sweep passes.

    `rs_max` replaces the Rs limit of the notebook.
    """
    ns = _ns()
    limits, choice = qc_settings()
    if rs_max is not None:
        limits = {**limits, "Rs": float(rs_max)}
    qc = ns["resolve_qc_metrics"](pd.read_pickle(OUT / "sweep_qc_df.pkl"), choice)
    return ns["ndap"].apply_qc_limits(qc, limits, fallbacks={})


@lru_cache(None)
def drive():
    """Port of cell 47032d05: every loaded spot against the mean Rs of its recording.

    Returns the spot table (column `kept`: Rs of the recording ≤ RS_MAX), {column: one row per
    cell of the kept recordings} and {column: statistics across those cells}.
    """
    ns = _ns()
    _, choice = qc_settings()
    base = pd.read_pickle(OUT / "all_hotspot_base_df.pkl")
    cache = pd.read_pickle(OUT / "all_hotspot_trace_cache.pkl")
    rs = (ns["resolve_qc_metrics"](pd.read_pickle(OUT / "sweep_qc_df.pkl"), choice)
          .groupby(ns["QC_SWEEP_KEYS"], observed=True)["Rs"]
          .agg(mean_rs="mean", sd_rs="std", n_qc_sweeps="size").reset_index()
          .rename(columns={"depth": "final_depth"}))
    spots = base.copy()
    for frame in (spots, rs):
        for column in ("cell", "search_idx", "final_depth"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    spots = spots.merge(rs, on=LEVEL, how="left")
    spots = spots.dropna(subset=["mean_rs"])
    lo, hi = ns["HOTSPOT_AUC_WINDOW_MS"]
    values, table_windows = [], set()
    for row in spots.to_dict("records"):
        record = cache.get(ns["hotspot_trace_key"](row))
        if record is None:
            values.append([np.nan, np.nan])
            continue
        # Absolute charge is Σ|I| of the mean trace over the charge window; absolute amplitude is
        # max |I| of the same mean trace over the same window.
        t = np.asarray(record["time_ms"], float)
        mean = np.nanmean(np.asarray(record["traces"], float), axis=0)
        values.append([np.nanmax(np.abs(mean[(t >= lo) & (t <= hi)])),
                       ns["get_windowed_charges"](record["traces"], t, (lo, hi))[1]])
        table_windows.add(float(record["analysis_window_ms"]))
    spots[["abs_amplitude_pa", "abs_charge_pc"]] = values
    spots["alt_table_peak"] = np.maximum(spots["max_current_pa"].abs(), spots["min_current_pa"].abs())
    spots["alt_sum_peaks"] = spots["max_current_pa"].abs() + spots["min_current_pa"].abs()
    spots["alt_net_peak"] = spots["peak_amplitude_pa"].abs()
    spots["alt_contribution"] = spots["synaptic_contribution"].abs()
    spots["kept"] = spots["mean_rs"] <= RS_MAX
    spots.attrs["table_peak_window_ms"] = sorted(table_windows)
    cells, stats = {}, {}
    for column in [c for c, *_ in DRIVE] + list(ALTERNATIVES):
        cells[column], stats[column] = _cell_test(spots[spots.kept], column, ns["CELL_KEYS"])
        stats[column]["all"] = _cell_test(spots, column, ns["CELL_KEYS"])[1]
    return spots, cells, stats


def _cell_test(spots, column, keys):
    """Cell medians of `column` against the Rs of the recording: Spearman and least squares."""
    points = (spots.groupby(keys, observed=True)
              .agg(mean_rs=("mean_rs", "first"), value=(column, "median"),
                   n_spots=(column, "size")).reset_index()
              .dropna(subset=["mean_rs", "value"]))
    rho, p = spearmanr(points["mean_rs"], points["value"])
    line = linregress(points["mean_rs"], points["value"])
    return points, {"n_cells": len(points), "n_spots": int(points["n_spots"].sum()),
                    "n_mice": points["animal"].nunique(), "rho": rho, "p": p,
                    "r": line.rvalue, "r_p": line.pvalue, "slope": line.slope,
                    "intercept": line.intercept}


def excluded():
    """What the RS_MAX limit of panel A removes, and what the y limits hide."""
    ns = _ns()
    spots, cells, _ = drive()
    keys = ns["CELL_KEYS"]
    out, kept = spots[~spots.kept], spots[spots.kept]
    cells_all = spots.drop_duplicates(subset=keys)
    kept_cells = kept.drop_duplicates(subset=keys)
    gone = cells_all.merge(kept_cells[keys], on=keys, how="left", indicator=True)
    gone = gone[gone["_merge"] == "left_only"]
    partly = out.drop_duplicates(subset=keys).merge(kept_cells[keys], on=keys)
    summary = {
        "spots_all": len(spots), "cells_all": len(cells_all), "mice_all": spots.animal.nunique(),
        "recordings_all": len(spots.drop_duplicates(subset=LEVEL)),
        "spots_out": len(out), "recordings_out": len(out.drop_duplicates(subset=LEVEL)),
        "cells_out": len(gone), "cells_partly_out": len(partly),
        "mice_out": spots.animal.nunique() - kept.animal.nunique(),
        "spots_kept": len(kept), "cells_kept": len(kept_cells), "mice_kept": kept.animal.nunique(),
        "recordings_kept": len(kept.drop_duplicates(subset=LEVEL)),
        "rs_out_min": out.mean_rs.min(), "rs_out_max": out.mean_rs.max(),
        "rs_kept_min": kept.mean_rs.min(), "rs_kept_max": kept.mean_rs.max(),
        "sd_rs_max": kept.sd_rs.max(), "sd_rs_median": kept.drop_duplicates(subset=LEVEL).sd_rs.median(),
    }
    for column, _, top, _ in DRIVE:
        summary[f"{column}_spots_above"] = int((kept[column] > top).sum())
        summary[f"{column}_cells_above"] = int((cells[column]["value"] > top).sum())
        summary[f"{column}_spot_max"] = kept[column].max()
        summary[f"{column}_cell_max"] = cells[column]["value"].max()
    return summary


@lru_cache(None)
def quality():
    """Retained hotspots (Rs limit `RS_MAX`) with E and I charge and contribution by sign, and one row per cell.

    E and I charge are the negative and the positive part of the mean retained trace summed over
    the source charge window, so (I − E) / (I + E) is the table's charge-based sign index.
    A contribution is the hotspot's signed net response divided by the summed magnitudes of all
    retained hotspots of its cell: positive is net outward (inhibitory), negative net inward
    (excitatory). `peak_exc`, `peak_inh`, `charge_exc` and `charge_inh` hold its magnitude in %
    for the hotspots of that sign. Rs and Rm of a cell are means over the sweeps of its map that
    passed sweep QC.
    """
    ns = _ns()
    sites, cache = relaxed()
    sites = sites.copy()
    lo, hi = ns["HOTSPOT_AUC_WINDOW_MS"]
    charge, peaks = [], []
    for row in sites.to_dict("records"):
        record = cache[ns["hotspot_trace_key"](row)]
        t = np.asarray(record["time_ms"], float)
        window = (t >= lo) & (t <= hi)
        y = np.nanmean(record["traces"], axis=0)[window]
        scale = float(np.nanmedian(np.diff(t[window]))) / 1000.
        charge.append([-np.nansum(np.minimum(y, 0)) * scale, np.nansum(np.maximum(y, 0)) * scale])
        peak = record["traces"].mean(0)[(t >= PEAK_WINDOW_MS[0]) & (t <= PEAK_WINDOW_MS[1])]
        peaks.append([abs(peak.max()), abs(peak.min())])
    sites[["E_pc", "I_pc"]] = charge
    np.testing.assert_allclose(sites[["outward", "inward"]], peaks, atol=1e-8)
    np.testing.assert_allclose((sites.I_pc - sites.E_pc) / (sites.I_pc + sites.E_pc),
                               sites.hotspot_sign, atol=1e-8)
    np.testing.assert_allclose(sites.I_pc - sites.E_pc, sites.synaptic_charge_pc, atol=1e-8)
    np.testing.assert_allclose((sites.outward - sites.inward) / (sites.outward + sites.inward),
                               sites.peak_SI, atol=1e-8)

    # The contributions are the table's own columns; check their definition before using them.
    for name, (column, numerator) in {"peak": ("peak_contribution", "peak_amplitude_pa"),
                                      "charge": ("charge_contribution", "synaptic_charge_pc")}.items():
        total = sites.groupby(CELL)[numerator].transform(lambda v: v.abs().sum())
        np.testing.assert_allclose(sites[column], sites[numerator] / total, atol=1e-10)
        np.testing.assert_allclose(sites[column].abs().groupby([sites[c] for c in CELL]).sum(), 1.,
                                   atol=1e-9)
        if (sites[column] == 0).any():
            raise ValueError(f"A hotspot has a {name} contribution of exactly zero")
        magnitude = sites[column].abs() * 100.
        sites[f"{name}_exc"] = magnitude.where(sites[column] < 0)
        sites[f"{name}_inh"] = magnitude.where(sites[column] > 0)

    qc = resolved_qc(RS_MAX)
    rows = []
    for key, group in sites.groupby(LEVEL):
        match = np.ones(len(qc), bool)
        for column, value in zip(["animal", "results_folder", "cell", "search_idx", "depth"], key):
            match &= (qc[column] == value).to_numpy()
        sweeps = qc[match].sort_values("sweep_order")
        passed = sweeps[sweeps.qc_pass]
        # The retained table must have been built from exactly these sweeps.
        if not (group.n_tested == len(passed)).all() or len(passed) == 0:
            raise ValueError(f"Sweep QC does not match the retained table for {key}")
        rows.append({**dict(zip(LEVEL, key)), "group": group.group.iloc[0],
                     "n_sweeps_qc": len(passed), "Rs": passed.Rs.mean(), "Rm": passed.Rm.mean()})
    maps = pd.DataFrame(rows)
    # A cell with two maps (two searches): Rs and Rm are means over the sweeps of both.
    weight = maps.n_sweeps_qc
    maps = (maps.assign(Rs=maps.Rs * weight, Rm=maps.Rm * weight).groupby(CELL + ["group"], as_index=False)
            [["n_sweeps_qc", "Rs", "Rm"]].sum())
    maps[["Rs", "Rm"]] = maps[["Rs", "Rm"]].div(maps.n_sweeps_qc, axis=0)
    values = ["peak_exc", "peak_inh", "charge_exc", "charge_inh", "peak_SI", "hotspot_sign"]
    # A cell's value is the mean over its hotspots that have one: all of them for the sign
    # indices, those of one sign for the contributions (missing when the cell has none).
    cells = (sites.groupby(CELL)[values].mean().join(sites.groupby(CELL).size().rename("n_sites"))
             .reset_index().merge(maps, on=CELL, validate="1:1"))
    sites = sites.merge(maps[CELL + ["Rs", "Rm"]], on=CELL, validate="m:1")
    return sites, cells


@lru_cache(None)
def regressions():
    """Linear regression across cells for every line of panel B, and the same across mice.

    A mouse's x and y are the means over its cells that have a value. Spearman is given alongside.
    """
    sites, cells = quality()
    rows = []
    for key, (x, _, _, series, *_) in CHECKS.items():
        for column, _, label in series:
            use = cells.dropna(subset=[column])
            fit = linregress(use[x], use[column])
            rho, rho_p = spearmanr(use[x], use[column])
            mice = use.groupby("animal")[[x, column]].mean()
            mouse = linregress(mice[x], mice[column])
            mouse_rho, mouse_rho_p = spearmanr(mice[x], mice[column])
            rows.append({"axis": key, "x": x, "y": column, "label": label, "n_cells": len(use),
                         "n_hotspots": int(sites[column].notna().sum()),
                         "slope": fit.slope, "intercept": fit.intercept, "r": fit.rvalue, "p": fit.pvalue,
                         "spearman_rho": rho, "spearman_p": rho_p, "x_right": use[x].max(),
                         "n_mice": len(mice), "mouse_r": mouse.rvalue, "mouse_p": mouse.pvalue,
                         "mouse_rho": mouse_rho, "mouse_rho_p": mouse_rho_p})
    return pd.DataFrame(rows)


def count_dependence():
    """How a cell's mean |contribution| depends on its number of retained hotspots.

    Contributions add to 100 % within a cell, so the mean over all n hotspots of a cell is exactly
    100 / n %. Returns one row per contribution series (Spearman and Pearson between the cell mean
    and the cell's hotspot count) and the relation between hotspot count and Rs.
    """
    sites, cells = quality()
    for column in CONTRIBUTION.values():
        np.testing.assert_allclose(sites.groupby(CELL)[column].apply(lambda v: v.abs().mean() * 100.),
                                   100. / sites.groupby(CELL).size(), atol=1e-9)
    rows = []
    for key in CONTRIBUTION:
        for column, _, label in CHECKS[key][3]:
            use = cells.dropna(subset=[column])
            rho, p = spearmanr(use.n_sites, use[column])
            line = linregress(use.n_sites, use[column])
            rows.append({"axis": key, "y": column, "label": label, "n_cells": len(use),
                         "rho": rho, "p": p, "r": line.rvalue, "r_p": line.pvalue})
    line = linregress(cells.Rs, cells.n_sites)
    rho, p = spearmanr(cells.Rs, cells.n_sites)
    rs = {"n_cells": len(cells), "r": line.rvalue, "r_p": line.pvalue, "rho": rho, "p": p,
          "n_min": int(cells.n_sites.min()), "n_median": float(cells.n_sites.median()),
          "n_max": int(cells.n_sites.max())}
    return pd.DataFrame(rows), rs


# ----------------------------------------------------------------------------- drawing

LEFT, WIDTH, GAP = 30., 204., 56.
COLUMNS = [LEFT, LEFT + WIDTH + GAP]
A_AXES = [(x, 27, WIDTH, 110) for x in COLUMNS]
B_ROWS = [194]   # top of the axes of each row; title 20 pt and key 8 pt above
B_HEIGHT = 110
B_AXES = {key: (COLUMNS[i % 2], B_ROWS[i // 2], WIDTH, B_HEIGHT) for i, key in enumerate(CHECKS)}


def _r(value):
    """Correlation to two decimals without the leading zero; a rounded zero carries no sign."""
    value = round(float(value), 2) + 0.
    return f"{value:.2f}".replace("0.", ".").replace("-", "−")


def _p(p):
    """Exact p value: three decimals, two significant digits below .001."""
    return f"p = {p:.3f}".replace("0.", ".") if p >= .001 else f"p = {p:.1e}"


def _key(fig, centre, y, entries, size=5.5, dot_gap=4.5, gap=9.):
    """One-line colour key centred on `centre`: (colour, dot size, alpha, word) per entry."""
    texts = [ss.text(fig, 0, y, word, size=size, va="center") for *_, word in entries]
    renderer = fig.canvas.get_renderer()
    widths = [t.get_window_extent(renderer).width * 72. / fig.dpi for t in texts]
    x = centre - (sum(widths) + dot_gap * len(entries) + gap * (len(entries) - 1)) / 2
    for (color, dot, alpha, _), t, width in zip(entries, texts, widths):
        fig.add_artist(Line2D([(x + dot_gap / 2 - 1) / ss.W], [1 - y / ss.H], marker="o", ls="none",
                              markersize=dot, markerfacecolor=color, markeredgewidth=0, alpha=alpha,
                              transform=fig.transFigure))
        t.set_x((x + dot_gap) / ss.W)
        x += dot_gap + width + gap


def _end_labels(ax, ends):
    """Significance marks at the right end of each fit line, nudged apart when they collide."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 6.5 / (ax.get_position().height * ss.H)  # 6.5 pt in data units
    ends = sorted(ends, key=lambda e: e[1])
    ys = [e[1] for e in ends]
    if len(ys) == 2 and ys[1] - ys[0] < gap:
        mid = (ys[0] + ys[1]) / 2
        ys = [mid - gap / 2, mid + gap / 2]
    for (x, _, label, color), y in zip(ends, ys):
        # Stars sit low in their line box; lower them so they centre on the line like "n.s.".
        ax.annotate(label, (x, y), xytext=(4, -1.2 if "*" in label else 0), textcoords="offset points",
                    fontsize=6, color=color, va="center", ha="left", fontweight="bold",
                    annotation_clip=False)


def draw_A(fig):
    spots, cells, stats = drive()
    limits, _ = qc_settings()
    shown = spots[spots.kept]
    ss.title_bar(fig, 4, 506, 3, "Methods:", "response size against series resistance")
    for k, ((column, ylabel, top, ticks), box) in enumerate(zip(DRIVE, A_AXES)):
        ax = ss.axes(fig, *box)
        ss.letter_ax(fig, ax, "AB"[k], y=3 + ss.LETTER_DROP)
        points, s = cells[column], stats[column]
        ss.dots(ax, shown["mean_rs"], shown[column], SPOT, size=1.6, alpha=.45, zorder=1)
        ss.dots(ax, points["mean_rs"], points["value"], CELL_DOT, size=3., zorder=3, clip_on=False)
        ss.fit(ax, points["mean_rs"], points["value"], FIT, alpha=.22)
        ax.lines[-1].set_zorder(4)  # the line over the cell dots, its band behind them
        ax.axvline(float(limits["Rs"]), color=ss.INK, lw=.5, ls=(0, (3, 2)), zorder=2)
        ax.set_xlim(8, RS_MAX)
        ax.set_xticks([10, 20, 30, 40, 50])
        ax.set_ylim(0, top)
        ax.set_yticks(ticks)
        ax.set_xlabel("mean Rs of the recording (MΩ)")
        ax.set_ylabel(ylabel)
        right = points["mean_rs"].max()
        # The mark is the test on the cell values (Spearman); the line is their least-squares fit.
        _end_labels(ax, [(right, s["intercept"] + s["slope"] * right, ss.stars(s["r_p"]), FIT)])
        _key(fig, box[0] + box[2] / 2, box[1] - 8, [(SPOT, 2.2, .8, "spot"), (CELL_DOT, 3., 1., "cell")])


def draw_B(fig):
    sites, cells = quality()
    limits, _ = qc_settings()
    tests = regressions().set_index(["axis", "y"])
    ss.title_bar(fig, 4, 506, 162, "Methods:", "recording quality against hotspot contribution")
    for k, (key, box) in enumerate(B_AXES.items()):
        x, xlabel, ylabel, series, ylim, yticks = CHECKS[key]
        ax = ss.axes(fig, *box)
        ss.letter_ax(fig, ax, "CD"[k], dy=24)
        ends = []
        for column, color, label in series:
            use = cells.dropna(subset=[column])
            ss.dots(ax, sites[x], sites[column], color, size=1.6, alpha=.16, zorder=1)
            ss.dots(ax, use[x], use[column], color, size=3.2, alpha=.95, zorder=3, clip_on=False)
            ss.fit(ax, use[x], use[column], color)
            t = tests.loc[(key, column)]
            ends.append((t.x_right, t.intercept + t.slope * t.x_right, ss.stars(t.p), color))
        if x == "Rs":
            ax.set_xlim(8, RS_MAX)
            ax.set_xticks([10, 20, 30, 40, 50])
            ax.axvline(float(limits["Rs"]), color=ss.INK, lw=.5, ls=(0, (3, 2)), zorder=2)  # sweep QC limit, as in A
        else:
            ax.set_xlim(0, RM_TOP)
            ax.set_xticks(np.arange(0, RM_TOP + 1, 250))
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        if ylim[0] < 0:
            ax.axhline(0, color=ss.INK, lw=.4, ls=(0, (3, 2)), zorder=.5)
        _end_labels(ax, ends)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        centre = box[0] + box[2] / 2
        ss.text(fig, centre, box[1] - 21, TITLES[key], size=6.5, ha="center", weight="bold")
        if len(series) > 1:
            _key(fig, centre, box[1] - 7, [(color, 3.2, 1., label) for _, color, label in series])


RM_TOP = 1250   # right end of the Rm axis, MΩ; `quality` cells beyond it would be reported in notes()

PANELS = {"A-B": draw_A, "C-D": draw_B}
LETTERS = {"A": "A-B", "B": "C-D"}   # group letter used in the code and notes -> letters on the figure


def figure():
    with ss.style():
        return ss.build(PANELS)


def export():
    return ss.export("supp17", PANELS, notes=notes())


# ----------------------------------------------------------------------------- notes

RS_ESTIMATE = {"min": "the smaller of the RC-step fit and the sweep-header value",
               "computed": "the RC-step fit (sweep header where the fit is missing)",
               "header": "the sweep-header value (RC-step fit where the header is missing)"}


def _ms(window):
    return f"{window[0]:g}–{window[1]:g} ms"


def _signed(value, spec):
    return format(value, spec).replace("-", "−")


def _spearman(s):
    return f"ρ = {_r(s['rho'])}, {_p(s['p'])} ({ss.stars(s['p'])})"


def _linear(s):
    return f"r = {_r(s['r'])}, {_p(s['r_p'])} ({ss.stars(s['r_p'])})"


def notes():
    """Rows of (panel, item, value) for the parameter table beside the artboard."""
    ns = _ns()
    limits, choice = qc_settings()
    cutoff = float(limits["Rs"])
    window = tuple(ns["HOTSPOT_AUC_WINDOW_MS"])
    spots, _, stats = drive()
    out = excluded()
    amplitude, charge = (stats[c] for c, *_ in DRIVE)
    rows = [
        ("A", "data", f"tables saved before sweep QC and before hotspot detection: every spot stimulated in "
                      f"the repeated final-depth search of every loaded recording; {out['spots_all']:,} spots, "
                      f"{out['cells_all']} cells ({out['recordings_all']} recordings), {out['mice_all']} mice"),
        ("A", "Rs limit", f"recordings with mean Rs above {RS_MAX:g} MΩ are left out of the plot, the fit and "
                          f"the test: {out['spots_out']:,} spots, {out['cells_out']} cells "
                          f"({out['recordings_out']} recordings, Rs {out['rs_out_min']:.1f}–"
                          f"{out['rs_out_max']:.1f} MΩ), {out['mice_out']} mice; "
                          f"{out['cells_partly_out']} cells lose only part of their spots"),
        ("A", "n", f"{out['spots_kept']:,} spots, {out['cells_kept']} cells, {out['mice_kept']} mice; "
                   f"Rs {out['rs_kept_min']:.1f}–{out['rs_kept_max']:.1f} MΩ"),
        ("A", "plotted", "light dot: one stimulated spot; dark dot: one cell, the median over its spots; "
                         "line and band: least-squares line across the cell medians ± 1 SEM of the fitted mean"),
        ("A", "x axis", f"mean Rs of the recording over its sweeps; Rs is {RS_ESTIMATE[choice]}. SD of Rs "
                        f"over the sweeps of a recording: median {out['sd_rs_median']:.2f}, largest "
                        f"{out['sd_rs_max']:.1f} MΩ"),
        ("A", "dashed line", f"Rs cutoff of sweep QC, {cutoff:g} MΩ: sweeps above it are dropped before any "
                             f"hotspot analysis"),
        ("A", "absolute amplitude", f"max |I(t)| of the spot's mean trace (mean over all its sweeps) in "
                                    f"{_ms(window)} after stimulus onset, pA"),
        ("A", "absolute charge", f"Σ|I(t)| × sample interval of the same mean trace in the same window, pC; "
                                 f"inward and outward current add instead of cancelling"),
        ("A", "line and test (marks)", f"linear regression across cell medians, n = {amplitude['n_cells']} "
                                       f"cells: amplitude {_linear(amplitude)}, "
                                       f"slope {_signed(amplitude['slope'], '.3f')} pA per MΩ; charge {_linear(charge)}, "
                                       f"slope {_signed(charge['slope'] * 1000, '.2f')} fC per MΩ"),
        ("A", "rank test", f"Spearman correlation across the same cell medians: "
                           f"amplitude {_spearman(amplitude)}; charge {_spearman(charge)}"),
        ("A", "caveat", f"the marks report the regression of the drawn lines, as in B; the rank test, which a "
                        f"few large cells sway less, gives {ss.stars(amplitude['p'])} for amplitude and "
                        f"{ss.stars(charge['p'])} for charge"),
        ("A", "without the Rs limit", f"all {amplitude['all']['n_cells']} cells: amplitude "
                                      f"{_spearman(amplitude['all'])}, {_linear(amplitude['all'])}; charge "
                                      f"{_spearman(charge['all'])}, {_linear(charge['all'])}"),
    ]
    peak_window = spots.attrs["table_peak_window_ms"]
    for column, name in ALTERNATIVES.items():
        s = stats[column]
        rows.append(("A", "other amplitude measure", f"{name}: {_spearman(s)}; {_linear(s)}; "
                                                     f"n = {s['n_cells']} cells"))
    rows.append(("A", "table columns", f"max and min of the pre-QC table are taken over 0–"
                                       f"{' / '.join(f'{w:g}' for w in peak_window)} ms of the mean trace; "
                                       f"the net peak amplitude is the signed sum of the outward and inward "
                                       f"peak in {_ms(window)}, each averaged over "
                                       f"{ns['PEAK_AVERAGE_MS']:g} ms"))
    for column, _, top, _ in DRIVE:
        unit = "pA" if column.endswith("pa") else "pC"
        rows.append(("A", f"y axis, {DRIVE_NAME[column]}",
                     f"ends at {top:g} {unit}: {out[f'{column}_spots_above']} of {out['spots_kept']:,} spots lie "
                     f"above it and are not drawn (largest {out[f'{column}_spot_max']:.3g} {unit}); "
                     f"{out[f'{column}_cells_above']} cell medians do (largest "
                     f"{out[f'{column}_cell_max']:.3g} {unit})"))

    sites, cells = quality()
    tests = regressions()
    counts, rs_count = count_dependence()
    rows += [
        ("B", "data", f"retained hotspot table rebuilt with the Rs limit of sweep QC at {RS_MAX:g} MΩ instead of "
                      f"{cutoff:g} MΩ (dashed line), everything else as in the default pipeline: sweep QC, hotspot "
                      f"versus null, depth and group filters, sweep selection. {len(sites):,} hotspots, "
                      f"{len(cells)} cells, {cells.animal.nunique()} mice; {int((cells.Rs > cutoff).sum())} cells "
                      f"have a mean Rs above {cutoff:g} MΩ. The default table has "
                      f"{len(retained.sites()):,} hotspots in "
                      f"{retained.sites().groupby(CELL).ngroups} cells. Cells right of the Rm axis: "
                      f"{int((cells.Rm > RM_TOP).sum())}"),
        ("B", "sweep selection", f"a sweep is retained when its outward or inward peak in "
                                 f"{_ms(retained.SELECT_MS)} exceeds the {retained.PERCENTILE:g}th percentile "
                                 f"of the control-window peaks of its map; every hotspot value comes from "
                                 f"the mean of its retained sweeps"),
        ("B", "plotted", "light dot: one hotspot; bold dot: one cell, the mean over its hotspots (for the "
                         "contributions, over its hotspots of that sign); line and band: linear regression "
                         "across cells ± 1 SEM of the fitted mean; marks: p of that regression"),
        ("B", "Rs and Rm", f"mean over the sweeps of the cell's maps with Rs ≤ {RS_MAX:g} MΩ (two cells have two maps); "
                           f"each is {RS_ESTIMATE[choice]}. Rs {cells.Rs.min():.1f}–{cells.Rs.max():.1f} MΩ, "
                           f"Rm {cells.Rm.min():.0f}–{cells.Rm.max():.0f} MΩ"),
        ("B", "hotspot contribution", f"signed net response of a hotspot ÷ the summed magnitudes of the net "
                                      f"responses of all retained hotspots of its cell, so the |contributions| "
                                      f"of a cell add to 100 %. Peak-based: net peak amplitude, the signed sum "
                                      f"of the outward and the inward peak of the baseline-corrected mean retained "
                                      f"trace in {_ms(window)}, single samples of the 1 ms smoothed trace. "
                                      f"Charge-based: net charge of the mean retained trace in {_ms(window)}"),
        ("B", "sign of a hotspot", "positive contribution = net outward current = inhibitory (blue); negative "
                                   "= net inward current = excitatory (orange). Each axis splits the hotspots "
                                   "by the sign of the contribution it plots, so a hotspot can change colour "
                                   "between the two axes"),
    ]
    for key, name in (("peak", "peak contribution"), ("charge", "charge contribution")):
        part = tests[tests.axis == key]
        rows.append(("B", f"test: {name}", "linear regression across cells: " + "; ".join(
            f"{t.label} r = {_r(t.r)}, {_p(t.p)} ({ss.stars(t.p)}), n = {t.n_cells} cells"
            + (f" ({t.n_hotspots:,} hotspots)" if key in CONTRIBUTION else "") for t in part.itertuples())))
        rows.append(("B", f"Spearman: {name}", "across cells: " + "; ".join(
            f"{t.label} ρ = {_r(t.spearman_rho)}, {_p(t.spearman_p)}" for t in part.itertuples())))
        rows.append(("B", f"mouse level: {name}", "linear regression across mice, one value per mouse (mean "
                                                  "over its cells): " + "; ".join(
            f"{t.label} r = {_r(t.mouse_r)}, {_p(t.mouse_p)} ({ss.stars(t.mouse_p)}), n = {t.n_mice} mice"
            for t in part.itertuples())))
    rows += [
        ("B", "caveat: hotspot count", f"because contributions add to 100 % within a cell, the mean "
                                       f"|contribution| over all n hotspots of a cell is exactly 100 / n %: "
                                       f"cells with fewer hotspots have larger values. Spearman between the "
                                       f"cell mean and the cell's hotspot count: " + "; ".join(
            f"{c.axis} {c.label} ρ = {_r(c.rho)}, {_p(c.p)}, n = {c.n_cells}" for c in counts.itertuples())),
        ("B", "hotspot count and Rs", f"hotspots per cell {rs_count['n_min']}–{rs_count['n_max']}, median "
                                      f"{rs_count['n_median']:g}; against Rs across {rs_count['n_cells']} cells: "
                                      f"r = {_r(rs_count['r'])}, {_p(rs_count['r_p'])}; "
                                      f"ρ = {_r(rs_count['rho'])}, {_p(rs_count['p'])}"),
    ]
    return ss.reletter(rows, LETTERS)


def report():
    """Key numbers of every panel."""
    ns = _ns()
    limits, choice = qc_settings()
    spots, _, stats = drive()
    out = excluded()
    print(f"Sweep QC: limits {limits} on the {choice!r} estimate; charge window "
          f"{tuple(ns['HOTSPOT_AUC_WINDOW_MS'])} ms")
    print(f"A  {out['spots_all']:,} spots, {out['cells_all']} cells, {out['mice_all']} mice (tables before "
          f"sweep QC); above {RS_MAX:g} MOhm and left out: {out['spots_out']} spots, {out['cells_out']} cells, "
          f"{out['mice_out']} mice; kept: {out['spots_kept']:,} spots, {out['cells_kept']} cells, "
          f"{out['mice_kept']} mice")
    for column in [c for c, *_ in DRIVE] + list(ALTERNATIVES):
        s = stats[column]
        print(f"   {column}: n = {s['n_cells']} cells, Spearman rho = {s['rho']:+.4f}, p = {s['p']:.4g}; "
              f"linear r = {s['r']:+.4f}, p = {s['r_p']:.4g}, slope = {s['slope']:.4g} | all "
              f"{s['all']['n_cells']} cells: rho = {s['all']['rho']:+.4f}, p = {s['all']['p']:.4g}; "
              f"r = {s['all']['r']:+.4f}, p = {s['all']['r_p']:.4g}")
    for column, _, top, _ in DRIVE:
        print(f"   {column}: {out[f'{column}_spots_above']} spots and {out[f'{column}_cells_above']} cell "
              f"medians above the axis limit {top:g}")
    sites, cells = quality()
    print(f"B  {len(sites):,} retained hotspots, {len(cells)} cells, {cells.animal.nunique()} mice; "
          f"Rs {cells.Rs.min():.1f}–{cells.Rs.max():.1f} MOhm, Rm {cells.Rm.min():.0f}–{cells.Rm.max():.0f} MOhm")
    print(regressions().drop(columns=["intercept", "x_right"])
          .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    counts, rs_count = count_dependence()
    print("   cell mean |contribution| against the cell's hotspot count:")
    print(counts.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"   hotspot count against Rs, {rs_count['n_cells']} cells: r = {rs_count['r']:+.4f}, "
          f"p = {rs_count['r_p']:.4g}; rho = {rs_count['rho']:+.4f}, p = {rs_count['p']:.4g}")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    for path in export():
        print(path)
    report()
