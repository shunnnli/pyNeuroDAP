"""Supp 19, "dmdSpotvsMini": does a hotspot response look like one spontaneous miniature event?

A  Four seconds of one cell's raw baseline pool with the detected events (notebook D1).
B  The detection rule on three real candidates of that trace (one accepted per polarity, one
   rejected for a reversed recovery) and the key of the symbols that B and C share.
C  Eight audit candidates from the trace in A: per polarity the two largest accepted and the two
   largest rejected, by filtered amplitude (notebook D1b, which showed the four rejected ones).
D  Minimum current, maximum current and net charge against final search depth (notebook D7).
E  Detected amplitudes at each depth, hotspot against the same cells' spontaneous events
   (notebook D8c), with a Wasserstein-1 test per panel.
F  Outward amplitudes for all sites and by strength band (notebook D9), same test.

The Wasserstein test keeps the weights of the plotted histograms: cells are averaged within a
mouse, then mice. Its statistic is the area between the two mean cumulative curves in pA, on the
unbinned amplitudes. The null flips the sign of each mouse's curve difference, the unit that
`mini_depth.paired_cdf_test` also permutes.

The artboard carries only axes, short titles, compact keys and significance marks. Sample sizes,
detector settings, tests and exact statistics are in `notes()`, the table beside the artboard.

`python supp_minis.py` writes `Results/ep_lhb/supp/supp19_{A..F}.pdf`, `supp19.pdf`, `supp19.png`,
`supp19_notes.pdf` and `supp19_notes.csv`.
"""

import inspect
import re
from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import offset_copy

import mini_audit as ma
import mini_ceiling as ce
import mini_depth as md
import mini_windows as mw
import retained
import supp_style as ss
from hotspot_dynamics import RANGES, holm
from mini_events import CELL, NAMES, SEED, SIGNS, baseline, source_events

ANIMAL, CELL_ID, START, SECONDS = "SL455", 2, 0., 4.   # the example of notebook D1
ACCEPTED = "Nearby detection"   # audit label of a candidate that has a detector call next to it
REVERSED = "Recovery reversed"  # audit label of a candidate without a monotonic recovery window
OUTWARD_SAMPLE = 1_274_525       # outward example of B: a clean accepted event at 127.45 s of the cell's pool
PER_GROUP = 2                   # candidates shown per polarity and outcome in C
MIN_HOTSPOT_EVENTS, MIN_POOL_EVENTS = 5, 20   # events a cell needs to enter E and F
DRAWS = 10_000                  # sign-flip draws of the Wasserstein test
COLORS = {"negative": ss.INWARD, "positive": ss.OUTWARD}
LABEL = {"negative": "excitatory", "positive": "inhibitory"}   # inward events are EPSCs, outward events IPSCs
PURPLE, REVERSAL = md.PURPLE, "#a22a69"
BAND_COLORS = {"all": ss.INK, **ss.BANDS}
DEPTH_UNITS = {"min_current_pa": "pA", "max_current_pa": "pA", "synaptic_charge_pc": "pC"}


# ----------------------------------------------------------------------------- data

@lru_cache(None)
def data():
    """Retained site table and the two event caches of notebook D (never refreshed here)."""
    sites = retained.sites()
    src = source_events(sites)
    windows = mw.matched_windows(sites, src)
    return sites, src, windows


@lru_cache(None)
def example():
    """Raw samples, detector calls and audit candidates in the example interval."""
    _, src, _ = data()
    row = src["info"].query("animal == @ANIMAL and cell == @CELL_ID").iloc[0]
    fs = row.fs
    raw = baseline((ANIMAL, row.results_folder, CELL_ID))
    first, last = round(START * fs), round((START + SECONDS) * fs)
    calls = src["baseline"].query("animal == @ANIMAL and cell == @CELL_ID").sort_values("sample")
    events = calls[(calls["sample"] >= first) & (calls["sample"] < last)]
    audit, filtered, _ = ma.inspect_peaks(src, ANIMAL, CELL_ID, START, SECONDS)
    np.testing.assert_allclose(filtered[events["sample"]], events.amplitude_pa, atol=1e-7)
    return dict(row=row, fs=fs, raw=raw, first=first, last=last, calls=calls, events=events,
                audit=audit, filtered=filtered)


@lru_cache(None)
def candidates():
    """Per polarity, the largest accepted and the largest rejected audit candidates."""
    ex = example()
    audit = ex["audit"]
    rows = []
    for sign in SIGNS:
        g = audit[audit.polarity == sign]
        calls = ex["calls"].loc[ex["calls"].polarity == sign, "sample"].to_numpy()
        for accepted in (True, False):
            pool = g[(g.reason == ACCEPTED) == accepted]
            top = pool.loc[pool.filtered_pa.abs().nlargest(PER_GROUP).index]
            nearest = [calls[np.abs(calls - p).argmin()] for p in top["sample"]]
            rows.append(top.assign(accepted=accepted, call=nearest))
    c = pd.concat(rows, ignore_index=True)
    c["number"] = np.arange(1, len(c) + 1)
    # An accepted candidate shown here is itself the detector's event.
    assert (c.loc[c.accepted, "sample"] == c.loc[c.accepted, "call"]).all()
    return c


@lru_cache(None)
def schematic():
    """Examples of B: per kind, the largest audit candidate of the interval that C does not show.

    Kinds are accepted inward, inward with a reversed recovery, and accepted outward. An accepted
    example is itself the detector's event.
    """
    ex, shown = example(), candidates()
    audit = ex["audit"][~ex["audit"]["sample"].isin(shown["sample"])]
    rows = []
    for sign, accepted in (("negative", True), ("negative", False), ("positive", True)):
        calls = ex["calls"].loc[ex["calls"].polarity == sign, "sample"].to_numpy()
        source = ex["audit"]
        if sign == "positive":
            # The outward events of the 4 s interval are small or ride on other events, so this example
            # is a fixed, clean event from later in the same pool, audited the same way.
            source, _, _ = ma.inspect_peaks(data()[1], ANIMAL, CELL_ID, 0., len(ex["filtered"]) / ex["fs"])
            audit = source[source["sample"] == OUTWARD_SAMPLE]
            assert len(audit) == 1
        pool = audit[(audit.polarity == sign) & (audit.reason == (ACCEPTED if accepted else REVERSED))]
        if accepted:
            pool = pool[pool["sample"].isin(calls)]
        top = pool.loc[[pool.filtered_pa.abs().idxmax()]]
        # Rank by amplitude among all candidates of the same polarity and outcome in the interval
        # (the whole pool for the outward example).
        kind = source[(source.polarity == sign) & (source.reason == top.reason.iloc[0])]
        rows.append(top.assign(accepted=accepted,
                               call=calls[np.abs(calls - top["sample"].iloc[0]).argmin()],
                               rank=1 + (kind.filtered_pa.abs() > top.filtered_pa.abs().iloc[0]).sum(),
                               of=len(kind)))
    return pd.concat(rows, ignore_index=True)


@lru_cache(None)
def depth():
    sites = data()[0]
    cells = md.cell_depth(sites)
    fits, tests = md.depth_tests(cells)
    return sites, cells, fits, tests


def _curves(g, clip=None):
    """Per-mouse cumulative difference, hotspot minus spontaneous, on the pooled amplitude grid.

    Same construction as `mini_depth.paired_cdf_test`: equal cells within a mouse, each cell's
    events weighted 1/n or by its band weights. Rows are mice.
    """
    weights = g["event_weights"] if "event_weights" in g else [None] * len(g)
    cells = []
    for animal, x, base, w in zip(g.animal, g.event_values, g.base_values, weights):
        x, base = np.asarray(x, float), np.asarray(base, float)
        if clip is not None:
            x, base = np.minimum(x, clip), np.minimum(base, clip)
        cells.append((animal, x, base, np.full(len(x), 1 / len(x)) if w is None else np.asarray(w)))
    grid = np.unique(np.concatenate([v for _, x, base, _ in cells for v in (x, base)]))
    curves, mass = [], np.zeros(len(grid))
    for animal in pd.unique(g.animal):
        block = [c for c in cells if c[0] == animal]
        h, b = np.zeros(len(grid)), np.zeros(len(grid))
        for _, x, base, w in block:
            np.add.at(h, np.searchsorted(grid, x), w)
            np.add.at(b, np.searchsorted(grid, base), 1 / len(base))
        h, b = h / len(block), b / len(block)
        curves.append(np.cumsum(h - b))
        mass += (h + b) / 2
    return grid, np.stack(curves), mass


def wasserstein_test(g, draws=DRAWS, seed=SEED, clip=None):
    """Mouse-paired Wasserstein-1 test of hotspot against spontaneous amplitudes.

    W1 is the area between the two animal-balanced cumulative curves, in pA. Under the null a
    mouse's hotspot and spontaneous curves are exchangeable, so each mouse difference keeps or
    flips its sign. `p` uses `draws` seeded random flips, one-sided, with the observed data added.
    `p_exact` enumerates every flip pattern. `p_floor` is the smallest value `p_exact` can take.
    """
    grid, curves, mass = _curves(g, clip)
    n, dx = len(curves), np.diff(grid)

    def area(signs):
        return np.concatenate([(np.abs(s @ curves)[:, :-1] * dx).sum(1) / n
                               for s in np.array_split(signs, max(1, len(signs) // 500))])

    observed = area(np.ones((1, n)))[0]
    null = area(np.random.default_rng(seed).choice([-1., 1.], (draws, n)))
    exact = area(np.array(list(product((-1., 1.), repeat=n))))
    mean = curves.mean(0)
    return dict(mice=n, cells=len(g), w1_pa=observed,
                # mean hotspot amplitude minus mean spontaneous amplitude of the balanced curves
                shift_pa=-(mean[:-1] * dx).sum(),
                p=(1 + (null >= observed - 1e-12).sum()) / (1 + draws),
                p_exact=np.mean(exact >= observed - 1e-12), p_floor=2 / 2 ** n,
                cvm_statistic=(mean ** 2 * mass / n).sum())


def _test_row(g, clip):
    """Wasserstein test next to the existing Cramér–von Mises test on the same records."""
    old = md.paired_cdf_test(g)
    new = wasserstein_test(g)
    assert (old["mice"], old["cells"]) == (new["mice"], new["cells"])
    np.testing.assert_allclose(new.pop("cvm_statistic"), old["statistic"], rtol=1e-9)
    clipped = wasserstein_test(g, clip=clip)
    return dict(**new, w1_clipped_pa=clipped["w1_pa"], p_clipped=clipped["p"], cvm_p=old["p"],
                hotspot_events=sum(len(v) for v in g.event_values),
                spontaneous_events=sum(len(v) for v in g.base_values))


@lru_cache(None)
def depth_histograms():
    """Mouse-balanced histograms per depth and polarity (`mini_depth`) and their tests."""
    sites, src, windows = data()
    records = md.distribution_cells(sites, src, windows)
    summary = md.mean_histograms(records)
    # 'Matched detector' rows hold the unbinned amplitudes of the cells behind every 'Depth' row.
    matched = records[records.panel == "Matched detector"]
    by_cell = sites.groupby(CELL)[md.DEPTH].first()
    matched = matched.assign(panel=[f"Depth {by_cell[key]}"
                                    for key in matched[CELL].itertuples(index=False, name=None)])
    rows = []
    for (sign, panel), g in matched.groupby(["polarity", "panel"], sort=True):
        same = records[(records.polarity == sign) & (records.panel == panel)]
        assert same[CELL].values.tolist() == g[CELL].values.tolist()
        assert all(np.array_equal(a, b) for a, b in zip(same.hotspot, g.hotspot))
        assert all(np.array_equal(a, b) for a, b in zip(same.reference, g.reference))
        shown = summary[(summary.polarity == sign) & (summary.panel == panel)].iloc[0]
        row = _test_row(g, md.EDGES[-1])
        assert (row["cells"], row["mice"]) == (shown.cells, shown.mice)
        assert min(map(len, g.event_values)) >= MIN_HOTSPOT_EVENTS
        assert min(map(len, g.base_values)) >= MIN_POOL_EVENTS
        rows.append(dict(polarity=sign, panel=panel, depth=int(panel.split()[1]), **row,
                         overlap=shown.overlap))
    tests = pd.DataFrame(rows)
    tests["holm"] = holm(tests.p)
    tests["cvm_holm"] = holm(tests.cvm_p)
    return summary, tests


def _band_records(sites, windows, sign="positive"):
    """Unbinned amplitudes per cell and band: the records inside `mini_ceiling.compare`.

    `sign` picks the outward ("positive") or the inward ("negative") events; amplitudes are
    magnitudes in both cases.
    """
    d = windows.assign(parity=windows.sweep % 2, amplitude=windows[sign].abs())
    by_cell = dict(list(d[d.kind == "baseline"].groupby(CELL)))
    ev = d[d.kind == "hotspot"].merge(md.band_weights(sites), on=CELL + ["spot_idx", "parity"],
                                      how="left", validate="m:1").assign(all=1.)
    assert ev[ce.BANDS].notna().all().all()
    rows = []
    for key, g in ev.groupby(CELL):
        b = by_cell[key]
        if b.amplitude.count() < MIN_POOL_EVENTS or g.amplitude.count() < MIN_HOTSPOT_EVENTS:
            continue
        for band in ce.BANDS:
            if band != "all" and (g.loc[g.amplitude.notna(), ce.BANDS].sum() <= 0).any():
                continue
            v = g.loc[g.amplitude.notna(), ["amplitude", band]]
            v = v[v[band] > 0]
            rows.append(dict(zip(CELL, key), band=band, event_values=v.amplitude.to_numpy(),
                             event_weights=v[band].to_numpy() / v[band].sum(),
                             base_values=b.amplitude.dropna().to_numpy()))
    return pd.DataFrame(rows)


@lru_cache(None)
def band_histograms(sign="positive"):
    """Histograms by strength band and the Wasserstein test of each band, for one polarity.

    The histograms follow `mini_ceiling.compare`: per cell, then cells within mouse, then mice. For
    outward events they and the Cramér–von Mises test must equal that function's output. Holm
    correction runs over the four bands of one polarity, as in `mini_ceiling.compare`.
    """
    sites, _, windows = data()
    records = _band_records(sites, windows, sign)
    stats, rows = [], []
    for band in ce.BANDS:
        g = records[records.band == band]

        def balanced(values):
            return pd.DataFrame(np.stack(values), index=g.animal).groupby(level=0).mean().mean().values

        hotspot = balanced([np.histogram(x, ce.EDGES, weights=w)[0]
                            for x, w in zip(g.event_values, g.event_weights)])
        reference = balanced([np.histogram(x, ce.EDGES)[0] / len(x) for x in g.base_values])
        stats.append(dict(band=band, hotspot=hotspot, reference=reference))
        rows.append(dict(band=band, **_test_row(g, ce.EDGES[-2]),
                         overlap=np.minimum(hotspot, reference).sum()))
    stats, tests = pd.DataFrame(stats).set_index("band"), pd.DataFrame(rows)
    tests["holm"] = holm(tests.p)
    tests["cvm_holm"] = holm(tests.cvm_p)
    if sign == "positive":
        old = ce.compare(sites, windows).set_index("band").loc[ce.BANDS]
        for band, row in zip(ce.BANDS, tests.itertuples()):
            assert (row.cells, row.mice, row.cvm_p) == (old.cells[band], old.mice[band], old.p[band])
            np.testing.assert_allclose(stats.hotspot[band], old.hotspot[band])
            np.testing.assert_allclose(stats.reference[band], old.reference[band])
            np.testing.assert_allclose([row.overlap, row.cvm_holm], [old.overlap[band], old.holm[band]])
    return stats, tests


def tables():
    """Test tables for notebook D to save."""
    return {"D_depth_wasserstein": depth_histograms()[1],
            "D_outward_bands_wasserstein": band_histograms()[1],
            "D_inward_bands_wasserstein": band_histograms("negative")[1],
            "D_audit_examples": candidates()}


# ----------------------------------------------------------------------------- drawing helpers

WINDOW = "#e4e7ec"              # shading of the recovery window in B and C
PRE_MS, POST_MS = 6., 3.        # filtered trace drawn before the peak and after the window length
MARK_OFFSET = 3.2               # points between the raw trace and an event triangle in A
SHARED_TICK_S = .055            # candidates of C closer than this share one tick in A
JITTER = .12                    # sideways spread of the dots in D, in depth steps
TRACE_TOPS = {"negative": 93., "positive": 160.}   # the two rows of B and C, points
TRACE_W, TRACE_H = 62., 46.


def _histogram(ax, edges, width, reference, hotspot, color):
    for values, tone in ((reference, ss.GRAY), (hotspot, color)):
        ax.bar(edges, 100 * np.asarray(values), width=width, align="edge", color=tone, alpha=.55,
               lw=0)


def _mark_size(mark):
    """Asterisks are set one point larger than "n.s." to read at the same weight."""
    return 6 if mark == "n.s." else 7


def _mark(ax, p):
    """Significance mark in the upper right corner of an axis."""
    mark = ss.stars(p)
    ax.text(1, 1.02, mark, transform=ax.transAxes, ha="right", va="top", fontsize=_mark_size(mark))


def _line(fig, xs, ys, **kw):
    """Line or markers at artboard positions in points."""
    return fig.add_artist(Line2D(np.asarray(xs, float) / ss.W, 1 - np.asarray(ys, float) / ss.H,
                                 transform=fig.transFigure, **kw))


def _steps(event):
    """Samples of the recovery window of a candidate, and the steps that fail to recover."""
    ex = example()
    y, sign = ex["filtered"], event.polarity
    span, step, _ = ma.settings(data()[1]["config"], ex["fs"], sign)
    origin = int(event.check_start)
    ix = np.arange(origin, min(len(y), origin + span), step)
    bad = np.diff(y[ix]) * (1 if sign == "negative" else -1) <= 0
    assert event.accepted <= (not bad.any())
    return span, ix, bad


def _event(ax, event):
    """Filtered current around one audit candidate, in the symbols of B's key."""
    ex = example()
    y, fs, sign = ex["filtered"], ex["fs"], event.polarity
    span, ix, bad = _steps(event)
    p, origin = int(event.sample), int(event.check_start)
    k = np.arange(max(0, p - round(PRE_MS * fs / 1000)),
                  min(len(y), p + span + round(POST_MS * fs / 1000)))
    t = 1000 * (ix - p) / fs
    ax.axvspan(1000 * (origin - p) / fs, 1000 * (origin + span - p) / fs, color=WINDOW, lw=0,
               zorder=0)
    ax.plot(1000 * (k - p) / fs, y[k], color=ss.GRAY, lw=.6)
    ax.axhline(event.threshold_pa, color=ss.INK, lw=.4, ls=(0, (1, 1.5)))
    ax.plot(t, y[ix], "o-", color=COLORS[sign], ms=1.8, mec="none", lw=.7)
    for j in np.flatnonzero(bad):
        ax.plot(t[j:j + 2], y[ix[j:j + 2]], color=REVERSAL, lw=1., marker="x", ms=2.6, mew=.6)
    ax.plot(0, y[p], marker="D", ms=2.4, mfc=ss.INK, mec="none", zorder=5)
    ax.margins(y=.12)
    ax.locator_params(axis="y", nbins=4)
    ax.set_xticks([0, 5, 10, 15] if sign == "negative" else [0, 20, 40])


def _outcome(fig, left, top, lead, event):
    """One-line title of a candidate: coloured when accepted, ink when rejected."""
    ss.text(fig, left, top - 9.5, f"{lead} · {'accepted' if event.accepted else 'rejected'}",
            size=6, weight="bold", color=COLORS[event.polarity] if event.accepted else ss.INK)


# ----------------------------------------------------------------------------- panels

def draw_A(fig):
    ex = example()
    fs, raw, first, last, events = ex["fs"], ex["raw"], ex["first"], ex["last"], ex["events"]
    ss.letter(fig, 2, 3 + ss.LETTER_DROP, "A")
    ss.title_bar(fig, 2, 506, 3, "Synapse:", "raw baseline current with detected spontaneous events")
    ax = ss.axes(fig, 30, 22, 472, 31)
    # One path per half second keeps every sample and stays below Illustrator's anchor limit.
    chunk = round(.5 * fs)
    for i in range(first, last, chunk):
        k = np.arange(i, min(i + chunk + 1, last))
        ax.plot(k / fs, raw[k], color=ss.INK, lw=.3, solid_joinstyle="round")
    handles = []
    for sign, marker, dy in (("negative", "v", -MARK_OFFSET), ("positive", "^", MARK_OFFSET)):
        ix = events.loc[events.polarity == sign, "sample"].to_numpy(int)
        ax.plot(ix / fs, raw[ix], ls="none", marker=marker, ms=2.6, mfc=COLORS[sign], mec="none",
                transform=offset_copy(ax.transData, fig=fig, y=dy, units="points"), clip_on=False,
                zorder=3)
        handles.append(Line2D([], [], ls="none", marker=marker, ms=2.6, mfc=COLORS[sign], mec="none",
                              label=LABEL[sign]))
    ax.set(xlim=(first / fs, last / fs), xlabel="time in the pooled baseline (s)",
           ylabel="current (pA)")
    ax.set_xticks(np.arange(START, START + SECONDS + .01, .5))
    ax.locator_params(axis="y", nbins=4)
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.005, -.2), ncol=2,
              columnspacing=1.2, handletextpad=.1, fontsize=5.5)
    # Numbers point at the candidates enlarged in C. Close neighbours share one tick.
    marks = []
    for c in candidates().sort_values("time_s").itertuples():
        if marks and c.time_s - marks[-1][0][-1] < SHARED_TICK_S:
            marks[-1][0].append(c.time_s)
            marks[-1][1].append(c.number)
        else:
            marks.append(([c.time_s], [c.number]))
    for times, numbers in marks:
        x = np.mean(times)
        ax.plot([x, x], [1.0, 1.07], color=ss.INK, lw=.4, transform=ax.get_xaxis_transform(),
                clip_on=False)
        ax.text(x, 1.09, ",".join(map(str, numbers)), transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=5)


def draw_B(fig):
    ss.letter(fig, 2, 73 + ss.LETTER_DROP, "B")
    ss.title_bar(fig, 2, 186, 73, "Methods:", "detection of spontaneous events")
    lefts = {True: 32., False: 110.}   # accepted on the left, rejected on the right
    for event in schematic().itertuples():
        left, top = lefts[event.accepted], TRACE_TOPS[event.polarity]
        _event(ss.axes(fig, left, top, TRACE_W, TRACE_H), event)
        assert event.accepted or _steps(event)[2].any()
        _outcome(fig, left, top, LABEL[event.polarity], event)
    # Key of the symbols of B and C, in the free cell under the rejected example.
    x, top = lefts[False] + 1, TRACE_TOPS["positive"] + 3.5
    rows = top + 9.4 * np.arange(5)
    fig.add_artist(Rectangle((x / ss.W, 1 - (rows[0] + 3.2) / ss.H), 10 / ss.W, 6.4 / ss.H,
                             transform=fig.transFigure, facecolor=WINDOW, edgecolor="none", lw=0))
    _line(fig, [x, x + 10], [rows[1]] * 2, color=ss.INK, lw=.4, ls=(0, (1, 1.5)))
    _line(fig, [x + 5], [rows[2]], ls="none", marker="D", ms=2.4, mfc=ss.INK, mec="none")
    _line(fig, [x + 1, x + 9], [rows[3] + 1, rows[3] - 1], color=ss.INK, lw=.7, marker="o", ms=1.8,
          mec="none")
    _line(fig, [x + 1, x + 9], [rows[4] - 1, rows[4] + 1], color=REVERSAL, lw=1., marker="x",
          ms=2.6, mew=.6)
    for y, word in zip(rows, ("recovery window", "threshold", "peak", "recovery sample",
                              "reversal")):
        ss.text(fig, x + 14.5, y, word, size=5.5, va="center")
    middle = (TRACE_TOPS["negative"] + TRACE_TOPS["positive"] + TRACE_H) / 2
    ss.text(fig, 17, middle, "filtered current (pA)", size=6, rotation=90, ha="center", va="center")
    ss.text(fig, (lefts[True] + lefts[False] + TRACE_W) / 2, TRACE_TOPS["positive"] + TRACE_H + 8.5,
            "time from peak (ms)", size=6, ha="center")


def draw_C(fig):
    shown = candidates()
    ss.letter(fig, 191, 73 + ss.LETTER_DROP, "C")
    ss.title_bar(fig, 191, 506, 73, "Synapse:", "candidate events that pass or fail detection")
    lefts = 225 + 71 * np.arange(2 * PER_GROUP)
    for sign in SIGNS:
        for left, event in zip(lefts, shown[shown.polarity == sign].itertuples()):
            _event(ss.axes(fig, left, TRACE_TOPS[sign], TRACE_W, TRACE_H), event)
            _outcome(fig, left, TRACE_TOPS[sign], event.number, event)
    middle = (TRACE_TOPS["negative"] + TRACE_TOPS["positive"] + TRACE_H) / 2
    ss.text(fig, 206.5, middle, "filtered current (pA)", size=6, rotation=90, ha="center", va="center")
    ss.text(fig, (lefts[0] + lefts[-1] + TRACE_W) / 2, TRACE_TOPS["positive"] + TRACE_H + 8.5,
            "time from candidate peak (ms)", size=6, ha="center")


def draw_D(fig):
    sites, cells, fits, tests = depth()
    ss.letter(fig, 2, 226 + ss.LETTER_DROP, "D")
    ss.title_bar(fig, 2, 322, 226, "Synapse:", "hotspot current and charge against final search depth")
    depths = np.sort(sites[md.DEPTH].unique())
    grid = np.linspace(depths.min(), depths.max(), 80)
    offsets = np.random.default_rng(SEED).uniform(-JITTER, JITTER, len(cells))
    x = cells[md.DEPTH] + offsets
    for left, (metric, label), color in zip((37, 142, 247), md.METRICS.items(),
                                            (ss.INWARD, ss.OUTWARD, PURPLE)):
        f, test = fits[fits.metric == metric], tests[tests.metric == metric].iloc[0]
        included = cells.animal.isin(f.animal).to_numpy()
        lines = f.intercept.to_numpy()[:, None] + f.slope.to_numpy()[:, None] * grid
        mean, sem = lines.mean(0), lines.std(0, ddof=1) / np.sqrt(len(f))
        ax = ss.axes(fig, left, 240, 74, 56)
        ax.axhline(0, color=ss.GRAY, lw=.4, ls=(0, (1, 1.5)))
        ax.fill_between(grid, mean - sem, mean + sem, color=color, alpha=.18, lw=0, zorder=.6)
        ax.plot(grid, mean, color=color, lw=1., zorder=1.1, solid_capstyle="butt")
        ss.dots(ax, x[included], cells.loc[included, metric], color, size=2.4, alpha=.8, zorder=3)
        ax.scatter(x[~included], cells.loc[~included, metric], s=2.2 ** 2, facecolor="none",
                   edgecolor=color, linewidths=.5, zorder=3)
        ax.set(xticks=depths, xlim=(depths.min() - .35, depths.max() + .35),
               xlabel="final search depth", ylabel=label.lower().replace("(pa)", "(pA)").replace("(pc)", "(pC)"))
        ax.locator_params(axis="y", nbins=4)
        # The mark sits on the fit line, between the dots of the last two depths.
        j = np.abs(grid - depths[-2:].mean()).argmin()
        mark = ss.stars(test.holm)
        ax.annotate(mark, (grid[j], mean[j] + sem[j]), xytext=(0, 1.2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=_mark_size(mark), zorder=4)


def draw_E(fig):
    summary, tests = depth_histograms()
    depths = sorted(tests.depth.unique())
    ss.letter(fig, 2, 315 + ss.LETTER_DROP, "E")
    ss.title_bar(fig, 2, 322, 315, "Synapse:", "detected amplitudes at each search depth")
    lefts, tops, width, height = 34 + 73 * np.arange(len(depths)), {"negative": 337, "positive": 407}, 63, 55
    for sign in SIGNS:
        color, top = COLORS[sign], tops[sign]
        block = summary[(summary.polarity == sign) & summary.panel.str.startswith("Depth")]
        limit = 100 * max(block.hotspot.max(), block.reference.max()) * 1.08
        for left, value in zip(lefts, depths):
            g = block[block.panel == f"Depth {value}"].sort_values("lower")
            row = tests[(tests.polarity == sign) & (tests.depth == value)].iloc[0]
            ax = ss.axes(fig, left, top, width, height)
            _histogram(ax, g.lower.to_numpy(), 2, g.reference, g.hotspot, color)
            ax.set(xlim=(0, 52), ylim=(0, limit), xticks=[0, 10, 20, 30, 40, 51],
                   xticklabels=[0, 10, 20, 30, 40, "50+"])
            ax.locator_params(axis="y", nbins=4)
            if left != lefts[0]:
                ax.set_yticklabels([])
            _mark(ax, row.holm)
            if sign == SIGNS[0]:
                ss.text(fig, left + width / 2, top - 10, f"depth {value}", size=6.5, weight="bold",
                        ha="center")
        ss.text(fig, 8, top + height / 2, LABEL[sign], size=6.5, weight="bold", color=color,
                rotation=90, ha="center", va="center")
        ss.text(fig, 17.5, top + height / 2, "events (%)", size=6, rotation=90, ha="center",
                va="center")
    # One key, under the mark of the upper right histogram. The lower row has the colour of its label.
    right, top = lefts[-1] + width, tops[SIGNS[0]]
    ss.text(fig, right, top + 8, "spontaneous", size=5.5, color=ss.GRAY, ha="right")
    ss.text(fig, right, top + 14.5, "hotspot", size=5.5, color=COLORS[SIGNS[0]], ha="right")
    ss.text(fig, (lefts[0] + lefts[-1] + width) / 2, tops["positive"] + height + 8.5,
            "detected amplitude (pA)", size=6, ha="center")


def draw_F(fig):
    ss.letter(fig, 328, 226 + ss.LETTER_DROP, "F")
    ss.title_bar(fig, 328, 506, 226, "Synapse:", "excitatory and inhibitory amplitudes by strength")
    lefts, tops, width, height = (364, 440), 251 + 54 * np.arange(len(ce.BANDS)), 62, 44
    for left, sign in zip(lefts, SIGNS):
        stats, tests = band_histograms(sign)
        color = COLORS[sign]
        limit = 100 * max(max(r.hotspot.max(), r.reference.max()) for r in stats.itertuples()) * 1.08
        ss.text(fig, left + width / 2, tops[0] - 10, LABEL[sign], size=6.5, weight="bold",
                color=color, ha="center")
        for top, band in zip(tops, ce.BANDS):
            old, row = stats.loc[band], tests[tests.band == band].iloc[0]
            ax = ss.axes(fig, left, top, width, height)
            _histogram(ax, ce.EDGES[:-1], 4, old.reference, old.hotspot, color)
            ax.set(xlim=(0, 124), ylim=(0, limit), xticks=[0, 30, 60, 90, 120],
                   xticklabels=["0", "30", "60", "90", "120+"])
            ax.locator_params(axis="y", nbins=3)
            if top != tops[-1]:
                ax.set_xticklabels([])
            _mark(ax, row.holm)
            if sign == SIGNS[0]:
                ss.text(fig, 342.5, top + height / 2, "all" if band == "all" else band, size=6.5,
                        weight="bold", color=BAND_COLORS[band], rotation=90, ha="center", va="center")
                ss.text(fig, 350, top + height / 2, "events (%)", size=6, rotation=90, ha="center",
                        va="center")
        if sign == SIGNS[0]:
            ss.text(fig, left + width, tops[0] + 8, "spontaneous", size=5.5, color=ss.GRAY, ha="right")
            ss.text(fig, left + width, tops[0] + 14.5, "hotspot", size=5.5, color=color, ha="right")
    ss.text(fig, (lefts[0] + lefts[1] + width) / 2, tops[-1] + height + 8.5, "detected amplitude (pA)",
            size=6, ha="center")


PANELS = {"A": draw_A, "B": draw_B, "C": draw_C, "D": draw_D, "E": draw_E, "F": draw_F}


# ----------------------------------------------------------------------------- parameter table

def _num(v):
    return f"{v:g}".replace("-", "−")


def _signed(v, digits=1):
    return f"{v:+.{digits}f}".replace("-", "−")


def _exact(p):
    return f"{p:.4f}"


def _literal(function, pattern):
    """Numbers written in the source of an existing function, so the notes cannot drift from it."""
    found = re.findall(pattern, inspect.getsource(function))
    assert len(found) == 1, (function.__name__, pattern, found)
    values = [float(v) for v in np.atleast_1d(found[0])]
    return values[0] if len(values) == 1 else values


def _candidate(event):
    """One audit candidate in words."""
    reason = "" if event.accepted else f" ({event.reason.lower()})"
    return (f"{LABEL[event.polarity]}, {'accepted' if event.accepted else 'rejected'}{reason}; "
            f"{_signed(event.filtered_pa)} pA filtered at {event.time_s:.4f} s; "
            f"threshold {_signed(event.threshold_pa, 2)} pA")


def _histogram_note(row):
    return (f"{row.mice} mice, {row.cells} cells; {row.hotspot_events:,} hotspot and "
            f"{row.spontaneous_events:,} spontaneous events; overlap {row.overlap:.1%}; "
            f"W1 = {row.w1_pa:.2f} pA; mean hotspot minus mean spontaneous amplitude "
            f"{_signed(row.shift_pa, 2)} pA; p = {_exact(row.p)}; exact p = {_exact(row.p_exact)} "
            f"(smallest attainable {_exact(row.p_floor)}); Holm p = {_exact(row.holm)}; "
            f"shown as {ss.stars(row.holm)}")


def notes():
    """Rows (panel, item, value) of the table beside the artboard: what the panels no longer say."""
    sites, src, windows = data()
    cfg, info, ex = src["config"], src["info"], example()
    row, fs, audit = ex["row"], ex["fs"], ex["audit"]
    assert cfg.ipsc_max_amplitude_pa == np.finfo(float).max
    assert cfg.epsc_min_amplitude_pa == cfg.ipsc_min_amplitude_pa
    assert info.fs.nunique() == 1
    counts, total = ex["events"].polarity.value_counts(), src["baseline"].polarity.value_counts()
    in_cell = ex["calls"].polarity.value_counts()
    kinds = windows.kind.value_counts()
    shown, taught = candidates(), schematic()
    rule = {}
    for sign, prefix in zip(SIGNS, ("epsc", "ipsc")):
        span, step, interval = [getattr(cfg, f"{prefix}_{name}_ms")
                                for name in ("decay_window", "decay_step", "peak_interval")]
        samples = np.arange(0, span, step)
        # The audit and the detector round these to the same whole samples.
        assert ma.settings(cfg, fs, sign) == tuple(round(v * fs / 1000) for v in (span, step, interval))
        rule[sign] = dict(span=span, step=step, interval=interval, last=samples[-1], n=len(samples))
    prominence = _literal(ma.inspect_peaks, r"prominence=([.\d]+)")
    apart = 1000 * _literal(ma.inspect_peaks, r"distance=round\(([.\d]+)\*fs\)")
    out = []

    def add(panel, item, value):
        out.append((panel, item, value))

    # A
    add("A", "plotted",
        f"Unfiltered baseline current of one cell ({ANIMAL}, cell {CELL_ID}), {_num(START)}–"
        f"{_num(START + SECONDS)} s of its pooled stimulus-free baseline ({row.control_duration_s:.1f} s "
        f"in total), sampled at {_num(fs / 1000)} kHz. Every sample is drawn.")
    add("A", "triangles",
        f"Detected spontaneous events, {_num(MARK_OFFSET)} pt beyond the raw current at their peak "
        f"sample: {counts.get('negative', 0)} inward (down) and {counts.get('positive', 0)} outward (up) "
        f"in the interval; {in_cell['negative']:,} and {in_cell['positive']:,} in the cell's whole pool.")
    add("A", "labels",
        "Excitatory = inward events (EPSCs, orange); inhibitory = outward events (IPSCs, blue), throughout the figure.")
    add("A", "numbers",
        f"The {len(candidates())} candidates enlarged in C. Candidates less than {_num(1000 * SHARED_TICK_S)} ms "
        "apart share one tick.")

    # B
    add("B", "plotted",
        f"Band-pass filtered current around {len(taught)} candidate peaks of the same cell that C "
        "does not show. Inward accepted and inward rejected for a reversed recovery: the largest "
        f"one of the trace in A left after the {len(shown)} of C. Outward accepted: a clean event "
        f"chosen by eye from later in the same pool ({OUTWARD_SAMPLE / example()['fs']:.2f} s, outside "
        "the interval of A), because the outward events of the interval are small or ride on other "
        "events. Trace from "
        f"{_num(PRE_MS)} ms before the peak to {_num(POST_MS)} ms after one window length.")
    for event in taught.itertuples():
        add("B", f"{LABEL[event.polarity]} · {'accepted' if event.accepted else 'rejected'}",
            _candidate(event) + f"; number {event.rank} by amplitude of the {event.of} such "
            + ("candidates in the whole pool of the cell" if event.polarity == "positive"
               else "candidates in the interval"))
    add("B", "symbols (B and C)",
        "Diamond: candidate peak, time 0. Shading: recovery window. Dots: filtered current at each "
        "step of the window (recovery samples). Crosses with a magenta segment: a step at which "
        "the current did not recover (reversal). Dotted line: amplitude threshold of the cell for "
        "that polarity. Grey: filtered current.")
    add("B", "baseline pool",
        "In every cell the stimulus-free stretches of each sweep (RC test recovery to first "
        f"stimulus, and after the last stimulus) were pooled: {info.control_duration_s.sum() / 60:.1f} "
        f"min in {len(info)} cells from {info.animal.nunique()} mice.")
    add("B", "filter",
        f"Pool minus its median, then band-pass {_num(cfg.lowcut_hz)}–{cfg.highcut_hz:,.0f} Hz "
        f"(order-{cfg.filter_order} Butterworth, zero phase). Inward and outward events are "
        "detected separately.")
    for sign, verb in zip(SIGNS, ("rise", "fall")):
        r = rule[sign]
        add("B", f"recovery rule, {LABEL[sign]}",
            f"{_num(r['span'])} ms window; the filtered current must {verb} at every "
            f"{_num(r['step'])} ms step from 0 to {_num(r['last'])} ms ({r['n']} samples, strictly "
            f"monotonic). The peak is the extremum in the first {_num(r['interval'])} ms of the window.")
    add("B", "choice of windows",
        "Every sample can start a window. Windows that pass are taken earliest first and may not "
        "overlap.")
    add("B", "threshold",
        f"The peak must exceed {_num(cfg.epsc_min_amplitude_pa)} pA and the cell's noise limit: the "
        f"median plus or minus {_num(cfg.noise_sigma)} SD of the filtered trace after subtracting "
        f"its {_num(cfg.baseline_window_ms)} ms running median "
        f"({_signed(row.negative_noise_threshold_pa, 2)} and "
        f"{_signed(row.positive_noise_threshold_pa, 2)} pA in the example cell). No upper limit.")
    add("B", "events detected",
        f"{total['negative']:,} inward and {total['positive']:,} outward spontaneous events in "
        f"{len(info)} cells.")

    # C
    add("C", "plotted",
        f"The {len(shown)} largest audit candidates of the trace in A by filtered amplitude: per "
        f"polarity the {PER_GROUP} largest accepted and the {PER_GROUP} largest rejected. Numbers as "
        "in A. Symbols as in B.")
    add("C", "candidates",
        f"Peaks of the filtered current with at least {_num(prominence)} pA prominence, at least "
        f"{_num(apart)} ms apart and beyond the threshold of B. They are found without the "
        "recovery rule, to audit it.")
    add("C", "accepted",
        f"A detected event lies within {_num(rule['negative']['interval'])} ms (inward) or "
        f"{_num(rule['positive']['interval'])} ms (outward) of the candidate. Every accepted "
        "candidate shown is itself the detected event.")
    add("C", "rejected",
        "Recovery reversed: no window that could select the peak recovers monotonically; the "
        "window drawn starts at the peak. Earlier window occupied: a window recovers and selects "
        "the peak, but overlaps a window already taken; that window is drawn.")
    for event in shown.itertuples():
        add("C", f"candidate {event.number}", _candidate(event))
    table = audit.assign(reason=audit.reason.replace({ACCEPTED: "accepted"}).str.lower())
    add("C", "all candidates in A",
        "; ".join(f"{LABEL[sign]}: " + ", ".join(f"{n} {reason}" for reason, n in g.items())
                  for sign, g in ((s, table[table.polarity == s].reason.value_counts().sort_index())
                                  for s in SIGNS)) + ".")

    # D
    _, cells, fits, tests = depth()
    depths = np.sort(sites[md.DEPTH].unique())
    first = tests.iloc[0]
    assert tests.n_mice.nunique() == 1 and tests.n_cells.nunique() == 1
    outside = cells[~cells.animal.isin(fits.animal)]
    add("D", "plotted",
        "Dot: median over the hotspots of one cell of the hotspot's minimum current, maximum "
        f"current or net charge (retained site table). {len(cells)} cells, {cells.animal.nunique()} "
        f"mice, {len(sites):,} hotspots. Dots are spread sideways by up to {_num(JITTER)} depth steps. "
        "Dotted line: zero.")
    add("D", "cells / hotspots per depth",
        "; ".join(f"depth {v}: {(cells[md.DEPTH] == v).sum()} / {(sites[md.DEPTH] == v).sum()}"
                  for v in depths) + ". Every cell has one final depth.")
    add("D", "open dots",
        f"{len(outside)} cells of {outside.animal.nunique()} mice whose cells all have the same "
        "depth. They are outside the fit.")
    add("D", "line and band",
        f"Mean ± SEM of the within-mouse least-squares lines over cell medians: {first.n_mice} mice "
        f"with at least two depths, {first.n_cells} cells.")
    add("D", "test",
        f"Mean of the {first.n_mice} mouse slopes against zero: exact sign-flip test over all "
        f"{2 ** first.n_mice:,} sign patterns, two-sided. Holm over the {len(tests)} measures. The "
        "mark on each line is the Holm p.")
    for test in tests.itertuples():
        unit = DEPTH_UNITS[test.metric]
        add("D", md.METRICS[test.metric].split(" (")[0].lower(),
            f"slope {_signed(test.slope, 4)} ± {test.sem:.4f} {unit} per depth step (mean ± SEM "
            f"across mice); p = {_exact(test.p)}; Holm p = {_exact(test.holm)}; shown as "
            f"{ss.stars(test.holm)}")

    # E and F
    summary, by_depth = depth_histograms()
    stats, by_band = band_histograms()
    pre = 1000 * _literal(mw.filter_windows, r"round\(([.\d]+)\*fs\)\+1")
    length = 1000 * _literal(mw.score_cell, r"size = round\(([.\d]+)\*fs\)\+1")
    before, after = _literal(mw.score_cell, r"t >= (-?\d+)-1e-6\) & \(t <= (\d+)\+1e-6")
    onset, latest = [1000 * v for v in
                     _literal(mw.score, r"start, end = round\(([.\d]+)\*fs\), round\(([.\d]+)\*fs\)")]
    earliest = 1000 * _literal(mw.score, r"ix >= round\(([.\d]+)\*fs\)")
    assert onset == -before and length == after - before
    for sign in SIGNS:   # the cached events lie inside the stated latency window
        assert windows[sign + "_ms"].between(earliest, latest).sum() == windows[sign].notna().sum()
    add("E, F", "windows",
        f"Each retained hotspot sweep ({_num(before)} to {_num(after)} ms from the stimulus, "
        f"{kinds['hotspot']:,} sweeps) and consecutive {_num(length)} ms windows of the same cell's "
        f"baseline pool ({kinds['baseline']:,} windows) were filtered one by one as in B and "
        f"referenced to the median of their first {_num(pre)} ms ({_num(before)} to "
        f"{_num(before + pre)} ms).")
    add("E, F", "event of a window",
        f"The rules of B were applied from stimulus onset ({_num(onset)} ms into a pool window). "
        f"The largest accepted peak at {_num(earliest)}–{_num(latest)} ms, per polarity, is the "
        "window's event. A window without one adds no event.")
    add("E, F", "cells",
        f"A cell enters a polarity with at least {MIN_HOTSPOT_EVENTS} hotspot events and "
        f"{MIN_POOL_EVENTS} spontaneous events (events of its pool windows).")
    add("E, F", "histograms",
        "Grey: spontaneous events. Colour: hotspot events. Each cell's histogram sums to 100 %; "
        "cells are averaged within a mouse, then mice. Overlap: summed minimum of the two "
        "histograms. The y axis is shared within a row of E and across F.")
    add("E, F", "test",
        "Wasserstein-1 distance (W1): area between the two mouse-balanced cumulative curves, in "
        "pA, on the unbinned amplitudes (not folded into the last bin). Null: the sign of each "
        f"mouse's curve difference is flipped; p from {DRAWS:,} seeded random flips, one-sided, "
        "observed value included; exact p from all 2^n flip patterns.")
    floors = by_depth.drop_duplicates("mice").sort_values("mice")
    few, many = by_depth.mice.min(), by_depth.mice.max()
    floor_note = ("With n mice the exact p cannot go below 2/2^n: with the "
                  f"{few}–{many} mice of E, " +
                  ", ".join(f"{_exact(r.p_floor)} ({r.mice} mice)" for r in floors.itertuples()) + ".")
    if by_depth.p_floor.min() * len(by_depth) > .05:
        floor_note += (f" Holm over {len(by_depth)} tests needs p < {_num(.05 / len(by_depth))}, "
                       "so no histogram of E can reach Holm p < .05.")
    add("E, F", "smallest attainable p", floor_note)
    add("E, F", "correction and marks",
        f"Holm over the {len(by_depth)} histograms of E and, separately, over the {len(by_band)} of each polarity of "
        "F. The mark in the upper right of a histogram is its Holm p (n.s. ≥ .05, * < .05, "
        "** < .01, *** < .001).")
    add("E", "plotted",
        f"Detected amplitudes by final search depth of the cell, inward (sign reversed) and "
        f"outward. Bins of {_num(np.diff(md.EDGES)[0])} pA; the last bar (50+) holds every amplitude "
        f"of {_num(md.EDGES[-2])} pA or more.")
    for test in by_depth.itertuples():
        add("E", f"{LABEL[test.polarity]}, depth {test.depth}", _histogram_note(test))
    ranges = "; ".join(f"{band} {100 * RANGES[band][0]:g}–{100 * RANGES[band][1]:g} %"
                       for band in ce.BANDS if band != "all")
    add("F", "plotted",
        f"Inward (left) and outward (right) amplitudes of all hotspot events and of three strength "
        f"bands, as magnitudes. Bins of {_num(np.diff(ce.EDGES)[0])} pA; the last bar (120+) holds "
        f"every amplitude of {_num(ce.EDGES[-2])} pA or more.")
    add("F", "bands",
        f"Within-cell rank of I + E of the hotspot: {ranges}. An event is weighted by its hotspot's "
        "share in the band; the hotspot events counted below are those with a share. Band "
        "histograms use the cells with events in all three bands, so their spontaneous histogram "
        "is the same in the three.")
    add("F", "correction",
        "Holm correction over the four histograms of one polarity, as in notebook D for the outward "
        "events. Over all eight histograms of F the smallest Holm p is "
        f"{_exact(holm(np.concatenate([band_histograms(sign)[1].p for sign in SIGNS])).min())}.")
    for sign in SIGNS:
        for test in band_histograms(sign)[1].itertuples():
            add("F", f"{LABEL[sign]}, " + ("all hotspots" if test.band == "all" else test.band),
                _histogram_note(test))
    return out


def figure():
    with ss.style():
        return ss.build(PANELS)


def export():
    return ss.export("supp19", PANELS, notes=notes())


def report():
    for panel, item, value in notes():
        print(f"{panel:5s} {item}: {value}")
    print(candidates()[["number", "polarity", "accepted", "reason", "time_s", "filtered_pa",
                        "threshold_pa"]].to_string(index=False))
    print(depth()[3].to_string(index=False))
    for name in ("D_depth_wasserstein", "D_outward_bands_wasserstein"):
        print(name)
        print(tables()[name].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    for path in export():
        print(path)
    report()
