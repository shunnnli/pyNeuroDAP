"""Compare sweep-processing variants on the notebook-B percentile sensitivity analysis.

Nothing here replaces the default tables. Each variant writes its own files under
Results/ep_lhb/unified_check/.

  current    B as it stands: selection on levelled, smoothed sweeps; I, E and SI on the raw kept mean;
             net peak with the source notebook's 1 ms peak averaging.
  current_raw  current, with the net peak measured on the kept mean as cached (no second baseline subtraction).
  current_newpeak  current measurements (I, E, SI on the raw kept mean; net peak with 1 ms averaging), with
             sweeps selected on the unified smoothed array under the newpeak rule.
  unified    One preprocessing for everything: each sweep minus its median over -30 to -1 ms, then a
             1 ms boxcar. Selection, I, E, SI and the net peak all read that array. Two windows are
             kept: 0-50 ms for I, E and SI, 5-50 ms for the net peak.
  prestim    unified, and a sweep is dropped when its peak in -10 to 0 ms crosses the same cutoff.
  swapped    prestim, but sweeps are selected at every spot first and the hotspot call is then made
             on the mean of the kept sweeps.
  final      unified (boxcar kept, single-sample peaks on the smoothed sweeps) with the newpeak rule.
  final_avg  final, with every peak averaged over 1 ms centred on the extreme of the smoothed mean.
  plain_avg  newpeak without any boxcar, and every peak (per-sweep selection, control cutoffs, I, E, net
             peak) is the 1 ms average centred on the extreme sample.
  plain      unified without the boxcar: baseline subtraction only, single-sample peaks.
  newpeak    plain, and a pre-stimulus crossing only cancels a response crossing of the same
             direction when the response has no separate peak. A separate peak still exceeds the
             cutoff after the sweep is re-levelled on its median over the 2 ms before the stimulus.
"""
import sys
import numpy as np
import pandas as pd
import intermediate_maps as im
import switching as sw
from sweep_ranking import collect, source, training_peaks, OUT

LEVELS = [90., 92.5, 95., 97.5]
SELECT_MS = (5., 25.)
PRESTIM_MS = (-10., 0.)
ONSET_MS = (-2., 0.)
BASELINE_MS = (-30., -1.)
SIZE_MS = (0., 50.)
NET_MS = (5., 50.)
DEST = OUT / "unified_check"
CELL = ["animal", "results_folder", "cell"]


def preprocess(rec, smooth_ms=1.):
    t = np.asarray(rec["time_ms"], float)
    y = np.asarray(rec["traces"], float)
    y = y - np.nanmedian(y[:, (t >= BASELINE_MS[0]) & (t <= BASELINE_MS[1])], axis=1, keepdims=True)
    if not smooth_ms:
        return t, y
    width = max(1, int(round(smooth_ms / np.median(np.diff(t)))))
    y = np.apply_along_axis(lambda v: np.convolve(v, np.ones(width) / width, mode="same"), 1, y)
    return t, y


def window_peaks(t, y, window, average_ms=0.):
    """Largest outward and inward value per sweep; `average_ms` averages that width centred on each extreme."""
    idx = np.flatnonzero((t >= window[0]) & (t <= window[1]))
    a = y[:, idx]
    if not average_ms:
        return a.max(1), -a.min(1)
    half = int(round(average_ms / 2 / np.median(np.diff(t))))
    near = lambda j: np.array([row[max(k - half, 0):k + half + 1].mean() for row, k in zip(y, j)])
    return near(idx[a.argmax(1)]), -near(idx[a.argmin(1)])


def fresh_crossing(t, signal, cut, average_ms=0.):
    """Per sweep: does `signal` cross `cut` in SELECT_MS, discounting the tail of a pre-stimulus event?"""
    peak = window_peaks(t, signal, SELECT_MS, average_ms)[0]
    crossed = peak > cut
    early = window_peaks(t, signal, PRESTIM_MS, average_ms)[0] > cut
    out = crossed & ~early
    # Re-level a sweep with a pre-stimulus event on where it stood just before the stimulus.
    level = np.median(signal[:, (t >= ONSET_MS[0]) & (t <= ONSET_MS[1])], axis=1)
    both = crossed & early
    out[both] = (peak - level)[both] > cut
    return crossed, early, out


def measure(t, mean, average_ms=0.):
    """I, E and net peak of one preprocessed mean trace.

    `average_ms` averages the trace over that width centred on each extreme, as the source notebook does.
    """
    def extremes(window):
        idx = np.flatnonzero((t >= window[0]) & (t <= window[1]))
        hi, lo = idx[mean[idx].argmax()], idx[mean[idx].argmin()]
        if not average_ms:
            return mean[hi], mean[lo]
        near = lambda j: mean[(t >= t[j] - average_ms / 2) & (t <= t[j] + average_ms / 2)].mean()
        return near(hi), near(lo)
    top, bottom = extremes(SIZE_MS)
    net = extremes(NET_MS)
    return max(top, 0.), max(-bottom, 0.), net[0] + net[1]


def run(variant, ns, cache, spots, hot, da_traces):
    unified = not variant.startswith("current")
    smooth_select = unified or variant == "current_newpeak"
    shifts = []
    smooth = 0. if variant in ("plain", "newpeak", "plain_avg") else 1.
    avg = 1. if variant == "plain_avg" else 0.
    newpeak = variant in ("newpeak", "final", "final_avg", "plain_avg", "current_newpeak")
    prestim = variant in ("prestim", "swapped")
    swapped = variant == "swapped"
    references = ns["cell_control_reference"](spots, cache) if swapped else None
    rows, sites, counts = [], [], []
    rescued = np.zeros(2, int)
    pool_frame = spots if swapped else hot
    for key, g in pool_frame.groupby(im.LEVEL):
        m, _, c, _, _ = key
        recs = [sw.trace(cache, r) for r in g.itertuples()]
        if smooth_select:
            pre = [preprocess(rec, smooth) for rec in recs]
            sel = [window_peaks(t, y, SELECT_MS, avg) for t, y in pre]
            ctl = [window_peaks(t, y, sw.CONTROL_MS, avg) for t, y in pre]
            early = [window_peaks(t, y, PRESTIM_MS) for t, y in pre]
        else:
            peaks = [sw.sweep_peaks(rec, response=SELECT_MS) for rec in recs]
            sel = [p[2:4] for p in peaks]
            ctl = [p[4:6] for p in peaks]
        oc, ic = [np.percentile(np.concatenate([p[k] for p in ctl]), LEVELS) for k in (0, 1)]
        per_level = {d: [] for d in LEVELS}
        for n, (r, rec) in enumerate(zip(g.itertuples(), recs)):
            for l, d in enumerate(LEVELS):
                hit = (sel[n][0] > oc[l]) | (sel[n][1] > ic[l])
                crossed = hit.sum()
                dropped = 0
                if newpeak:
                    t, y = pre[n]
                    a = fresh_crossing(t, y, oc[l], avg)
                    b = fresh_crossing(t, -y, ic[l], avg)
                    fresh = a[2] | b[2]
                    tainted = hit & ((a[0] & a[1]) | (b[0] & b[1]))
                    dropped = int((hit & ~fresh).sum())
                    if d == 90.:
                        rescued += np.array([(tainted & fresh).sum(), ((a[0] & a[1] & a[2]) | (b[0] & b[1] & b[2])).sum()])
                    hit = fresh
                if prestim:
                    bad = (early[n][0] > oc[l]) | (early[n][1] > ic[l])
                    dropped = int((hit & bad).sum())
                    hit = hit & ~bad
                counts.append([d, len(hit), crossed, dropped, hit.sum()])
                if not hit.any():
                    continue
                if swapped:
                    z = ns["spot_detection_metrics"](rec["traces"][hit], rec["time_ms"], None,
                                                     reference=references.get((r.animal, r.results_folder, r.cell)))
                    called = z["charge_excess_z"] > float(ns["DETECTION_MIN_CHARGE_Z"])
                    sites.append([d, m, c, r.spot_idx, bool(r.was_hotspot), bool(called), int(hit.sum())])
                    if not called:
                        continue
                else:
                    sites.append([d, m, c, r.spot_idx, True, True, int(hit.sum())])
                if unified:
                    t, y = pre[n]
                    i, e, q = measure(t, y[hit].mean(0), 1. if variant in ("final_avg", "plain_avg") else 0.)
                else:
                    t = rec["time_ms"]
                    raw = rec["traces"][hit].mean(0)[(t >= 0) & (t <= 50)]
                    i, e = abs(raw.max()), abs(raw.min())
                    q = training_peaks(rec, np.vstack([hit, hit]), ns)[0]
                    if variant == "current_raw":
                        full = rec["traces"][hit].mean(0)
                        w = np.flatnonzero((t >= NET_MS[0]) & (t <= NET_MS[1]))
                        near = lambda j: full[(t >= t[j] - .5) & (t <= t[j] + .5)].mean()
                        q_raw = near(w[full[w].argmax()]) + near(w[full[w].argmin()])
                        shifts.append([d, m, c, r.spot_idx, int(hit.sum()), q, q_raw])
                        q = q_raw
                per_level[d].append([q, i + e, (i - e) / (i + e)])
        for d, v in per_level.items():
            if not v:
                continue
            q, u, si = np.array(v).T[:, None, :]
            for rank, strength in [("net", q), ("sum", u)]:
                collect(rows, [], (rank, d), m, c, strength, q, si)
    cells = pd.DataFrame(rows, columns=["rule", "animal", "cell", "band", "F", "G", "H", "mean_si"])
    mice = cells.groupby(["rule", "band", "animal"]).mean(numeric_only=True).reset_index()
    mice["G"] = mice.G.round(10)
    mice["da"] = mice.animal.map({a: im.slope(t[-20:]) for a, t in da_traces.items()})
    mice[["rank", "level"]] = pd.DataFrame(mice.pop("rule").tolist(), index=mice.index)
    stats = []
    for (rank, d, band), f in mice.groupby(["rank", "level", "band"]):
        for p in "FGH":
            z = f.dropna(subset=[p])
            y = z.da.abs() if p == "H" else z.da
            rho = z[p].corr(y, method="spearman")
            stats.append([variant, rank, d, band, p, len(z), rho, im.exact_rank_p(z[p], y) if np.isfinite(rho) else np.nan])
    stats = pd.DataFrame(stats, columns=["variant", "rank", "level", "band", "panel", "mice", "rho", "p"])
    sites = pd.DataFrame(sites, columns=["level", "animal", "cell", "spot_idx", "was_hotspot", "called", "kept"])
    counts = pd.DataFrame(counts, columns=["level", "sweeps", "crossed", "prestim_dropped", "kept"]).groupby("level").sum()
    DEST.mkdir(exist_ok=True)
    stats.to_csv(DEST / f"{variant}_stats.csv", index=False)
    sites.to_csv(DEST / f"{variant}_sites.csv", index=False)
    counts.to_csv(DEST / f"{variant}_counts.csv")
    if shifts:
        pd.DataFrame(shifts, columns=["level", "animal", "cell", "spot_idx", "kept", "q", "q_raw"]).to_csv(DEST / f"{variant}_shifts.csv", index=False)
    if newpeak:
        print(f"P90: {rescued[0]} sweeps with a pre-stimulus crossing kept, {rescued[1]} of them for a separate same-direction peak")
    return stats, sites, counts


def inputs():
    ns, _ = source()
    hot, da_traces = im.inputs()
    cache = pd.read_pickle(OUT / "qc_hotspot_trace_cache.pkl")
    spots = pd.read_pickle(OUT / "qc_hotspot_base_df.pkl")
    maps = hot[im.LEVEL].drop_duplicates()
    spots = spots.merge(maps, on=im.LEVEL)
    flag = hot[[*im.LEVEL, "spot_idx"]].assign(was_hotspot=True)
    spots = spots.merge(flag, on=[*im.LEVEL, "spot_idx"], how="left"); spots["was_hotspot"] = spots.was_hotspot.eq(True)
    return ns, cache, spots, hot, da_traces


if __name__ == "__main__":
    ns, cache, spots, hot, da_traces = inputs()
    print(f"{len(spots)} spots, {len(hot)} hotspots, {hot.groupby(CELL).ngroups} cells, {hot.animal.nunique()} mice")
    for variant in sys.argv[1:] or ["current", "unified", "prestim", "swapped"]:
        stats, sites, counts = run(variant, ns, cache, spots, hot, da_traces)
        print(variant)
        print(counts.to_string())
        print(sites.groupby("level").agg(scored=("called", "sum"), with_kept=("called", "size"), single=("kept", lambda k: (k == 1).sum())).to_string())
