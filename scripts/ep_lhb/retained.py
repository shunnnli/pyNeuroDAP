"""Default site table: every hotspot value comes from its retained sweeps.

Sweeps are preprocessed once (`unified.py`: baseline subtraction, then a 1 ms boxcar) and selection
and every value read that array. A sweep is retained when its outward or inward peak in `SELECT_MS`
exceeds the `PERCENTILE`th percentile of the control-window peaks pooled over the hotspots of its
map, per direction. A crossing that follows a pre-stimulus crossing of the same cutoff counts only
when the response is a separate peak. A hotspot needs `MIN_KEPT` retained sweeps. Hotspot versus
null calls are unchanged: they come from all sweeps. The trace cache holds the preprocessed kept sweeps.

`python retained.py` writes the table and the matching trace cache. `sites()` and `cache()` read them.
"""

import numpy as np
import pandas as pd
import unified as un
from dmd_source import OUT, source

PERCENTILE = 90.
SELECT_MS = (5., 25.)
MIN_KEPT = 1
SITES = OUT / "sites_retained.csv"
CACHE = OUT / "retained_trace_cache.pkl"
FULL_CACHE = OUT / "qc_hotspot_trace_cache.pkl"
LEVEL = ["animal", "results_folder", "cell", "search_idx", "final_depth"]
RULE = (f"control P{PERCENTILE:g}, {SELECT_MS[0]:g}–{SELECT_MS[1]:g} ms, separate from pre-stimulus events, "
        f"≥{MIN_KEPT} kept sweep")


def detect(frame, full, percentile=PERCENTILE, select_ms=SELECT_MS):
    """Boolean mask of retained sweeps for every row of `frame`, with the cutoffs of its map."""
    import switching as sw
    masks, cuts = {}, {}
    for _, g in frame.groupby(LEVEL):
        sweeps = {r.Index: un.preprocess(sw.trace(full, r)) for r in g.itertuples()}
        control = [un.window_peaks(t, y, un.CONTROL_MS) for t, y in sweeps.values()]
        out_cut, in_cut = [np.percentile(np.concatenate([p[k] for p in control]), percentile) for k in (0, 1)]
        for i, (t, y) in sweeps.items():
            masks[i] = un.kept(t, y, out_cut, in_cut, select_ms)
            cuts[i] = (out_cut, in_cut)
    return masks, cuts


def compute(frame, full, ns):
    """Retained site table, the hotspot frame with kept-sweep counts and the kept-sweep cache.

    `frame` is a hotspot table of the source pipeline (unique default index) and `full` its trace
    cache; nothing is written.
    """
    import sites as dm
    assert frame.is_hotspot.all()
    masks, cuts = detect(frame, full)
    kept = pd.Series({i: m.sum() for i, m in masks.items()}).loc[frame.index]
    frame = frame.assign(n_tested=frame.n_sweeps, n_sweeps=kept.to_numpy())
    use = frame[frame.n_sweeps >= MIN_KEPT]
    cache = {}
    for i, row in zip(use.index, use.to_dict("records")):
        key = ns["hotspot_trace_key"](row)
        cache[key] = {**full[key], "traces": un.preprocess(full[key])[1][masks[i]], "kept": masks[i]}
    # The boxcar has already averaged each sweep over 1 ms, so the net peak reads single samples.
    ns["PEAK_AVERAGE_MS"] = 0.
    log = pd.read_pickle(OUT / "all_analysis_base_log_df.pkl")
    calc, _ = ns["recalculate_hotspot_metrics"](use, log, cache, sign_mode=ns["HOTSPOT_SIGN_MODE"],
                                                auc_window_ms=ns["HOTSPOT_AUC_WINDOW_MS"])
    assert len(calc) == len(use)
    calc["synaptic_contribution"] = calc["peak_contribution"]
    sites = dm.site_metrics(calc, cache, ns)
    # I, E and I + E of the mean retained trace over 0–50 ms: the default strength ranking.
    peaks = []
    for row in sites.to_dict("records"):
        rec = cache[ns["hotspot_trace_key"](row)]
        peaks.append(un.measure(np.asarray(rec["time_ms"], float), rec["traces"].mean(0)))
    sites[["outward", "inward", "net_single"]] = np.array(peaks)
    sites["total_peak"] = sites.outward + sites.inward
    # The source net peak re-levels each sweep on a baseline that is already exactly zero.
    np.testing.assert_allclose(sites.q, sites.net_single, atol=1e-8)
    sites = sites.drop(columns="net_single")
    np.testing.assert_allclose((sites.outward - sites.inward) / sites.total_peak, sites.peak_SI, atol=1e-8)
    return sites, frame, cache


def build():
    ns, _ = source()
    sites, frame, cache = compute(pd.read_csv(OUT / "hotspot_metrics_df.csv"), pd.read_pickle(FULL_CACHE), ns)
    sites.to_csv(SITES, index=False)
    pd.to_pickle(cache, CACHE)
    dropped = frame[frame.n_sweeps < MIN_KEPT]
    dropped.to_csv(OUT / "sites_unretained.csv", index=False)
    return sites, frame


def sites():
    return pd.read_csv(SITES)


def cache():
    return pd.read_pickle(CACHE)


if __name__ == "__main__":
    s, frame = build()
    print(RULE)
    print(f"{int(frame.n_sweeps.sum()):,} of {int(frame.n_tested.sum()):,} sweeps kept · "
          f"{len(s):,} of {len(frame):,} hotspots · {s.groupby(dm_cell := ['animal','results_folder','cell']).ngroups} cells · "
          f"{s.animal.nunique()} mice")
    print(s.groupby("group").agg(sites=("q", "size"), mice=("animal", "nunique")))
