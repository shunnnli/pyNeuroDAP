"""Illustrations using retained hotspot coordinates and measured repeat means."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from analysis import OUT
from switching import trace
from sites import LEVEL


def representatives(cell_sites, spot_ids=None):
    """Rank absolute contributions within one map. Prefer separated, sign-diverse examples."""
    if len(cell_sites[LEVEL].drop_duplicates()) != 1 or len(cell_sites) < 10:
        raise ValueError("Choose one recording map with at least ten sites")
    d = cell_sites.assign(magnitude=cell_sites.peak_contribution.abs()).sort_values(
        ["magnitude", "spot_idx"]).reset_index(drop=True)
    d["rank_pct"] = (np.arange(len(d)) + .5) * 100 / len(d)
    d["decile"] = (d.rank_pct // 10).astype(int) + 1
    if spot_ids is not None:
        picks = d.set_index("spot_idx", drop=False).loc[list(spot_ids)].reset_index(drop=True)
        if picks.decile.tolist() != list(range(1, 11)):
            raise ValueError("The example spots must still span D1 through D10 in order")
        return picks
    selected = []
    for k, group in d.groupby("decile"):
        # Two near-balanced examples, then alternate polarity when available.
        desired = 0 if k <= 2 else (-1 if k % 2 else 1)
        sign = np.where(group.peak_SI.abs() <= .2, 0, np.sign(group.peak_SI))
        score = (group.rank_pct - (10*k - 5)).abs() + 100 * (sign != desired)
        for idx in selected:
            other = d.loc[idx]
            distance = np.hypot(group.spot_col-other.spot_col, group.spot_row-other.spot_row)
            score += 6 * np.maximum(0, 4-distance)
        selected.append(score.idxmin())
    return d.loc[selected].reset_index(drop=True)


def trace_deciles(s, animal="SL455", cell=2, spot_ids=None):
    d = s[(s.animal == animal) & (s.cell == cell)]
    picks = representatives(d, spot_ids)
    cache = pd.read_pickle(OUT / "qc_hotspot_trace_cache.pkl")
    curves = {}
    for r in d.itertuples():
        rec = trace(cache, r)
        t = np.asarray(rec["time_ms"])
        y = np.mean(rec["traces"], axis=0)
        peak = y[(t >= 0) & (t <= 50)]
        i, e = abs(peak.max()), abs(peak.min())
        np.testing.assert_allclose((i-e)/(i+e), r.peak_SI, atol=1e-6)
        keep = (t >= -10) & (t <= 60)
        curves[r.spot_idx] = (t[keep], y[keep])
    del cache
    # Record the actual deflection for comparison with the signed net peak.
    peaks = []
    for spot in picks.spot_idx:
        t, y = curves[spot]
        indices = np.flatnonzero((t >= 0) & (t <= 50))
        j = indices[np.argmax(abs(y[indices]))]
        peaks.append((y[j], t[j]))
    picks[["deflection_pa", "peak_time_ms"]] = peaks
    cmap = LinearSegmentedColormap.from_list("plum", ["#d8b8df", "#a552b2", "#421065"])
    colors = cmap(np.linspace(0, 1, 10))
    fig, (stack, grid) = plt.subplots(1, 2, figsize=(16, 8.4), width_ratios=[1.16, 1], layout="constrained")
    # Leave extra space where opposing deflections would obscure each other.
    gaps = np.maximum(6., 1.2 + np.maximum(0, -picks.deflection_pa.values[:-1])
                      + np.maximum(0, picks.deflection_pa.values[1:]))
    offsets = np.r_[np.cumsum(gaps[::-1])[::-1], 0.]
    bottom = min(-9, picks.deflection_pa.iloc[-1]-1)
    stack.axvline(0, color="#d5cddd", lw=1, ls=":")
    stack.set(xticks=[], yticks=[],
              xlim=(-12, 61), ylim=(bottom, offsets[0]+6))
    stack.spines[:].set_visible(False)
    columns = [1.06, 1.19, 1.33, 1.50, 1.72]
    for x, label in zip(columns, ["Rank", "Spot", "Peak (pA)", "Peak SI", "Contribution"]):
        stack.text(x, 1.01, label, transform=stack.transAxes, ha="center", weight="bold", fontsize=10)
    grid.set_aspect("equal")
    width = 2**int(d.final_depth.iloc[0])
    grid.set(xlim=(-1, width), ylim=(width, -1), xlabel="Spot column", ylabel="Spot row")
    grid.set_title(f"Depth {int(d.final_depth.iloc[0])}   ·   {len(d)} retained hotspots", pad=14)
    stack.set_title(f"{animal}   ·   cell {cell}   ·   mean responses", loc="left", pad=14)
    for r in d.itertuples():
        t, y = curves[r.spot_idx]
        grid.plot(r.spot_col + .92*(t-25)/70, r.spot_row - y/15, lw=.7, color="#abb1ba")
    for i,r in enumerate(picks.itertuples()):
        t, y = curves[r.spot_idx]
        off = offsets[i]
        color = colors[i]
        stack.hlines(off, -10, 60, color="#ece8ef", lw=.75, zorder=0)
        stack.plot(t, off+y, color=color, lw=1.5, clip_on=False)
        for x, label in zip(columns, [f"D{i+1}", str(int(r.spot_idx)), f"{r.deflection_pa:+.2f}", f"{r.peak_SI:+.2f}", f"{r.peak_contribution:+.5f}"]):
            stack.text(x, off, label, transform=stack.get_yaxis_transform(), va="center", ha="center",
                       color=color if x==columns[0] else "#392748", weight="bold" if x==columns[0] else "normal")
        grid.plot(r.spot_col + .92*(t-25)/70, r.spot_row - y/15, color=color, lw=1.35, zorder=4)
        grid.scatter(r.spot_col, r.spot_row, s=187, edgecolor=color, facecolor='none', lw=1.5, zorder=5)
        grid.annotate(str(i+1), (r.spot_col, r.spot_row), xytext=(0, 9), textcoords="offset points",
                      ha="center", color="#36134e", fontsize=9, weight="bold", zorder=6,
                      bbox=dict(boxstyle="round,pad=.1", fc="white", ec="none", alpha=.85))
    # Scale bars in trace coordinates, independent of the vertical offsets.
    x0, y0 = -10, bottom + 1
    stack.plot([x0, x0, x0+10], [y0+5, y0, y0], lw=1.8, c="#362a42", solid_capstyle="butt")
    stack.annotate("5 pA", (x0, y0+2.5), xytext=(-5,0), textcoords="offset points", ha="right", va="center")
    stack.annotate("10 ms", (x0+5, y0), xytext=(0,-5), textcoords="offset points", ha="center", va="top")
    return fig, picks
