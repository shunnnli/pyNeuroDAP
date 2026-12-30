"""Count-conditioned reference for B4a.3, independent of DA measurements."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import hotspot_dynamics as hd
import scatter_style as style

METRICS = {"effective": "Effective hotspot count", "share": "Top-five drive share"}


def reference(sites, counts, draws=10000, seed=2026):
    """Each draw samples N independent relative peak sizes from balanced controls."""
    d = sites.loc[sites.group.eq("random"), ["animal", "cell", "q"]].dropna().copy()
    d["size_pa"] = d.q.abs()
    cell = d.groupby(["animal", "cell"]).size_pa
    means = cell.transform("mean")
    if d.empty or (means <= 0).any():
        raise ValueError("Need positive total drive in every control cell")
    values = (d.size_pa / means).to_numpy()
    weights = 1. / (cell.transform("size") * d.groupby("animal").cell.transform("nunique"))
    weights = (weights / weights.sum()).to_numpy()
    rows = []
    for n in sorted(set(counts)):
        rng = np.random.default_rng([seed, int(n)])
        x = rng.choice(values, size=(draws, n), p=weights)
        total = x.sum(axis=1)
        if (total <= 0).any():
            raise ValueError("Zero total drive in a simulated map")
        effective = total**2 / np.square(x).sum(axis=1)
        share = (np.partition(x, n-5, axis=1)[:, -5:].sum(axis=1) / total
                 if n > 5 else np.ones(draws))
        row = dict(spots=n, draws=draws)
        for k, v in [("effective", effective), ("share", share)]:
            row[k+"_mean"] = v.mean()
            row[k+"_sd"] = v.std(ddof=1)
            row[k+"_lo"], row[k+"_hi"] = np.quantile(v, [.025, .975])
        rows.append(row)
    return pd.DataFrame(rows)


def normalize(detail, ref):
    d = detail.merge(ref, on="spots", how="left", validate="m:1")
    for k in METRICS:
        sd = d[k+"_sd"]
        d[k+"_z"] = (d[k] - d[k+"_mean"]) / sd.where(sd > 1e-12)
        scale = 100 if k == "share" else 1
        d[k+"_delta"] = (scale * (d[k] - d[k+"_mean"])).where(sd > 1e-12)
    return d


def reference_plot(d, ref):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
    for ax, (k, label) in zip(axes, METRICS.items()):
        ax.fill_between(ref.spots, ref[k+"_lo"], ref[k+"_hi"], color="#cedbe9", alpha=.7)
        ax.plot(ref.spots, ref[k+"_mean"], color="#345689", label="Expected mean")
        ax.scatter(d.spots, d[k], color="#17866b", s=21, label="Recorded cell", zorder=3)
        ax.set(xscale="log", xlabel="Retained hotspots per cell", ylabel=label)
        ax.set_xticks([4, 10, 20, 50, 100, 230], ["4","10","20","50","100","230"])
    from matplotlib.ticker import PercentFormatter
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].legend(loc="upper left", fontsize=8)
    return fig


def associations(d, cell_refit, *, raw=False, expected=False):
    """Report cell-weighted and mouse-weighted associations with different inference."""
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.6), sharey=True, layout="constrained")
    records = []
    rng = np.random.default_rng(2026)
    for j, (k, label) in enumerate(METRICS.items()):
        key = k+"_mean" if expected else (k if raw else k+"_delta")
        cells = d.dropna(subset=[k+"_delta", "abs_slope"])
        mice = cells.groupby("animal", as_index=False)[[key, "abs_slope"]].mean()
        for i, data in enumerate([cells, mice]):
            x, y = data[key], data.abs_slope
            ax = axes[i, j]
            if i == 0:
                rho, p, grid, se = cell_refit(data, key, rng)
                fit = np.polyval(np.polyfit(x, y, 1), grid)
                ax.fill_between(grid, fit-se, fit+se, color="#17866b", alpha=.17, lw=0)
                ax.plot(grid, fit, color="#17866b", lw=1.7)
            else:
                rho, p = x.corr(y, method="spearman"), hd.exact_rank_p(x, y)
                style.trend(ax, x, y, color="#17866b")
            unit = "mice" if i else "cells"
            records.append(dict(metric=k, unit=unit, cells=len(cells), mice=len(mice), rho=rho, p=p))
            if not (raw or expected):
                ax.axvline(0, color=".55", ls=":", lw=1)
            ax.scatter(x, y, color="#17866b", s=29, lw=0, zorder=3)
            ax.set_title(f"{len(data)} {unit}    ρ {rho:+.2f}    p {p:.3f}", fontsize=10)
            if raw or expected:
                ax.set_xlabel("Expected " + label.lower() if expected else label)
                if k == "share":
                    from matplotlib.ticker import PercentFormatter
                    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            else:
                ax.set_xlabel("Effective hotspots above expected (count)" if k == "effective"
                              else "Top-five share above expected (percentage points)")
            ax.set_ylim(0, .138)
            if not j:
                ax.set_ylabel("|DA slope|")
    tests = pd.DataFrame(records)
    tests["holm"] = hd.holm(tests.p)
    return fig, tests
