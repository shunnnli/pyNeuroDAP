"""Figures for H4d–H4f in notebook C. All numbers come from crossing.py tables."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import crossing as cx
import switch_transport as st
from sites import CELL

TEAL, ORANGE, PURPLE, INK, GRAY, LIGHT = "#00796e", "#c0582b", "#7254ac", "#172637", "#8998a6", "#d5dce3"


def flow(ax, steps, note=None):
    """A row of labelled boxes joined by arrows. It shows a procedure, never a site's history."""
    ax.set(xlim=(0, len(steps)), ylim=(0, 1))
    ax.axis("off")
    for i, (title, body, color) in enumerate(steps):
        ax.add_patch(FancyBboxPatch((i + .06, .2), .8, .62, boxstyle="round,pad=.02", fc="white", ec=color, lw=1.6))
        ax.text(i + .46, .66, title, ha="center", va="center", fontsize=10, fontweight="bold", color=color)
        ax.text(i + .46, .4, body, ha="center", va="center", fontsize=8.5, color=INK)
        if i < len(steps) - 1:
            ax.annotate("", (i + 1.05, .51), (i + .89, .51), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
    if note:
        ax.text(0.06, .04, note, fontsize=8.5, color=GRAY, style="italic")


def map_axes(ax, limit, title):
    ticks = [t for t in [0, 2, 5, 10, 20, 50, 100] if t < limit]
    ax.plot([0, limit], [0, limit], ":", color="gray", lw=1)
    ax.set_xscale("symlog", linthresh=2)
    ax.set_yscale("symlog", linthresh=2)
    ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Inhibitory peak I (pA)", ylabel="Excitatory peak E (pA)")
    ax.set_title(title, fontsize=10)
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.text(.97, .04, "inhibitory dominant", transform=ax.transAxes, ha="right", fontsize=8, color="gray")
    ax.text(.03, .96, "excitatory dominant", transform=ax.transAxes, va="top", fontsize=8, color="gray")


def bubbles(ax, cloud, color, label, ring=False):
    x, w = cloud
    ax.scatter(x[:, 0], x[:, 1], s=w * 1500, facecolors="none" if ring else color, edgecolors=color,
               lw=1.6 if ring else 0, alpha=1 if ring else .65, label=label)


def pct(v):
    return f"{100 * v:.1f}%"


# ------------------------------------------------------------------ H4d
def bootstrap_example(P, da, boot, observed, mice=("SL456", "SL455"), draw=0, seed=cx.SEED):
    """Schematic, then recorded maps beside one seeded bootstrap replicate for two mice."""
    order = list(da.sort_values("slope").animal)
    rng = np.random.default_rng(cx.seeds(seed, int(boot.draw.max()) + 1, 1)[draw])
    pool, frames = cx.draw_maps(P, order, rng)
    controls = P.z[P.z.animal.isin(P.controls)]
    fig = plt.figure(figsize=(15, 4.3 * len(mice) + 2.2), layout="constrained")
    grid = fig.add_gridspec(len(mice) + 1, 3, height_ratios=[.55] + [1] * len(mice))
    flow(fig.add_subplot(grid[0, :]), [
        ("Recorded maps", "5 control mice\n10 DA mice", INK),
        ("Resample", "control mice, then cells,\nthen whole sweeps per site", PURPLE),
        ("Rebuild maps", "mean waveform → I and E\nsame weights and compression", PURPLE),
        ("Fit twice", "fixed sign (M6c)\nand crossing allowed", TEAL),
        ("Minimum crossing", "least weight that must\ncross I = E to fit", ORANGE)],
        "Schematic of the procedure. Arrows show the order of the computation, not the history of any site.")
    limit = 1.05 * max(P.z.outward.max(), P.z.inward.max())
    fixed = boot[(boot.setting == "Fixed tolerance")]
    for i, mouse in enumerate(mice):
        ax = fig.add_subplot(grid[i + 1, 0])
        o = observed.set_index("animal").loc[mouse]
        bubbles(ax, st.cloud(controls), GRAY, "Pooled controls")
        bubbles(ax, st.cloud(P.z[P.z.animal == mouse]), INK, mouse, ring=True)
        map_axes(ax, limit, f"Recorded · {mouse}\nfixed-sign mismatch {o.fixed_score:.2f} × tolerance, minimum crossing {pct(o.crossing)}")
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, .9), markerscale=.7)
        ax = fig.add_subplot(grid[i + 1, 1])
        source, target = st.cloud(pool), st.cloud(frames[mouse])
        r = cx.minimum(source, target, P.tol, P.si_tol, P.noise, full=True)
        saved = fixed[(fixed.draw == draw) & (fixed.animal == mouse)].crossing.iloc[0]
        np.testing.assert_allclose(r["crossing"], saved, atol=1e-7)  # the picture is the cached draw
        bubbles(ax, source, PURPLE, "Resampled controls")
        bubbles(ax, target, INK, f"Resampled {mouse}", ring=True)
        map_axes(ax, limit, f"Bootstrap replicate {draw + 1} · {mouse}\nfixed-sign mismatch {r['fixed_score']:.2f} × tolerance, minimum crossing {pct(r['crossing'])}")
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, .9), markerscale=.7)
        ax = fig.add_subplot(grid[i + 1, 2])
        v = 100 * fixed[fixed.animal == mouse].crossing.to_numpy()
        ax.hist(v, bins=np.linspace(0, max(5, np.nanmax(v)) * 1.02, 41), color=LIGHT, ec="white")
        ax.axvline(100 * o.crossing, color=ORANGE, lw=2, label=f"Recorded {pct(o.crossing)}")
        ax.axvline(100 * r["crossing"], color=PURPLE, lw=1.5, ls="--", label=f"Replicate at left {pct(r['crossing'])}")
        ax.set(xlabel="Minimum crossing (% of map weight)", ylabel="Bootstrap experiments", yscale="symlog")
        ax.set_title(f"All {len(v)} replicates · {mouse}\n{(v > 100 * cx.ZERO).mean():.0%} need any crossing", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    return fig


def bootstrap_summary(boot, observed, da):
    """Per mouse and setting: median, 95% percentile interval and share of draws above numerical zero."""
    rows = []
    for (setting, animal), g in boot.groupby(["setting", "animal"]):
        v = g.crossing
        rows.append(dict(setting=setting, animal=animal, kind=g.kind.iloc[0], draws=len(v), infeasible=int(v.isna().sum()),
                         median=v.median(), low=v.quantile(.025), high=v.quantile(.975),
                         above_zero=(v > cx.ZERO).sum() / v.notna().sum()))
    out = pd.DataFrame(rows).merge(observed[["animal", "crossing", "slope"]].rename(columns={"crossing": "observed"}), on="animal")
    return out.sort_values(["setting", "kind", "slope", "animal"], ascending=[True, False, True, True]).reset_index(drop=True)


def bootstrap_mice(boot, observed, da):
    """One distribution per mouse, ordered by DA slope, with held-out controls at the right."""
    summary = bootstrap_summary(boot, observed, da)
    s = summary[summary.setting == "Fixed tolerance"].reset_index(drop=True)
    fixed = boot[boot.setting == "Fixed tolerance"]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(14, 7.5), layout="constrained", sharex=True, height_ratios=[2.2, 1])
    rng = np.random.default_rng(cx.SEED)
    for x, r in s.iterrows():
        v = 100 * fixed[fixed.animal == r.animal].crossing.dropna().to_numpy()
        color = INK if r.kind == "DA" else GRAY
        top.scatter(x + rng.uniform(-.28, .28, len(v)), v, s=5, color=color, alpha=.18, lw=0, rasterized=True)
        top.plot([x, x], [100 * r.low, 100 * r.high], color=color, lw=3, solid_capstyle="round")
        top.scatter(x, 100 * r["median"], marker="D", s=46, color="white", edgecolors=color, zorder=4, lw=1.6)
        top.scatter(x + .36, 100 * r.observed, marker="<", s=70, color=ORANGE, zorder=5)
        bottom.bar(x, 100 * r.above_zero, color=color, width=.62)
        bottom.text(x, 100 * r.above_zero + 2, f"{100 * r.above_zero:.0f}", ha="center", fontsize=9)
    n_da = int((s.kind == "DA").sum())
    for ax in (top, bottom):
        ax.axvline(n_da - .5, color="gray", ls=":", lw=1)
    top.scatter([], [], s=12, color=INK, alpha=.5, label="One bootstrap experiment")
    top.scatter([], [], marker="D", s=46, color="white", edgecolors=INK, lw=1.6, label="Bootstrap median")
    top.plot([], [], color=INK, lw=3, label="95% percentile interval")
    top.scatter([], [], marker="<", s=70, color=ORANGE, label="Recorded maps")
    top.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    top.set(ylabel="Minimum crossing (% of map weight)")
    top.set_title(f"Minimum crossing in {fixed.draw.nunique()} hierarchical bootstrap experiments · tolerances held fixed")
    top.text(n_da - .4, top.get_ylim()[1] * .93, "held-out controls,\nfitted from the other four", fontsize=8.5, color=GRAY, va="top")
    bottom.set(ylabel="Experiments needing\nany crossing (%)", ylim=(0, 112), xticks=range(len(s)),
               xticklabels=[f"{r.animal}\n{r.slope:+.3f}" if r.kind == "DA" else f"{r.animal}\ncontrol" for r in s.itertuples()])
    bottom.set_xlabel("DA mice ordered by DA slope, then control mice")
    return fig, summary


def cohort(boot, da, draws=10000, seed=cx.SEED):
    """Per-draw maximum and equal-mouse mean over the ten DA mice, and a mouse-resampled mean."""
    d = boot[(boot.kind == "DA")]
    wide = {s: g.pivot(index="draw", columns="animal", values="crossing") for s, g in d.groupby("setting")}
    stats = pd.concat([pd.DataFrame(dict(setting=s, draw=w.index, maximum=w.max(1).to_numpy(), mean=w.mean(1).to_numpy(),
                                         top=w.idxmax(1).where(w.max(1) > cx.ZERO, "none").to_numpy()))
                       for s, w in wide.items()], ignore_index=True)
    # Population interval: DA mice are also resampled as clusters, each with its own map draw.
    w = wide["Fixed tolerance"].to_numpy()
    rng = np.random.default_rng(cx.seeds(seed, 1, 5)[0])
    rows = rng.integers(0, len(w), draws)
    cols = rng.integers(0, w.shape[1], (draws, w.shape[1]))
    return stats, w[rows[:, None], cols].mean(1)


def bootstrap_population(boot, observed, da):
    """Fixed-cohort maximum and mean, the mouse-resampled mean, and the sensitivity checks."""
    stats, population = cohort(boot, da)
    obs = observed[observed.kind == "DA"].crossing
    f = stats[stats.setting == "Fixed tolerance"]
    fig, axs = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    ax = axs[0, 0]
    ax.hist(100 * f.maximum, bins=40, color=LIGHT, ec="white")
    ax.axvline(100 * obs.max(), color=ORANGE, lw=2, label=f"Recorded maximum {pct(obs.max())}")
    lo, hi = f.maximum.quantile([.025, .975])
    ax.set(xlabel="Largest minimum crossing among the ten DA mice (% of map weight)", ylabel="Bootstrap experiments",
           title=f"Maximum over the fixed cohort\nmedian {pct(f.maximum.median())}, 95% interval {pct(lo)} to {pct(hi)}, "
                 f"{(f.maximum > cx.ZERO).mean():.0%} above zero")
    ax.legend(frameon=False)
    ax = axs[0, 1]
    bins = np.linspace(0, 100 * max(f["mean"].max(), np.quantile(population, .995)) * 1.02, 41)
    ax.hist(100 * f["mean"], bins=bins, color=LIGHT, ec="white", label="Same ten mice in every experiment")
    ax.hist(100 * population, bins=bins, histtype="step", color=PURPLE, lw=1.6, weights=np.full(len(population), len(f) / len(population)),
            label="DA mice also resampled")
    ax.axvline(100 * obs.mean(), color=ORANGE, lw=2, label=f"Recorded mean {pct(obs.mean())}")
    a, b = f["mean"].quantile([.025, .975])
    c, e = np.quantile(population, [.025, .975])
    ax.set(xlabel="Equal-mouse mean of the minimum crossing (% of map weight)", ylabel="Bootstrap experiments",
           title=f"Mean over mice\nfixed cohort {pct(a)} to {pct(b)} · mice resampled {pct(c)} to {pct(e)}")
    ax.legend(frameon=False, fontsize=8.5)
    ax = axs[1, 0]
    order = list(da.sort_values("slope").animal)
    share = f.top.value_counts(normalize=True).reindex(["none", *order]).fillna(0)
    ax.bar(range(len(share)), 100 * share, color=[GRAY] + [INK] * len(order))
    ax.set(xticks=range(len(share)), ylabel="Bootstrap experiments (%)",
           title="Which mouse carries the maximum\n'none' means no DA mouse needs any crossing")
    ax.set_xticklabels(["none", *order], rotation=45, ha="right")
    ax = axs[1, 1]
    settings = ["Fixed tolerance", "Recalibrated tolerance", *sorted(s for s in boot.setting.unique() if s.startswith("Without"))]
    d = boot[boot.kind == "DA"].assign(pos=lambda v: v.crossing > cx.ZERO)
    grid = d.groupby(["setting", "animal"]).pos.mean().unstack().loc[settings, order] * 100
    grid.insert(0, "any DA mouse", [100 * (stats[stats.setting == s].maximum > cx.ZERO).mean() for s in settings])
    im = ax.imshow(grid.to_numpy(), cmap="Purples", vmin=0, vmax=100, aspect="auto")
    for (i, j), v in np.ndenumerate(grid.to_numpy()):
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.5, color="white" if v > 55 else INK)
    ax.set(xticks=range(grid.shape[1]), yticks=range(len(settings)), yticklabels=settings,
           title="Experiments needing any crossing (%)\nby tolerance choice and by control mouse left out")
    ax.set_xticklabels(grid.columns, rotation=45, ha="right")
    ax.spines[["left", "bottom"]].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=.7, label="% of experiments")
    table = pd.DataFrame(dict(
        setting=settings,
        any_mouse=[(stats[stats.setting == s].maximum > cx.ZERO).mean() for s in settings],
        max_median=[stats[stats.setting == s].maximum.median() for s in settings],
        max_high=[stats[stats.setting == s].maximum.quantile(.975) for s in settings],
        mean_low=[stats[stats.setting == s]["mean"].quantile(.025) for s in settings],
        mean_high=[stats[stats.setting == s]["mean"].quantile(.975) for s in settings]))
    table.attrs.update(population_low=c, population_high=e, top=share)
    return fig, table


# ------------------------------------------------------------------ H4e
def mouse_mean(t, column):
    """Sites equal within cell, cells equal within mouse."""
    return t.groupby(CELL)[column].mean().groupby("animal").mean()


def interval(v, draws=5000, seed=cx.SEED):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (draws, len(v)))].mean(1)
    return v.mean(), *np.quantile(means, [.025, .975])


def split_example(P, sites, animal="CM020", cell=2, seed=cx.SEED):
    """Sweeps, two disjoint halves and their SI for a clearly signed and a near-balanced site.

    Selection, from sites of this cell with at least four retained sweeps: the clearly signed site is the one with
    the largest I + E among sites whose halves never disagree. The near-balanced site is the one
    with the largest I + E among sites whose halves disagree in at least 40% of splits.
    """
    d = sites[(sites.animal == animal) & (sites.cell == cell)]
    full = d[d.n >= min(4, d.n.max())].assign(total=lambda v: v.outward + v.inward)
    picks = [("Clearly signed", full[full.disagree == 0].total.idxmax()),
             ("Near balanced", full[full.disagree >= .4].total.idxmax())]
    rng = np.random.default_rng(cx.seeds(seed, 1, 6)[0])
    ia, ea, ib, eb = cx.split(P, d.index.to_numpy(), rng)
    sa, sb = cx.signed_index(ia, ea), cx.signed_index(ib, eb)
    # Recover the same halves for the two plotted sites.
    rng = np.random.default_rng(cx.seeds(seed, 1, 6)[0])
    orders = {}
    rows = d.index.to_numpy()
    for k in np.unique(P.n[rows]):
        take = rows[P.n[rows] == k]
        orders.update(zip(take, rng.random((len(take), int(k))).argsort(1)))
    import retained
    cache = retained.cache()
    fig = plt.figure(figsize=(16, 8), layout="constrained")
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.25])
    for i, (kind, row) in enumerate(picks):
        rec = cache[tuple(P.z.loc[row, cx.KEYS])]
        t, y = np.asarray(rec["time_ms"], float), np.asarray(rec["traces"], float)
        keep = (t >= -10) & (t <= 60)
        h = len(y) // 2
        parts = [orders[row][:h], orders[row][h:2 * h]]
        j = list(rows).index(row)
        ax = fig.add_subplot(grid[i, 0])
        shift = 1.15 * np.ptp(y[:, keep], axis=1).max()
        for k in range(len(y)):
            color = TEAL if k in parts[0] else PURPLE if k in parts[1] else GRAY
            ax.plot(t[keep], y[k, keep] - k * shift, color=color, lw=.8)
        ax.axvline(0, color="k", lw=.5, ls=":")
        ax.set(xlabel="Time from stimulus (ms)", yticks=[], ylabel=f"{len(y)} retained sweeps, first at top")
        ax.set_title(f"{kind} · I + E = {P.z.outward[row] + P.z.inward[row]:.1f} pA\nevery retained sweep", fontsize=10)
        ax.spines["left"].set_visible(False)
        for c, (part, name, color, si) in enumerate([(parts[0], "Half A", TEAL, sa[j]), (parts[1], "Half B", PURPLE, sb[j])]):
            ax = fig.add_subplot(grid[i, 1 + c], sharey=None)
            mean = y[part].mean(0)
            window = (t >= cx.WINDOW[0]) & (t <= cx.WINDOW[1])
            np.testing.assert_allclose(cx.signed_index(abs(mean[window].max()), abs(mean[window].min())), si)
            ax.plot(t[keep], y[part][:, keep].T, color=color, lw=.6, alpha=.35)
            ax.plot(t[keep], mean[keep], color=color, lw=2)
            ax.axhline(0, color="k", lw=.5, ls=":")
            ax.axvspan(*cx.WINDOW, color=LIGHT, alpha=.25, lw=0)
            ax.set(xlabel="Time from stimulus (ms)", ylabel="Current (pA)" if c == 0 else "")
            ax.set_title(f"{name} · mean of {len(part)} sweeps\nSI = {si:+.2f}, {'inhibitory' if si > 0 else 'excitatory'} dominant", fontsize=10)
        if i == 0:
            ax.text(.98, .03, "shaded: peak window", transform=ax.transAxes, ha="right", fontsize=8, color=GRAY)
    ax = fig.add_subplot(grid[:, 3])
    for lo, hi in [((-1, 0), (0, 1)), ((0, 1), (-1, 0))]:
        ax.fill_between(lo, hi[0], hi[1], color=ORANGE, alpha=.12, lw=0)
    split = np.isfinite(sa) & np.isfinite(sb)
    differ = (np.sign(sa) != np.sign(sb)) & split
    ax.scatter(sa[~differ], sb[~differ], s=22, color=GRAY, label="Same sign in both halves")
    ax.scatter(sa[differ], sb[differ], s=26, color=ORANGE, label="Opposite signs")
    for kind, row in picks:
        j = list(rows).index(row)
        ax.scatter(sa[j], sb[j], s=190, facecolors="none", edgecolors="k", lw=1.5)
        ax.annotate(kind, (sa[j], sb[j]), textcoords="offset points", xytext=(9, 9), fontsize=9)
    ax.plot([-1, 1], [-1, 1], ":", color="gray", lw=1)
    ax.axhline(0, color="k", lw=.5)
    ax.axvline(0, color="k", lw=.5)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), xlabel="Peak SI in half A", ylabel="Peak SI in half B", aspect="equal")
    ax.set_title(f"{animal} cell {cell} · one random split of every site\n{differ[split].mean():.0%} of {int(split.sum())} sites with two or more retained sweeps change sign between halves", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    return fig


def split_population(sites, da):
    """Sign disagreement between halves by distance from zero, strength and repeat count, per mouse."""
    order = list(da.sort_values("slope").animal)
    mice = sorted(sites.animal.unique(), key=lambda m: (m not in order, order.index(m) if m in order else m))
    is_da = np.array([m in order for m in mice])
    fig, axs = plt.subplots(2, 2, figsize=(14, 9.5), layout="constrained")
    summary = {}

    def lines(ax, table, x, labels):
        table = table.reindex(mice)
        for m, row in table.iterrows():
            ax.plot(x, 100 * row.to_numpy(), color=INK if m in order else GRAY, lw=.8, alpha=.45, marker="o", ms=3)
        stats = np.array([interval(table[c]) for c in table.columns]) * 100
        ax.errorbar(x, stats[:, 0], yerr=[stats[:, 0] - stats[:, 1], stats[:, 2] - stats[:, 0]], color=ORANGE, lw=2.2,
                    marker="D", ms=6, capsize=3, zorder=5)
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 60)
        ax.axhline(50, color="gray", ls=":", lw=1)
        return stats

    # Distance from zero: half A places the site in a bin, half B is tested against it.
    k = len(cx.SI_EDGES) - 1
    cells = sites.groupby(CELL)[[f"bin_{a}_{j}" for a in "nx" for j in range(k)]].sum()
    rate = pd.DataFrame({j: cells[f"bin_x_{j}"] / cells[f"bin_n_{j}"].where(cells[f"bin_n_{j}"] > 0) for j in range(k)})
    by_si = rate.groupby("animal").mean()
    labels = [f"{a:.2g}–{min(b, 1):.2g}" for a, b in zip(cx.SI_EDGES[:-1], cx.SI_EDGES[1:])]
    summary["si"] = lines(axs[0, 0], by_si, np.arange(k), labels)
    axs[0, 0].set(xlabel="|Peak SI| of half A", ylabel="Half B has the opposite sign (% of splits)",
                  title="By distance from SI zero\nbin set by half A, tested on the independent half B")

    # Fractional overlap keeps all five bands equally weighted even with four sites.
    from redistribution import rank_weights
    weights = rank_weights(sites.strength.to_numpy(), sites.groupby(CELL).ngroup().to_numpy())
    w = pd.DataFrame(weights, index=sites.index)
    keys = [sites[k] for k in CELL]
    totals = w.mul(sites.disagree, axis=0).groupby(keys).sum()
    by_strength = (totals / w.groupby(keys).sum()).groupby("animal").mean()
    summary["strength"] = lines(axs[0, 1], by_strength, np.arange(5), ["weakest\nfifth", "2", "3", "4", "strongest\nfifth"])
    axs[0, 1].set(xlabel="Within-cell rank of I + E", ylabel="Halves disagree in sign (% of splits)",
                  title="By site strength\nrank uses all repeats, including the ones being split")

    ten = sites[sites.n >= 4]
    by_count = pd.DataFrame({c: mouse_mean(ten, f"disagree_{c}") for c in cx.COUNTS})
    summary["count"] = lines(axs[1, 0], by_count, np.array(cx.COUNTS), [str(c) for c in cx.COUNTS])
    axs[1, 0].set(xlabel="Sweeps averaged in each half", ylabel="Halves disagree in sign (% of splits)",
                  title=f"By repeat count · {len(ten)} sites with ≥4 retained sweeps\nlarger halves use only the sites that have enough sweeps")

    ax = axs[1, 1]
    random, drift = mouse_mean(sites, "disagree").reindex(mice) * 100, mouse_mean(sites, "drift_disagree").reindex(mice) * 100
    ax.scatter(random[is_da], drift[is_da], s=46, color=INK, label="DA mouse")
    ax.scatter(random[~is_da], drift[~is_da], s=46, color=GRAY, label="Control mouse")
    top = max(random.max(), drift.max()) * 1.1
    ax.plot([0, top], [0, top], ":", color="gray", lw=1)
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="Random halves disagree (% of sites)", ylabel="First and last repeats disagree (% of sites)",
           title="Drift check\nabove the line means the sign drifts across repeats")
    ax.legend(frameon=False, fontsize=9)
    summary.update(random=random, drift=drift, by_count=by_count, by_si=by_si)
    fig.suptitle("Sign disagreement between two halves of the same recording · thin lines are mice (dark DA, grey control) · diamonds are mouse means with 95% bootstrap intervals")
    return fig, summary


def half_map_plot(half, sites, da):
    """Raw disagreement of identified sites against the H4 minimum crossing between half maps."""
    order = list(da.sort_values("slope").animal)
    # A mouse with no site of two or more retained sweeps has no half maps.
    order = [m for m in order if m in set(half.animal)]
    mice = [*order, *sorted(set(half.animal) - set(order))]
    full = half[half.per_half == 0]
    g = full.groupby("animal")
    table = pd.DataFrame(dict(raw=g.raw.mean(), crossing=g.crossing.mean(), high=g.crossing.quantile(.975),
                              above_zero=g.crossing.apply(lambda v: (v > cx.ZERO).mean()), score=g.fixed_score.median(),
                              infeasible=g.crossing.apply(lambda v: int(v.isna().sum())))).loc[mice]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    x = np.arange(len(mice))
    ax = axs[0]
    ax.bar(x - .2, 100 * table.raw, width=.38, color=GRAY, label="Identified sites whose halves differ in sign (weighted)")
    ax.bar(x + .2, 100 * table.crossing, width=.38, color=ORANGE, label="H4 minimum crossing between the half maps")
    ax.errorbar(x + .2, 100 * table.crossing, yerr=[np.zeros(len(x)), 100 * np.maximum(table.high - table.crossing, 0)], fmt="none", color=INK, capsize=2)
    ax.axvline(len(order) - .5, color="gray", ls=":", lw=1)
    ax.set_xticks(x, mice, rotation=45, ha="right")
    ax.set(ylabel="% of map weight", title="Two measures of the same split\nmean over splits, whisker to the 97.5th percentile")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax = axs[1]
    ax.bar(x, 100 * table.above_zero, color=[INK] * len(order) + [GRAY] * (len(mice) - len(order)))
    for i, v in enumerate(100 * table.above_zero):
        ax.text(i, v + .3, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x, mice, rotation=45, ha="right")
    ax.set(ylabel="Splits needing any crossing (%)", title="How often two halves of one mouse\ncannot be fitted without crossing")
    ax = axs[2]
    sizes = sorted(half.per_half.unique(), key=lambda v: (v == 0, v))
    names = ["all (≤5)" if v == 0 else str(v) for v in sizes]
    mean = half.groupby(["animal", "per_half"]).crossing.mean().unstack()[sizes] * 100
    pos = half.assign(p=half.crossing > cx.ZERO).groupby(["animal", "per_half"]).p.mean().unstack()[sizes] * 100
    for m in mice:
        ax.plot(range(len(sizes)), pos.loc[m], color=INK if m in order else GRAY, lw=.8, alpha=.5, marker="o", ms=3)
    ax.plot(range(len(sizes)), pos.mean(), color=ORANGE, lw=2.2, marker="D", ms=6)
    ax.set_xticks(range(len(sizes)), names)
    ax.set(xlabel="Sweeps averaged in each half", ylabel="Splits needing any crossing (%)",
           title="Fewer repeats, more spurious crossing\nlines are mice, diamonds the mouse mean")
    table.attrs.update(by_count=pos.mean(), mean_by_count=mean.mean())
    return fig, table


# ------------------------------------------------------------------ H4f
def injection_plot(P, inj, animal="SL455", cell=2, level=.2, seed=cx.SEED):
    """A known switch in one cell, then recovery of injected switching weight at map level."""
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.8), layout="constrained")
    g = P.z[(P.z.animal == animal) & (P.z.cell == cell)]
    out, realised, picked = cx.inject(g, level, "Inhibitory to excitatory", np.random.default_rng(cx.seeds(seed, 1, 7)[0]))
    ax = axs[0]
    limit = 1.05 * max(g.outward.max(), g.inward.max())
    ax.scatter(g.outward, g.inward, s=16, color=GRAY, label="Recorded site")
    a, b = g.iloc[picked], out.iloc[picked]
    ax.plot(np.c_[a.outward, b.outward].T, np.c_[a.inward, b.inward].T, color=ORANGE, lw=.7, alpha=.6)
    ax.scatter(b.outward, b.inward, s=24, color=ORANGE, label="After the simulated switch")
    map_axes(ax, limit, f"Simulated switch · {animal} cell {cell}\nI and E swapped in {pct(realised)} of the cell's weight")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, .9))
    colors = dict(zip(cx.DIRECTIONS, [ORANGE, TEAL, PURPLE]))
    for ax, selection in zip(axs[1:3], cx.SELECTIONS):
        d = inj[inj.selection == selection]
        top = 100 * d.realised.max() * 1.05
        ax.plot([0, top], [0, top], ":", color="gray", lw=1, label="Perfect recovery")
        for direction, h in d.groupby("direction", sort=False):
            s = h.groupby("level").agg(x=("realised", "mean"), y=("crossing", "mean"), lo=("crossing", "min"), hi=("crossing", "max")) * 100
            ax.errorbar(s.x, s.y, yerr=[s.y - s.lo, s.hi - s.y], color=colors[direction], marker="o", capsize=3, label=direction)
        ax.set(xlabel="Injected switching weight, realised (% of map)", ylabel="Recovered minimum crossing (% of map)",
               xlim=(-1, top), ylim=(-1, top), title=f"{selection}\nmean and range over {int(d.rep.max()) + 1} random injections")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axs[3]
    for selection, ls in zip(cx.SELECTIONS, ["-", "--"]):
        for direction, h in inj[inj.selection == selection].groupby("direction", sort=False):
            s = h.groupby("level").agg(x=("realised", "mean"), y=("fixed_score", "mean"))
            ax.plot(100 * s.x, s.y, color=colors[direction], ls=ls, marker="o", ms=4)
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.text(.02, 1.02, "tolerance · crossing is needed only above this line", fontsize=8.5, transform=ax.get_yaxis_transform())
    ax.plot([], [], color=INK, ls="-", label=cx.SELECTIONS[0])
    ax.plot([], [], color=INK, ls="--", label=cx.SELECTIONS[1])
    ax.legend(frameon=False, fontsize=8, loc="center left")
    ax.set(xlabel="Injected switching weight, realised (% of map)", ylabel="Fixed-sign mismatch ÷ tolerance", ylim=(0, 1.3),
           title="Why recovery fails\nthe fixed-sign fit stays inside the tolerance")
    fig.suptitle("Algorithm validation on simulated switches in the pooled control map · no sweep noise, no selection")
    table = inj.groupby(["selection", "direction", "level"]).agg(realised=("realised", "mean"), recovered=("crossing", "mean"),
                                                                detected=("crossing", lambda v: (v > cx.ZERO).mean()),
                                                                fixed_score=("fixed_score", "mean")).reset_index()
    return fig, table
