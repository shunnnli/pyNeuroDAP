"""Figures for H6 in notebook C. Simulated panels are labelled as simulated."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import crossing as cx
import virtual as vt
from crossing_plots import flow, TEAL, ORANGE, PURPLE, INK, GRAY, LIGHT, pct

SHOW = (vt.T >= -10) & (vt.T <= 60)


def net(w):
    return np.abs(w.max(-1)) - np.abs(w.min(-1))


def generator_figure(G, sweeps, animal="SL455", cell=2, seed=cx.SEED):
    """The generator, then recorded sites of one cell beside the same inputs simulated once.

    Sites, chosen among those with ten repeats: the largest expected inhibitory peak, the largest
    expected excitatory peak, the most sweeps with both successes, and the weakest input whose
    simulated measured sign differs from its latent sign (the weakest input if none differs).
    """
    rows = G.z.index[(G.z.animal == animal) & (G.z.cell == cell)].to_numpy()
    v = vt.own_map(G, [animal])
    v = v[v.parent.isin(rows)].reset_index(drop=True)
    rng = np.random.default_rng(cx.seeds(seed, 1, 30)[0])
    flags = {}
    sim = vt.simulate(G, v, rng, flags=flags)
    m = vt.measure(v, sim)
    expected = vt.waveform(G, v)
    latent, measured = net(expected), (m.outward - m.inward).to_numpy()
    ten = (v.n == 10).to_numpy()
    wrong = (np.sign(latent) != np.sign(measured)) & (latent != 0) & ten & np.isfinite(measured)
    weak = np.where(wrong if wrong.any() else ten & (latent != 0), np.abs(latent), np.inf).argmin()
    picks = [("Strong inhibitory input", np.where(ten, np.abs(expected.max(1)), -1).argmax()),
             ("Strong excitatory input", np.where(ten, np.abs(expected.min(1)), -1).argmax()),
             ("Overlapping responses", np.where(ten, G.z.both.to_numpy()[v.parent], -1).argmax()),
             ("Weak input", weak)]
    fig = plt.figure(figsize=(19, 10.5), layout="constrained")
    grid = fig.add_gridspec(3, 5, height_ratios=[.5, 1, 1])
    flow(fig.add_subplot(grid[0, :]), [
        ("Latent input", "event rates, sizes, latencies\nsign of expected waveform", INK),
        ("Net peak draws", "each sweep: none, one or both\nwith the cell's dependence", PURPLE),
        ("Sweep", "event waveforms + graded part\n+ same-cell baseline stretch", PURPLE),
        ("Detection and QC", "conditioned on detection, or\nre-detected above noise", TEAL),
        ("H4", "mean waveform → I, E → maps\n→ tolerances → minimum crossing", ORANGE)],
        "Schematic of one virtual input. The latent sign is fixed before any noise is added. Lower rows are an illustration from one cell.")
    cell_sweeps = np.concatenate([sweeps[r] for r in rows])
    stats = vt.sweep_stats(cell_sweeps)
    cut_i, cut_e = vt.cut(stats.null_inh), vt.cut(stats.null_exc)

    def draw(ax, y, has_i, has_e, title, mean=None):
        y = y - np.median(y[:, vt.PRE], axis=1, keepdims=True)
        for k in range(len(y)):
            color = PURPLE if has_i[k] and has_e[k] else TEAL if has_i[k] else ORANGE if has_e[k] else GRAY
            ax.plot(vt.T[SHOW], y[k, SHOW], color=color, lw=.8, alpha=.9 if has_i[k] or has_e[k] else .5)
        ax.plot(vt.T[SHOW], y.mean(0)[SHOW], color="k", lw=2)
        if mean is not None:
            ax.plot(vt.T[vt.WIN], mean, color="k", lw=1.4, ls="--")
        ax.axhline(0, color="k", lw=.5, ls=":")
        ax.axvline(0, color="k", lw=.5, ls=":")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Time from stimulus (ms)")

    name = {1: "inhibitory", -1: "excitatory", 0: "none"}
    for c, (kind, j) in enumerate(picks):
        r = v.parent[j]
        s = vt.sweep_stats(sweeps[r])
        ax = fig.add_subplot(grid[1, c])
        draw(ax, sweeps[r], *vt.counted(s, cut_i, cut_e),
             f"Recorded · {kind}\nI {G.z.outward[r]:.1f}, E {G.z.inward[r]:.1f} pA · measured sign {name[int(np.sign(G.z.outward[r] - G.z.inward[r]))]}")
        if c == 0:
            ax.set_ylabel("Current (pA)")
            for color, label in [(TEAL, "Outward hit"), (ORANGE, "Inward hit"), (PURPLE, "Both"), (GRAY, "Failure")]:
                ax.plot([], [], color=color, label=label)
            ax.plot([], [], color="k", lw=2, label="Mean of sweeps")
            ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        ax = fig.add_subplot(grid[2, c], sharey=ax)
        draw(ax, sim[j], *flags[j],
             f"Simulated · same input\nlatent sign {name[int(np.sign(latent[j]))]} · measured sign {name[int(np.sign(measured[j]))]}",
             mean=expected[j])
        if c == 0:
            ax.set_ylabel("Current (pA)")
            ax.plot([], [], color="k", lw=1.4, ls="--", label="Noise-free expected waveform")
            ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax = fig.add_subplot(grid[1, 4])
    x = (np.arange(len(G.kernels["inh"])) - vt.KERNEL[0]) * vt.DT
    ax.plot(x, G.kernels["inh"], color=TEAL, label=f"Inhibitory · {G.kernels['inh_events']} events")
    ax.plot(x, G.kernels["exc"], color=ORANGE, label=f"Excitatory · {G.kernels['exc_events']} events")
    ax.axhline(0, color="k", lw=.5, ls=":")
    ax.set(xlabel="Time from event peak (ms)", ylabel="Unit size")
    ax.set_title("Mixed-current templates\nmedian of clear peaks, all mice", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(grid[2, 4])
    bad = np.sign(latent) != np.sign(measured)
    ax.scatter(latent[~bad], measured[~bad], s=18, color=GRAY, label="Measured sign = latent sign")
    ax.scatter(latent[bad], measured[bad], s=22, color=ORANGE, label="Measured sign differs")
    for kind, j in picks:
        ax.scatter(latent[j], measured[j], s=150, facecolors="none", edgecolors="k", lw=1.2)
    ax.axhline(0, color="k", lw=.5)
    ax.axvline(0, color="k", lw=.5)
    ax.set_xscale("symlog", linthresh=2)
    ax.set_yscale("symlog", linthresh=2)
    ax.set(xlabel="Latent I − E of the expected waveform (pA)", ylabel="Measured I − E in this simulation (pA)")
    ax.set_title(f"Simulated cell · {len(v)} inputs\n{bad.mean():.0%} measured with the wrong sign, none switched", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    return fig


def predictive_figure(G, observed, pred, da):
    """Observed mouse summaries against simulated 95% ranges, for fitted summaries and independent checks."""
    order = [*da.sort_values("slope").animal, *G.controls]
    modes = [("Own inputs", TEAL, -.25), ("Held out · null A", GRAY, 0.), ("Held out · null B", PURPLE, .25)]
    names = {**vt.FITTED, **vt.CHECKS}
    fig, axs = plt.subplots(4, 4, figsize=(20, 14), layout="constrained")
    rows = []
    for ax, (key, label) in zip(axs.flat, names.items()):
        obs = observed[key].reindex(order)
        text = []
        for mode, color, shift in modes:
            mice = order if not mode.endswith("B") else order[:len(da)]
            g = pred[pred["mode"] == mode].groupby("animal")[key]
            lo, mid, hi = (g.quantile(q).reindex(mice) for q in (.025, .5, .975))
            x = np.arange(len(mice)) + shift
            ax.vlines(x, lo, hi, color=color, lw=3, alpha=.75)
            ax.scatter(x, mid, s=10, color=color, zorder=3)
            inside = ((obs[mice] >= lo) & (obs[mice] <= hi))[obs[mice].notna()]
            rows.append(dict(summary=label, fitted=key in vt.FITTED, mode=mode, covered=int(inside.sum()), mice=len(inside)))
            text.append(f"{inside.sum()}/{len(inside)}")
        ax.scatter(range(len(order)), obs, s=34, color="k", zorder=5)
        ax.axvline(len(da) - .5, color="gray", ls=":", lw=1)
        ax.set_xticks(range(len(order)), order, rotation=60, ha="right", fontsize=8)
        ax.set_title(f"{'Fitted' if key in vt.FITTED else 'Diagnostic'} · {label}\ninside the range: " + " · ".join(text), fontsize=9.5,
                     color=INK if key in vt.FITTED else ORANGE)
    for ax in axs.flat[len(names):]:
        ax.axis("off")
    ax = axs.flat[len(names)]
    ax.scatter([], [], s=34, color="k", label="Recorded")
    for mode, color, _ in modes:
        ax.plot([], [], color=color, lw=3, label=f"Simulated 95% range · {mode}")
    ax.legend(frameon=False, loc="center", fontsize=11)
    fig.suptitle("Recorded mouse summaries against simulated cohorts · DA mice ordered by slope, then controls · counts give own inputs · held out A · held out B")
    return fig, pd.DataFrame(rows)


def cohort_stats(sim):
    """Per simulated experiment: maximum and equal-mouse mean of the minimum crossing over the DA targets."""
    d = sim[sim.kind == "DA"]
    keys = ["null", "variant", "direction", "level", "repeats", "sim"]
    return d.groupby(keys).agg(maximum=("crossing", "max"), mean=("crossing", "mean"), realised=("realised", "mean"),
                               wrong=("wrong", "mean"), missing=("crossing", lambda v: int(v.isna().sum())),
                               tolerance=("tolerance", "first")).reset_index()


def null_table(null, observed, extra=None):
    """Upper-tail fractions of the recorded maximum and mean under every null and selection variant."""
    obs = observed[observed.kind == "DA"].crossing
    stats = cohort_stats(null)
    if extra is not None:
        stats = pd.concat([stats, cohort_stats(extra).assign(variant="Baseline artifacts capped")])
    rows = []
    for (name, variant), g in stats.groupby(["null", "variant"], sort=False):
        t, m = vt.tail(g.maximum, obs.max()), vt.tail(g["mean"], obs.mean())
        rows.append(dict(null=vt.NULLS[name], variant=variant, experiments=t["sims"], observed_max=obs.max(),
                         null_95=g.maximum.quantile(.95), any_crossing=(g.maximum > cx.ZERO).mean(), p_max=t["p"],
                         p_low=t["low"], p_high=t["high"], p_mean=m["p"], missing_maps=int(g.missing.sum()),
                         wrong_sign=g.wrong.mean(), tolerance=g.tolerance.median()))
    return pd.DataFrame(rows)


def null_figure(null, observed, da, variant="Conditioned on detection"):
    """Reference distributions of the primary statistic, the mean and the individual mice under each null."""
    obs = observed.set_index("animal")
    order = [*da.sort_values("slope").animal, *sorted(set(null.animal) - set(da.animal))]
    stats = cohort_stats(null[null.variant == variant])
    top, mean = obs.loc[da.animal, "crossing"].max(), obs.loc[da.animal, "crossing"].mean()
    fig, axs = plt.subplots(len(vt.NULLS), 3, figsize=(17, 4.2 * len(vt.NULLS)), layout="constrained", width_ratios=[1, 1, 1.5])
    for row, (key, label) in zip(axs, vt.NULLS.items()):
        g = stats[stats.null == key]
        for ax, column, value, text in [(row[0], "maximum", top, "Largest minimum crossing among ten targets"), (row[1], "mean", mean, "Equal-mouse mean of the minimum crossing")]:
            t = vt.tail(g[column], value)
            v = 100 * g[column].dropna()
            ax.hist(v, bins=np.linspace(0, max(v.max(), 100 * value) * 1.05 + 1e-9, 41), color=LIGHT, ec="white")
            ax.axvline(100 * value, color=ORANGE, lw=2, label=f"Recorded {pct(value)}")
            ax.set_yscale("symlog", linthresh=10)
            ax.set(xlabel=f"{text} (% of map weight)", ylabel="Simulated experiments")
            ax.set_title(f"{label}\n{t['at_least']} of {t['sims']} ≥ recorded · p = {t['p']:.3f} ({t['low']:.3f}–{t['high']:.3f})", fontsize=9.5)
            ax.legend(frameon=False, fontsize=8.5)
        ax = row[2]
        d = null[(null.variant == variant) & (null.null == key)]
        q = d.groupby("animal").crossing.quantile([.5, .95, .975]).unstack().reindex(order) * 100
        share = d.assign(p=d.crossing > cx.ZERO).groupby("animal").p.mean().reindex(order) * 100
        x = np.arange(len(order))
        ax.vlines(x, 0, q[.975], color=[INK] * len(da) + [GRAY] * (len(order) - len(da)), lw=4, alpha=.6)
        ax.scatter(x + .25, 100 * obs.loc[order, "crossing"], marker="<", color=ORANGE, s=60, zorder=4)
        for i, s in enumerate(share):
            ax.text(i, .98, f"{s:.0f}%", ha="center", va="top", fontsize=8, color=GRAY, transform=ax.get_xaxis_transform())
        ax.axvline(len(da) - .5, color="gray", ls=":", lw=1)
        ax.set_xticks(x, order, rotation=45, ha="right")
        ax.set(ylabel="Minimum crossing (% of map weight)")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
        ax.set_title("Per mouse layout · bar to simulated 97.5th percentile · triangle = recorded\ngrey numbers: simulated experiments needing any crossing", fontsize=9.5)
    return fig


def recovery_figure(rec, null):
    """Detection of known switching with realistic noise, by direction, repeat count and visibility."""
    main = "Excitatory to inhibitory"
    base = cohort_stats(null[null.null == "A"])
    stats = cohort_stats(rec)
    cutoff = {("Conditioned on detection", 1.): base[base.variant == "Conditioned on detection"].maximum.quantile(.95),
              ("Re-detected above noise", 1.): base[base.variant == "Re-detected above noise"].maximum.quantile(.95)}
    for repeats in (.5, 2.):
        cutoff["Conditioned on detection", repeats] = stats[(stats.level == 0) & (stats.repeats == repeats)].maximum.quantile(.95)
    rows = []
    for (variant, direction, level, repeats), g in stats[stats.level > 0].groupby(["variant", "direction", "level", "repeats"]):
        c = cutoff[variant, repeats]
        rows.append(dict(variant=variant, direction=direction, level=level, repeats=repeats, realised=g.realised.mean(),
                         detected=(g.maximum > c + 1e-12).mean(), recovered_max=g.maximum.mean(), recovered_mean=g["mean"].mean(), cutoff=c, sims=len(g)))
    t = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.8), layout="constrained")
    colors = dict(zip(cx.DIRECTIONS, [ORANGE, TEAL, PURPLE]))
    standard = t[(t.variant == "Conditioned on detection") & (t.repeats == 1)]
    for direction, g in standard.groupby("direction", sort=False):
        axs[0].plot(100 * g.realised, 100 * g.detected, marker="o", color=colors[direction], label=direction)
        axs[1].plot(100 * g.realised, 100 * g.recovered_mean, marker="o", color=colors[direction], label=direction)
    axs[0].axhline(5, color="k", ls="--", lw=1)
    axs[0].text(.02, 11, "dashed: the cutoff's 5% false-positive rate", fontsize=8.5, transform=axs[0].get_yaxis_transform())
    axs[0].set(xlabel="True switching weight in every target mouse (%)", ylabel="Experiments detected (%)", ylim=(0, 100),
               title=f"Power by direction\ndetected = maximum above {pct(cutoff['Conditioned on detection', 1.])}")
    axs[0].legend(frameon=False, fontsize=8.5)
    top = 100 * standard.realised.max()
    axs[1].plot([0, top], [0, top], ":", color="gray", lw=1, label="Perfect recovery")
    axs[1].set(xlabel="True switching weight in every target mouse (%)", ylabel="Recovered minimum crossing, mean over mice (%)",
               title="Recovered against true switching\nthe minimum is a lower bound, not an estimate")
    axs[1].legend(frameon=False, fontsize=8.5)
    for repeats, color in [(.5, GRAY), (1., INK), (2., PURPLE)]:
        g = t[(t.variant == "Conditioned on detection") & (t.direction == main) & (t.repeats == repeats)]
        axs[2].plot(100 * g.realised, 100 * g.detected, marker="o", color=color, label=f"{repeats:g} × recorded repeats")
    axs[2].axhline(5, color="k", ls="--", lw=1)
    axs[2].set(xlabel="True switching weight (%)", ylabel="Experiments detected (%)", ylim=(0, 100),
               title=f"Power by repeat count · {main.lower()}\neach curve uses its own null cutoff")
    axs[2].legend(frameon=False, fontsize=8.5)
    for variant, color in [("Conditioned on detection", INK), ("Re-detected above noise", TEAL)]:
        g = t[(t.variant == variant) & (t.direction == main) & (t.repeats == 1)]
        axs[3].plot(100 * g.realised, 100 * g.detected, marker="o", color=color, label=variant)
    axs[3].axhline(5, color="k", ls="--", lw=1)
    axs[3].set(xlabel="True switching weight (%)", ylabel="Experiments detected (%)", ylim=(0, 100),
               title=f"Power by visibility · {main.lower()}\neach curve uses its own null cutoff")
    axs[3].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Simulated known switching added to the control-resampling null · sweep noise and selection included")
    return fig, t


def shared_check(G, sweeps, shared, original, observed, animal="SL455", cell=2):
    """A single mixed response per repeat, followed by the cohort maximum statistic."""
    example = G.z[(G.z.animal == animal) & (G.z.cell == cell)]
    j = example.both.idxmax()
    v = vt.own_map(G).iloc[[j]]
    template = vt.waveform(G, v)[0]
    gains = vt.shared_gains(template, sweeps[j])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
    for ax, traces, title in zip(axes[:2], [sweeps[j][:,vt.WIN], gains[:,None]*template],
            [f"{animal} cell {cell} · spot {G.z.spot_idx[j]}", "One gain per mixed response"]):
        ax.plot(vt.T[vt.WIN], traces.T, color=PURPLE, lw=.9, alpha=.48)
        ax.plot(vt.T[vt.WIN], traces.mean(0), color=INK, lw=2)
        ax.axhline(0, color=GRAY, lw=.7, ls=':')
        ax.set(title=title, xlabel="Time from stimulus (ms)", ylabel="Current (pA)")
    lo, hi = (min(ax.get_ylim()[0] for ax in axes[:2]), max(ax.get_ylim()[1] for ax in axes[:2]))
    for ax in axes[:2]:
        ax.set_ylim(lo, hi)
    ax = axes[2]
    reference = observed.loc[observed.kind=='DA','crossing'].max()
    original = original[(original.null=='A') & (original.variant=='Conditioned on detection')]
    original = original[original.sim.isin(shared.sim)]
    rows = []
    for name, data, color in [('Peak draws',original,GRAY), ('Shared gain',shared,TEAL)]:
        stats = cohort_stats(data)
        # A small map can lose every input when none has a retained sweep. Those maps are counted, not fitted.
        assert not stats.realised.any()
        result = vt.tail(stats.maximum, reference)
        rows.append(dict(model=name, tolerance=stats.tolerance.median(), sign_error=stats.wrong.mean(),
                         missing_maps=int(stats.missing.sum()), **result))
        x = np.sort(100*stats.maximum)
        ax.step(np.r_[0,x], np.linspace(1,0,len(x)+1), where='post', color=color, lw=2,
                label=f"{name} · p {result['p']:.3f}")
    ax.axvline(100*reference, color=ORANGE, ls='--', label=f"Observed {reference:.1%}")
    ax.set(title="Null A · zero latent switching", xlabel="Maximum required crossing (%)",
           ylabel="Fraction of experiments above x", ylim=(-.02,1.02))
    ax.legend(frameon=False,fontsize=9)
    return fig, pd.DataFrame(rows)
