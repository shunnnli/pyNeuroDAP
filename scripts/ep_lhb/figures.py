"""Plotting helpers for the terminal whole-cell and hotspot notebooks."""

from pathlib import Path
import os
import shutil
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis import OUT, compare, standardized_effects, SEED

DA = {"amplitude": "#6b7280", "slope": "#008765"}
TASK = {"reward": "#17816c", "punish": "#8056bd", "random": "#747e8a"}


def models_figure(frame, models, adjust, terms, labels):
    """OLS and ridge on identical folds, with bootstrap effects for one joint OLS."""
    ols = compare(frame, "SI", models, adjust, ridge=False)
    ridge = compare(frame, "SI", models, adjust)
    table = ols.assign(ridge_mae=ridge.mae)
    effects = standardized_effects(frame, [*adjust, *terms])
    fig, (bar, coef) = plt.subplots(
        1, 2, figsize=(12.6, 5.6), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    ypos = np.arange(len(ols))
    base = ols.mae.iloc[0]
    bars = bar.barh(
        ypos, ols.mae, color=np.where(ols.mae < base, "#258575", "#a9bbcf"), height=0.67
    )
    bars[0].set_color("#344861")
    bar.axvline(base, color="#28344b", ls="--", lw=1, zorder=1)
    bar.scatter(
        ridge.mae,
        ypos,
        marker="D",
        s=22,
        color="#cd7326",
        edgecolors="white",
        lw=0.55,
        zorder=3,
    )
    for y, v in zip(ypos, ols.mae):
        bar.text(0.37, y, f"{v:.3f}", va="center", ha="right", fontsize=9)
    bar.set(
        yticks=ypos,
        yticklabels=ols.model.replace(
            {
                "Baseline": "Contingency only"
                if len(adjust) == 1
                else "Contingency × reversal baseline"
            }
        ),
        xlim=(0, max(0.38, ols.mae.max() + 0.05)),
        xlabel="Leave-one-mouse-out MAE (SI units)",
        title="OLS error   ·   lower is better",
    )
    bar.tick_params(axis="y", labelsize=9)
    bar.invert_yaxis()
    bar.legend(
        handles=[
            Line2D([], [], marker="D", color="#cd7326", ls="", label="Ridge check"),
            Line2D([], [], color="#28344b", ls="--", label="OLS baseline"),
        ],
        loc="upper left",
        bbox_to_anchor=(0, -0.12),
        ncol=2,
        fontsize=9,
    )
    e = effects.iloc[::-1]
    coef.axvline(0, color=".65", ls="--", lw=0.9)
    coef.hlines(np.arange(len(e)), e.lo, e.hi, color="#356799", lw=2)
    coef.scatter(e.beta, np.arange(len(e)), color="#214567", s=35)
    coef.set(
        yticks=np.arange(len(e)),
        yticklabels=e.term.map(labels),
        xlabel="Standardized coefficient (95% interval)",
        title="Joint OLS model",
        ylim=(-0.7, len(e) - 0.3),
    )
    coef.tick_params(axis="y", labelsize=9)
    return table, effects


def stable_plot(cells):
    """Use the MATLAB panel only for the matching input and plotting scripts."""
    source = Path(__file__).with_name("stable_figure.m")
    method = source.parents[3] / "NeuroDAP/Methods/plotScatterBar.m"
    csv = OUT / "A_stable_cells.csv"
    fig = OUT / "A_stable.png"
    content = cells.to_csv(index=False)
    changed = not csv.exists() or csv.read_text() != content
    if changed:
        csv.write_text(content)
    if not fig.exists() or fig.stat().st_mtime < max(
        f.stat().st_mtime for f in (csv, source, method)
    ):
        matlab = (
            os.getenv("MATLAB_BIN")
            or shutil.which("matlab")
            or "/Applications/MATLAB_R2024b.app/bin/matlab"
        )
        folder = str(OUT).replace("'", "''")
        subprocess.run(
            [matlab, "-batch", f"stable_figure('{folder}')"],
            cwd=source.parent,
            check=True,
        )
    return fig


def scan_panels(scan, cohort):
    """Common axes for associations, nominal p values and prediction error."""
    fig, axs = plt.subplots(3, 3, figsize=(13.6, 9.4), sharex=False, sharey="col")
    fig.suptitle(
        "Available mice at each window"
        if cohort == "available"
        else "Fixed cohort across all windows",
        fontsize=15,
        weight="bold",
        y=1.06,
    )
    colors = {**DA, "contingency alone": "#b47432"}
    keys = [
        Line2D([], [], color=v, lw=2, ls="--" if i == 2 else "-", label=k.capitalize())
        for i, (k, v) in enumerate(colors.items())
    ]
    fig.legend(
        handles=keys,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=3,
        frameon=False,
    )
    for j, width in enumerate([10, 20, 30]):
        sample = scan[(scan.cohort == cohort) & (scan.width == width)].sort_values(
            "offset"
        )
        r, p, m = axs[j]
        for measure, g in sample.groupby("measure"):
            for ax, col in zip(axs[j], ["rho", "p", "mae"]):
                ax.plot(-g.offset, g[col], color=DA[measure], lw=2)
                corrected = g[g.p_scan < 0.05]
                if len(corrected):
                    ax.scatter(
                        -corrected.offset, corrected[col], s=20, color=DA[measure]
                    )
        m.plot(
            -g.offset, g.baseline, color=colors["contingency alone"], ls="--", lw=1.6
        )
        r.axhline(0, color=".7", lw=0.9)
        p.axhline(0.05, ls="--", color=".6", lw=1)
        r.set(ylim=(-0.55, 0.8), ylabel=f"{width} trials\nSpearman ρ")
        p.set(yscale="log", ylim=(0.0001, 1.15), ylabel="Two-sided p value")
        p.set_yticks(
            [0.0001, 0.001, 0.01, 0.05, 1], labels=[".0001", ".001", ".01", ".05", "1"]
        )
        m.set_ylabel("MAE (SI units)")
        for ax in axs[j]:
            ax.set_xlim(-20, 0)
            ax.set_xticks([-20, -15, -10, -5, 0])
            ax.grid(axis="x", alpha=0.12)
        counts = g.set_index("offset").mice.reindex([20, 15, 10, 5, 0])
        # Counts correspond to the same ticks on all three axes.
        r.set_xticklabels([f"{-k}\n{v}" for k, v in counts.items()])
        r.tick_params(labelbottom=True)
        r.text(-0.095, -0.157, "n", ha="right", transform=r.transAxes, fontsize=9)
        if j == 0:
            for ax, title in zip(
                axs[j],
                ["Association with SI", "Pointwise significance", "Held-out SI error"],
            ):
                ax.set_title(title)
    for ax in axs[2]:
        ax.set_xlabel("Window end relative to final trial")
    return fig


def scan_heatmaps(scan):
    fig, axs = plt.subplots(
        2, 2, figsize=(11, 7.2), sharex=True, sharey=True, layout="constrained"
    )
    for row, cohort in enumerate(["available", "fixed"]):
        for col, measure in enumerate(DA):
            ax = axs[row, col]
            g = scan[(scan.cohort == cohort) & (scan.measure == measure)]
            grid = g.assign(end=-g.offset).pivot(
                index="width", columns="end", values="rho"
            )
            im = ax.imshow(
                grid,
                origin="lower",
                cmap="RdBu_r",
                aspect="auto",
                interpolation="nearest",
                extent=(-20.5, 0.5, 9.5, 40.5),
                vmin=-0.75,
                vmax=0.75,
            )
            if row == 0:
                ax.set_title("Signed DA amplitude" if col == 0 else "DA slope")
            if col == 0:
                ax.set_ylabel(
                    ("Available mice" if row == 0 else "Fixed mice")
                    + "\nWindow length (trials)"
                )
            if row == 1:
                ax.set_xlabel("Window end relative to final trial")
            ax.set_xticks(range(-20, 1, 5))
            ax.set_yticks(range(10, 41, 5))
    fig.colorbar(im, ax=axs, label="Spearman ρ with terminal SI", shrink=0.85)
    return fig


def dmd_panels(scan, moving=False):
    """Plot terminal window lengths or end-aligned moving windows."""
    fig, axes = plt.subplots(
        2, 3, figsize=(14, 6.8), layout="constrained", sharex=False, sharey="col"
    )
    z = scan[scan.cohort == "available"].copy()
    if moving:
        z = z[z.width.isin([10, 20])].copy()
        z["x"] = -z.offset
        z["style"] = np.where(z.width == 10, "--", "-")
    else:
        z = z[z.offset == 0].copy()
        z["x"] = z.width
        z["style"] = "-"
        ref = z[z.width == 10].copy()
        z = pd.concat([z, ref.assign(style="--"), ref.assign(style="--", x=31)])
    z = z.sort_values("x")
    title = "Moving windows · smoothed DA" if moving else "Terminal windows · raw DA"
    fig.suptitle(title, weight="bold", fontsize=14)
    for i, tail in enumerate(["strong", "intermediate", "weak"]):
        part = z[z["tail"] == tail]
        for (measure, ls), g in part.groupby(["measure", "style"]):
            for ax, key in zip(axes[i], ["rho", "p", "mae"]):
                ax.plot(
                    g.x,
                    g[key],
                    ls,
                    color=DA[measure],
                    lw=1.9,
                    label=measure,
                )
            if measure == "amplitude":
                axes[i, 2].plot(g.x, g.baseline, ls, color="#b8752b", lw=1.4)
        r, p, m = axes[i]
        r.axhline(0, lw=0.8, color=".7")
        p.axhline(0.05, lw=1, color=".55", ls=":")
        r.set(ylabel=tail.title() + " decile\nSpearman ρ", ylim=(-1, 1))
        p.set(yscale="log", ylabel="Two-sided p", ylim=(0.003, 1.15))
        p.set_yticks(
            [0.005, 0.01, 0.05, 0.1, 0.5, 1],
            labels=[".005", ".01", ".05", ".1", ".5", "1"],
        )
        m.set_ylabel("Signed contribution MAE")
        ticks = [-21, -16, -11, -6, 0] if moving else [10, 15, 20, 25, 31]
        for ax in axes[i]:
            ax.set_xticks(ticks)
            ax.set_xlim(min(ticks), max(ticks))
        if i == 0:
            for ax, name in zip(
                axes[i],
                [
                    "Association",
                    "Pointwise significance",
                    "Held-out contribution error",
                ],
            ):
                ax.set_title(name)
        else:
            for ax in axes[i]:
                ax.set_xlabel(
                    "Window end relative to final trial"
                    if moving
                    else "Window length (trials)"
                )

    def count(x):
        g = part[part.x == x]
        if moving:
            return "/".join(
                str(int(g[g.width == k].mice.iloc[0])) if any(g.width == k) else "–"
                for k in [20, 10]
            )
        return str(int(g[g["style"] == "-"].mice.iloc[0]))

    axes[1, 0].set_xticks(ticks, [f"{x}\nn={count(x)}" for x in ticks])
    axes[1, 1].set_xticks(ticks, [str(x) for x in ticks])
    # A common legend describes both rows.
    fig.legend(
        handles=[Line2D([], [], color=v, lw=2, label=k.title()) for k, v in DA.items()]
        + [
            Line2D([], [], color="#b8752b", label="Contingency only"),
            Line2D(
                [], [], color=".2", label="20 trials" if moving else "Variable length"
            ),
            Line2D([], [], color=".2", ls="--", label="10 trials"),
        ],
        loc="outside lower center",
        ncol=5,
        frameon=False,
        fontsize=9,
    )
    return fig


def dmd_maps(scan):
    fig, axs = plt.subplots(
        3, 4, figsize=(14, 9), layout="constrained", sharex=True, sharey=True
    )
    for row, tail in enumerate(["strong", "intermediate", "weak"]):
        for j, cohort in enumerate(["available", "fixed"]):
            for k, variable in enumerate(DA):
                ax = axs[row, 2 * j + k]
                g = scan[
                    (scan.cohort == cohort)
                    & (scan.measure == variable)
                    & (scan["tail"] == tail)
                ]
                z = g.assign(end=-g.offset).pivot(
                    index="width", columns="end", values="rho"
                )
                ax.set_facecolor("#e1e5e9")
                ax.set_yticks([10, 15, 20, 25, 30])
                im = ax.imshow(
                    z,
                    extent=(-21.5, 0.5, 9.5, 31.5),
                    origin="lower",
                    vmin=-1,
                    vmax=1,
                    cmap="RdBu_r",
                    aspect="auto",
                    interpolation="nearest",
                )
                if not row:
                    ax.set_title(f"{cohort.title()} · {variable}", fontsize=11)
                if not j and not k:
                    ax.set_ylabel(f"{tail.title()}\nLength (trials)")
                if row:
                    ax.set_xlabel("Window end (trials)")
    fig.colorbar(im, ax=axs, label="Spearman ρ", shrink=0.85)
    return fig


def label_mouse(ax, x, y, name, placed):
    """Space nearby labels horizontally or vertically, in axes coordinates."""
    # Resolve pending autoscaling before placing labels in axes coordinates.
    ax.get_xlim()
    ax.get_ylim()
    xy = ax.transLimits.transform((x, y))
    shifts = [
        (0.015, 0.028),
        (0.015, -0.054),
        (-0.13, 0.028),
        (-0.13, -0.054),
        (0.015, 0.078),
        (-0.13, -0.103),
        (0.015, 0.13),
    ]

    def penalty(d):
        a, b = xy + d
        return sum(
            abs(a - u) < 0.126 and abs(b - v) < 0.049 for u, v in placed
        ) + 10 * int(a < 0 or b < 0 or a > 0.87 or b > 0.96)

    dx, dy = min(shifts, key=penalty)
    pos = xy + [dx, dy]
    placed.append(pos)
    ax.annotate(
        name,
        (x, y),
        xytext=pos,
        textcoords=ax.transAxes,
        fontsize=8,
        arrowprops=dict(arrowstyle="-", lw=0.5, color=".6", shrinkB=4)
        if abs(dy) > 0.07
        else None,
    )


def reversal_panels(p):
    fig, axs = plt.subplots(
        1, 3, figsize=(14.7, 4.35), layout="constrained", sharex=True
    )
    for ax, key, title in zip(
        axs, ["B", "strong", "weak"], ["All hotspots", "Strongest 10%", "Weakest 10%"]
    ):
        x = p.level * p.direction
        y = p[key] * p.direction
        lim = 1.2 * (
            abs(y).max()
            if key == "B"
            else p[["strong", "intermediate", "weak"]].abs().max().max()
        )
        ax.set(
            xlim=(min(x) - 0.6, max(x) + 0.95),
            ylim=(-lim, lim),
            title=title,
            ylabel="Aligned cell balance"
            if key == "B"
            else "Aligned signed contribution",
            xlabel="DA aligned to new contingency",
        )
        ax.axvspan(ax.get_xlim()[0], 0, ymin=0.5, color="#e1f4e9", zorder=-5)
        for ref in [ax.axvline, ax.axhline]:
            ref(0, color=".6", lw=0.8)
        placed = []
        for r in p.itertuples():
            a, b = r.direction * r.level, r.direction * getattr(r, key)
            ax.scatter(
                a, b, c=TASK[r.task], marker="o" if r.old_supported else "x", s=48
            )
            label_mouse(ax, a, b, r.animal, placed)
        ax.text(
            0.025,
            0.95,
            "Old DA / new bias",
            transform=ax.transAxes,
            fontsize=9,
            va="top",
        )
    fig.legend(
        handles=[
            Line2D([], [], marker=mark, color=color, ls="", label=label)
            for mark, color, label in [
                ("o", TASK["reward"], "Reward"),
                ("o", TASK["punish"], "Punishment"),
                ("o", ".25", "Prior DA supports old direction"),
                ("x", ".25", "Prior DA lacks expected polarity"),
            ]
        ],
        loc="outside lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    return fig


def raw_reversal(p):
    """Show old and current DA on the original axis at the one terminal slice value."""
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharey="col", layout="constrained")
    for j, (col, title) in enumerate(
        [
            ("B", "All sites"),
            ("strong", "Strong · top 20%"),
            ("intermediate", "Intermediate · 40–60%"),
            ("weak", "Weak · bottom 20%"),
        ]
    ):
        lim = 1.25 * (
            p[col].abs().max()
            if col == "B"
            else p[["strong", "intermediate", "weak"]].abs().max().max()
        )
        for i, task in enumerate(["reward", "punish"]):
            ax = axes[i, j]
            group = p[p.task == task]
            low, high = (-0.85, 2.3) if not i else (-0.55, 5.4)
            ax.set(xlim=(low, high), ylim=(-lim, lim), xlabel="Signed DA amplitude")
            if not i:
                ax.set_title(title)
            if not j:
                ax.set_ylabel(
                    ("Puff → water" if not i else "Water → puff") + "\nCell balance"
                )
            else:
                ax.set_ylabel("Signed contribution")
            ax.axvspan(
                low if not i else 0,
                0 if not i else high,
                ymin=0.5 if not i else 0,
                ymax=1 if not i else 0.5,
                color="#e0f0e8",
            )
            ax.axhline(0, color=".65", lw=0.8)
            ax.axvline(0, color=".65", lw=0.8)
            placed = []
            for r in group.itertuples():
                y = getattr(r, col)
                ax.plot([r.old_level, r.level], [y, y], lw=1, color=".6")
                ax.scatter(
                    r.old_level, y, color="white", edgecolor=".4", s=33, zorder=3
                )
                ax.scatter(r.level, y, color=TASK[task], s=43, zorder=4)
                label_mouse(ax, r.level, y, r.animal, placed)
    fig.legend(
        handles=[
            Line2D([], [], marker="o", color=c, markeredgecolor=".4", ls="", label=l)
            for c, l in [
                ("white", "Prior DA"),
                (TASK["reward"], "Reward patch DA"),
                (TASK["punish"], "Punishment patch DA"),
            ]
        ],
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    return fig


def timed_heatmaps(scan):
    from matplotlib.patches import Patch

    fig, axs = plt.subplots(2, 2, figsize=(14, 8), sharey=True, layout="constrained")
    for row, signal in enumerate(["raw", "smoothed"]):
        for col, width in enumerate([10, 20]):
            ax = axs[row, col]
            g = scan[(scan.signal == signal) & (scan.width == width)]
            grid = g.pivot(index="decile", columns="offset", values="rho").sort_index(
                axis=1, ascending=False
            )
            lag = int(grid.columns.max())
            im = ax.imshow(
                grid,
                extent=(-lag - 0.5, 0.5, 0.5, 10.5),
                vmin=-1,
                vmax=1,
                origin="lower",
                aspect="auto",
                cmap="RdBu_r",
                interpolation="nearest",
            )
            for r in g[g.p < 0.05].itertuples():
                ax.text(
                    -r.offset,
                    r.decile,
                    "★" if r.adjusted < 0.05 else "○",
                    color="white" if abs(r.rho) > 0.6 else "black",
                    fontsize=12,
                    ha="center",
                    va="center",
                )
            ax.set_title(f"{signal.title()} DA   ·   {width} trials")
            ticks = sorted(
                set([lag, *range(0, lag + 1, 3 if lag > 15 else 2)]), reverse=True
            )
            counts = g.groupby("offset").mice.first()
            ax.set_xticks([-x for x in ticks], [f"{x}\n{counts[x]}" for x in ticks])
            ax.set_yticks(range(1, 11))
            ax.set_xlabel("Trials before session end   ·   n below ticks")
            if col == 0:
                ax.set_ylabel("Strength decile (10 = strongest)")
    fig.colorbar(im, ax=axs, label="Spearman ρ with DA slope", shrink=0.85)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                mfc="none",
                color=".2",
                ls="",
                label="Nominal p < .05 only",
            ),
            Line2D(
                [],
                [],
                marker="*",
                color=".2",
                ls="",
                label="Holm p < .05 across all four maps",
            ),
        ],
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    return fig


def paper_style():
    """Fig. 4 typography, short inward ticks and open black axes."""
    plt.rcParams.update({
        "font.family": ["Helvetica", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.labelcolor": "black", "axes.edgecolor": "black", "axes.linewidth": .85,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.major.size": 3,
        "ytick.major.size": 3, "xtick.major.width": .8, "ytick.major.width": .8,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False,
    })


BAND_COLORS = {"strong": "#691347", "intermediate": "#913bbb", "weak": "#079d9d"}


def _rho_palette(palette="blue-orange"):
    from matplotlib.colors import LinearSegmentedColormap
    low, high = {"blue-orange": ("#4e92ff", "#fb9b00"),
                 "green-purple": ("#009e73", "#8768f7")}[palette]
    return LinearSegmentedColormap.from_list(palette, [low, "#ffffff", high], N=257)


def _band_box(ax, low, high, name):
    from matplotlib import patheffects
    ax.add_patch(plt.Rectangle(
        (19.5, low-.5), 1, high-low+1, fill=False, edgecolor=BAND_COLORS[name],
        linewidth=2.4, clip_on=False, zorder=5,
        path_effects=[patheffects.Stroke(linewidth=4.7, foreground="white"),
                      patheffects.Normal()]))


def scatter_band_map(data, bands, palettes=("blue-orange",)):
    """Show each decile separately and report paired contributions in the margin."""
    titles = {"slope": "DA slope", "level": "Mean signed DA"}
    labels = {"blue-orange": "Blue – white – orange", "green-purple": "Green – white – purple"}
    fig, axes = plt.subplots(2, len(palettes)+1, figsize=(7*len(palettes)+2.5, 8.4),
                             layout="constrained", width_ratios=[5]*len(palettes)+[1.2])
    for row, (target, title) in enumerate(titles.items()):
        d = data[data.target == target]
        grid = d.pivot(index="decile", columns="width", values="rho")
        selected = bands[(bands.width == 20) & (bands.target == target)]
        for col, palette in enumerate(palettes):
            ax = axes[row,col]
            im = ax.imshow(grid, origin="lower", aspect="auto", extent=(9.5,31.5,.5,10.5),
                           interpolation="nearest", vmin=-1, vmax=1, cmap=_rho_palette(palette))
            for r in d[d.p < .05].itertuples():
                ax.text(r.width, r.decile, "★" if r.adjusted < .05 else "○",
                        color="white" if abs(r.rho) > .65 and palette == "green-purple" else "black",
                        ha="center", va="center")
            ax.set(yticks=range(1,11), xticks=range(10,32),
                   title=f"{title}   ·   {labels[palette]}", xlabel="Maximum number of final EP-only trials")
            if not col:
                ax.set_ylabel("Strength decile (10 = strongest)")
            for r in selected.itertuples():
                _band_box(ax, r.low, r.high, r.group)
            fig.colorbar(im, ax=ax, label="Spearman ρ", pad=.02, ticks=[-1,-.5,0,.5,1])
        side = axes[row,-1]
        side.set(xlim=(0,1), ylim=(.5,10.5), title="B4a   ·   up to 20 trials")
        side.set_axis_off()
        for r in selected.itertuples():
            y = (r.low + r.high)/2
            color = BAND_COLORS[r.group]
            side.plot([.04,.04], [r.low-.36,r.high+.36], color=color, lw=2.4)
            side.text(.11, y, f"{r.group.title()}   D{r.low}–{r.high}\nρ {r.rho:+.3f}   p {r.p:.3f}",
                      va="center", color=color, fontsize=10, linespacing=1.45)
    fig.suptitle(f"{data.mice.iloc[0]} mice   ·   ○ nominal p < .05     ★ Holm p < .05")
    return fig


def terminal_map(d):
    cmap = _rho_palette()
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True, layout="constrained")
    for ax, (key, title) in zip(
        axs, [("amplitude", "Mean signed DA"), ("slope", "DA slope")]
    ):
        g = d[d.measure == key]
        grid = g.pivot(index="decile", columns="width", values="rho")
        im = ax.imshow(
            grid,
            origin="lower",
            aspect="auto",
            extent=(9.5, 31.5, 0.5, 10.5),
            vmin=-1,
            vmax=1,
            cmap=cmap, interpolation="nearest",
        )
        for r in g[g.p < 0.05].itertuples():
            ax.text(
                r.width,
                r.decile,
                "★" if r.adjusted < 0.05 else "○",
                color="white" if r.rho < -0.6 else "black",
                ha="center",
                va="center",
                fontsize=12,
            )
        if key == "slope":
            for low, high, name in [(9,10,"strong"), (5,6,"intermediate"), (1,2,"weak")]:
                _band_box(ax, low, high, name)
        ticks = [10, 14, 15, 20, 24, 25, 28, 31]
        counts = g.groupby("width").mice.first()
        ax.set_xticks(ticks, [f"{x}\n{counts[x]}" for x in ticks])
        ax.set(
            yticks=range(1, 11),
            title=title,
            xlabel="Final trials included   ·   n below ticks",
        )
    axs[0].set_ylabel("Strength decile (10 = strongest)")
    fig.colorbar(im, ax=axs, label="Spearman ρ")
    fig.suptitle(
        "Terminal windows   ·   ○ nominal p < .05     ★ Holm p < .05", weight="bold"
    )
    return fig


def reversal_guide(p):
    g = p.sort_values(
        ["old_supported", "direction", "animal"], ascending=[False, False, True]
    )
    cols = ["old_level", "level", "B", "strong", "intermediate", "weak"]
    v = g[cols].mul(g.direction, axis=0)
    fig, ax = plt.subplots(figsize=(11, 4.7), layout="constrained")
    ax.imshow(
        np.sign(v),
        cmap=plt.matplotlib.colors.ListedColormap(["#f7dfcf", "#cef0e2"]),
        vmin=-1,
        vmax=1,
        aspect="auto",
    )
    for i, row in enumerate(v.values):
        for j, x in enumerate(row):
            ax.text(j, i, f"{x:+.3f}", ha="center", va="center", fontsize=10)
    ax.set_xticks(
        range(6),
        ["Prior DA", "Patch DA", "All sites", "Strong", "Intermediate", "Weak"],
    )
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(g)), [f"{r.animal}  ·  {r.task}" for r in g.itertuples()])
    ax.axvline(1.5, color="white", lw=4)
    ax.axhline(g.old_supported.sum() - 0.5, color="white", lw=4)
    ax.set_title(
        "Peach = old direction    ·    Green = new direction    ·    Values aligned to patch task",
        pad=16,
    )
    return fig


def split_agreement(rates, paired):
    """Mouse rows with DA polarity context and a shared, centered color scale."""
    from matplotlib.colors import LinearSegmentedColormap

    z = rates.merge(
        paired[["animal", "old_supported", "level", "direction"]],
        how="left",
        on="animal",
        validate="1:1",
    )
    z["state"] = np.select(
        [z.level.isna(), ~z.old_supported.eq(True), z.level * z.direction < 0],
        ["No patch DA", "Prior DA atypical", "Old DA retained"],
        default="New DA polarity",
    )
    z = z.sort_values(
        ["state", "group", "animal"],
        key=lambda v: (
            v.map(
                {
                    "Old DA retained": 0,
                    "New DA polarity": 1,
                    "Prior DA atypical": 2,
                    "No patch DA": 3,
                }
            )
            if v.name == "state"
            else v
        ),
    ).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 5.9), layout="constrained")
    cmap = LinearSegmentedColormap.from_list(
        "agreement", ["#a94922", "#fffaf3", "#087163"]
    )
    v = z[["strong", "intermediate", "weak"]].to_numpy()
    im = ax.imshow(v, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(v):
        for j, pct in enumerate(row):
            ax.text(
                j,
                i,
                f"{pct:.1f}%",
                ha="center",
                va="center",
                color="white" if pct < 18 or pct > 82 else "#19293a",
                weight="bold",
            )
        if i and z.state[i] != z.state[i - 1]:
            ax.axhline(i - 0.5, color="white", lw=4)
    ax.set_xticks(
        range(3), ["Strong · top 20%", "Intermediate · 40–60%", "Weak · bottom 20%"]
    )
    ax.xaxis.tick_top()
    ax.set_yticks(
        range(len(z)),
        [f"{r.animal}  ·  {r.group}  ·  {r.state}" for r in z.itertuples()],
    )
    ax.tick_params(length=0, pad=8)
    ax.set_title("Splits favoring the new contingency", pad=16, weight="bold")
    fig.colorbar(
        im, ax=ax, ticks=[0, 25, 50, 75, 100], label="Agreement (%)", shrink=0.8
    )
    return fig
