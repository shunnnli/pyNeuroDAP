"""Fig. 5 typography and layout helpers for the DMD supplementary figures (Supp 17–23).

Every panel is drawn on a figure the size of the Illustrator artboard, at its final position, so
the exported PDFs drop into the .ai file without scaling. Lengths are points measured from the
top-left corner of the artboard, like Illustrator's rulers. Text is exported as live Arial and
swapped to Helvetica on import.
"""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

from scatter_style import mean_fit

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Results/ep_lhb/supp"
W, H = 510.236, 481.890  # artboard, points

INK = "#202535"
STRONG, INTER, WEAK = "#009e73", "#3888df", "#c778d6"
BANDS = {"strong": STRONG, "intermediate": INTER, "weak": WEAK}
TASK = {"random": "#808080", "reward": "#009e73", "punish": "#8056bd"}
EPSC, IPSC = "#ffa53c", "#5b9bff"          # Supp 10
SI_PEAK, SI_CHARGE = "#a87d7d", "#e1c08a"  # Supp 10
INWARD, OUTWARD = EPSC, IPSC               # inward = excitatory (orange), outward = inhibitory (blue)
GRAY, NULL, CONTROL = "#9aa3ad", "#cccccc", "#b04f50"
REGISTRATION = "#fe01fe"  # full-page rectangle the Illustrator import aligns on, then deletes

RC = {
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 5, "axes.titlesize": 6, "axes.labelsize": 6, "axes.titlepad": 2,
    "axes.labelpad": 1.5, "axes.unicode_minus": False, "mathtext.default": "regular",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": .4,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.facecolor": "none", "figure.facecolor": "white", "savefig.facecolor": "white",
    "xtick.direction": "out", "ytick.direction": "out", "xtick.color": INK, "ytick.color": INK,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.width": .4, "ytick.major.width": .4,
    "xtick.minor.size": 1.2, "ytick.minor.size": 1.2, "xtick.minor.width": .3, "ytick.minor.width": .3,
    "xtick.major.pad": 1.2, "ytick.major.pad": 1.2, "xtick.labelsize": 5, "ytick.labelsize": 5,
    "lines.linewidth": .75, "lines.markersize": 3, "patch.linewidth": 0, "hatch.linewidth": .3,
    "legend.frameon": False, "legend.fontsize": 5, "legend.handlelength": 1.4,
    "legend.borderaxespad": .2, "legend.labelspacing": .25, "legend.handletextpad": .4,
    "figure.dpi": 200, "savefig.dpi": 300, "path.simplify": False,
    # matplotlib defaults that the seaborn theme of pyNeuroDAP.plots changes when it is imported
    "xtick.bottom": True, "ytick.left": True, "xtick.top": False, "ytick.right": False,
    "patch.force_edgecolor": False, "lines.solid_capstyle": "projecting", "axes.axisbelow": "line",
}


@contextmanager
def style():
    with mpl.rc_context(RC):
        yield


def figure():
    """Blank figure the size of the artboard."""
    return plt.figure(figsize=(W / 72, H / 72))


def axes(fig, left, top, width, height, **kw):
    """Axes whose plotting area has its top-left corner at (left, top), in points."""
    return fig.add_axes([left / W, 1 - (top + height) / H, width / W, height / H], **kw)


def text(fig, x, y, s, size=5, color=INK, ha="left", va="top", weight="normal", **kw):
    return fig.text(x / W, 1 - y / H, s, fontsize=size, color=color, ha=ha, va=va,
                    fontweight=weight, **kw)


def letter(fig, x, y, s):
    """Bold 10 pt panel letter with its top-left corner at (x, y)."""
    return text(fig, x, y, s, size=10, color="black", weight="bold")


LETTER_DROP = 9.5   # a panel letter sits this far below the top of its title bar, at the panel's left edge


def letter_ax(fig, ax, s, dx=28., dy=13., y=None):
    """Panel letter at the top-left of an axes: `dx` left of it, `dy` above its top (or at `y`)."""
    box = ax.get_position()
    return letter(fig, box.x0 * W - dx, (1 - box.y1) * H - dy if y is None else y, s)


def reletter(rows, mapping):
    """Rename the panel column of note rows, and panel references inside their text, old letter to new.

    Only single letters after 'panel', 'as in', 'in' or 'of' are treated as references; 'I + E',
    'I and E' and ranges such as 'E–H' (Fig. 5) are left alone.
    """
    import re
    ref = re.compile(r"\b(panels? |as in |in |of )([A-Z])\b(?! \+| and E|–|-)")
    swap = lambda m: m.group(1) + mapping.get(m.group(2), m.group(2))
    return [(mapping.get(p, p), item, ref.sub(swap, str(value))) for p, item, value in rows]


def title_bar(fig, left, right, top, bold, rest="", height=7.5):
    """Black Fig. 5 title bar: bold lead-in, regular remainder, centred white 6 pt text."""
    fig.add_artist(Rectangle((left / W, 1 - (top + height) / H), (right - left) / W, height / H,
                             transform=fig.transFigure, facecolor="black", edgecolor="none", lw=0))
    y = 1 - (top + height / 2 + .2) / H
    a = fig.text(0, y, bold, fontsize=6, color="white", fontweight="bold", ha="left", va="center")
    b = fig.text(0, y, rest, fontsize=6, color="white", ha="left", va="center")
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    wa, wb = [to_fig.transform_bbox(t.get_window_extent(renderer)).width if t.get_text() else 0.
              for t in (a, b)]
    gap = 1.6 / W if bold and rest else 0.
    start = (left + right) / 2 / W - (wa + gap + wb) / 2
    a.set_x(start)
    b.set_x(start + wa + gap)
    return a, b


def paragraph(fig, x, y, lines, size=5, leading=1.32, color=INK):
    """Left-aligned text block. A line starting with '**' is set bold."""
    for i, line in enumerate(lines):
        bold = line.startswith("**")
        text(fig, x, y + i * size * leading, line[2:] if bold else line, size=size, color=color,
             weight="bold" if bold else "normal")


def formula(fig, x, y, tex, size=7., color=INK, fontset="cm"):
    """A LaTeX-style formula as vector outlines with its top-left corner at (x, y), in points.

    `tex` is matplotlib mathtext without the dollar signs. Outlines keep the maths intact in
    Illustrator, where the import would otherwise swap its symbol fonts for Helvetica.
    Returns the (width, height) of the formula in points.
    """
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import PathPatch
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D
    with mpl.rc_context({"mathtext.fontset": fontset, "mathtext.default": "it"}):
        path = TextPath((0, 0), f"${tex}$", size=size, prop=FontProperties(math_fontfamily=fontset))
    box = path.get_extents()
    place = Affine2D().translate(x - box.x0, H - y - box.y1).scale(1 / 72) + fig.dpi_scale_trans
    fig.add_artist(PathPatch(path, transform=place, facecolor=color, edgecolor="none", lw=0))
    return box.width, box.height


def stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."


def p_text(p):
    if not np.isfinite(p):
        return "p = n/a"
    return "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".")


def dots(ax, x, y, color, size=3., alpha=1., **kw):
    """Filled markers `size` points across, without outline, as in Fig. 5 F–H."""
    return ax.scatter(x, y, s=size ** 2, color=color, alpha=alpha, linewidths=0, **kw)


def fit(ax, x, y, color, lw=1., alpha=.18):
    """Least-squares line with a ±1 SEM band over the data range."""
    result = mean_fit(x, y)
    if result is None:
        return
    grid, line, se = result
    ax.fill_between(grid, line - se, line + se, color=color, alpha=alpha, lw=0, zorder=.6)
    ax.plot(grid, line, color=color, lw=lw, zorder=1.1, solid_capstyle="butt")


def mean_sem(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (v.mean(), v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else (v.mean() if len(v) else np.nan, np.nan)


def bar_dots(ax, groups, colors, labels=None, width=.62, jitter=.16, seed=0, dot=2.2, bar_alpha=.75):
    """Mean ± SEM bars with one dot per unit. `groups` is a list of arrays."""
    rng = np.random.default_rng(seed)
    for i, (v, c) in enumerate(zip(groups, colors)):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        m, s = mean_sem(v)
        ax.bar(i, m, width=width, color=c, alpha=bar_alpha, lw=0, zorder=1)
        ax.scatter(i + rng.uniform(-jitter, jitter, len(v)), v, s=dot ** 2, color=c, linewidths=0,
                   zorder=3, clip_on=False)
        if np.isfinite(s):
            ax.errorbar(i, m, s, color=INK, lw=.5, capsize=1.2, capthick=.5, zorder=4)
    ax.set_xticks(range(len(groups)), labels or [""] * len(groups))
    ax.tick_params(axis="x", length=0)


def bracket(ax, i, j, y, label, size=5, pad=.01):
    """Horizontal comparison line in data x, axes-fraction y, with its label above."""
    trans = ax.get_xaxis_transform()
    ax.plot([i, j], [y, y], color=INK, lw=.5, transform=trans, clip_on=False)
    ax.text((i + j) / 2, y + pad, label, ha="center", va="bottom", fontsize=size, transform=trans)


def scale_bar(ax, x, y, dx=None, dy=None, xlabel="", ylabel="", lw=.5, size=5):
    """L-shaped scale bar with its corner at (x, y) in data units."""
    if dx:
        ax.plot([x, x + dx], [y, y], color=INK, lw=lw, clip_on=False, solid_capstyle="butt")
        ax.text(x + dx / 2, y, xlabel, ha="center", va="top", fontsize=size)
    if dy:
        ax.plot([x, x], [y, y + dy], color=INK, lw=lw, clip_on=False, solid_capstyle="butt")
        ax.text(x, y + dy / 2, ylabel + " ", ha="right", va="center", fontsize=size)


def bare(ax):
    """Trace panel without axes."""
    ax.set_axis_off()
    return ax


def build(panels, keys=None):
    """All panels (or `keys`) on one artboard-sized figure. `panels` maps a name to draw(fig)."""
    fig = figure()
    for key in keys or panels:
        panels[key](fig)
    return fig


def show(panels, keys=None):
    """Display the chosen panels in a notebook; the inline backend crops to their extent."""
    with style():
        fig = build(panels, [keys] if isinstance(keys, str) else keys)
        if not fig.axes:  # the inline backend skips a figure without axes, so frame a text-only panel
            fig.canvas.draw()
            box = Bbox.union([t.get_window_extent() for t in fig.findobj(mtext.Text) if t.get_text()])
            fig.add_axes(box.transformed(fig.transFigure.inverted()).bounds).set_axis_off()
        plt.show()


def show_notes(notes, panels=None):
    """Display the parameter rows of the chosen panels as a table in a notebook."""
    import pandas as pd
    from IPython.display import display
    keep = None if panels is None else {panels} if isinstance(panels, str) else set(panels)
    table = pd.DataFrame([r for r in notes if keep is None or r[0] in keep], columns=["panel", "item", "value"])
    with pd.option_context("display.max_colwidth", None, "display.max_rows", None):
        display(table)


NOTES_W = 380.  # width of the parameter table that sits beside the artboard, points


def notes_figure(rows, title=""):
    """Parameter table for the pasteboard: `rows` are (panel, item, value) strings.

    Sample sizes, tests, exact p values and definitions go here instead of on the artboard.
    """
    import textwrap
    size, lead, x_item, x_value = 6., 7.6, 22., 124.
    wrapped = [(str(panel), textwrap.wrap(str(item), 30) or [""], textwrap.wrap(str(value), 84) or [""])
               for panel, item, value in rows]
    height = 22. + sum(max(len(i), len(v)) * lead + 3. for _, i, v in wrapped) + 6.
    fig = plt.figure(figsize=(NOTES_W / 72, height / 72))

    def put(x, y, s, **kw):
        fig.text(x / NOTES_W, 1 - y / height, s, fontsize=size, ha="left", va="top", **kw)

    put(4, 4, title, fontweight="bold")
    y, last = 22., None
    for panel, item, value in wrapped:
        if panel != last:
            put(4, y, panel, fontweight="bold")
            last = panel
        for k, line in enumerate(item):
            put(x_item, y + k * lead, line, fontweight="bold")
        for k, line in enumerate(value):
            put(x_value, y + k * lead, line)
        y += max(len(item), len(value)) * lead + 3.
    return fig


def export(name, panels, out=OUT, notes=None):
    """One vector PDF per panel for Illustrator, plus a composite PDF and PNG preview.

    Each panel PDF is a full artboard with a registration rectangle behind the artwork, so every
    panel lands at its position after the import aligns that rectangle with the artboard.
    `notes`, rows of (panel, item, value), become `<name>_notes.pdf` and `.csv`: the parameter
    table that the import places on the pasteboard to the right of the artboard.
    """
    out.mkdir(parents=True, exist_ok=True)
    files = []
    with style():
        for key, draw in panels.items():
            fig = figure()
            fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, zorder=-100,
                                     facecolor=REGISTRATION, edgecolor="none", lw=0))
            draw(fig)
            path = out / f"{name}_{key}.pdf"
            fig.savefig(path, facecolor="none")
            plt.close(fig)
            files.append(path)
        fig = build(panels)
        fig.savefig(out / f"{name}.pdf")
        fig.savefig(out / f"{name}.png", dpi=300)
        plt.close(fig)
        if notes:
            import csv
            fig = notes_figure(notes, f"{name}: parameters of each panel (not part of the figure)")
            fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, zorder=-100,
                                     facecolor=REGISTRATION, edgecolor="none", lw=0))
            path = out / f"{name}_notes.pdf"
            fig.savefig(path, facecolor="none")
            plt.close(fig)
            files.append(path)
            with open(out / f"{name}_notes.csv", "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows([("panel", "item", "value"), *notes])
    return files
