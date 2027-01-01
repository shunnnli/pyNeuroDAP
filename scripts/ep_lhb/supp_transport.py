"""Supp 23 · can the control map be turned into a learned map without any site changing sign?

Optimal-transport feasibility fits of notebook C, section H4 (`switch_transport`), drawn in the
Fig. 5 style. Every number comes from `switch_transport`: the fits are rerun on the retained-sweep
site table exactly as in the notebook, and only the plotting is redone here.

    A  worked example, SL456: start, target, fitted maps, SI distributions, six rules
    B  mice fitted against the tolerance
    C  minimum mismatch of the 15 rules, all hotspots free to move
    D  the same with only intermediate hotspots (I + E ranks 40–60 %) free to move

The artboard carries axes, short titles and colour keys only. `notes()` returns the parameter table
(rules, score, tolerances, n and every value read off the panels) that is placed beside the artboard.
The figure is descriptive: it has no statistical test and so no significance marks.
"""

import sys
import tempfile
from contextlib import contextmanager
from functools import lru_cache, wraps
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib as mpl
import numpy as np
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgba
from matplotlib.container import ErrorbarContainer
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

import organization as org
import retained
import sites as dm
import supp_style as ss
import switch_transport as st
import trajectory_tests as tt
from trials import patch_da

if str(ss.ROOT) not in sys.path:
    sys.path.append(str(ss.ROOT))
with mpl.rc_context():  # importing the lab package applies a seaborn theme: keep the caller's settings
    from pyNeuroDAP.plots import plotScatterBar

# Settings of that theme which supp_style.RC does not set. Panels are drawn with matplotlib's own values,
# so the figure is the same whether or not the lab package was imported earlier in the session.
RC = {"xtick.bottom": True, "ytick.left": True, "xtick.top": False, "ytick.right": False,
      "patch.force_edgecolor": False, "patch.edgecolor": "black", "lines.solid_capstyle": "projecting",
      "axes.axisbelow": "line", "legend.title_fontsize": None}


def _panel(draw):
    """Run a panel's drawing function under RC."""
    @wraps(draw)
    def drawn(fig, *args, **kwargs):
        with mpl.rc_context(RC):
            return draw(fig, *args, **kwargs)
    return drawn

MOUSE = "SL456"
BAND = "40–60%"                              # intermediate hotspots, as in st.RESTRICTED
SIX = ["M1c", "M3c", "M5c", "M6a", "M6c", "M6"]  # rules of the worked example, as in st.example
PANELS_B = [["M1", "M1c", "M2", "M2c", "M3", "M3c"], ["M4", "M5", "M5c", "M6", "M6a", "M6c"]]
RULE_COLORS = st.COLORS + ["#365395", "#a07621", "#ac4775"]  # st.calibration_sensitivity
COLOR = {m: c for models in PANELS_B for m, c in zip(models, RULE_COLORS)}
FIT, MISS = "#4d5668", ss.CONTROL            # within tolerance, above tolerance
RING = "#435369"
FIT_LIMIT = 1 + 1e-6                         # "within tolerance", as in st.restricted_overview


@contextmanager
def _keep_caches():
    """`organization` and the fits save csv tables as a side effect. Send them to a temp folder."""
    old = org.OUT, st.OUT
    with tempfile.TemporaryDirectory() as tmp:
        org.OUT = st.OUT = Path(tmp)
        try:
            yield
        finally:
            org.OUT, st.OUT = old


@lru_cache(maxsize=1)
def data():
    """Site table and DA table of notebook C (first code cell), then the H4 fits."""
    s = retained.sites()
    mice = dm.mice(dm.summarize(s))
    a, traces = patch_da(return_traces=True)
    paired = mice.merge(a, on="animal", validate="1:1")
    assert (paired.group == paired.task).all()
    sites, _, _ = dm.strength_profiles(s, sign="hotspot_sign")
    labels = org.compare({mouse: traces[mouse] for mouse in paired.animal})
    np.testing.assert_allclose(labels.raw20, paired.set_index("animal").loc[labels.animal, "slope"])
    da = paired.merge(labels[["animal", "original"]], validate="1:1")
    with _keep_caches():
        peak_sites, _, _ = org.organization(tt.dmd_sample(sites, labels), paired)
        calibration, transport = st.fit(peak_sites, da)
        restricted = st.restricted_fit(peak_sites, da, transport)
    return dict(sites=s, peak_sites=peak_sites, da=da, calibration=calibration,
                transport=transport, restricted=restricted)


# ---------------------------------------------------------------- numbers behind each panel

@lru_cache(maxsize=None)
def example(mouse=MOUSE):
    """Clouds, fitted clouds and rule scores of one mouse: the computation of st.example."""
    d = data()
    z, res = d["peak_sites"], d["transport"]
    source = st.cloud(z[z.trajectory == "random"])
    target = st.cloud(z[z.animal == mouse])
    table = res.query("animal==@mouse and price=='Both' and cap==1").set_index("model")
    tol, si_tol, noise = table.iloc[0][["tolerance", "si_tolerance", "noise"]]
    sets = {"Controls": source, mouse: target}
    for rule in ("M6c", "M6"):
        sets[rule], ratio = st.fitted_cloud(source, target, rule, noise, tol, si_tol)
        np.testing.assert_allclose(ratio, table.loc[rule, "ratio"], atol=1e-6)
    cdf = {}
    for name, (x, w) in sets.items():
        si = st.sign_index(x)
        idx = np.argsort(si)
        cdf[name] = dict(x=np.r_[-1, si[idx], 1], y=np.r_[0, w[idx].cumsum(), 1],
                         positive=w[si > 0].sum())
    return dict(sets=sets, cdf=cdf, scores=table.loc[SIX, "ratio"], tol=tol, si_tol=si_tol,
                noise=noise, limit=max(points.max() for points, _ in sets.values()) * 1.05)


def scores():
    """Mouse × rule minimum mismatch ÷ tolerance with every hotspot free to move (st.overview)."""
    d = data()["transport"].query("price=='Both' and cap==1")
    x = d.pivot(index="animal", columns="model", values="ratio")[st.MODELS]
    if not np.isfinite(x.values).all():
        raise ValueError("Missing mouse mismatch scores")
    return x


def restricted_scores(band=BAND):
    """The same with one band of I + E ranks free to move, and mice within tolerance per rule."""
    r = data()["restricted"]
    x = r[r.band == band].pivot(index="animal", columns="model", values="ratio")[st.MODELS]
    counts = r.assign(ok=r.ratio <= FIT_LIMIT).groupby(["model", "band"]).ok.sum().unstack()
    share = r[r.band == band].share.unique()
    assert len(share) == 1
    return x, counts.loc[st.MODELS, ["all", band]], float(share[0])


def sensitivity():
    """Steps of mice fitted against the tolerance and the three yardsticks (st.calibration_sensitivity)."""
    d = data()
    cal, res = d["calibration"], d["transport"]
    res = res[(res.price == "Both") & (res.cap == 1)]
    levels = cal.groupby("kind")[["distance", "si_distance"]].median()
    scale = levels.loc["Repeat halves"]
    controls = cal[cal.kind == "Control pairs"].mouse
    cells = cal[(cal.kind == "Within mouse") & cal.mouse.isin(controls)][["distance", "si_distance"]].median()
    marks = {"repeat halves": 1.,
             "two control mice": float((levels.loc["Control pairs"] / scale).max()),
             "two cells of a control mouse": float((cells / scale).max())}
    steps = {m: np.sort(res[res.model == m].ratio.values) for models in PANELS_B for m in models}
    return steps, marks, dict(repeat=scale, controls=levels.loc["Control pairs"], cells=cells)


def rule_key():
    """What each rule family and suffix allows, read from st.RULES."""
    name = {m: text.split(" · ", 1)[1] for m, text in st.RULES.items()}
    suffix = {}
    for s in "ac":
        tails = {name[m].rsplit(", ", 1)[-1] for m in st.MODELS if m.endswith(s)}
        assert len(tails) == 1, tails
        suffix[s] = tails.pop()
    return {m: name[m] for m in ["M1", "M2", "M3", "M4", "M5", "M6"]}, suffix


# ---------------------------------------------------------------- panel A

def _map(ax, e, name, rings):
    limit = e["limit"]
    ax.plot([0, limit], [0, limit], ":", color=ss.GRAY, lw=.5, zorder=0)
    if rings:  # the target underneath: a ring left empty received no fitted weight
        y, v = e["sets"][MOUSE]
        ax.scatter(y[:, 0], y[:, 1], s=v * AREA, facecolors="none", edgecolors=RING, linewidths=.4, zorder=2)
    x, w = e["sets"][name]
    side = np.sign(x[:, 0] - x[:, 1])
    colors = np.where(side > 0, ss.OUTWARD, np.where(side < 0, ss.INWARD, ss.GRAY))
    ax.scatter(x[:, 0], x[:, 1], s=w * AREA, c=list(colors), alpha=.75, linewidths=0, zorder=3)
    ax.set(xlim=(0, limit), ylim=(0, limit))
    # Most weight sits below 20 pA: symmetric-log axes, linear below 2 pA, as in st.example.
    ax.set_xscale("symlog", linthresh=LINEAR)
    ax.set_yscale("symlog", linthresh=LINEAR)
    major = [t for t in (0, 2, 10, 100) if t < limit]
    minor = [t for t in (5, 20, 50) if t < limit]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(major, [str(t) for t in major])
        axis.set_ticks(minor, minor=True)
    ax.text(.98, .03, "I > E", transform=ax.transAxes, ha="right", va="bottom", fontsize=5, color=ss.OUTWARD)
    ax.text(.03, .97, "E > I", transform=ax.transAxes, ha="left", va="top", fontsize=5, color=ss.INWARD)


AREA = 170.   # marker area in pt² per unit of map weight
LINEAR = 2    # pA, the map axes are linear below this and logarithmic above
A_COLS, A_ROWS, A_SIZE = (30, 136), (26, 138), 84
A3_LEFT, A3_WIDTH = 250, 88
C_STRIP = 126   # top of the title bar of the six-rule panel, below the x label of the sign-index panel
MAP_NAMES = {"Controls": "controls", MOUSE: MOUSE, "M6c": "M6c", "M6": "M6"}


@_panel
def draw_A(fig):
    e = example()
    ss.letter(fig, 4, 3 + ss.LETTER_DROP, "A")                       # the four maps
    ss.letter(fig, A3_LEFT - 30, 3 + ss.LETTER_DROP, "B")            # sign-index distributions
    ss.letter(fig, A3_LEFT - 30, C_STRIP + ss.LETTER_DROP, "C")      # mismatch of six rules
    ss.title_bar(fig, 4, A3_LEFT - 34, 3, "Synapse:", f"transport fit of one mouse ({MOUSE})")
    ss.title_bar(fig, A3_LEFT - 30, A3_LEFT + A3_WIDTH, 3, "Synapse:", "sign index of the fits")
    ss.title_bar(fig, A3_LEFT - 30, A3_LEFT + A3_WIDTH, C_STRIP, "Synapse:", "mismatch of six rules")
    titles = {"Controls": "start: controls", MOUSE: f"target: {MOUSE}",
              "M6c": "M6c: sign kept", "M6": "M6: may cross"}
    for k, name in enumerate(e["sets"]):
        row, col = divmod(k, 2)
        ax = ss.axes(fig, A_COLS[col], A_ROWS[row], A_SIZE, A_SIZE)
        _map(ax, e, name, rings=name in ("M6c", "M6"))
        ss.text(fig, A_COLS[col], A_ROWS[row] - 9, titles[name], size=6, weight="bold")
        if col == 0:
            ax.set_ylabel("excitatory peak E (pA)")
        if row == 1:
            ax.set_xlabel("inhibitory peak I (pA)")

    ax = ss.axes(fig, A3_LEFT, A_ROWS[0], A3_WIDTH, A_SIZE)
    look = {"Controls": (ss.GRAY, "-"), MOUSE: (ss.INK, "-"), "M6c": (COLOR["M6c"], "-"), "M6": (COLOR["M6"], (0, (2, 1.5)))}
    handles = []
    for name, c in e["cdf"].items():
        color, ls = look[name]
        ax.step(c["x"], c["y"], where="post", color=color, ls=ls, lw=.8)
        handles.append(Line2D([], [], color=color, ls=ls, lw=.8, label=MAP_NAMES[name]))
    ax.axvline(0, color=ss.GRAY, ls=":", lw=.5, zorder=0)
    ax.set(xlim=(-1.05, 1.05), ylim=(0, 1.02), xticks=[-1, 0, 1], yticks=[0, .5, 1],
           ylabel="cumulative weight")
    ax.set_xlabel("peak synaptic index", labelpad=1)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-.01, 1.02), fontsize=5, handlelength=1.8)

    ax = ss.axes(fig, A3_LEFT, A_ROWS[1], A3_WIDTH, A_SIZE)
    vals = e["scores"]
    ax.bar(range(len(vals)), vals, width=.7, lw=0, color=[FIT if v <= FIT_LIMIT else MISS for v in vals])
    ax.axhline(1, ls="--", color=ss.INK, lw=.5)
    ax.set(ylim=(0, max(vals.max(), 1) * 1.2), xlim=(-.6, len(vals) - .4), yticks=[0, .5, 1, 1.5],
           ylabel="mismatch ÷ tolerance")
    ax.set_xticks(range(len(vals)), list(vals.index))
    ax.tick_params(axis="x", length=0)
    ax.legend(handles=[Patch(color=FIT, lw=0, label=KEY[0]), Patch(color=MISS, lw=0, label=KEY[1])],
              loc="upper right", bbox_to_anchor=(1.03, 1.03), fontsize=5, handlelength=.8, handleheight=.8)


# ---------------------------------------------------------------- panel B

B_LEFT, B_WIDTH = 374, 128
B_TITLES = ["one current", "both currents"]
B_KEY = {"repeat halves": "repeat halves", "two control mice": "two control mice",
         "two cells of a control mouse": "two cells"}
B_STYLES = ["--", ":", "-."]
C_DASH = (0, (2.2, 1.6))  # sign-preserving "c" rules, so the rule they overlap stays visible


@_panel
def draw_B(fig):
    steps, marks, _ = sensitivity()
    ss.letter(fig, 343, 3 + ss.LETTER_DROP, "D")
    ss.title_bar(fig, 343, 506, 3, "Synapse:", "mice fitted depends on the tolerance")
    styles = dict(zip(marks, B_STYLES))
    for k, (models, top) in enumerate(zip(PANELS_B, A_ROWS)):
        ax = ss.axes(fig, B_LEFT, top, B_WIDTH, A_SIZE)
        handles = []
        for model in models:
            vals = steps[model]
            ls = C_DASH if model.endswith("c") else "-"
            ax.step(np.r_[0, vals, 6], np.r_[0, np.arange(1, len(vals) + 1), len(vals)], where="post",
                    color=COLOR[model], lw=.8, ls=ls, clip_on=False, solid_capstyle="butt", dash_capstyle="butt")
            handles.append(Line2D([], [], color=COLOR[model], lw=.8, ls=ls, label=model))
        for name, level in marks.items():
            ax.axvline(level, color=ss.INK, ls=styles[name], lw=.5, zorder=0)
        ax.set(xlim=(0, 6), ylim=(0, 10.4), yticks=[0, 5, 10], xticks=range(7), ylabel="mice fitted (of 10)")
        rules = ax.legend(handles=handles, ncol=2, loc="upper right", bbox_to_anchor=(1.02, .93), fontsize=5,
                          handlelength=2.2, columnspacing=1.)
        if k == 0:
            ax.add_artist(rules)
            ax.legend(handles=[Line2D([], [], color=ss.INK, lw=.5, ls=styles[n], label=B_KEY[n]) for n in marks],
                      loc="lower right", bbox_to_anchor=(1.02, .02), fontsize=5, handlelength=2.2)
        else:
            ax.set_xlabel("tolerance (× repeat-half level)")
        ss.text(fig, B_LEFT, top - 9, B_TITLES[k], size=6, weight="bold")


# ---------------------------------------------------------------- panels C and D

BAR_LEFT, BAR_WIDTH, BAR_HEIGHT = 30, 472, 88
C_TOP, D_TOP = 244, 364
DOT = 2.7                                     # dot diameter, points
KEY = ("within tolerance", "above")           # dark and red, in A (bars) and C, D (dots)
SEEDS = {"C": 0, "D": 1}                      # horizontal jitter of the dots


def _bars(ax, x, seed):
    """Lab bar plot (mean ± SEM, one dot per mouse) with dots dark within tolerance, red above.

    `plotScatterBar` gives every dot of a rule one colour, so its dots are recoloured afterwards,
    and its bar outline and whiskers are set to the Fig. 5 look.
    """
    groups = [x[m].to_numpy() for m in x.columns]
    before = len(ax.collections)
    state = np.random.get_state()
    np.random.seed(seed)  # the helper draws its jitter from numpy's global generator
    try:
        plotScatterBar(groups, style="bar", ax=ax, colors=[to_rgba(ss.NULL)] * len(groups), width=.62,
                       scatter_alpha=1., scatter_size=DOT ** 2, error_bar_width=.6)
    finally:
        np.random.set_state(state)
    for patch in ax.patches:
        patch.set_linewidth(0)
    clouds = [c for c in ax.collections[before:] if isinstance(c, PathCollection)]
    assert len(clouds) == len(groups)
    for cloud, v in zip(clouds, groups):
        assert len(cloud.get_offsets()) == len(v)
        cloud.set_facecolor([FIT if u <= FIT_LIMIT else MISS for u in v])
        cloud.set(zorder=3, clip_on=False)
    for box in ax.containers:
        if isinstance(box, ErrorbarContainer):
            _, caps, whiskers = box.lines
            for a in (*caps, *whiskers):
                a.set(color=ss.INK, zorder=4)
            for cap in caps:
                cap.set_markersize(2.4)
    ax.axhline(1, ls="--", color=ss.INK, lw=.5, zorder=2)
    ax.set_xticks(range(len(groups)), list(x.columns))
    ax.tick_params(axis="x", length=0)
    ax.set(xlim=(-.6, len(groups) - .4), ylim=(0, max(1, x.values.max()) * 1.08), ylabel="mismatch ÷ tolerance")
    ax.yaxis.set_major_locator(MultipleLocator(.5))


@_panel
def draw_C(fig, top=C_TOP):
    x = scores()
    ss.letter(fig, 4, top + 1 + ss.LETTER_DROP, "E")
    ss.title_bar(fig, 4, 506, top + 1, "Synapse:", "minimum mismatch of each rule, all hotspots free to move")
    ax = ss.axes(fig, BAR_LEFT, top + 17, BAR_WIDTH, BAR_HEIGHT)
    _bars(ax, x, SEEDS["C"])
    ax.legend(handles=[Line2D([], [], color=c, marker="o", ms=DOT, mew=0, lw=0, label=label)
                       for c, label in zip((FIT, MISS), KEY)],
              loc="upper right", bbox_to_anchor=(1., 1.04), fontsize=5, handlelength=.8, handletextpad=.2)


@_panel
def draw_D(fig, top=D_TOP):
    x, _, _ = restricted_scores()
    ss.letter(fig, 4, top + 1 + ss.LETTER_DROP, "F")
    ss.title_bar(fig, 4, 506, top + 1, "Synapse:", "minimum mismatch when only intermediate hotspots can move")
    ax = ss.axes(fig, BAR_LEFT, top + 17, BAR_WIDTH, BAR_HEIGHT)
    _bars(ax, x, SEEDS["D"])


PANELS = {"A-C": draw_A, "D": draw_B, "E": draw_C, "F": draw_D}
LETTERS = {"A": "A-C", "B": "D", "C": "E", "D": "F"}   # group letter used in the code and notes -> letters on the figure


def figure():
    with ss.style():
        return ss.build(PANELS)


def export():
    return ss.export("supp23", PANELS, notes=notes())


# ---------------------------------------------------------------- parameter table (off the artboard)

# What a site may change, from the rule table of notebook C, section H4. The names come from st.RULES.
RULE_DETAIL = {
    "M1": "the inhibitory peak I is set to the target's, E stays",
    "M2": "the excitatory peak E is set to the target's, I stays",
    "M3": "each site picks one: change I as in M1 or E as in M2",
    "M4": "I rises by an amount and E falls by the same amount, or the reverse, so I + E stays fixed",
    "M5": "M4 with a step that would cross I = E cut short just before it",
    "M6": "both I and E are set to the target's, nothing is constrained, a site may cross I = E",
}
SUFFIX_DETAIL = {
    "a": "a step that would cross I = E is cut short just before it (direct path)",
    "c": "the mismatch is minimised within the site's original sign and the rule's own constraint; "
         "a target of the opposite sign is approached at I = E from the starting side",
}


def _pct(v):
    return f"{v:.0%}"


def _each(values, fmt):
    return ", ".join(f"{k} {fmt(v)}" for k, v in values.items())


def notes():
    """Parameter table of the figure: rows of (panel, item, value), computed from the plotted objects."""
    d, e = data(), example()
    z, da, cal = d["peak_sites"], d["da"], d["calibration"]
    x = scores()
    r, counts, share = restricted_scores()
    steps, marks, levels = sensitivity()
    family, suffix = rule_key()
    n = len(x)
    assert n == len(r) == len(da) and all(len(v) == n for v in steps.values())
    controls = z[z.trajectory == "random"].animal.nunique()
    halves = cal[cal.kind == "Repeat halves"]
    np.testing.assert_allclose([halves.distance.median(), halves.si_distance.median()], [e["tol"], e["si_tol"]])
    paired = z.out0.notna() & z.in0.notna()
    within = (x <= FIT_LIMIT).sum()
    assert (within == counts["all"]).all()
    lo, hi = st.RESTRICTED[BAND]
    np.testing.assert_allclose(share, hi - lo)
    slope = da.set_index("animal").slope
    which = "the mouse with the steepest rising DA slope" if slope.idxmax() == MOUSE else "one mouse with DA"
    shown = [m for models in PANELS_B for m in models]

    rows = [
        ("all", "question", "Feasibility fit by optimal transport (notebook C, H4): can the pooled control map be "
         "turned into the map of one mouse when every site may change only as a rule allows? Descriptive: "
         "nothing is held out and no statistical test is made."),
        ("all", "n", f"{n} mice with DA are the targets, each fitted on its own; the start map is the {controls} "
         f"random-control mice pooled. Site table: {len(d['sites']):,} hotspots, "
         f"{d['sites'].groupby(dm.CELL).ngroups} cells, {d['sites'].animal.nunique()} mice (retained sweeps)."),
        ("all", "map", "Every hotspot is one point at (inhibitory peak I, excitatory peak E) in pA, the mean of its "
         "retained sweeps. Mice, cells and sites are weighted equally at each level. Each map is compressed to at "
         "most 10 representative points per sign, each carrying the weight of its sites (weights sum to 1)."),
        ("all", "fit", "All start weight is paired with target weight, every target point filled exactly. Each bit "
         "of weight stays where it is or takes one step allowed by the rule. The pairing is chosen to minimise "
         "the score."),
        ("all", "caveats", "A rule within tolerance is possible, not demonstrated; a rule above it is ruled out "
         "only for this start map and these tolerances. Every mouse starts from the same pooled control map, "
         "because no map was recorded before learning. The number of mice fitted depends on the tolerance (B)."),
    ]
    rows += [("all", f"rule {m}", f"{family[m]}: {RULE_DETAIL[m]}") for m in family]
    rows += [("all", f"suffix {s}", f"{suffix[s]} ({', '.join(m for m in st.MODELS if m.endswith(s))}): "
              f"{SUFFIX_DETAIL[s]}") for s in suffix]
    rows += [
        ("all", "score (mismatch ÷ tolerance)", f"The larger of current mismatch ÷ {e['tol']:.2f} pA and sign-index "
         f"mismatch ÷ {e['si_tol']:.2f}. Current mismatch: weighted mean of |ΔI| + |ΔE| between where a point lands "
         "and the target point it is paired with. Sign-index mismatch: weighted mean gap in (I − E)/(I + E). "
         "A rule fits a mouse (within tolerance) when the score is ≤ 1, the dashed line."),
        ("all", "tolerance", f"Repeat-half level: maps built from the even and from the odd retained sweeps of one "
         f"mouse differ by a median of {e['tol']:.2f} pA and {e['si_tol']:.2f} sign-index units "
         f"(n = {len(halves)} mice with halves; halves exist for the {paired.sum():,} of {len(z):,} hotspots "
         "with two or more retained sweeps)."),

        ("A", "plotted", f"{MOUSE}, {which} (slope {slope[MOUSE]:.3f}). Four maps: start (pooled controls), target "
         f"({MOUSE}), and the minimum-mismatch fits of M6c (sign kept) and M6 (may cross). Points per map: "
         + _each({MAP_NAMES[k]: len(v[1]) for k, v in e["sets"].items()}, str) + "."),
        ("A", "dot area", f"Proportional to map weight ({AREA:.0f} pt² per unit weight; the weights of a map sum to 1). "
         "Blue: I > E. Orange: E > I. Dotted diagonal: I = E."),
        ("A", "open rings", f"The target points of {MOUSE}, drawn under the two fitted maps with the same area "
         "scale. A ring left empty received no fitted weight."),
        ("A", "map axes", f"Symmetric log, linear below {LINEAR} pA, 0 to {e['limit']:.0f} pA."),
        ("A", "sign index", "Cumulative map weight against peak synaptic index (I − E)/(I + E) of the four maps. "
         "Weight with index > 0 (inhibitory dominant): "
         + _each({MAP_NAMES[k]: v["positive"] for k, v in e["cdf"].items()}, _pct) + ". M6 is dashed."),
        ("A", "six rules", f"Mismatch ÷ tolerance of {MOUSE}: " + _each(e["scores"], "{:.2f}".format)
         + ". Dark bars are within tolerance (≤ 1): " + ", ".join(e["scores"].index[e["scores"] <= FIT_LIMIT])
         + ". Red bars are above: " + ", ".join(e["scores"].index[e["scores"] > FIT_LIMIT]) + "."),

        ("B", "plotted", f"Number of the {n} mice whose score is at or below the tolerance on the x axis, for "
         f"{len(shown)} rules. X: tolerance as a multiple of the repeat-half level ({e['tol']:.2f} pA and "
         f"{e['si_tol']:.2f} sign-index units together). Rules with suffix c are dashed."),
        ("B", "axes", f"{B_TITLES[0]}: {', '.join(PANELS_B[0])}. {B_TITLES[1]}: {', '.join(PANELS_B[1])}."),
        ("B", "reference lines", "How much two maps differ, as a multiple of the repeat-half level (the larger of "
         "the pA and the sign-index ratio): "
         + "; ".join(f"{B_KEY[k]} {v:.2f}× ({line})" for (k, v), line in zip(marks.items(), ("dashed", "dotted", "dash-dot")))
         + f". Medians: repeat halves {levels['repeat'].distance:.2f} pA and {levels['repeat'].si_distance:.2f}; "
         f"two control mice {levels['controls'].distance:.2f} pA and {levels['controls'].si_distance:.2f} "
         f"(n = {(cal.kind == 'Control pairs').sum()} control mice, each against the other controls); two cells of "
         f"one control mouse {levels['cells'].distance:.2f} pA and {levels['cells'].si_distance:.2f} "
         f"(n = {((cal.kind == 'Within mouse') & cal.mouse.isin(cal[cal.kind == 'Control pairs'].mouse)).sum()} "
         "control mice with two or more cells)."),
        ("B", "mice fitted at 1×", _each({m: (steps[m] <= FIT_LIMIT).sum() for m in shown}, str) + f" (of {n})."),
        ("B", "tolerance at which all fit", _each({m: steps[m].max() for m in shown}, "{:.2f}×".format) + "."),

        ("C", "plotted", f"Every hotspot of the control map may move. Bar: mean across the {n} mice with DA. "
         "Whisker: ± SEM. Dot: one mouse, with horizontal jitter; dark within tolerance (score ≤ 1), red above."),
        ("C", "mice within tolerance", _each(within, str) + f" (of {n})."),
        ("C", "mean ± SEM", _each({m: x[m] for m in x}, lambda v: f"{v.mean():.2f} ± {v.sem():.2f}") + "."),
        ("C", "M6", f"M6 can copy every paired target point, so its mismatch is zero by construction "
         f"(largest score {x['M6'].max():.2f}); it is the unrestricted reference."),
        ("C", "range", _each({m: x[m] for m in x}, lambda v: f"{v.min():.2f} to {v.max():.2f}") + "."),

        ("D", "plotted", f"As C (n = {n} mice), with only the intermediate hotspots of the control map free to move."),
        ("D", "intermediate band", f"Control hotspots ranked {lo * 100:.0f}–{hi * 100:.0f}% by I + E within "
         f"their cell, {_pct(share)} of the map weight (fractional weights for ties and boundary sites). All other "
         "hotspots stay as they are and still count toward the mismatch."),
        ("D", "mice within tolerance", "All hotspots free → intermediate only: "
         + _each({m: f"{counts.at[m, 'all']} → {counts.at[m, BAND]}" for m in r}, str) + f" (of {n})."),
        ("D", "mean ± SEM", _each({m: r[m] for m in r}, lambda v: f"{v.mean():.2f} ± {v.sem():.2f}") + "."),
        ("D", "range", _each({m: r[m] for m in r}, lambda v: f"{v.min():.2f} to {v.max():.2f}") + "."),
    ]
    return ss.reletter([(p, i, str(v)) for p, i, v in rows], LETTERS)


def numbers():
    """Key numbers of every panel, as text."""
    d, e = data(), example()
    out = [f"sites {len(d['sites'])}, cells {d['sites'].groupby(dm.CELL).ngroups}, mice {d['sites'].animal.nunique()}, "
           f"with DA {len(d['da'])}, controls {d['peak_sites'].query('trajectory==\"random\"').animal.nunique()}",
           f"tolerance {e['tol']:.3f} pA, SI tolerance {e['si_tol']:.3f}, site noise {e['noise']:.3f} pA",
           f"A  {MOUSE}: points per map " + ", ".join(f"{k} {len(v[1])}" for k, v in e["sets"].items()),
           "A  weight with SI > 0: " + ", ".join(f"{k} {v['positive']:.3f}" for k, v in e["cdf"].items()),
           "A  mismatch ÷ tolerance: " + ", ".join(f"{k} {v:.2f}" for k, v in e["scores"].items())]
    steps, marks, levels = sensitivity()
    out.append("B  yardsticks (× repeat-half level): " + ", ".join(f"{k} {v:.3f}" for k, v in marks.items()))
    out.append("B  levels (pA, SI): " + ", ".join(f"{k} {v.distance:.2f}, {v.si_distance:.2f}" for k, v in levels.items()))
    out.append("B  mice fitted at 1×: " + ", ".join(f"{m} {(v <= FIT_LIMIT).sum()}" for m, v in steps.items()))
    out.append("B  tolerance at which all 10 fit: " + ", ".join(f"{m} {v.max():.2f}" for m, v in steps.items()))
    x = scores()
    out.append(f"C  n = {len(x)} mice; mean ± SEM (mice ≤ 1): " + ", ".join(
        f"{m} {x[m].mean():.2f} ± {x[m].sem():.2f} ({(x[m] <= FIT_LIMIT).sum()})" for m in x))
    r, counts, share = restricted_scores()
    out.append(f"D  band {BAND}, movable weight {share:.2f}, n = {len(r)} mice; mean ± SEM (all → restricted): " + ", ".join(
        f"{m} {r[m].mean():.2f} ± {r[m].sem():.2f} ({counts.at[m, 'all']} → {counts.at[m, BAND]})" for m in r))
    return "\n".join(out)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    for path in export():
        print(path)
    print(numbers())
