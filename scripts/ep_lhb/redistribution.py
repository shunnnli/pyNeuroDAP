"""Distributional diagnostics for cross-sectional EP→LHb maps."""
from itertools import combinations
from math import comb

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import OUT
from scatter_style import plane_trend
from hotspot_dynamics import holm
from organization import BANDS, PALETTE, TITLE
from sites import CELL

GROUPS = ["random", "down", "stable", "up"]


def samples(z):
    """Within-band distribution. Both half maps receive half of each cell's mass."""
    parts = []
    for prefix, band in BANDS.items():
        for j in (0, 1) if prefix else (0,):
            d = z[CELL + ["trajectory"]].copy()
            d["I"] = z[f"out{1-j}" if prefix else "outward"]
            d["E"] = z[f"in{1-j}" if prefix else "inward"]
            d["w"] = z[f"{prefix}fraction{j}"] if prefix else 1.
            d = d.loc[d.w > 1e-10].copy()
            d["w"] /= d.groupby(CELL).w.transform("sum") * (2 if prefix else 1)
            d["band"] = band
            parts.append(d)
    a = pd.concat(parts, ignore_index=True)
    np.testing.assert_allclose(a.groupby(["band", *CELL]).w.sum(), 1.)
    a["w"] /= a.groupby(["band", "animal"]).w.transform("sum")
    a["S"] = a.I + a.E
    a["D"] = a.I - a.E
    if not np.isfinite(a[["S","D"]]).all().all() or (a.S <= 0).any():
        raise ValueError("Invalid current magnitude")
    return a


def perm_p(x, y):
    pool = np.r_[x, y]
    k = len(x)
    observed = abs(x.mean() - y.mean())
    count = 0
    for idx in combinations(range(len(pool)), k):
        total = pool[list(idx)].sum()
        gap = total/k - (pool.sum()-total)/len(y)
        count += abs(gap) >= observed - 1e-12
    return count / comb(len(pool), k)


def spread(a):
    rows = []
    for (band, group, mouse), g in a.groupby(["band","trajectory","animal"]):
        avg = g.w @ g.S
        within = 0
        for _, c in g.groupby(CELL):
            within += c.w @ (c.S - np.average(c.S, weights=c.w))**2
        rows.append([band, group, mouse, avg, np.sqrt(g.w @ (g.S-avg)**2),
                     np.sqrt(within), g.w @ g.D])
    m = pd.DataFrame(rows, columns=["band","trajectory","animal","mean_S","sd_S","within_S","mean_D"])
    m.to_csv(OUT/"C_currents_mouse.csv",index=False)
    fig, axes = plt.subplots(1,4,figsize=(14,3.9),sharey=True,layout="constrained")
    tests = []
    for ax, band in zip(axes,BANDS.values()):
        r = m[m.band == band]
        for j,k in enumerate(GROUPS):
            y = r.loc[r.trajectory==k,"within_S"].values
            ax.scatter(j+np.linspace(-.11,.11,len(y)),y,color=PALETTE[k],s=32)
            ax.hlines(y.mean(),j-.22,j+.22,color="#172637",lw=2)
            if j:
                ref = r.loc[r.trajectory=="random","within_S"].values
                tests.append([band,k,"within_S",y.mean()-ref.mean(),perm_p(y,ref)])
        ax.set_xticks(range(4), ["Random","Down","Middle","Up"])
        ax.set_title(band)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Within-cell spread of S (pA)")
    tests = pd.DataFrame(tests,columns=["band","trajectory","metric","delta","p"])
    tests["adjusted"] = holm(tests.p)
    tests.to_csv(OUT/"C_spread_tests.csv",index=False)
    return fig,m,tests


def geometry(a,m):
    fig, axes = plt.subplots(4,4,figsize=(14,12),layout="constrained")
    for ax,band in zip(axes,BANDS.values()):
        r = m[m.band==band]
        g = a[a.band==band]
        top = g.S.max()*1.05
        ref = r[r.trajectory=="random"][["mean_D","mean_S"]].mean().values
        for panel,k in zip(ax,GROUPS):
            u = g[g.trajectory==k]
            v = r[r.trajectory==k]
            panel.plot([-top,0,top],[top,0,top],lw=.7,color="#afb7be")
            panel.scatter(u.D,u.S,s=8,alpha=.19,color=PALETTE[k],lw=0)
            panel.scatter(v.mean_D,v.mean_S,marker="D",s=32,color=PALETTE[k],edgecolor="k",lw=.6)
            center = v[["mean_D","mean_S"]].mean().values
            panel.scatter(*ref,marker="+",s=100,color="k",zorder=5)
            panel.annotate("",center,ref,arrowprops=dict(arrowstyle="->",color="k",lw=1.4))
            panel.set(xscale="asinh",yscale="asinh",xlim=(-top,top),ylim=(0,top))
            plane_trend(panel,v.mean_D,v.mean_S)
            panel.axvline(0,lw=.7,color=".65")
            for axis, ticks in [(panel.xaxis,[-100,-30,-10,-3,0,3,10,30,100]),
                                (panel.yaxis,[0,1,3,10,30,100])]:
                show = [x for x in ticks if abs(x)<top]
                axis.set_ticks(show,labels=list(map(str,show)),fontsize=8)
        ax[0].set_ylabel(band+"\nS (pA)")
    for panel,k in zip(axes[0],GROUPS):
        panel.set_title(TITLE[k])
    for panel in axes[-1]:
        panel.set_xlabel("D = inhibitory − excitatory (pA)")
    return fig

# Secondary one-component benchmarks use the same signed direction and grid.
def rank_weights(q, cells):
    """Fractional quintile membership in each cell, with ties in input order."""
    order = np.lexsort((np.abs(q), cells))
    n = np.bincount(cells)
    starts = np.cumsum(n)-n
    rank = np.empty(len(q), dtype=int)
    rank[order] = np.arange(len(q))-starts[cells[order]]
    edges = n[cells,None]*np.arange(6)/5
    return np.diff(np.clip(edges-rank[:,None],0,1),axis=1)
