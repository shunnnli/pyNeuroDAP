"""Behavior-only grouping and mouse-level DMD organization tests."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from analysis import OUT
from scatter_style import trend, highlight, plane_trend
from figures import label_mouse
from sites import CELL
from hotspot_dynamics import exact_rank_p, holm, RANGES

BANDS = {"": "All sites", "strong_": "Strong", "mid_": "Intermediate", "weak_": "Weak"}
ORDER = ["down", "stable", "up"]
PALETTE = {"random":"#777777", "stable":"#bf8746", "down":"#7753c4", "up":"#038563"}
TITLE = dict(zip(PALETTE, ["Random", "Middle", "Decrease", "Increase"]))


def ranked(x):
    """Midranks keep identical slopes together at a boundary."""
    x = pd.Series(x)
    if len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("Three or more finite slopes required")
    rank = (x.rank() - .5) / len(x)
    return np.array(ORDER)[np.floor(3 * rank).astype(int)]


def compare(traces):
    rows = []
    for animal,y in sorted(traces.items()):
        y = np.asarray(y)
        smooth = pd.Series(y).rolling(5, center=True, min_periods=1).mean().values
        def slope(v):
            return np.polyfit(np.arange(len(v)),v,1)[0]
        lengths = list(range(15,min(40,len(y))+1)) or [len(y)]
        rows.append((animal,len(y),np.mean([slope(smooth[-k:]) for k in lengths]),
                     slope(smooth[-20:]),slope(y[-20:])))
    d = pd.DataFrame(rows,columns=["animal","n","original","smooth20","raw20"])
    for col in ["original","smooth20","raw20"]:
        km = KMeans(n_clusters=3,n_init=100,random_state=2626).fit(d[[col]])
        d[col+"_km"] = np.array(ORDER)[km.cluster_centers_.ravel().argsort().argsort()[km.labels_]]
    d["trajectory"] = ranked(d.raw20)
    return d.sort_values("raw20").reset_index(drop=True)


def comparison_plot(d):
    fig,axs=plt.subplots(1,4,figsize=(13,4.8),sharey=True,layout="constrained")
    for ax,metric,key,title in zip(axs,["original","smooth20","raw20","raw20"],
            ["original_km","smooth20_km","raw20_km","trajectory"],
            ["15–40 smoothed · k-means","20 smoothed · k-means","20 raw · k-means","20 raw · thirds"]):
        ax.axvline(0,color=".65",lw=1)
        counts=[]
        for label in ORDER:
            g=d[d[key]==label]
            counts.append(len(g))
            ax.scatter(g[metric],g.index,color=PALETTE[label],label=TITLE[label],s=45)
        ax.set(yticks=d.index,yticklabels=d.animal,xlabel="DA slope per trial",
               title=title+"\n"+" / ".join(map(str,counts)))
    axs[0].legend(fontsize=8)
    return fig


def sensitivity(w, groups):
    d=w[["animal","SI","slope"]].merge(groups[["animal","cluster"]],on="animal")
    d["third"]=ranked(d.slope)
    fig,axs=plt.subplots(1,2,figsize=(9,4),sharey=True,layout="constrained")
    for ax,key,title in zip(axs,["cluster","third"],["Paper groups","Raw last 20 · thirds"]):
        ticks=[]
        for i,label in enumerate(ORDER):
            g=d[d[key]==label]
            ticks.append(f"{TITLE[label]} ({len(g)})")
            ax.scatter(i+np.linspace(-.13,.13,len(g)),g.SI,color=PALETTE[label])
            ax.hlines(g.SI.mean(),i-.27,i+.27,color="k",lw=2)
        ax.set(xticks=range(3),xticklabels=ticks,title=title)
        ax.axhline(0,color=".6",lw=.7)
    axs[0].set_ylabel("Mean cell SI per mouse")
    d.to_csv(OUT/"A_group_sensitivity.csv",index=False)
    return fig,d


def organization(d, da):
    cache = pd.read_pickle(OUT / "qc_hotspot_trace_cache.pkl")
    peaks = []
    for r in d.itertuples():
        rec = cache[r.animal,r.results_folder,r.cell,r.search_idx,r.final_depth,r.spot_order]
        t = rec["time_ms"]
        y = np.nanmean(rec["traces"],axis=0)[(t>=0)&(t<=50)]
        values = [abs(np.nanmin(y)), abs(np.nanmax(y))]
        for j in [0,1]:
            half = np.nanmean(rec["traces"][j::2],axis=0)[(t>=0)&(t<=50)]
            values.extend([abs(np.nanmin(half)), abs(np.nanmax(half))])
        peaks.append(values)
    z = d.copy()
    z[["inward","outward","in0","out0","in1","out1"]] = peaks
    z["total_peak"] = z.inward + z.outward
    z["difference"] = z.outward - z.inward
    np.testing.assert_allclose(z.difference/z.total_peak,z.peak_SI,atol=1e-8)
    z["polarization"] = z.peak_SI.abs()
    cols = ["inward","outward","total_peak","difference","peak_SI","polarization"]
    cell = z.groupby(CELL)[cols].mean()
    # Each site can occupy different ranks on the two repeat halves.
    for band,(lo,hi) in RANGES.items():
        prefix = "mid_" if band == "intermediate" else band + "_"
        for j in (0,1):
            ranks = z.groupby(CELL)[f"q{j}"].transform(lambda v: v.abs().rank(method="first"))
            n = z.groupby(CELL)[f"q{j}"].transform("size")
            overlap = (ranks/n).clip(lo,hi) - ((ranks-1)/n).clip(lo,hi)
            z[f"{prefix}fraction{j}"] = overlap * n
            for component,short in [("inward","in"),("outward","out")]:
                score = z[f"{short}{1-j}"] * overlap / (hi-lo)
                name = prefix + component
                cell[name] = cell.get(name,0) + .5 * score.groupby([z[k] for k in CELL]).sum()
        cell[prefix+"total_peak"] = cell[prefix+"outward"] + cell[prefix+"inward"]
        cell[prefix+"difference"] = cell[prefix+"outward"] - cell[prefix+"inward"]
    cell["balance"] = z.groupby(CELL).peak_contribution.sum()
    cell["cancellation"] = cell.polarization - cell.peak_SI.abs()
    cell["trajectory"] = z.groupby(CELL).trajectory.first()
    mouse = cell.groupby("animal").mean(numeric_only=True).join(
        da.set_index("animal")[["level","slope","evoked","abs_level"]],how="inner")
    cell.to_csv(OUT/"B_organization_cells.csv")
    mouse.to_csv(OUT/"B_organization_mice.csv")
    return z,cell.reset_index(),mouse


def associations(m, pairs, stem):
    rows=[]
    for x,y in pairs:
        a,b=m[x],m[y]
        rows.append((x,y,a.corr(b,method="spearman"),exact_rank_p(a,b)))
    table=pd.DataFrame(rows,columns=["x","y","rho","p"])
    table["adjusted"]=holm(table.p)
    table.to_csv(OUT/(stem+".csv"),index=False)
    columns = 4 if len(pairs) % 4 == 0 else 3
    fig,axes=plt.subplots(len(pairs)//columns,columns,figsize=(15,3.9*(len(pairs)//columns)),layout="constrained")
    names={"level":"Signed DA amplitude","abs_level":"Absolute DA amplitude",
           "evoked":"Baseline-relative DA","slope":"DA slope, final 20 EP-only trials (amplitude / trial)",
           "balance":"Directional balance","polarization":"Polarization",
           "cancellation":"Within-cell cancellation","inward":"Excitatory magnitude (pA)",
           "outward":"Inhibitory magnitude (pA)","total_peak":"Sum of peak magnitudes (pA)",
           "difference":"Inhibitory − excitatory (pA)","peak_SI":"Mean peak SI"}
    for ax,r in zip(axes.flat,table.itertuples()):
        x,y=m[r.x],m[r.y]
        highlight(ax,r.p,r.adjusted)
        trend(ax,x,y,"#116c7a")
        ax.scatter(x,y,color="#116c7a",s=28,zorder=2)
        ax.margins(.2,.2)
        placed=[]
        for mouse in m.index:
            label_mouse(ax,x[mouse],y[mouse],mouse,placed)
        prefix = next((p for p in BANDS if p and r.y.startswith(p)), "")
        label = names[r.y.removeprefix(prefix)]
        if r.x=="slope":
            label = BANDS[prefix] + " · " + label
        ax.set(xlabel=names[r.x],ylabel=label,
               title=f"ρ {r.rho:+.2f}   p {r.p:.3f}   Holm {r.adjusted:.3f}")
    return fig,table


def peak_plane(z,c):
    fig,axes=plt.subplots(4,4,figsize=(15,14),sharex=True,sharey=True,layout="constrained")
    peaks=z[["inward","outward","in0","out0","in1","out1"]].to_numpy()
    low,high=peaks[peaks>0].min()*.8,peaks.max()*1.25
    for i,(prefix,band) in enumerate(BANDS.items()):
        for ax,(key,col) in zip(axes[i],PALETTE.items()):
            g=z[z.trajectory==key]
            v=c[c.trajectory==key].groupby("animal")[[prefix+"inward",prefix+"outward"]].mean()
            if prefix:
                for j in (0,1):
                    weights=g[f"{prefix}fraction{j}"]
                    mask=weights>1e-10
                    ax.scatter(g.loc[mask,f"in{1-j}"],g.loc[mask,f"out{1-j}"],
                               s=12*weights[mask],color=col,alpha=.38,linewidths=0)
            else:
                ax.scatter(g.inward,g.outward,s=8,color=col,alpha=.34,linewidths=0)
            ax.scatter(*v.to_numpy().T,marker="D",s=35,color=col,edgecolors="k",linewidths=.8)
            ax.plot([low,high],[low,high],ls="--",color=".45",lw=.9)
            ax.set(xscale="log",yscale="log",xlim=(low,high),ylim=(low,high),aspect="equal")
            plane_trend(ax,*v.to_numpy().T)
            if i==0:
                ax.set_title(f"{TITLE[key]} · n = {len(v)}")
            if i==3:
                ax.set_xlabel("Excitatory magnitude (pA)")
        axes[i,0].set_ylabel(f"{band}\nInhibitory magnitude (pA)")
    return fig
