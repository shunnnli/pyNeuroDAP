"""Behavior-only grouping and mouse-level DMD organization tests."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from analysis import OUT
from scatter_style import highlight, trend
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
    import retained
    cache = retained.cache()
    peaks = []
    for r in d.itertuples():
        rec = cache[r.animal,r.results_folder,r.cell,r.search_idx,r.final_depth,r.spot_order]
        t = rec["time_ms"]
        y = np.nanmean(rec["traces"],axis=0)[(t>=0)&(t<=50)]
        values = [abs(np.nanmin(y)), abs(np.nanmax(y))]
        for j in [0,1]:
            # Halves exist only for sites with two or more retained sweeps. They calibrate repeat noise.
            if len(rec["traces"]) < 2:
                values.extend([np.nan, np.nan])
                continue
            half = np.nanmean(rec["traces"][j::2],axis=0)[(t>=0)&(t<=50)]
            values.extend([abs(np.nanmin(half)), abs(np.nanmax(half))])
        peaks.append(values)
    z = d.copy()
    z[["inward","outward","in0","out0","in1","out1"]] = peaks
    np.testing.assert_allclose(z.inward + z.outward, z.total_peak, atol=1e-8)
    z["total_peak"] = z.inward + z.outward
    z["difference"] = z.outward - z.inward
    np.testing.assert_allclose(z.difference/z.total_peak,z.peak_SI,atol=1e-8)
    z["polarization"] = z.peak_SI.abs()
    cols = ["inward","outward","total_peak","difference","peak_SI","polarization"]
    cell = z.groupby(CELL)[cols].mean()
    # Rank by I + E within the cell and score the same retained-sweep peaks.
    for band,(lo,hi) in RANGES.items():
        prefix = "mid_" if band == "intermediate" else band + "_"
        ranks = z.groupby(CELL).total_peak.rank(method="first")
        n = z.groupby(CELL).total_peak.transform("size")
        overlap = (ranks/n).clip(lo,hi) - ((ranks-1)/n).clip(lo,hi)
        for j in (0,1):
            z[f"{prefix}fraction{j}"] = overlap * n
        for component in ["inward","outward"]:
            score = z[component] * overlap / (hi-lo)
            cell[prefix + component] = score.groupby([z[k] for k in CELL]).sum()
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
    return table


def association_figure(m, table, columns, *, fit=False):
    """Draw a subset without recomputing the full family's Holm correction."""
    if len(table) % columns:
        raise ValueError("Expected a complete grid")

    fig,axes=plt.subplots(len(table)//columns,columns,figsize=(15,3.9*(len(table)//columns)),layout="constrained")
    names={"level":"Signed DA amplitude","abs_level":"Absolute DA amplitude",
           "evoked":"Baseline-relative DA","slope":"DA slope, final 20 EP-only trials (amplitude / trial)",
           "balance":"Directional balance","polarization":"Polarization",
           "cancellation":"Within-cell cancellation","inward":"Excitatory magnitude (pA)",
           "outward":"Inhibitory magnitude (pA)","total_peak":"Sum of peak magnitudes (pA)",
           "difference":"Inhibitory − excitatory (pA)","peak_SI":"Mean peak SI"}
    for ax,r in zip(axes.flat,table.itertuples()):
        x,y=(m[r.y],m[r.x]) if r.x=="slope" else (m[r.x],m[r.y])
        highlight(ax,r.p,r.adjusted)
        if fit:
            trend(ax, x, y, "#116c7a")
        ax.scatter(x,y,color="#116c7a",s=28,zorder=2)
        ax.margins(.2,.2)
        placed=[]
        for mouse in m.index:
            label_mouse(ax,x[mouse],y[mouse],mouse,placed)
        prefix = next((p for p in BANDS if p and r.y.startswith(p)), "")
        label = names[r.y.removeprefix(prefix)]
        if r.x=="slope":
            label = BANDS[prefix] + " · " + label
        ax.set(xlabel=label if r.x=="slope" else names[r.x],
               ylabel="DA slope / trial" if r.x=="slope" else label,
               title=f"ρ {r.rho:+.2f}   p {r.p:.3f}   Holm {r.adjusted:.3f}")
    return fig


def peak_plane(z,c):
    fig,axes=plt.subplots(4,4,figsize=(15,14),sharex=True,sharey=True,layout="constrained")
    peaks=z[["inward","outward"]].to_numpy()
    low,high=peaks[peaks>0].min()*.8,peaks.max()*1.25
    for i,(prefix,band) in enumerate(BANDS.items()):
        for ax,(key,col) in zip(axes[i],PALETTE.items()):
            g=z[z.trajectory==key]
            v=c[c.trajectory==key].groupby("animal")[[prefix+"inward",prefix+"outward"]].mean()
            if prefix:
                # Band membership and plotted peaks come from the same retained sweeps.
                weights=g[f"{prefix}fraction0"]
                mask=weights>1e-10
                ax.scatter(g.loc[mask,"inward"],g.loc[mask,"outward"],
                           s=24*weights[mask],color=col,alpha=.38,linewidths=0)
            else:
                ax.scatter(g.inward,g.outward,s=8,color=col,alpha=.34,linewidths=0)
            ax.scatter(*v.to_numpy().T,marker="D",s=35,color=col,edgecolors="k",linewidths=.8)
            ax.plot([low,high],[low,high],ls="--",color=".45",lw=.9)
            ax.set(xscale="log",yscale="log",xlim=(low,high),ylim=(low,high),aspect="equal")
            if i==0:
                ax.set_title(f"{TITLE[key]} · n = {len(v)}")
            if i==3:
                ax.set_xlabel("Excitatory magnitude (pA)")
        axes[i,0].set_ylabel(f"{band}\nInhibitory magnitude (pA)")
    return fig


def cdf_groups(sites, traces):
    """Keep random controls separate. Slope partitions use DA mice only."""
    mice = sites[['animal','group']].drop_duplicates()
    data = {m: traces[m] for m in mice.loc[mice.group != 'random', 'animal']}
    d = compare(data)
    d['raw10'] = [np.polyfit(np.arange(len(data[m][-10:])), data[m][-10:], 1)[0] for m in d.animal]
    d['raw10_third'] = ranked(d.raw10)
    out = mice.merge(d, on='animal', how='left', validate='1:1')
    cols = ['original_km', 'trajectory', 'raw10_third']
    out.loc[out.group == 'random', cols] = 'random'
    if out[cols].isna().any().any():
        raise ValueError('Missing slope assignment')
    return out


def cdf_panel(sites, groups, key, title, *, cutoff=.05):
    """Pairwise hotspot nulls above the site-weighted CDF, retaining off-screen mass."""
    from itertools import combinations
    import task_tails as tt

    d = sites[['animal','peak_contribution']].merge(groups[['animal',key]], validate='m:1')
    d = d.rename(columns={key:'group'}).dropna()
    palette = dict(random='tab:gray',reward='tab:green',punish='tab:purple',
                   stable='#c69c6d',down='#8768f7',up='#009e73')
    task = key == 'group'
    order = ['random','reward','punish'] if task else ['random','stable','down','up']
    pairs = tt.PAIRS if task else [(b,a) for a,b in combinations(order,2)]
    tests, nulls = tt.compare(d, cutoff=cutoff, pairs=pairs, tails=task)
    rows = len(pairs)//3
    fig = plt.figure(figsize=(12, 5+2*rows), layout='constrained')
    grid = fig.add_gridspec(rows+1, 3, height_ratios=[1]*rows+[2.7])
    for i, r in enumerate(tests[tests.metric=='W1'].itertuples()):
        ax = fig.add_subplot(grid[i//3,i%3])
        tt.draw_null(ax, r, nulls)
        if i%3 == 0:
            ax.set_ylabel('Shuffles (%)')
        if i//3 == rows-1:
            ax.set_xlabel('Wasserstein distance')
    fig.suptitle(f'{title}   ·   purple bars = shuffled hotspots   ·   orange line = observed')
    cdf = fig.add_subplot(grid[-1,:])
    for group in order:
        g = d[d.group==group]
        x = np.sort(g.peak_contribution.values)
        label = f'{tt.NAMES[group]}   ({g.animal.nunique()} mice, {len(x)} sites)'
        xx = np.r_[min(-.1,x[0]),x,max(.1,x[-1])]
        cdf.step(xx,np.r_[0,np.arange(1,len(x)+1)/len(x),1],where='post',lw=2,
                 color=palette[group],label=label.replace('1 mice,','1 mouse,'))
    cdf.axvline(0,color='0.2',ls='--',lw=1)
    cdf.set(ylim=(0,1.02),ylabel='Cumulative fraction', xlim=(-.1,.1),
            xlabel='Hotspot contribution', xticks=np.linspace(-.1,.1,5))
    cdf.legend(loc='upper left',frameon=False,fontsize=9)
    return fig, tests, nulls


def _cdf_permutation(d, labels):
    """Exact whole-mouse permutations for two or three equally sized groups.

    Statistic = integral of the weighted between-group variance of the CDFs
    against the pooled empirical distribution. Each mouse carries its site
    weights into every allocation. Tied observations enter the CDF together.
    """
    from itertools import combinations
    mice = [sorted(d.loc[d.group == k, 'animal'].unique()) for k in labels]
    n = len(mice[0])
    if not n or any(len(g) != n for g in mice) or len(labels) not in (2, 3):
        raise ValueError("Expected two or three equally sized mouse groups")
    ids = sum(mice, [])
    if len(set(ids)) != len(ids):
        raise ValueError("Each mouse must have one task label")
    hist = d[d.group.isin(labels)].pivot_table(
        index='animal', columns='peak_contribution', values='weight',
        aggfunc='sum', fill_value=0).loc[ids].to_numpy(float)
    hist /= hist.sum()
    measure = hist.sum(axis=0)
    centered = hist.cumsum(axis=1) - hist.sum(axis=1, keepdims=True)*measure.cumsum()
    gram = (centered * measure) @ centered.T

    # Cache each possible group's contribution. Its complement is a bit mask.
    sets = np.array(list(combinations(range(len(ids)), n)))
    member = np.zeros((len(sets), len(ids)))
    member[np.arange(len(sets))[:, None], sets] = 1
    masks = (1 << sets).sum(axis=1)
    full = (1 << len(ids))-1
    scores = np.zeros(full+1)
    scores[masks] = ((member @ gram)*member).sum(axis=1)/(member @ hist.sum(axis=1))
    observed = sum(scores[((1 << n)-1) << (n*i)] for i in range(len(labels)))
    if len(labels) == 2:
        null = scores[masks] + scores[full ^ masks]
    else:
        parts = []
        for a in masks:
            b = masks[(masks & a) == 0]
            parts.append(scores[a] + scores[b] + scores[full ^ a ^ b])
        null = np.concatenate(parts)
    return dict(statistic=observed, allocations=len(null),
                p=np.mean(null >= observed-1e-12))


def task_cdf_tests(sites):
    """Test the displayed hotspot CDF and an equal-mouse, equal-cell sensitivity."""
    from itertools import combinations
    labels = ['random', 'reward', 'punish']
    d = sites.dropna(subset=['peak_contribution']).copy()
    if set(d.group) != set(labels):
        raise ValueError('Unexpected task groups')
    cell_n = d.groupby(CELL).peak_contribution.transform('size')
    cell_weight = 1 / cell_n
    weights = cell_weight / cell_weight.groupby(d.animal).transform('sum')
    rows = []
    for mode, weight in [('site', 1.), ('mouse', weights)]:
        d['weight'] = weight
        for group in [labels, *combinations(labels, 2)]:
            rows.append(dict(weighting=mode, comparison=' vs '.join(group),
                             **_cdf_permutation(d, group)))
    result = pd.DataFrame(rows)
    for _, g in result.groupby('weighting'):
        idx = g.index[1:]
        result.loc[idx,'holm'] = holm(g.loc[idx,'p'])
    return result
