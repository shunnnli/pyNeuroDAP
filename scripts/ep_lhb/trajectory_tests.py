"""Mouse-weighted trajectory comparisons for EP→LHb A6 and B3."""
from itertools import combinations
from math import comb
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from analysis import OUT, SEED
from hotspot_dynamics import holm, exact_rank_p, RANGES
from sites import CELL, LEVEL
from scatter_style import trend, highlight

ORDER = ["random", "stable", "down", "up"]
NAMES = ["Random", "Stable", "DA decrease", "DA increase"]
COLORS = ["#777777", "#bf8746", "#7753c4", "#038563"]


def whole_sample(groups):
    d = pd.read_csv(OUT / "whole.csv").rename(columns={"Animal": "animal"})
    d["value"] = (d.I-d.E)/(d.I+d.E)
    d["trajectory"] = d.animal.map(groups.set_index("animal").cluster)
    d.loc[d.Task.str.lower().eq("random"), "trajectory"] = "random"
    return d.dropna(subset=["trajectory","value"]).assign(weight=1.0)


def dmd_labels(traces):
    # Shun_dmd_analysis, cells 33–34. Cluster before filtering on slice availability.
    def recent(y):
        v = pd.Series(y).rolling(5, center=True, min_periods=1).mean().to_numpy()
        return np.mean([np.polyfit(np.arange(k),v[-k:],1)[0]
                        for k in (list(range(15,min(40,len(v))+1)) or [len(v)])])
    slopes = pd.Series({m:recent(y) for m,y in traces.items()},name="recent")
    model = KMeans(n_clusters=3,n_init=100,random_state=2626).fit(slopes.to_numpy()[:,None])
    labels = np.array(["down","stable","up"])[model.cluster_centers_.ravel().argsort().argsort()[model.labels_]]
    return slopes.rename_axis("animal").reset_index().assign(trajectory=labels)


def dmd_sample(s,labels):
    d = s.merge(labels, how="left",on="animal",validate="m:1")
    d.loc[d.group.eq("random"),"trajectory"]="random"
    assert d.trajectory.notna().all()
    return d.assign(value=d.peak_contribution,weight=1/d.groupby(CELL).q.transform("size"))


def moments(d,cut):
    v = d.value.to_numpy()
    x = pd.DataFrame(dict(mean=v,second=v*v,negative=(v < -cut).astype(float),
                          positive=(v > cut).astype(float)),index=d.index)
    keys = [d.trajectory,d.animal]
    return x.mul(d.weight,axis=0).groupby(keys).sum().div(d.weight.groupby(keys).sum(),axis=0)


def spread_stats(m):
    # SD about each group's own mean separates spread from a location shift.
    def estimate(a):
        return np.stack([np.sqrt(np.maximum(0,a[...,1]-a[...,0]**2)),a[...,2],a[...,3]],axis=-1)
    ref=m.loc["random"].to_numpy()
    rng=np.random.default_rng(SEED)
    rows=[]
    for key in ORDER:
        g=m.loc[key].to_numpy()
        obs=estimate(g.mean(0))
        p=np.full(3,np.nan)
        if key!="random" and len(g)>=2:
            x=np.vstack([ref,g])
            n,k=len(x),len(ref)
            exact=comb(n,k)<=50000
            if exact:
                idx=np.array(list(combinations(range(n),k)))
            else:
                idx=rng.random((49999,n)).argsort(axis=1)[:,:k]
            a=x[idx].sum(1)
            null=estimate((x.sum(0)-a)/(n-k))-estimate(a/k)
            diff=obs-estimate(ref.mean(0))
            p=((abs(null)>=abs(diff)-1e-12).sum(0)+int(not exact))/(len(null)+int(not exact))
        rows.append([key,len(g),g[:,0].mean(),*obs,*p])
    table=pd.DataFrame(rows,columns=["trajectory","mice","mean","sd","negative","positive","p_sd","p_neg","p_pos"])
    p=table.iloc[:,-3:].to_numpy().copy()
    p[np.isfinite(p)]=holm(p[np.isfinite(p)])
    table[["adj_sd","adj_neg","adj_pos"]]=p
    return table


def spread_panel(d,cut,limit,xlabel,stem):
    names = NAMES if stem=="A_tails" else ["Random","Middle","DA decrease","DA increase"]
    m=moments(d,cut)
    stats=spread_stats(m)
    stats.to_csv(OUT/f"{stem}_stats.csv",index=False)
    m.to_csv(OUT/f"{stem}_mice.csv")
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    for i,(k,name,c) in enumerate(zip(ORDER,names,COLORS)):
        g=d[d.trajectory==k].sort_values("value")
        w=g.weight/g.groupby("animal").weight.transform("sum")/g.animal.nunique()
        r=stats.iloc[i]
        axes[0].step(g.value,w.cumsum(),where="post",color=c,lw=2,label=f"{name}  n={r.mice}")
        if stem in ("B_tails","C_tails"):
            axes[0].step(g.value,np.arange(1,len(g)+1)/len(g),where="post",color=c,ls="--",lw=1)
        axes[1].bar(i,r.sd,color=c,alpha=.84)
        axes[1].text(i,r.sd,f"{r.sd:.3f}",ha="center",va="bottom")
        for j,col in enumerate(["negative","positive"]):
            vals=100*m.loc[k,col].sort_values().to_numpy()
            x=i+(j-.5)*.36
            axes[2].bar(x,vals.mean(),width=.33,color=c,alpha=.35 if not j else .9)
            axes[2].scatter(x+np.linspace(-.09,.09,len(vals))*(len(vals)>1),vals,s=12,c="#263440")
    for x in [-cut,cut]: axes[0].axvline(x,color=".6",lw=.8,ls=":")
    axes[0].set(xlim=(-limit,limit),ylim=(0,1.01),xlabel=xlabel,ylabel="Cumulative fraction",title="Mouse weighted · dashed pools sites" if stem in ("B_tails","C_tails") else "Equal weight per mouse")
    axes[0].legend(fontsize=8)
    axes[1].set(title="Spread around the group mean",ylabel="Standard deviation")
    axes[1].set_ylim(0,stats.sd.max()*1.18)
    axes[2].set(title=f"Light < −{cut}     Dark > +{cut}",ylabel="Observations in each tail (%)")
    for ax in axes[1:]: ax.set_xticks(range(4),["Random",names[1],"DA ↓","DA ↑"])
    return fig,stats


def middle_panel(d):
    rows=[]
    for key,g in d.groupby(LEVEL):
        edges=np.linspace(0,1,len(g)+1)
        for band,(lo,hi) in RANGES.items():
            weights=np.diff(np.clip(edges,lo,hi))/(hi-lo)
            # Full peak SI matches B3a. Cross-check polarity on held-out repeats.
            order=np.argsort(abs(g.q.to_numpy()),kind="stable")
            si=g.peak_SI.to_numpy()[order]
            scores=[]
            for rank,score in [("q0","q1"),("q1","q0")]:
                idx=np.argsort(abs(g[rank].to_numpy()),kind="stable")
                scores.append(weights@np.sign(g[score].to_numpy()[idx]))
            rows.append(dict(zip(LEVEL,key),trajectory=g.trajectory.iloc[0],band=band,
                             peak=weights@si,absolute=weights@abs(si),held=np.mean(scores)))
    a=pd.DataFrame(rows).groupby(["trajectory","band",*CELL])[["peak","absolute","held"]].mean()
    z=a.groupby(["trajectory","band","animal"]).mean().reset_index()
    z.to_csv(OUT/"C_trajectory_sign.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    for ax,col,title in zip(axes,["peak","absolute","held"],["Mean peak SI","Mean |peak SI|","Held-out polarity (−1 to +1)"]):
        ax.axvspan(.55,1.45,color="#e8edf2",alpha=.7)
        for i,(k,name,c) in enumerate(zip(ORDER,["Random","Middle","DA decrease","DA increase"],COLORS)):
            t=z[z.trajectory==k].pivot(index="animal",columns="band",values=col)[["weak","intermediate","strong"]]
            x=np.arange(3)+(i-1.5)*.18
            for j,vals in enumerate(t.values.T):
                ax.scatter(x[j]+np.linspace(-.035,.035,len(vals))*(len(vals)>1),vals,color=c,s=17,alpha=.75)
            ax.plot(x,t.mean().values,"_-",ms=14,mew=3,color=c,label=f"{name} ({len(t)})")
        ax.set(xticks=range(3),xticklabels=["Weak","Intermediate","Strong"],title=title,ylim=(-.04 if col=="absolute" else -1.06,1.06))
        ax.axhline(0,color=".65",lw=.7)
    axes[1].legend(fontsize=8,loc="lower right")
    return fig,z


def exposure_panel(sites,profile,paired):
    counts=[]
    for r in paired.itertuples():
        with h5py.File(OUT/"cache"/f"analysis_{r.session}.mat") as f:
            a=f["analysis"]
            def txt(ref):return "".join(map(chr,f[ref][()].ravel()))
            ids=np.concatenate([f[t]["trialNumber"][()].ravel() for e,t,n in zip(*(a[k][()].ravel() for k in ["event","trialInfo","name"]))
                                if txt(n)=="dLight" and txt(e) in ["Stim only","Pair","Tone only"]])
            counts.append((r.animal,len(np.unique(ids[np.isfinite(ids)])),r.n,r.minutes))
    q=pd.DataFrame(counts,columns=["animal","trials","ep_only","minutes"])
    by_cell=sites.groupby(CELL)[["whole","others"]].mean().groupby("animal").mean()
    q=q.join(1-by_cell,on="animal").sort_values("trials")
    q["duration"]=np.where(q.trials<=q.trials.median(),"Short","Long")
    q.to_csv(OUT/"B_session_length.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout="constrained")
    for label,c in zip(["Short","Long"],["#bd6526","#216c96"]):
        g=q[q.duration==label]
        p=profile[profile.animal.isin(g.animal)].groupby("bin").whole.agg(["mean","sem","count"]).reindex(range(5,100,10))
        axes[0].plot(p.index,p["mean"],"o-",color=c,label=f"{label} {g.trials.min()}–{g.trials.max()} ({len(g)})")
        axes[0].fill_between(p.index,(p["mean"]-p["sem"]).clip(0,1),(p["mean"]+p["sem"]).clip(0,1),color=c,alpha=.16)
        for ax,col in zip(axes[1:],["whole","others"]):
            ax.scatter(g.trials,100*g[col],color=c,s=36)
            for row in g.itertuples():
                ax.annotate(row.animal,(row.trials,100*getattr(row,col)),xytext=(3,4),textcoords="offset points",fontsize=7)
    axes[0].set(xlabel="Absolute contribution (% of cell maximum)",ylabel="Fraction agreeing with cell",title="By patch-session cue count",ylim=(0,1.04))
    axes[0].legend(fontsize=8)
    for ax,col,title in zip(axes[1:],["whole","others"],["Whole-cell reference","Exclude the focal site"]):
        p=exact_rank_p(q.trials,q[col])
        highlight(ax,p)
        trend(ax,q.trials,100*q[col])
        rho=q.trials.corr(q[col],method="spearman")
        ax.set(xlabel="Patch-session cue trials",ylabel="Mean disagreement (%)",title=f"{title}\nρ = {rho:.2f}   exact p = {p:.3f}")
        ax.margins(.19,.16)
    return fig,q


def si_spread(sites):
    """SD of peak SI among the sites of one cell in one contribution bin, then cells averaged per mouse.

    A cell enters a bin only with two or more sites there. Other bins stay missing, never zero.
    """
    bins=np.arange(5,100,10)
    cell=sites.groupby(CELL+["bin"]).peak_SI.agg(lambda v: v.std() if v.count()>=2 else np.nan)
    return cell.unstack().reindex(columns=bins).groupby(level="animal").mean()


TASKS = [("random", "Random", "#888888"), ("reward", "Reward", "#17816c"), ("punish", "Punish", "#8056bd")]


def drive_panel(sites):
    """Drive per bin, cumulative drive and SD of SI against within-cell contribution.

    Top row: one mean ± SEM line per trajectory group when the table has a trajectory column,
    otherwise all mice pooled. A second row splits random, reward and punish mice when the table
    has two or more of them in its group column.
    """
    # Keep every cell in every bin, even where it has no contributing spot.
    bins=np.arange(5,100,10)
    cell=sites.groupby(CELL+["bin"]).magnitude.sum().unstack(fill_value=0).reindex(columns=bins,fill_value=0)*100
    np.testing.assert_allclose(cell.sum(axis=1),100)
    mice=cell.groupby(level="animal").mean()
    mice.to_csv(OUT/"B_drive.csv")
    spread=si_spread(sites)
    spread.to_csv(OUT/"B_drive_si_sd.csv")

    def split(column,keys):
        label=sites.groupby("animal")[column].first()
        return [(name,c,label.index[label==k]) for k,name,c in keys if (label==k).any()]

    rows=[split("trajectory",zip(ORDER,NAMES,COLORS)) if "trajectory" in sites else [(None,"#075b67",mice.index)]]
    if "group" in sites and len(tasks:=split("group",TASKS))>=2:
        rows.append(tasks)
    total=mice.cumsum(axis=1)
    total.insert(0,0,0)
    panels=[(mice,bins,"Share of absolute drive (%)","Drive per bin"),
            (total,np.r_[0,bins+5],"Share of absolute drive (%)","Cumulative drive from weakest"),
            (spread,bins,"SD of SI within cell","Spread of SI per bin")]
    fig,grid=plt.subplots(len(rows),3,figsize=(16.5,4.2*len(rows)),layout="constrained",squeeze=False,sharey="col")
    for axes,groups in zip(grid,rows):
        for ax,(frame,x,ylabel,title) in zip(axes,panels):
            for name,color,animals in groups:
                g=frame.loc[animals]
                y,e=g.mean().values,g.sem().fillna(0).values
                ax.plot(x,g.T.values,color=color if name else "#b8c6ce",lw=.7,alpha=.3 if name else .6)
                ax.plot(x,y,"o-",color=color,lw=2,ms=5 if name else 6,label=name and f"{name} ({len(g)})")
                ax.fill_between(x,y-e,y+e,color=color,alpha=.16,lw=0)
            ax.set(xticks=np.arange(0,101,10),xlabel="Absolute contribution (% of cell maximum)",ylabel=ylabel,title=title)
            ax.tick_params(labelleft=True)
        axes[2].set_ylim(0,None)
        if groups[0][0]:
            axes[0].legend(title="Mice",loc="upper left")
    return fig,mice


def envelope_panel(d):
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True,layout="constrained")
    edges=np.linspace(-1,1,17)
    for ax,k,name,c in zip(axes.flat,ORDER,NAMES,COLORS):
        g=d[d.trajectory==k]
        ax.scatter(g.percent,g.peak_SI,s=8,color=c,alpha=.42,linewidths=0)
        for x,b in g.groupby("bin"):
            hist,_=np.histogram(b.peak_SI,bins=edges)
            w=4*hist/hist.max()
            ax.fill_betweenx(edges,np.r_[x-w,x-w[-1]],np.r_[x+w,x+w[-1]],step="post",color=c,alpha=.22)
        ax.axhline(0,lw=.7,color=".55")
        ax.set(title=f"{name}  ·  n = {g.animal.nunique()}  ·  {len(g)} sites",xticks=range(0,101,10),ylim=(-1.06,1.06))
    fig.supxlabel("Absolute contribution (% of cell maximum)")
    fig.supylabel("Hotspot peak SI")
    return fig
