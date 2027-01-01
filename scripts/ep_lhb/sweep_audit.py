"""Notebook B. H5 sweep decisions and rank sensitivity on the original hotspot maps."""
import numpy as np
import pandas as pd
import functools
import matplotlib.pyplot as plt
import figures as fp
from sweep_ranking import im, sw, source, training_peaks, collect, OUT
import unified as un


def _paper(plot):
    """Draw in the notebook's paper style, as B's other figure cells do, and leave rcParams untouched."""
    @functools.wraps(plot)
    def wrapper(*args,**kwargs):
        with plt.rc_context():
            fp.paper_style()
            return plot(*args,**kwargs)
    return wrapper


RANK_LABELS = {**im.RANKS, 'charge': 'Summed absolute charge'}
GRID = {'sd': [1.5, 2., 2.5, 3.], 'percentile': [87.5, 90., 92.5, 95., 97.5]}
# Both rules keep a sweep only for a crossing in this early part of the response window.
# Hotspot versus null calls, and the saved H5 success counts, still use sw.RESPONSE_MS.
SELECT_MS = (5., 25.)


def _tag(method):
    if method not in GRID:
        raise ValueError("method is 'sd' or 'percentile'")
    return '' if method == 'sd' else '_percentile'


def _cutoffs(v, levels, method):
    """One cutoff per level from a pool of control peaks, as a column.

    'sd' is median + level × robust SD. 'percentile' is the empirical percentile itself.
    """
    if method == 'percentile':
        return np.percentile(v, levels)[:,None]
    return np.median(v) + np.asarray(levels)[:,None]*sw.robust_sd(v)


def _sweeps(rec, method):
    """Time, smoothed sweeps and the response and control peaks of one record.

    The percentile rule is the default pipeline and reads the unified preprocessing. The SD rule keeps
    the levelling of `switching.sweep_peaks`, which its saved cutoffs were made with.
    """
    if method != 'percentile':
        return sw.sweep_peaks(rec, response=SELECT_MS)
    t, y = un.preprocess(rec)
    return (t, y, *un.window_peaks(t, y, SELECT_MS), *un.window_peaks(t, y, un.CONTROL_MS))


def _hits(time, y, h, e, oc, ic, method):
    """Kept sweeps at every level (rows). The percentile rule discounts tails of pre-stimulus events."""
    if method != 'percentile':
        return (h>oc)|(e>ic)
    return np.stack([un.kept(time, y, o, i, SELECT_MS) for o, i in zip(oc[:,0], ic[:,0])])


def _values(rec, time, y, use, ns, method):
    """Net peak, I + E, peak SI and rectified charge of the mean of each subset of sweeps in `use`."""
    dt = np.median(np.diff(time))/1000
    if method == 'percentile':
        i, a, q = un.measure_masks(time, y, use)
        z = use.astype(float) @ y[:,(time>=0)&(time<=50)] / use.sum(1)[:,None]
    else:
        # training_peaks checks its first two rows against the source, so pad with all-sweep rows.
        pad = np.ones((1, use.shape[1]), bool)
        q = training_peaks(rec, np.vstack([pad, use, pad]), ns)[1:-1]
        t = rec['time_ms']
        z = use.astype(float) @ rec['traces'][:,(t>=0)&(t<=50)] / use.sum(1)[:,None]
        i, a = abs(z.max(1)), abs(z.min(1))
    # Outward plus inward charge of the mean trace over 0–50 ms, in pC. Signs cannot cancel.
    return np.column_stack([q, i+a, (i-a)/(i+a), abs(z).sum(1)*dt])


def audit(sd=2., method='sd'):
    """`sd` is the level to illustrate: a robust-SD multiplier, or a percentile of the control peaks."""
    tag = _tag(method)
    if method == 'sd' and (not np.isfinite(sd) or sd < 0):
        raise ValueError("Use a finite nonnegative threshold multiplier")
    if method == 'percentile' and not 0 < sd < 100:
        raise ValueError("Use a percentile between 0 and 100")
    levels = np.unique([*GRID[method], sd])
    j = list(levels).index(sd)
    # Only the SD rule at 2 has saved cutoffs and success counts to check against.
    ref = list(levels).index(2.) if method == 'sd' else None
    sites, traces = im.inputs()
    # Fixed Figure 5D map IDs from B_decile_examples.csv, independent of H5.
    ids = {('SL455',2,k):n for n,k in enumerate([811,270,121,586,653,777,625,403,690,434],1)}
    cache = pd.read_pickle(OUT/'qc_hotspot_trace_cache.pkl')
    ns,_ = source()
    rows, details, waves, decisions = [], [], {}, []
    timing_rows = []
    for key,g in sites.groupby(im.LEVEL):
        m,_,c,_,_ = key
        parts = [(r,sw.trace(cache,r)) for r in g.itertuples()]
        peaks = [_sweeps(rec,method) for r,rec in parts]
        def cuts(k):
            v = np.concatenate([p[k] for p in peaks])
            return _cutoffs(v, levels, method)
        oc,ic = cuts(4),cuts(5)
        values = []
        for (r,rec),(time,y,h,e,hn,en) in zip(parts,peaks):
            hit = _hits(time,y,h,e,oc,ic,method)
            null = (hn>oc)|(en>ic)
            if ref is not None:
                np.testing.assert_allclose([oc[ref,0],ic[ref,0]], [r.out_cut,r.in_cut])
                # The saved counts were made on the full response window, so check them there.
                fh,fe = sw.sweep_peaks(rec)[2:4]
                assert ((fh>oc[ref,0])|(fe>ic[ref,0])).sum()==r.successes and null[ref].sum()==r.null_successes
            # Scan outside H5 as well, without preselecting responsive sweeps.
            for direction,signal,cut in [('Inward',-y,ic[j,0]),('Outward',y,oc[j,0])]:
                edges = np.searchsorted(time,np.arange(-10,101)-1e-7)
                above = signal > cut
                sums = np.r_[0,above.sum(0).cumsum()]
                rates = np.diff(sums[edges])/np.maximum(1,np.diff(edges))/len(y)
                timing_rows.append([direction,m,c,r.spot_idx,*rates])
            label = ids.get((m,c,r.spot_idx))
            if label is not None:
                waves[label] = (r.spot_idx,time,y,hit[j],oc[j,0],ic[j,0])
                for k,flag in enumerate(hit[j]):
                    decisions.append([label,r.spot_idx,k+1,h[k],e[k],oc[j,0],ic[j,0],flag])
            # Exclude empty masks from all ranks and scores.
            valid = hit.any(1)
            v = np.full((len(levels),4),np.nan)
            if valid.any():
                v[valid] = _values(rec,time,y,hit[valid],ns,method)
            values.append(v)
            for l,d in enumerate(levels):
                details.append([d,m,c,r.spot_idx,len(h),hit[l].sum(),null[l].sum(),r.q,r.total_peak,*v[l]])
        for l,d in enumerate(levels):
            x = np.array(values)[:,l]
            kept = np.isfinite(x[:,0])
            a,b,f = g.loc[kept,['q','total_peak','peak_SI']].to_numpy().T[:,None,:]
            for rank,strength in [('net_all',a),('sum_all',b)]:
                collect(rows,[],(rank,d),m,c,strength,a,f)
            q,u,si,ch = x[kept].T[:,None,:]
            for rank,strength in [('net',q),('sum',u),('charge',ch)]:
                collect(rows,[],(rank,d),m,c,strength,q,si)
    time_df = pd.DataFrame(timing_rows,columns=['direction','animal','cell','spot',*range(-10,100)])
    time_df = time_df.groupby(['direction','animal','cell'])[list(range(-10,100))].mean().groupby(level=[0,1]).mean()*100
    time_df.to_csv(OUT/f'B_H5{tag}_timing_mice.csv')
    assert sorted(waves)==list(range(1,11))
    flags = pd.DataFrame(decisions,columns=['example','spot_idx','sweep','out_pa','in_magnitude_pa','out_cut','in_cut','retained'])
    flags.sort_values(['example','sweep']).to_csv(OUT/f'B_H5{tag}_examples.csv',index=False)
    detail = pd.DataFrame(details,columns=['sd','animal','cell','spot_idx','sweeps','hits','null_hits','q','total','q_hit','total_hit','si_hit','charge_hit'])
    detail.to_csv(OUT/f'B_H5{tag}_sites.csv',index=False)
    stats = _summary(rows,traces,tag[1:]+tag[:1]+'sensitivity')
    return waves,detail,stats


def _summary(rows,traces,name):
    cells = pd.DataFrame(rows,columns=['rule','animal','cell','band','F','G','H','mean_si'])
    mice = cells.groupby(['rule','band','animal']).mean(numeric_only=True).reset_index()
    mice['G'] = mice.G.round(10)
    mice['da'] = mice.animal.map({m:im.slope(t[-20:]) for m,t in traces.items()})
    mice[['rank','sd']] = pd.DataFrame(mice.pop('rule').tolist(),index=mice.index)
    mice.to_csv(OUT/f'B_H5_{name}_mice.csv',index=False)
    stats = []
    for (rank,d,band),g in mice.groupby(['rank','sd','band']):
        for p in 'FGH':
            f = g.dropna(subset=[p])
            rho = f[p].corr(f.da.abs() if p=='H' else f.da,method='spearman')
            prob = im.exact_rank_p(f[p], f.da.abs() if p=='H' else f.da) if np.isfinite(rho) else np.nan
            stats.append([rank,d,band,p,len(f),rho,prob])
    stats = pd.DataFrame(stats,columns=['rank','sd','band','panel','mice','rho','p'])
    stats.to_csv(OUT/f'B_H5_{name}.csv',index=False)
    return stats



def export(fig,name):
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'B_H5_{name}.{ext}',dpi=160,bbox_inches='tight')
    plt.show()


@_paper
def examples(waves,sd):
    fig,axes=plt.subplots(2,5,figsize=(16,6.4),layout='constrained')
    colors=['#c251ce']*2+['#2782ea']*4+['#008870']*4
    for n,ax in enumerate(axes.flat,1):
        spot,t,y,hit,o,i=waves[n]
        keep=(t>=-10)&(t<=60)
        ax.axvspan(*sw.RESPONSE_MS,color='#fff1dc',zorder=-3)
        ax.axvline(0,color='.4',lw=.7)
        for cut in [o,-i]:
            ax.axhline(cut,color='.3',ls='--',lw=.8)
        for mask,color in [(~hit,'#a7adb4'),(hit,colors[n-1])]:
            ax.plot(t[keep],y[mask][:,keep].T,color=color,lw=1,alpha=.83)
        ax.set_title(f'Spot {n}   ·   #{spot}    {hit.sum()}/{len(y)}',color=colors[n-1])
        retained=', '.join(map(str,np.flatnonzero(hit)+1)) or 'none'
        ax.set(xlim=(-10,60),xlabel='Kept '+retained)
        if (n-1)%5==0:
            ax.set_ylabel('Current (pA)')
    fig.suptitle(f'SL455 cell 2    ·    Time from stimulation (ms)    ·    Color = retained, gray = rejected    ·    H5 × {sd:g}    ·    Cuts +{o:.1f} / −{i:.1f} pA')
    export(fig,'examples')


@_paper
def transitions(detail,sd,method='sd'):
    """Retained sweeps only: quintile matrix, three-band matrix and the I + E scatter in one row."""
    g=detail[(detail.sd==sd)&(detail.hits>0)].copy()
    cell=[g.animal,g.cell]
    for var in ['q_hit','total_hit']:
        ranks=g[var].abs().groupby(cell)
        g[var+'_bin']=1+((ranks.rank(method='first')-.5)*5/ranks.transform('size')).astype(int)
    full=pd.crosstab(g.q_hit_bin,g.total_hit_bin).reindex(index=range(1,6),columns=range(1,6),fill_value=0)
    share=100*full.values/np.maximum(1,full.values.sum(1,keepdims=True))
    fig,axes=plt.subplots(1,3,figsize=(18.5,5),layout='constrained',width_ratios=[1.15,1,1.25])
    # Keep Q2 and Q4 in denominators even when only three bands are displayed.
    for ax,labels,indices,tag,title in [(axes[0],['Weak','Q2','Mid','Q4','Strong'],list(range(5)),'','All five quintiles'),
                                        (axes[1],['Strong','Intermediate','Weak'],[4,2,0],'_bands','Strong, intermediate and weak')]:
        counts=full.iloc[indices,indices]
        pct=share[np.ix_(indices,indices)]
        counts.to_csv(OUT/f'B_H5_matrix{tag}_hit.csv')
        img=ax.imshow(pct,cmap='BuPu',vmin=0,vmax=100)
        for (r,c),v in np.ndenumerate(pct):
            ax.text(c,r,f'{v:.1f}%\n({counts.iloc[r,c]})',ha='center',va='center',color='white' if v>55 else '#15273b',
                    fontsize=8 if len(labels)==5 else 10)
        ax.set(xticks=range(len(labels)),yticks=range(len(labels)),xticklabels=labels,yticklabels=labels,
               xlabel='I + E rank',ylabel='Absolute contribution rank',title=title)
    fig.colorbar(img,ax=axes[:2],label='Share of row (%)',shrink=.8,location='left',pad=.02)

    scatter=axes[2]
    x=g.q_hit / g.q_hit.abs().groupby(cell).transform('sum')
    y=g.total_hit
    strong=g.total_hit_bin==5
    both=strong & (g.q_hit_bin==1)
    g['signed_contribution_hit']=x
    g['large_weak_hit']=both
    # X is I + E and Y is signed contribution. Bands are within-cell rank fifths (counts), so no value
    # cutoff separates them in pooled data; colour gives each spot's own I + E band instead.
    # Dark = the contribution rank puts the spot in the same band, pale = it does not.
    banded=g.total_hit_bin.isin([1,3,5])
    scatter.scatter(y[~banded],x[~banded],s=8,color='#b4bcc8',alpha=.4,edgecolors='none')
    handles=[]
    for (name,q),color in zip(im.BANDS.items(),im.COLORS):
        sel=g.total_hit_bin==q+1
        agree=sel & (g.q_hit_bin==q+1)
        scatter.scatter(y[sel&~agree],x[sel&~agree],s=13,color=color,alpha=.3,edgecolors='none')
        scatter.scatter(y[agree],x[agree],s=15,color=color,edgecolors='none')
        g.loc[sel,'band_hit']=name
        g.loc[sel,'band_agrees_hit']=agree[sel]
        handles+=[plt.Line2D([],[],ls='',marker='o',ms=5,color=color,label=f'{name}, both rankings ({agree.sum()})'),
                  plt.Line2D([],[],ls='',marker='o',ms=5,color=color,alpha=.3,label=f'{name}, I + E only ({(sel&~agree).sum()})')]
    scatter.scatter(y[both],x[both],s=34,facecolors='none',edgecolors='#15273b',linewidth=.9)
    handles+=[plt.Line2D([],[],ls='',marker='o',ms=5,color='#b4bcc8',alpha=.6,label=f'Q2 or Q4 by I + E ({(~banded).sum()})'),
              plt.Line2D([],[],ls='',marker='o',ms=6,mfc='none',mec='#15273b',label=f'Strong I + E, weak contribution ({both.sum()})')]
    scatter.axhline(0,color='.5',lw=.7,ls=':',zorder=0)
    scatter.set_yscale('symlog',linthresh=.005)
    scatter.set_yticks([-.5,-.05,-.005,0,.005,.05,.5],['−.5','−.05','−.005','0','.005','.05','.5'])
    scatter.set(ylabel='Signed contribution',xlabel='I + E (pA)',title=f'{both.sum()} / {strong.sum()} high I + E are weak ({100*both.sum()/max(1,strong.sum()):.1f}%)')
    scatter.legend(handles=handles,title='Band = within-cell rank fifth (by count)',fontsize=7,title_fontsize=7,
                   loc='center left',bbox_to_anchor=(1.01,.5),frameon=False)
    rule=(f'H5 × {sd:g}' if method=='sd' else f'Control P{sd:g}')+f', {SELECT_MS[0]:g}–{SELECT_MS[1]:g} ms'
    fig.suptitle(f'{len(g)} hotspots with ≥1 retained sweep    ·    Retained sweeps only    ·    {rule}')
    g.to_csv(OUT/'B_H5_identity.csv',index=False)
    export(fig,'transition')


def _point_pvalues(ax, panel):
    """Keep labels in curve order and clear of coincident markers."""
    from itertools import combinations
    colors=dict(zip(im.BANDS,im.COLORS))
    ax.margins(x=.09)
    for x,group in panel.groupby('sd'):
        group=group.dropna(subset=['rho','p']).sort_values('rho')
        y=group.rho.to_numpy()
        if not len(y):
            continue
        options=np.arange(-.98,1.,.03)
        options=options[(abs(options[:,None]-y)>.135).all(axis=1)]
        choices=np.array(list(combinations(options,len(y))))
        choices=choices[(np.diff(choices,axis=1)>.155).all(axis=1)]
        labels=choices[np.argmin(((choices-y)**2).sum(1))]
        for h,r in zip(labels,group.itertuples()):
            color=colors[r.band]
            label='p<.001' if r.p<.001 else f'p={r.p:.3f}'
            ax.annotate(label,(x,r.rho),xytext=(x,h),ha='center',va='center',
                        fontsize=8.5,color=color,fontweight='bold' if r.p<.05 else 'normal',
                        bbox=dict(boxstyle='round,pad=.1',fc='white',ec='none',alpha=.9),
                        arrowprops=dict(arrowstyle='-',color=color,lw=.7,shrinkB=5)
                        if abs(h-r.rho)>.22 else None)


@_paper
def sensitivity(stats,sd,*,comparison=None,unrestricted=False,name="sensitivity",title="Same sweeps for rank and score",
                all_sweeps=True,xlabel='H5 multiplier',ranks=('net','sum'),point_p=False):
    """`all_sweeps=False` drops the dashed all-sweep curves and their table rows. `ranks` picks the rows."""
    stats=stats[stats['rank'].str.replace('_all','').isin(ranks)]
    scale=len(ranks)/2
    kinds=[('', 'kept'),('_all','all')] if all_sweeps else [('', 'kept')]
    if comparison is not None:
        matched,split=comparison
        modes={'No split ≥1':stats,'No split ≥2':matched,'Split ≥2':split}
        combined=pd.concat(modes,names=['mode']).reset_index(level=0)
        combined.to_csv(OUT/('B_H5_comparison.csv' if name=='sensitivity' else f'B_H5_{name}_comparison.csv'),index=False)
        fig=plt.figure(figsize=(18,(17 if all_sweeps else 13)*scale+.9*(scale<1)),layout='constrained')
        grid=fig.add_gridspec(2*len(ranks),3,height_ratios=[2,3.6 if all_sweeps else 1.9]*len(ranks))
    else:
        fig=plt.figure(figsize=(15,11*scale+.9*(scale<1)),layout='constrained')
        grid=fig.add_gridspec(2*len(ranks),3,height_ratios=[2,1.4]*len(ranks))
    axes=[[fig.add_subplot(grid[2*r,k]) for k in range(3)] for r in range(len(ranks))]
    for row,rank in enumerate(ranks):
        for ax,p,panel_title in zip(axes[row],'FGH',['F   Signed contribution','G   Inhibitory fraction','H   Within-cell SI spread']):
            ax.axhline(0,color='.65',lw=.7)
            ax.axvline(sd,color='.55',ls=':',lw=1)
            tab=fig.add_subplot(grid[2*row+1,'FGH'.index(p)])
            tab.axis('off')
            data=[]
            probs=[]
            for band,color in zip(im.BANDS,im.COLORS):
                z=stats[(stats['rank']==rank)&(stats.band==band)&(stats.panel==p)]
                base=stats[(stats['rank']==rank+'_all')&(stats.band==band)&(stats.panel==p)]
                if all_sweeps:
                    ax.plot(base.sd,base.rho,'--',color=color,alpha=.75,lw=1.3)
                ax.plot(z.sd,z.rho,'o-',color=color,label=band)
                for vals in (z,base) if all_sweeps else (z,):
                    probs.append(vals.p.to_numpy())
                    data.append(['<.001' if v<.001 else f'{v:.3f}' for v in vals.p])
            if comparison is not None:
                levels=sorted(stats.sd.unique())
                block=combined[(combined.panel==p)&combined['rank'].isin([rank,rank+'_all'])]
                lookup=block.pivot(index=['band','rank','mode'],columns='sd',values='p')
                values=[]
                raw_p=[]
                for band in im.BANDS:
                    for suffix,kind in kinds:
                        for mode in modes:
                            ps=lookup.loc[(band,rank+suffix,mode),levels].to_numpy()
                            raw_p.append(ps)
                            values.append([band+' '+kind,mode,*['<.001' if v<.001 else f'{v:.3f}' for v in ps]])
                table=tab.table(cellText=values,colLabels=['Band · sweeps','Mode',*[f'{v:g}' for v in levels]],
                    colWidths=[.29,.21,*([.5/len(levels)]*len(levels))],cellLoc='center',bbox=[0,.01,1,.98])
                table.auto_set_font_size(False)
                table.set_fontsize(9)
                for (r,c),cell in table.get_celld().items():
                    cell.set_edgecolor('white')
                    if r==0:
                        cell.set_facecolor('#e2eaf1')
                    else:
                        cell.set_facecolor('#f2f5f8' if ((r-1)//3)%2 else 'white')
                        if c==0:
                            cell.get_text().set_color(im.COLORS[(r-1)//(3*len(kinds))])
                        if c==1 and r%3==0:
                            cell.get_text().set_weight('bold')
                        if c>=2 and raw_p[r-1][c-2]<.05:
                            cell.set_facecolor('#ffedb9')
            else:
                table=tab.table(cellText=data,colLabels=[f'{v:g}' for v in z.sd],
                    rowLabels=[b+' '+k for b in im.BANDS for _,k in kinds],
                    cellLoc='center',bbox=[.31,.01,.68,.97])
                table.auto_set_font_size(False)
                table.set_fontsize(9)
                for (r,c),cell in table.get_celld().items():
                    cell.set_edgecolor('white')
                    if r==0:
                        cell.set_facecolor('#eaeff4')
                    elif c==-1:
                        cell.get_text().set_color(im.COLORS[(r-1)//len(kinds)])
                    elif probs[r-1][c]<.05:
                        cell.set_facecolor('#ffedb9')
            if point_p:
                _point_pvalues(ax,stats[(stats['rank']==rank)&(stats.panel==p)])
            ax.set(ylim=(-1.10,1.10) if point_p else (-1.06,1.06),xticks=sorted(stats.sd.unique()),xlabel=xlabel)
            if row==0:
                ax.set_title(panel_title)
        axes[row][0].set_ylabel(RANK_LABELS[rank]+'\nSpearman ρ')
    axes[0][0].legend(fontsize=8,loc='lower left')
    label='all repeats, every QC hotspot' if unrestricted else 'all sweeps at the same sites'
    dashed='    ·    Dashed = '+label if all_sweeps else ''
    fig.suptitle(title+'\nSolid = retained sweeps'+dashed+'    ·    Tables show two-sided exact p   ·   Gold = nominal p < .05')
    export(fig,name)


@_paper
def timing(sd):
    df=pd.read_csv(OUT/'B_H5_timing_mice.csv',index_col=[0,1])
    df.columns=df.columns.astype(int)
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),sharey=True,layout='constrained')
    for ax,(direction,g),color in zip(axes,df.groupby(level=0),['#d57137','#3485ca']):
        x=g.columns.to_numpy()+.5
        y=g.mean().to_numpy()
        sem=g.sem().to_numpy()
        ax.axvspan(*sw.RESPONSE_MS,color='#fff2da')
        ax.axvline(0,color='.5',lw=.8)
        ax.axhline(g.loc[:,65:99].mean().mean(),color='.4',ls='--',label='65–100 ms mean')
        ax.plot(x,y,color=color)
        ax.fill_between(x,y-sem,y+sem,color=color,alpha=.2)
        ax.set(xlabel='Time from stimulus onset (ms)',title=direction+' current',xlim=(-10,100))
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel('Time beyond cutoff (%)')
    axes[0].legend(frameon=False)
    fig.suptitle(f'All sweeps   ·   H5 × {sd:g}   ·   Mouse mean ± SEM')
    export(fig,'timing')

def _split_masks(hit,order):
    """Balance successes, then fill each half with failures. Both analyses share assignments."""
    n = len(hit)
    if hit.sum()<2:
        raise ValueError('Need one success per half')
    ordered = hit[order]
    left = np.where(ordered, ordered.cumsum(1)<=hit.sum()//2,
                    (~ordered).cumsum(1)<=n//2-hit.sum()//2)
    left = np.take_along_axis(left,order.argsort(1),axis=1)
    full = np.stack([left,~left],axis=1)
    return np.stack([full & hit,full])


def split_audit(detail,repeats=1000,seed=540,method='sd'):
    """Cross-fit F–H on paired halves. Reuse the original map-level background calibration."""
    tag=_tag(method)
    if repeats<1:
        raise ValueError('Use at least one partition')
    sites,traces=im.inputs()
    levels=np.sort(detail.sd.unique())
    counts=detail.pivot(index=['animal','cell','spot_idx'],columns='sd',values='hits')
    ns,_=source()
    cache=pd.read_pickle(OUT/'qc_hotspot_trace_cache.pkl')
    rng=np.random.default_rng(seed)
    rows,matched,coverage=[],[],[]
    for key,g in sites.groupby(im.LEVEL):
        m,_,c,_,_=key
        n=int(g.n_sweeps.iloc[0])
        assert g.n_sweeps.eq(n).all()
        order=rng.random((repeats,n)).argsort(1)
        parts=[(r,sw.trace(cache,r)) for r in g.itertuples()]
        peaks=[_sweeps(rec,method) for r,rec in parts]
        cuts=[]
        for k in (4,5):
            v=np.concatenate([p[k] for p in peaks])
            cuts.append(_cutoffs(v,levels,method))
        by_level=[[] for _ in levels]
        for (r,rec),(time,y,h,e,_,_) in zip(parts,peaks):
            hits=_hits(time,y,h,e,cuts[0],cuts[1],method)
            np.testing.assert_array_equal(hits.sum(1), counts.loc[(m,c,r.spot_idx)].values)
            valid=np.flatnonzero(hits.sum(1)>=2)
            if not len(valid):
                continue
            # Evaluate each distinct subset just once, including unsplit matched controls.
            masks=np.stack([_split_masks(hits[k],order) for k in valid])
            whole=masks[:, :, 0].any(axis=2)
            flat=np.vstack([masks.reshape(-1,n),whole.reshape(-1,n)])
            use,inverse=np.unique(flat,axis=0,return_inverse=True)
            result=_values(rec,time,y,use,ns,method)[inverse.ravel()]
            vals=result.reshape(-1,4)
            split=vals[:-whole.shape[0]*2].reshape(len(valid),2,2*repeats,4)
            base=vals[-whole.shape[0]*2:].reshape(len(valid),2,1,4)
            for j,k in enumerate(valid):
                by_level[k].append((split[j],base[j]))
        for d,group in zip(levels,by_level):
            coverage.append([d,m,c,len(group),repeats,seed])
            if not group:
                continue
            for j,dest in enumerate([rows,matched]):
                data=np.stack([v[j] for v in group],axis=-1)
                other=np.arange(data.shape[1]) ^ (1-j)
                for suffix,arr in zip(['','_all'],data):
                    q,total,si,ch=arr.transpose(1,0,2)
                    for rank,strength in [('net',q),('sum',total),('charge',ch)]:
                        collect(dest,[],(rank+suffix,d),m,c,strength,q[other],si[other])
    pd.DataFrame(coverage,columns=['sd','animal','cell','sites','repeats','seed']).to_csv(
        OUT/f'B_H5{tag}_split_coverage.csv',index=False)
    prefix=tag[1:]+tag[:1]
    return _summary(rows,traces,prefix+'split'),_summary(matched,traces,prefix+'split_matched')


def unsplit(detail,sd):
    """Rank and score each mode on its full usable sample. Also cross rank and SI source."""
    sites,traces=im.inputs()
    keys=['animal','cell','spot_idx']
    data=detail.merge(sites[keys+['peak_SI']],on=keys,validate='many_to_one')
    assert len(data)==len(detail)
    rows,diag,turnover=[],[],[]
    for (d,m,c),g in data.groupby(['sd','animal','cell']):
        for suffix,r in [('_all',g),('',g[g.hits>0])]:
            cols=['q','total','peak_SI'] if suffix else ['q_hit','total_hit','si_hit']
            q,u,si=r[cols].to_numpy().T[:,None,:]
            for rank,strength in [('net',q),('sum',u)]:
                collect(rows,[],(rank+suffix,d),m,c,strength,q,si)
        if d!=sd:
            continue
        for minimum in (1,2):
            r=g[g.hits>=minimum]
            if len(r)<10:
                continue
            pair=[im.weights(r[x].to_numpy())[:,2] for x in ['q','q_hit']]
            shared=np.minimum(*pair)
            turnover.append([m,c,minimum,len(r),shared.sum(),pair[0].sum(),
                             (pair[0]-shared)[r.hits.eq(1)].sum(),(pair[1]-shared)[r.hits.eq(1)].sum()])
            for rank,x in [('All','q'),('Kept','q_hit')]:
                w=im.weights(r[x].to_numpy())[:,2]*5/len(r)
                for score,y in [('All','peak_SI'),('Kept','si_hit')]:
                    si=r[y].to_numpy()
                    spread=np.sqrt(w@((si-w@si)**2))
                    diag.append([m,c,minimum,len(r),rank,score,spread,abs(im.slope(traces[m][-20:]))])
    pd.DataFrame(turnover,columns=['animal','cell','minimum','sites','shared','band_weight',
        'single_leaving','single_entering']).to_csv(OUT/'B_H5_intermediate_overlap.csv',index=False)
    stats=_summary(rows,traces,'unsplit')
    cells=pd.DataFrame(diag,columns=['animal','cell','minimum','sites','rank','score','spread','abs_da'])
    cells.to_csv(OUT/'B_H5_intermediate_cells.csv',index=False)
    sensitivity(stats,sd,unrestricted=True,name='unsplit',title='No split   ·   Rank and score on all available sweeps in each mode')
    return stats,cells


@_paper
def intermediate_check(cells):
    """Change rank, waveform and eligibility separately, on the same cells where indicated."""
    subset=cells[cells.minimum==2][['animal','cell']].drop_duplicates()
    one=cells[cells.minimum==1]
    groups=[one,one.merge(subset),cells[cells.minimum==2]]
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    records=[]
    for ax,g,title in zip(axs,groups,['≥1 success','≥1, cells eligible at ≥2','≥2 successes']):
        mice=g.groupby(['rank','score','animal'])[['spread','abs_da']].mean().reset_index()
        mat=np.zeros((2,2))
        for i,rank in enumerate(['All','Kept']):
            for j,score in enumerate(['All','Kept']):
                a=mice[(mice['rank']==rank)&(mice.score==score)]
                rho=a.spread.corr(a.abs_da,method='spearman')
                p=im.exact_rank_p(a.spread,a.abs_da) if np.isfinite(rho) else np.nan
                mat[i,j]=rho
                records.append([title,rank,score,len(a),rho,p])
                ax.text(j,i,f'ρ {rho:+.2f}\np {p:.3f}',ha='center',va='center')
        ax.imshow(mat,vmin=-1,vmax=1,cmap='PuOr',alpha=.5)
        ax.set(xticks=[0,1],xticklabels=['All','Kept'],yticks=[0,1],yticklabels=['All','Kept'],
               xlabel='Sweeps for SI',ylabel='Sweeps for ranking',title=f'{title}  ·  {len(a)} mice')
    fig.suptitle('Intermediate SI spread vs |DA slope|   ·   Absolute contribution ranking, no split')
    pd.DataFrame(records,columns=['sample','rank','score','mice','rho','p']).to_csv(OUT/'B_H5_intermediate_check.csv',index=False)
    export(fig,'intermediate_check')
