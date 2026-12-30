"""Figure 5 rank identity, final-window sensitivity and local spread."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from intermediate_maps import OUT, weights, partitions, training_peaks, sw, source, LEVEL
from hotspot_dynamics import exact_rank_p, holm
from analysis import slope


def crossfit(sites):
    """Score each balanced split twice, alternating training and scoring halves."""
    cache = pd.read_pickle(OUT/'qc_hotspot_trace_cache.pkl')
    ns,_ = source()
    rows = []
    for key,g in sites.groupby(LEVEL):
        m,_,c,_,_ = key
        n = len(g)
        if g.group.iloc[0]=='random' and n<10:
            continue
        masks = np.array([a for a,_ in partitions(int(g.n_sweeps.iloc[0]))])
        assert np.array_equal(masks[::2], ~masks[1::2])
        net, total, si = [], [], []
        for r in g.itertuples():
            rec = sw.trace(cache,r)
            t,y = rec['time_ms'],rec['traces']
            net.append(training_peaks(rec,masks,ns))
            z = masks.astype(float) @ y[:,(t>=0)&(t<=50)] / masks.sum(1)[:,None]
            i,e = abs(z.max(1)),abs(z.min(1))
            total.append(i+e)
            si.append((i-e)/(i+e))
        opposite = np.arange(len(masks)) ^ 1
        q = np.array(net).T[opposite]
        q /= abs(q).sum(axis=1,keepdims=True)
        score = np.array(si).T[opposite]
        for bins in [5,10]:
            w = weights(np.array(total).T,bins)
            drive = np.einsum('fn,fnb->fb',q,w)
            np.testing.assert_allclose(drive.sum(1), q.sum(1), atol=1e-10)
            a = w*bins/n
            avg = np.einsum('fn,fnb->fb',score,a)
            if n>=2*bins:
                var = np.einsum('fn,fnb->fb',score**2,a)-avg**2
                sd = np.sqrt(np.maximum(0,var)/(1-(a*a).sum(axis=1)))
            else:
                sd = np.full_like(avg,np.nan)
            for j in range(bins):
                rows.append(dict(animal=m,cell=c,spots=n,group=g.group.iloc[0],
                                 trajectory=g.trajectory.iloc[0],bins=bins,rank=j+1,
                                 drive=drive[:,j].mean(),sd=sd[:,j].mean(),
                                 split_sd=drive[:,j].reshape(-1,2).mean(axis=1).std(),
                                 splits=len(masks)//2))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'B_decile_crossfit.csv',index=False)
    return out


def identities(sites):
    """Hard IDs for lookup and fractional intersection for maps at bin boundaries."""
    ids, overlaps = [], []
    for (m,c),g in sites.groupby(['animal','cell']):
        n=len(g)
        a,b = abs(g.q.to_numpy()),g.total_peak.to_numpy()
        frame=g[['animal','cell','results_folder','search_idx','final_depth','spot_idx','spot_order','q','total_peak','peak_SI']].copy()
        for name,v in [('net',a),('sum',b)]:
            pct=(rankdata(v,method='ordinal')-.5)/n
            frame[name+'_decile']=1+(pct*10).astype(int)
            frame[name+'_quintile']=1+(pct*5).astype(int)
        ids.append(frame)
        for bins in [5,10]:
            for fold in ['full',0,1]:
                x,y=(a,b) if fold=='full' else (g[f'q{fold}'].values,(g[f'out{fold}']+g[f'in{fold}']).values)
                common=np.minimum(weights(x,bins),weights(y,bins)).sum(0)*bins/n
                for k,v in enumerate(common):
                    overlaps.append([m,c,bins,k+1,str(fold),v])
    d=pd.concat(ids)
    d.to_csv(OUT/'B_rank_identity_sites.csv',index=False)
    z=pd.DataFrame(overlaps,columns=['animal','cell','bins','rank','fold','overlap'])
    z['method']=np.where(z.fold=='full','Full','Halves')
    z=z.groupby(['method','bins','animal','rank']).overlap.mean().reset_index()
    z.to_csv(OUT/'B_rank_overlap_mice.csv',index=False)
    mat=pd.crosstab(d.net_quintile,d.sum_quintile).reindex(index=range(1,6),columns=range(1,6),fill_value=0)
    p=mat.div(mat.sum(axis=1),axis=0)
    fig,(ax,side)=plt.subplots(1,2,figsize=(10.8,4.4),layout='constrained')
    ax.imshow(p,origin='lower',aspect='auto',cmap='Purples',vmin=0,vmax=.75)
    for i,j in np.ndindex(5,5):
        v=p.iloc[i,j]
        ax.text(j,i,f'{v:.0%}\n({mat.iloc[i,j]})',ha='center',va='center',color='white' if v>.44 else 'black',fontsize=9)
    ticks=['Weak','Q2','Mid','Q4','Strong']
    ax.set(xticks=range(5),yticks=range(5),xticklabels=ticks,yticklabels=ticks,
           xlabel='Summed current quintile',ylabel='Absolute contribution quintile',
           title=f'Same hotspots   ·   {len(d)} sites   ·   row percentages')
    for mode,color in [('Full','#008878'),('Halves','#8454bb')]:
        g=z[(z.method==mode)&(z.bins==10)].groupby('rank').overlap
        side.errorbar(range(1,11),100*g.mean(),100*g.sem(),fmt='o-',capsize=2,label=mode,color=color)
    side.set(xticks=range(1,11),xlabel='Decile (10 = strongest)',ylabel='Shared membership (%)',
             title='Equal weight per mouse   ·   mean ± SEM',ylim=(0,100))
    side.legend()
    return fig


def dip(sites,cf,traces):
    rows=[]
    for (m,c),g in sites.groupby(['animal','cell']):
        for j in (0,1):
            q=g[f'q{1-j}'].values
            rows.append([m,c,*(q@weights((g[f'in{j}']+g[f'out{j}']).values,10)/abs(q).sum())])
    odd=pd.DataFrame(rows,columns=['animal','cell',*range(1,11)]).groupby('animal').mean()
    even=cf[(cf.bins==10)&cf.animal.isin(traces)].pivot_table(index='animal',columns='rank',values='drive')
    result=[]
    drops=[]
    for mode,x in [('Odd/even',odd),('All splits',even)]:
        for width in range(10,32):
            y=pd.Series({m:slope(traces[m][-width:]) for m in x.index})
            for k in range(1,11):
                a=x[k]
                result.append([mode,width,k,a.corr(y,method='spearman'),exact_rank_p(a,y)])
            if width==20:
                for omit in [None,*x.index]:
                    sub=x if omit is None else x.drop(omit)
                    diff=sub[4]+sub[5]-sub[3]-sub[6]
                    for k in range(1,11):
                        drops.append([mode,omit or 'None',k,sub[k].corr(y,method='spearman'),
                                      diff.corr(y,method='spearman'),exact_rank_p(diff,y.loc[diff.index])])
    res=pd.DataFrame(result,columns=['mode','width','decile','rho','p'])
    res['holm']=res.groupby('mode').p.transform(holm)
    res.to_csv(OUT/'B_decile_splits.csv',index=False)
    loo=pd.DataFrame(drops,columns=['mode','omitted','decile','rho','contrast_rho','contrast_p'])
    loo.to_csv(OUT/'B_decile_influence.csv',index=False)
    fig,axs=plt.subplots(2,2,figsize=(11,6.5),layout='constrained',width_ratios=[1.55,1])
    for i,mode in enumerate(['Odd/even','All splits']):
        g=res[res['mode']==mode]
        ax,side=axs[i]
        im=ax.imshow(g.pivot(index='decile',columns='width',values='rho'),extent=(9.5,31.5,10.5,.5),
                     aspect='auto',vmin=-1,vmax=1,cmap='PRGn',interpolation='nearest')
        for r in g[g.p<.05].itertuples():
            ax.text(r.width,r.decile,'★' if r.holm<.05 else '•',ha='center',va='center',color='white' if r.rho>.5 else 'black')
        ax.add_patch(plt.Rectangle((9.5,3.5),22,2,fill=False,ec='#d46522',lw=1.5,clip_on=False))
        ax.set(yticks=range(1,11),ylabel='I + E decile',xlabel='Maximum terminal trials',
               title=f'{mode}   ·   • nominal p < .05    ★ Holm p < .05')
        fig.colorbar(im,ax=ax,label='Spearman ρ')
        side.axvspan(3.5,5.5,color='#ffe4cb')
        l=loo[loo['mode']==mode].pivot(index='decile',columns='omitted',values='rho')
        side.plot(l.index,l.drop(columns='None'),color='.75',lw=.8)
        side.plot(l.index,l['None'],'o-',color='#008878')
        side.set(xticks=range(1,11),ylim=(-.55,1.05),xlabel='I + E decile',ylabel='Spearman ρ',
                 title='20 trials   ·   gray omits one mouse')
    return fig


def spread(cf):
    fig,axs=plt.subplots(2,2,figsize=(11,7.4),layout='constrained',sharey=True)
    groups={'trajectory':[('random','Random','#888888'),('down','DA decrease','#8056bd'),
                          ('stable','Middle','#c69c6d'),('up','DA increase','#009e73')],
            'group':[('random','Random','#888888'),('reward','Reward','#17816c'),('punish','Punish','#8056bd')]}
    d=cf.dropna(subset=['sd']).groupby(['bins','animal','group','trajectory','rank']).sd.mean().reset_index()
    d.to_csv(OUT/'B_rank_sd_mice.csv',index=False)
    for j,bins in enumerate([10,5]):
        for i,(col,labels) in enumerate(groups.items()):
            ax=axs[i,j]
            for code,label,color in labels:
                z=d[(d.bins==bins)&(d[col]==code)].pivot(index='rank',columns='animal',values='sd')
                if z.empty:
                    continue
                ax.plot(z.index,z,color=color,alpha=.24,lw=.8)
                y,e=z.mean(axis=1),z.sem(axis=1)
                ax.plot(z.index,y,'o-',color=color,lw=2,ms=4,label=f'{label} ({len(z.columns)})')
                if len(z.columns)>1:
                    ax.fill_between(z.index,y-e,y+e,color=color,alpha=.14,lw=0)
            unit='decile' if bins==10 else 'quintile'
            ax.set(xticks=range(1,bins+1),xlabel=f'Summed current {unit} ({bins} = strongest)',
                   ylabel='Within-cell SD of peak SI',ylim=(0,None))
            ax.legend(fontsize=8,ncol=2,loc='upper center')
    axs[0,0].set_ylim(0,axs[0,0].get_ylim()[1]*1.25)
    fig.suptitle('SI spread on held-out repeats   ·   thin lines = mice    ·    thick lines = mean ± SEM')
    return fig
