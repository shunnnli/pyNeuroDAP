"""Figure 5 E–H and split-repeat diagnostics for intermediate hotspots."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.special import expit, logit
from analysis import OUT, slope
from trials import patch_da
from hotspot_dynamics import exact_rank_p, holm
from release_bands import training_peaks, partitions, source, sw, LEVEL
import scatter_style as style

BANDS = {'Strong': 4, 'Intermediate': 2, 'Weak': 0}
COLORS = ['#009e73','#3788fa','#cd65d7']
RANKS = {'net': 'Absolute net contribution', 'sum': 'Summed peaks (I + E)'}


def weights(x, bins=5):
    """Fractional bin membership. Last dimension is the site axis."""
    n = x.shape[-1]
    rank = np.argsort(np.argsort(abs(x), axis=-1, kind='stable'), axis=-1)
    edges = np.arange(bins+1)*n/bins
    return np.diff(np.clip(edges-rank[..., None], 0, 1), axis=-1)


def inputs():
    da, traces = patch_da(return_traces=True)
    sites = pd.read_csv(OUT/'C_success_sites.csv')
    sites = sites[sites.animal.isin(da.animal)].copy()
    assert sites.groupby(['animal','cell']).search_idx.nunique().max() == 1
    return sites, {m: traces[m] for m in sorted(sites.animal.unique())}


def summarize(sites, traces):
    rows, dec, samples = [], [], []
    for (m,c), g in sites.groupby(['animal','cell']):
        n = len(g)
        for j in (0,1):
            q = g[f'q{1-j}'].to_numpy()
            i,e = [g[f'{k}{1-j}'].to_numpy() for k in ('out','in')]
            si = (i-e)/(i+e)
            for rule, train in [('net', g[f'q{j}']), ('sum', g[f'out{j}']+g[f'in{j}'])]:
                w = weights(train.to_numpy())
                net = q/abs(q).sum()
                dec.append([rule,m,c,*(net @ weights(train.to_numpy(),10))])
                for band,b in BANDS.items():
                    a = w[:,b]*5/n
                    rows.append([rule,m,c,band,w[:,b]@net,100*(a@(np.sign(q)+1))/2,
                                 np.sqrt(a@((si-a@si)**2)) if n>=10 else np.nan, a@si])
                    if b:
                        samples.extend((rule,m,c,band,val,wt/2) for val,wt in zip(si,a) if wt>0)
    mice, tests, heat = summarize_scores(rows, dec, traces)
    points = pd.DataFrame(samples,columns=['rank_by','animal','cell','band','si','w'])
    points.w /= points.groupby(['rank_by','band','animal']).w.transform('sum')
    for name,df in [('mice',mice),('tests',tests),('heat',heat),('sites',points)]:
        df.to_csv(OUT/f'B_rank_{name}.csv',index=False)
    return mice,tests,heat,points


def summarize_scores(rows, dec, traces):
    cells = pd.DataFrame(rows,columns=['rank_by','animal','cell','band','F','G','H','mean_si'])
    mice = cells.groupby(['rank_by','band','animal']).mean(numeric_only=True).reset_index()
    mice["G"] = mice.G.round(10)  # Preserve exact fractional ties at 0, 50 and 100 percent.
    mice['slope'] = mice.animal.map({m:slope(t[-20:]) for m,t in traces.items()})
    tests = []
    for (rule,band), g in mice.groupby(['rank_by','band']):
        for panel in 'FGH':
            z = g.dropna(subset=[panel])
            x,y = z[panel], z.slope.abs() if panel=='H' else z.slope
            tests.append([rule,band,panel,len(z),x.corr(y,method='spearman'),exact_rank_p(x,y)])
    tests = pd.DataFrame(tests,columns=['rank_by','band','panel','mice','rho','p'])
    tests['holm'] = tests.groupby('rank_by').p.transform(holm)
    dec = pd.DataFrame(dec,columns=['rank_by','animal','cell',*range(1,11)])
    heat = []
    for rule,g in dec.groupby('rank_by'):
        x = g.groupby('animal')[list(range(1,11))].mean()
        for width in range(10,32):
            y = pd.Series({m:slope(traces[m][-width:]) for m in x.index})
            for k in x:
                heat.append([rule,k,width,x[k].corr(y,method='spearman'),exact_rank_p(x[k],y)])
    heat = pd.DataFrame(heat,columns=['rank_by','decile','width','rho','p'])
    heat['holm'] = heat.groupby('rank_by').p.transform(holm)
    return mice, tests, heat


def stability(sites):
    """Exhaustive balanced halves and independent three-way validation."""
    cache = pd.read_pickle(OUT/'qc_hotspot_trace_cache.pkl')
    ns,_ = source()
    rng = np.random.default_rng(2026)
    rows, validation = [], []
    for key,g in sites.groupby(LEVEL):
        m,_,c,_,_ = key
        n = len(g)
        recs = [sw.trace(cache,r) for r in g.itertuples()]
        repeats = len(recs[0]['traces'])
        halves = np.array([a for a,_ in partitions(repeats)])
        extra = []
        if n>=10 and repeats>=6:
            # Two independent rank sets plus untouched SI sweeps.
            k = repeats//3
            for _ in range(120):
                perm = rng.permutation(repeats)
                extra.extend([perm<k, (perm>=k)&(perm<2*k), perm>=2*k])
        masks = np.vstack([halves,extra]) if extra else halves
        net, total, signs = [], [], []
        for rec in recs:
            y,t = rec['traces'],rec['time_ms']
            assert len(y)==repeats
            net.append(training_peaks(rec,masks,ns))
            mean = masks.astype(float) @ y[:,(t>=0)&(t<=50)] / masks.sum(1)[:,None]
            i,e = abs(mean.max(1)),abs(mean.min(1))
            total.append(i+e)
            signs.append((i-e)/(i+e))
        h = len(halves)
        assert np.array_equal(halves[::2], ~halves[1::2])
        for rule,v in [('net',net),('sum',total)]:
            w = weights(np.array(v).T)
            mat = np.einsum('fni,fnj->ij',w[:h:2],w[1:h:2])
            mat = (mat+mat.T)*5/(n*h)
            np.testing.assert_allclose(mat.sum(1),1)
            for a,b in np.ndindex(5,5):
                rows.append([m,c,rule,a+1,b+1,mat[a,b],n,h//2])
            if extra:
                score = np.array(signs).T[h+2::3]
                mid = w[h::3,:,2]*w[h+1::3,:,2]
                # Weight folds by their overlap, normalize within each cell.
                if mid.sum()>0:
                    validation.append([m,c,rule,(score*mid).sum()/mid.sum(),mid.sum()/len(mid)])
    cells = pd.DataFrame(rows,columns=['animal','cell','rank_by','first','second','prob','spots','splits'])
    check = pd.DataFrame(validation,columns=['animal','cell','rank_by','held_si','mean_overlap_sites'])
    cells.to_csv(OUT/'B_rank_stability.csv',index=False)
    check.to_csv(OUT/'B_rank_repeat_mid.csv',index=False)
    return cells,check


def scatter(ax,x,y,color):
    ax.scatter(x,y,s=27,color=color,linewidths=0,zorder=3)
    style.trend(ax,x,y,color=color)
    ax.margins(.15)


def panels(mice,tests,heat,rule,title=None):
    fig = plt.figure(figsize=(12,11.8),layout='constrained')
    grid = fig.add_gridspec(4,4,height_ratios=[1.3,1,1,1],width_ratios=[1,1,1,.76])
    h = heat[heat.rank_by==rule]
    ax = fig.add_subplot(grid[0,:])
    cmap = LinearSegmentedColormap.from_list("paper",['#8768f7','white','#009e73'],N=257)
    im = ax.imshow(h.pivot(index='decile',columns='width',values='rho'),aspect='auto',
                   extent=(9.5,31.5,10.5,.5),vmin=-1,vmax=1,cmap=cmap,interpolation='nearest')
    for r in h[h.p<.05].itertuples():
        ax.text(r.width,r.decile,'★' if r.holm<.05 else '●',color='white' if abs(r.rho)>.46 else 'black',
                ha='center',va='center',fontsize=7)
    ax.set(xticks=range(10,32),yticks=range(1,11),xlabel='Maximum final EP-only trials',
           ylabel='Strength decile (10 = strongest)',title='E    Signed contribution vs DA slope   ·   ● p < .05    ★ Holm p < .05')
    fig.colorbar(im,ax=ax,label='Spearman ρ')
    for row,(panel,label) in enumerate(zip('FGH',['Signed contribution (%)','Inhibitory hotspots (%)','Within-cell SD of peak SI']),1):
        bars = fig.add_subplot(grid[row,3])
        for j,(band,color) in enumerate(zip(BANDS,COLORS)):
            g=mice[(mice.rank_by==rule)&(mice.band==band)].dropna(subset=[panel])
            t=tests[(tests.rank_by==rule)&(tests.band==band)&(tests.panel==panel)].iloc[0]
            ax=fig.add_subplot(grid[row,j])
            y=g.slope.abs() if panel=='H' else g.slope
            scatter(ax,g[panel]*(100 if panel=='F' else 1),y,color)
            ax.set(ylim=(0,.14) if panel=='H' else (-.10,.145),xlabel=label)
            ax.set_title(f'{band}   ρ {t.rho:+.2f}   p {t.p:.3f}',fontsize=10)
            if j==0:
                ax.set_ylabel(panel+'    '+('|DA slope|' if panel=='H' else 'DA slope'))
            bars.bar(j,t.rho,color=color,width=.7)
            bars.text(j,t.rho+(.08 if t.rho>=0 else -.10),f'{t.rho:.2f}',ha='center',va='center',fontsize=9)
        bars.axhline(0,color='.4',lw=.7)
        bars.set(xticks=[0,1,2],xticklabels=['Strong','Mid','Weak'],ylim=(-1,1),ylabel='Spearman ρ',title=f'n = {len(g)} mice')
    fig.suptitle(title or 'Figure 5   ·   ranked by '+RANKS[rule],fontsize=14)
    return fig


def rank_plot(cells,check,da):
    fig,axes=plt.subplots(2,2,figsize=(9,7.6),layout='constrained')
    stats=[]
    for col,(rule,title) in enumerate(RANKS.items()):
        ax=axes[0,col]
        d=cells[cells.rank_by==rule].groupby(['animal','first','second']).prob.mean()
        mat=d.groupby(level=['first','second']).mean().unstack('first').values
        im=ax.imshow(mat,origin='lower',vmin=0,vmax=.55,cmap='Purples',aspect='auto')
        for i,j in np.ndindex(5,5):
            ax.text(j,i,f'{mat[i,j]:.1%}',ha='center',va='center',color='white' if mat[i,j]>.32 else 'black')
        ax.set(xticks=range(5),yticks=range(5),xticklabels=range(1,6),yticklabels=range(1,6),
               xlabel='First half quintile',ylabel='Other half quintile',title=title+'   ·   chance 20%')
        ax.add_patch(plt.Rectangle((1.5,1.5),1,1,fill=False,edgecolor='#009e73',lw=2))
        g=check[check.rank_by==rule].groupby('animal').held_si.mean()
        y=da.loc[g.index]
        rho,p=g.corr(y,method='spearman'),exact_rank_p(g,y)
        stats.append(dict(rank_by=rule,weak=mat[0,0],middle=mat[2,2],strong=mat[4,4],n=len(g),rho=rho,p=p))
        ax=axes[1,col]
        scatter(ax,g,y,COLORS[1])
        ax.set(xlabel='Held-out SI of twice-intermediate spots',ylabel='DA slope',
               title=f'{len(g)} mice   ·   ρ {rho:+.2f}   p {p:.3f}')
    stats=pd.DataFrame(stats)
    stats['holm']=holm(stats.p)
    stats.to_csv(OUT/'B_rank_overlap_tests.csv',index=False)
    return fig


def distribution(points,da,rule):
    """LOMO CDF prediction. Same training-only empirical reference and one DA coefficient."""
    from scipy.optimize import minimize_scalar
    grid = np.linspace(-1,1,401)
    rows,errors=[],[]
    for band in ['Strong','Intermediate']:
        subset=points[(points.rank_by==rule)&(points.band==band)]
        cdfs=[]
        for m in da.index:
            g=subset[subset.animal==m].sort_values('si')
            v,w=g.si.values,g.w.values
            np.testing.assert_allclose(w.sum(),1.)
            cdfs.append(np.r_[0,w.cumsum()][np.searchsorted(v,grid,side='right')])
            row=dict(rank_by=rule,band=band,animal=m,slope=da[m],fraction=w[v>0].sum())
            for label,mask in [('positive',v>0),('negative',v<0)]:
                row[label]=v[mask][np.searchsorted(w[mask].cumsum(),w[mask].sum()/2)] if mask.any() else np.nan
            rows.append(row)
        cdfs=np.array(cdfs)
        for t,m in enumerate(da.index):
            keep=np.arange(len(da))!=t
            base=cdfs[keep].mean(axis=0)
            neg=base[len(grid)//2]
            assert 0 < neg < 1
            left=np.minimum(base/neg,1)
            right=np.maximum((base-neg)/(1-neg),0)
            z=(da.values-da.values[keep].mean())/.1
            def predict(model,b):
                if model=='Shift':
                    arg=grid-b*z[:,None]
                    pred=np.interp(arg,grid,base,left=0,right=1)
                    pred[:,-1]=1
                    return pred
                pos=expit(logit(1-neg)+b*z[:,None])
                return (1-pos)*left+pos*right
            for model in ['Baseline','Shift','Mixture']:
                if model=='Baseline':
                    b,fit=0,base
                else:
                    def loss(b):
                        return np.abs(predict(model,b)[keep,:-1]-cdfs[keep,:-1]).mean()
                    limit=1.5 if model=='Shift' else 10
                    coarse=np.linspace(-limit,limit,81)
                    best=coarse[np.argmin([loss(v) for v in coarse])]
                    step=limit/40
                    b=minimize_scalar(loss,bounds=(max(-limit,best-step),min(limit,best+step)),method='bounded').x
                    fit=predict(model,b)[t]
                errors.append(dict(rank_by=rule,band=band,animal=m,model=model,beta=b,
                                   W1=np.abs(fit[:-1]-cdfs[t,:-1]).sum()*(grid[1]-grid[0])))
    return pd.DataFrame(rows),pd.DataFrame(errors)


def distribution_plot(points,da,rule):
    d,errors=distribution(points,da,rule)
    fig,axs=plt.subplots(2,4,figsize=(13,6.4),layout='constrained')
    tests=[]
    for i,(band,color) in enumerate(zip(['Strong','Intermediate'],COLORS)):
        for j,(k,label) in enumerate([('fraction','Positive SI (%)'),('positive','Median positive SI'),('negative','Median negative SI')]):
            g=d[d.band==band].dropna(subset=[k])
            x,y=g[k].round(12),g.slope
            rho,p=x.corr(y,method='spearman'),exact_rank_p(x,y)
            tests.append(dict(rank_by=rule,band=band,metric=k,n=len(g),rho=rho,p=p))
            ax=axs[i,j]
            scatter(ax,x*(100 if j==0 else 1),y,color)
            ax.set(xlabel=label,ylim=(-.1,.15))
            ax.set_title(f'n={len(g)}   ρ {rho:+.2f}   p {p:.3f}',fontsize=10)
            if j==0:
                ax.set_ylabel(band+'   ·   DA slope')
        ax=axs[i,3]
        w=errors[errors.band==band].pivot(index='animal',columns='model',values='W1')[['Baseline','Shift','Mixture']]
        ax.plot(range(3),w.T,color='.7',lw=.8,marker='o',ms=3)
        ax.plot(range(3),w.mean(),color=color,lw=2,marker='D')
        ax.set(xticks=range(3),xticklabels=w.columns,ylabel='Held-out W₁ (SI)',title='Lower error is better')
    fig.suptitle('Ranked by '+RANKS[rule]+'   ·   gray = held-out mouse, diamonds = mean')
    tests=pd.DataFrame(tests)
    tests['holm']=holm(tests.p)
    for tag,df in [('signs',d),('models',errors),('sign_tests',tests)]:
        df.to_csv(OUT/f'B_rank_{rule}_{tag}.csv',index=False)
    return fig
