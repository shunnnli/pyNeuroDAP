"""Mouse-level diagnostics of composition, current magnitude, spatial domains and visibility."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist
import switch_stats as ss
from scatter_style import trend, highlight
from analysis import OUT
from sites import CELL,LEVEL
from organization import BANDS
from hotspot_dynamics import holm
from redistribution import rank_weights

TEAL,ORANGE,PURPLE,GRAY='#00796e','#bf5729','#7053ab','#81909b'
SEED=666367

def mouse_average(z,cols):
    return z.groupby(CELL)[cols].mean().groupby(level='animal').mean()

def scatter(ax,d,x,y,c=TEAL,*,adjusted=None):
    v=d[[x,y]].replace([np.inf,-np.inf],np.nan).dropna()
    ax.scatter(v[x],v[y],s=34,c=c,alpha=.9,edgecolor='white',lw=.5,zorder=3)
    trend(ax,v[x],v[y],c)
    test=ss.infer(d,x,y)
    highlight(ax,test['p'],adjusted)
    annotate_test(ax,test)
    if v[x].min()<0<v[x].max():ax.axvline(0,c=GRAY,lw=.7,ls=':',zorder=0)
    return test['p']


def highlight_family(results):
    """Apply the same correction as the exported family of scatter tests."""
    valid=[(ax,p) for ax,p in results if np.isfinite(p)]
    if valid:
        for (ax,p),adj in zip(valid,holm([p for _,p in valid])):
            highlight(ax,p,adj)


def composition(z,da):
    """Full map uses all repeats. Rank and measure on disjoint halves in each band."""
    rows=[]
    for key,g in z.groupby(CELL):
        for half in [0,1]:
            rank=rank_weights(g[f'q{half}'].values,np.zeros(len(g),int))
            for name,col in zip(BANDS.values(),[None,4,2,0]):
                if col is None:
                    if half:continue
                    q=g.q.values;si=g.peak_SI.values;w=np.ones(len(g))
                else:
                    q=g[f'q{1-half}'].values
                    i,e=g[f'out{1-half}'].values,g[f'in{1-half}'].values
                    si=(i-e)/(i+e);w=rank[:,col]
                count=w@np.sign(q)/w.sum()
                balance=(w@q)/(w@abs(q))
                rows.append([*key,name,(count+1)/2,count,balance-count,balance,w@si/w.sum()])
    cell=pd.DataFrame(rows,columns=CELL+['band','positive','count_term','weight_term','balance','SI'])
    m=cell.groupby(CELL+['band']).mean().groupby(level=['animal','band']).mean().reset_index()
    np.testing.assert_allclose(m.balance,m.count_term+m.weight_term)
    m=m.merge(da[['animal','slope','level','original']],how='left')
    m.to_csv(OUT/'C_composition.csv',index=False)
    rows=[]
    for name,g in m.dropna().groupby('band'):
        keep=g.animal!='SL456'
        for k in ['slope','level','original']:
            for y in ['positive','count_term','weight_term','balance','SI']:
                x,a=g[k].values,g[y].values
                rows.append(dict(band=name,predictor=k,outcome=y,**ss.infer(g,k,y),
                                 beta=np.polyfit(x,a,1)[0],omit_SL456=np.polyfit(x[keep],a[keep],1)[0]))
    tests=pd.DataFrame(rows)
    for k,g in tests[tests.outcome!='count_term'].groupby('predictor'):
        tests.loc[g.index,'holm']=holm(g.p)
    tests.to_csv(OUT/'C_correlations.csv',index=False)
    return m,tests

def matrix(m,x,tests):
    fig,axes=plt.subplots(4,4,figsize=(14,10),layout='constrained')
    for row,band in zip(axes,BANDS.values()):
        d=m.query('band==@band')
        for ax,y,title in zip(row,['positive','weight_term','balance','SI'],['Positive fraction','Weighting W','Balance B','Mean peak SI']):
            adj=tests.query('band==@band and predictor==@x and outcome==@y').holm.iloc[0]
            horizontal,vertical=(y,x) if x=='slope' else (x,y)
            scatter(ax,d,horizontal,vertical,adjusted=adj)
            if band=='All sites':ax.set_title(title)
            if band=='Weak':ax.set_xlabel(title if x=='slope' else 'DA amplitude')
            if adj<.05:
                ax.text(.9,.93,'*',transform=ax.transAxes)
        row[0].set_ylabel(band + (' · DA slope / trial' if x=='slope' else ''),weight='bold')
    return fig

def coefficients(t):
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,x,title in zip(axs,['slope','original','level'],['Raw terminal slope','15–40 slope','Amplitude']):
        for j,(v,c) in enumerate(zip(['count_term','weight_term','balance'],[TEAL,ORANGE,PURPLE])):
            d=t.query('predictor==@x and outcome==@v').set_index('band').loc[list(BANDS.values())]
            y=np.arange(4)+(j-1)*.24
            ax.barh(y,d.beta,height=.21,color=c,label=['Count','Weight','Net'][j])
            ax.scatter(d.omit_SL456,y,color='k',s=13)
        ax.set(yticks=range(4),yticklabels=BANDS.values(),title=title,xlabel='Change per predictor unit')
        ax.axvline(0,c=GRAY,lw=.7);ax.invert_yaxis()
    axs[0].legend(ncol=3,loc='lower left',bbox_to_anchor=(0,1.1))
    return fig

def transitions(z,da):
    # Define high S without consulting DA, using the median of control-cell medians.
    threshold=z.query("trajectory=='random'").groupby(CELL).total_peak.median().groupby(level=0).median().median()
    v=z.copy()
    v['high']=v.total_peak>=threshold
    # Repeat halves exist only for sites with two or more retained sweeps. Others stay missing.
    split=v.out0.notna()&v.out1.notna()
    v['stable_sign']=((v.out0-v.in0)*(v.out1-v.in1)>0).astype(float).where(split)
    v['repeated']=True
    for j in [0,1]:
        a,b=v[f'out{j}'],v[f'in{j}']
        v['repeated'] &= ((a-b).abs()<=.2*(a+b)) & (a+b>=threshold)
    v['repeated']=v.repeated.astype(float).where(split)
    for t in [1,2,3]:v[f'near{t}']=(v.peak_SI.abs()<=t/10)&v.high
    v['positive_tail']=v.peak_SI>.7
    v['negative_tail']=v.peak_SI<-.7
    a=mouse_average(v,['near1','near2','near3','high','repeated','stable_sign','positive_tail','negative_tail'])
    a['variance']=v.groupby(CELL).peak_SI.var(ddof=0).groupby(level=0).mean()
    a=a.reset_index().merge(da[['animal','slope','level','n']],how='left')
    a['absolute']=a.slope.abs()
    a['opposed']=(a.slope*a.level<0).astype(float).where(a.slope.notna())
    a['cutoff']=threshold
    a.to_csv(OUT/'C_transition.csv',index=False)
    fig,axs=plt.subplots(1,4,figsize=(14,3.7),sharey=True,layout='constrained')
    for ax,key,label in zip(axs,['random','down','stable','up'],['Random','Lower slope','Middle slope','Upper slope']):
        g=v[v.trajectory==key]
        ax.scatter(g.total_peak,g.peak_SI,s=7,color=GRAY,alpha=.4)
        ax.set_xscale('log')
        h=g[g.near2]
        ax.scatter(h.total_peak,h.peak_SI,s=13,c=TEAL)
        ax.axvline(threshold,c=ORANGE,ls='--',lw=1)
        ax.axhspan(-.2,.2,color=TEAL,alpha=.09)
        ax.set(xscale='log',xlabel='I + E (pA)',title=label,xlim=(v.total_peak.min()*.8,v.total_peak.max()*1.2))
    axs[0].set_ylabel('Peak SI')
    return fig,a

def timecourse(a):
    f,axes=plt.subplots(2,5,figsize=(15,5.4),layout='constrained')
    family=[]
    for row,y,label in zip(axes,['near2','repeated'],['Full repeats','Both halves']):
        for ax,x,title in zip(row,['slope','absolute','level','n','opposed'],['DA slope','|DA slope|','DA amplitude','EP-only trials','Slope vs amplitude']):
            if x in ('slope','absolute'):
                family.append((ax,scatter(ax,a,y,x)))
                ax.set(xlabel=label+' · fraction',ylabel=title,xlim=(-.012,None))
                continue
            if x=='opposed':
                for k,g in a.groupby(x):
                    ax.scatter(np.linspace(k-.075,k+.075,len(g)),g[y],color=TEAL)
                    ax.hlines(g[y].mean(),k-.2,k+.2,color='k')
                ax.set(xticks=[0,1],xticklabels=['Same','Opposite'])
            else:family.append((ax,scatter(ax,a,x,y)))
            ax.set_xlabel(title);ax.set_ylim(bottom=-.012)
        row[2].set_ylabel(label+' · fraction')
    highlight_family(family)
    return f

def spatial(z,da,draws=999):
    """Preserve locations and sign counts in each map, then average maps within cell."""
    rng=np.random.default_rng(SEED);records=[];neighbors=[];local=[]
    for key,g in z.groupby(LEVEL):
        if len(g)<4:continue
        xy=np.array([((g[f'spot_{k}1_px']+g[f'spot_{k}2_px'])/2)/(g[f'spot_{k}2_px']-g[f'spot_{k}1_px']+1).median() for k in ['x','y']]).T
        dist=pdist(xy);i,j=np.triu_indices(len(g),1)
        signs=np.sign(g.q.values)
        expected=np.mean(signs[i]==signs[j])
        # Tile ranges are disjoint. Count one unordered pair once.
        bins=np.digitize(dist,[1.51,3.01,6.01])
        for k in range(4):
            sel=np.flatnonzero(bins==k)
            if not len(sel):continue
            left,right=i[sel],j[sel]
            observed=np.mean(signs[left]==signs[right])
            null=[]
            for start in range(0,draws,32):
                shuffled=signs[rng.random((min(32,draws-start),len(g))).argsort(axis=1)]
                null.extend((shuffled[:,left]==shuffled[:,right]).mean(1))
            p=(1+sum(abs(np.array(null)-expected)>=abs(observed-expected)-1e-10))/(draws+1)
            records.append([*key,k,len(sel),observed-expected,p,observed,expected])
            if k==0:
                local.append([*key,len(sel),observed,expected,*null])
        from scipy.spatial.distance import squareform
        mat=squareform(dist);np.fill_diagonal(mat,np.inf)
        for h in [0]:
            # Rank by I + E and score on the same retained sweeps.
            rank=rank_weights(g.total_peak.values,np.zeros(len(g),int)).argmax(1)
            q=g.q.values
            si=g.peak_SI
            strong=rank==4
            if not strong.any():continue
            nearest=np.argmin(mat[:,strong],axis=1)
            agree=np.sign(q)==np.sign(q[strong])[nearest]
            for k in [0,2]:
                if (rank==k).any():neighbors.append([*key,k,agree[rank==k].mean()])
            near=np.abs(si.values)<=.2
            mixed=(q[np.argsort(mat,axis=1)[:,:2]]>0).sum(1)==1
            for k,sel in [(5,near),(6,~near)]:
                if sel.any():neighbors.append([*key,k,mixed[sel].mean()])
    d=pd.DataFrame(records,columns=LEVEL+['bin','pairs','excess','perm_p','observed','expected'])
    d.to_csv(OUT/'C_spatial_maps.csv',index=False)
    m=d.groupby(CELL+['bin']).excess.mean().groupby(level=['animal','bin']).mean().unstack()
    n=pd.DataFrame(neighbors,columns=LEVEL+['metric','fraction']).groupby(CELL+['metric']).fraction.mean().groupby(level=['animal','metric']).mean().unstack()
    m.columns=['d'+str(k) for k in m.columns];n.columns=['n'+str(k) for k in n.columns]
    a=m.join(n).reset_index().merge(da[['animal','slope']],how='left')
    a.to_csv(OUT/'C_spatial.csv',index=False)
    fig,axs=plt.subplots(1,5,figsize=(16,3.6),layout='constrained')
    rng=np.random.default_rng(SEED)
    ticks=[]
    for j,col in enumerate(m):
        vals=100*m[col].dropna().values
        ticks.append(['≤1.5','1.5–3','3–6','>6'][j]+f'\nn={len(vals)}')
        interval=np.quantile(rng.choice(vals,(10000,len(vals))).mean(1),[.025,.975])
        axs[0].scatter(j+rng.uniform(-.16,.16,len(vals)),vals,c=GRAY,s=14,alpha=.65)
        axs[0].errorbar(j,vals.mean(),yerr=abs(interval[:,None]-vals.mean()),fmt='D',color=TEAL,capsize=4,lw=2)
    axs[0].set(xticks=range(4),xticklabels=ticks,title='Do neighbors share a sign?')
    axs[0].set_ylabel('Observed − shuffled same-sign pairs (pp)',fontsize=9)
    lo,hi=axs[0].get_ylim();axs[0].set_ylim(lo,hi+.22*(hi-lo))
    axs[0].text(.03,.97,'dot = mouse  ·  0 = chance\ndiamond = mean and 95% interval',transform=axs[0].transAxes,va='top',fontsize=7.5,color='#4a5560')
    for ax,cols,labels,title in [(axs[3],n[['n0','n2']],['Weak','Middle'],'Nearest strong agrees'),(axs[4],n[['n5','n6']],['Near 0','Other'],'Mixed neighbors')]:
        ax.plot(cols.values.T,'o-',color=GRAY,alpha=.4,ms=3)
        ax.plot(cols.mean().values,'o-',color=TEAL,lw=2.5)
        ax.set(xticks=range(len(labels)),xticklabels=labels,title=title)
    axs[0].set_xlabel('Distance between sites (tile widths)')
    family=[]
    for ax,y,title in [(axs[1],'d0','≤1.5 widths'),(axs[2],'d1','1.5–3 widths')]:
        family.append((ax,scatter(ax,a.assign(**{y:100*a[y]}),y,'slope')))
        ax.set(title=title,ylabel='DA slope',xlabel='Excess (pp)')
    highlight_family(family)
    for ax in axs[:3]:ax.axhline(0,lw=.7,c=GRAY,ls=':')
    draws_table=pd.DataFrame(local,columns=LEVEL+['pairs','observed','expected',*range(draws)])
    cols=['observed','expected',*range(draws)]
    by_mouse=mouse_average(draws_table,cols)
    by_mouse.insert(0,'pairs',draws_table.groupby('animal').pairs.sum())
    by_mouse.to_csv(OUT/'C_local_shuffles.csv')
    return fig,a

def detection(a,da,m):
    """Losses of each polarity at each stage, set beside what fixed signs would need.

    a holds the responding sites with q set to the successes-only net peak. m is the mouse
    table from bounds(). Returns the figure, the per-mouse yields and the loss table.
    """
    keys=LEVEL+['spot_idx']
    traj=m.trajectory
    # Stage 1 · the online search. Spots with an offline response, by the polarity of their larger peak.
    search=pd.read_csv(OUT/'search_polarity.csv')
    search=search[search.animal.isin(a.animal.unique())&(search.z>.5)]
    search=search.assign(polarity=np.where(search.inhibitory>search.excitatory,1,-1),lost=1-search.detected)
    # Stage 2 · the re-test. Flagged spots in the same maps, including those not kept.
    pre=pd.read_csv(OUT/'all_hotspot_pretype_df.csv')
    pre=pre.merge(a[LEVEL].drop_duplicates(),on=LEVEL,validate='m:1').merge(a[keys+['q']],how='left',on=keys,validate='1:1')
    assert pre.q.count()==len(a)
    pre['out_rate']=(pre.q>0).astype(float)
    pre['in_rate']=(pre.q<0).astype(float)
    pre['detected']=pre.q.notna().astype(float)
    pre['polarity']=np.sign(pre.peak_amplitude_pa)
    pre['lost']=1-pre.detected
    rates=mouse_average(pre,['out_rate','in_rate','detected']).reset_index().merge(da[['animal','slope']],how='left')
    # Counts per cell do not depend on how many spots the search flagged.
    cells=a.assign(inh=a.q>0,exc=a.q<0).groupby(CELL)[['inh','exc']].sum().groupby(level='animal').mean()
    cells.columns=['inhibitory_per_cell','excitatory_per_cell']
    cells['sites_per_cell']=cells.sum(axis=1)
    rates=rates.merge(cells.reset_index(),how='left')
    rates.to_csv(OUT/'C_yield.csv',index=False)
    # Stage 3 · replay. Recorded responses at half size planted in no-stimulus stretches.
    replay=pd.read_csv(OUT/'replay.csv')
    replay=replay[replay.scale==.5].assign(polarity=replay.sign,lost=1-replay.detected.astype(float))
    slope=da.set_index('animal').slope
    rng=np.random.default_rng(SEED)
    tests=[];biases={}
    def by_mouse(d,name):
        cell=d.groupby(['animal','cell','polarity']).lost.mean().unstack()
        v=cell.groupby(level='animal').mean()
        # Bias is the excess loss of inhibitory-leaning spots. Fixed signs need it to fall as DA slope rises.
        b=(v[1]-v[-1]).rename('bias').to_frame().join(slope).dropna()
        biases[name]=b
        tests.append(dict(stage=name,unit='mouse',**ss.infer(b,'slope','bias')))
        # Cells as observations. Slopes are shuffled between mice, so cells of one mouse stay together.
        c=(cell[1]-cell[-1]).rename('bias').reset_index().dropna()
        c=c[c.animal.isin(slope.dropna().index)]
        ranks=c.bias.rank()
        stat=lambda sl:np.corrcoef(c.animal.map(sl).rank(),ranks)[0,1]
        mice=slope.dropna().loc[c.animal.unique()]
        null=np.array([stat(pd.Series(rng.permutation(mice.values),index=mice.index)) for _ in range(5000)])
        obs=stat(mice)
        tests.append(dict(stage=name,unit='cell, mice shuffled',n=len(c),rho=obs,p=(1+np.sum(abs(null)>=abs(obs)-1e-12))/(1+len(null))))
        return v.join(traj).query("trajectory in ['down','up']")
    p=m.groupby('trajectory').positive.mean()
    need=pd.DataFrame({1:[max(0,1-p['down']/p['up']),max(0,1-p['up']/p['down'])],
                       -1:[max(0,1-(1-p['down'])/(1-p['up'])),max(0,1-(1-p['up'])/(1-p['down']))]},index=['down','up'])
    stages=[('Needed by fixed signs',None),('Stage 1 · dropped by the search',by_mouse(search,'Stage 1')),
            ('Stage 2 · not kept after re-test',by_mouse(pre,'Stage 2')),('Stage 3 · planted response missed',by_mouse(replay,'Stage 3'))]
    within=[]
    f,grid=plt.subplots(2,4,figsize=(16,8.4),layout='constrained')
    axs=grid[0]
    for ax in axs[1:]:ax.sharey(axs[0])
    rows=[]
    for ax,(title,v) in zip(axs,stages):
        for i,g in enumerate(['down','up']):
            for sign,color,dx in [(1,TEAL,-.18),(-1,ORANGE,.18)]:
                if v is None:height=need.loc[g,sign];pts=[]
                else:
                    pts=v.loc[v.trajectory==g,sign].dropna().values;height=pts.mean()
                ax.bar(i+dx,100*height,width=.34,color=color,alpha=.8 if v is None else .45,
                       label=('Inhibitory dominant' if sign==1 else 'Excitatory dominant') if i==0 else None)
                ax.scatter(np.full(len(pts),i+dx),100*np.asarray(pts),color=color,s=22,zorder=3,edgecolor='white',lw=.5)
                ax.text(i+dx,100*height+2,f'{100*height:.0f}',ha='center',fontsize=8.5)
                rows.append((title,g,'inhibitory' if sign==1 else 'excitatory',height,len(pts)))
        ax.set(xticks=[0,1],xticklabels=['Low-slope\nmice','High-slope\nmice'],title=title,ylim=(0,142))
        ax.set_yticks(range(0,101,20))
        if v is not None:
            from itertools import product
            from scipy.stats import ttest_rel
            for i,g in enumerate(['down','up']):
                # Within one group: inhibitory against excitatory loss, paired by mouse.
                pair=v.loc[v.trajectory==g,[1,-1]].dropna()
                diff=(pair[1]-pair[-1]).values
                flips=np.array([np.dot(sg,diff) for sg in product([1,-1],repeat=len(diff))])
                exact=np.mean(abs(flips)>=abs(diff.sum())-1e-12)
                within.append(dict(stage=title[:7],group=g,mice=len(diff),difference=diff.mean(),exact_p=exact,
                                   paired_t_p=ttest_rel(pair[1],pair[-1]).pvalue if len(diff)>1 else np.nan))
                top=100*pair.values.max()+7
                ax.plot([i-.18,i-.18,i+.18,i+.18],[top-2,top,top,top-2],color='k',lw=.9)
                ax.text(i,top+1,f'p = {exact:.2f}'.replace('0.','.'),ha='center',va='bottom',fontsize=8.5)
            # One bracket across both groups: does the polarity bias change with DA slope?
            t=next(k for k in tests if k['stage']==title[:7] and k['unit']=='mouse')
            highlight(ax,t['p'])
            ax.plot([-.18,-.18,1.18,1.18],[124,128,128,124],color='k',lw=1)
            ax.text(.5,129.5,f"bias vs DA slope:  ρ = {t['rho']:+.2f},  p = {t['p']:.3f}".replace('0.','.'),ha='center',va='bottom',fontsize=9,
                    fontweight='bold' if t['p']<.05 else 'normal')
    axs[0].set_ylabel('Sites of that polarity lost (%)')
    axs[0].legend(frameon=False,fontsize=8,loc='upper center')
    axs[0].text(.5,.62,'bar = mean of mice\ndot = one mouse',transform=axs[0].transAxes,ha='center',va='top',fontsize=8,color='#4a5560')
    ax=grid[1,0];ax.axis('off')
    ax.text(0,.9,'Test, all ten DA mice',fontsize=11,fontweight='bold',va='top')
    ax.text(0,.8,'Small brackets, top row: inhibitory against\nexcitatory loss within one group, paired\nby mouse, exact sign-flip p (three mice).\n\nWide bracket and these plots:\nbias = inhibitory lost − excitatory lost,\none value per mouse.\n\nFixed signs need the bias to fall\nas DA slope rises: low-slope mice\nlose inhibitory sites, high-slope\nmice lose excitatory ones.\n\nρ and exact p are across mice.',
            fontsize=9.5,va='top',color='#333d47')
    for ax,name in zip(grid[1,1:],['Stage 1','Stage 2','Stage 3']):
        b=biases[name].reset_index()
        b['bias']*=100
        ax.axhline(0,color='k',lw=.6,ls=':')
        scatter(ax,b,'bias','slope')
        ax.set(ylabel='DA slope',xlabel='Bias: inhibitory − excitatory lost (points)',title=name+' · bias against DA slope')
        ax.locator_params(axis='x',nbins=5)
    losses=pd.DataFrame(rows,columns=['stage','group','polarity','lost','mice'])
    losses.to_csv(OUT/'C_detection_losses.csv',index=False)
    tests=pd.DataFrame(tests)[['stage','unit','n','rho','lo','hi','p']]
    tests.to_csv(OUT/'C_detection_tests.csv',index=False)
    within=pd.DataFrame(within)
    within.to_csv(OUT/'C_detection_within.csv',index=False)
    return f,rates,losses,tests,within


def site_balance(rates):
    """Does the gain in inhibitory-dominant sites come with a matching loss of excitatory-dominant ones?

    Pure switching trades one for the other, so the total stays flat and the two yields are
    negatively related across mice. Added sites raise the total.
    """
    from scipy.stats import theilslopes
    d=rates.dropna(subset=['slope']).sort_values('slope').reset_index(drop=True)
    f,axs=plt.subplots(1,3,figsize=(15,4.3),layout='constrained')
    ax=axs[0]
    x=np.arange(len(d))
    ax.bar(x,100*d.out_rate,color=TEAL,label='Inhibitory dominant')
    ax.bar(x,100*d.in_rate,bottom=100*d.out_rate,color=ORANGE,label='Excitatory dominant')
    ax.set(xticks=x,ylabel='Responding sites (% of re-tested spots)',title='1 · Sites per mouse, by sign')
    ax.set_xticklabels(d.animal,rotation=60,ha='right')
    ax.set_xlabel('Mice from falling to rising DA')
    ax.legend(frameon=False,fontsize=8,loc='upper left')
    ax=axs[1]
    scatter(ax,d,'out_rate','in_rate',ORANGE)
    ax.set(xlabel='Inhibitory-dominant sites (share of re-tested spots)',ylabel='Excitatory-dominant sites (share of re-tested spots)',
           title='2 · Is one gained at the cost of the other?')
    ax.text(.97,.04,'switching predicts a falling line',transform=ax.transAxes,ha='right',fontsize=8,color='#4a5560')
    ax=axs[2]
    rng=np.random.default_rng(SEED)
    def slopes(v):
        b=[theilslopes(v[k].to_numpy(copy=True),v.slope.to_numpy(copy=True))[0] for k in ['out_rate','in_rate','detected']]
        return b+[-b[1]/b[0] if b[0] else np.nan]
    est=np.array(slopes(d))
    boot=[]
    while len(boot)<4000:
        v=d.iloc[rng.integers(0,len(d),len(d))]
        if v.slope.nunique()>2:boot.append(slopes(v))
    boot=np.array(boot)
    lo,hi=np.nanquantile(boot,[.025,.975],axis=0)
    names=['Inhibitory\ndominant','Excitatory\ndominant','All sites']
    for k,c in enumerate([TEAL,ORANGE,'#172637']):
        ax.plot([k,k],[lo[k],hi[k]],color=c,lw=2.5)
        ax.scatter(k,est[k],color=c,s=60,zorder=3)
    ax.plot([1.7,2.3],[0,0],color='k',lw=1.5,ls='--')
    ax.text(2.32,0,' pure switching',va='center',fontsize=8)
    ax.axhline(0,color='k',lw=.6,ls=':')
    ax.set(xticks=range(3),xticklabels=names,xlim=(-.5,3.1),ylabel='Change in site share per unit DA slope',title='3 · How each count changes with DA slope')
    ax.text(.03,.04,'dot = robust slope across mice\nbar = 95% mouse-bootstrap interval',transform=ax.transAxes,fontsize=8,color='#4a5560')
    table=pd.DataFrame({'estimate':est,'lo':lo,'hi':hi},index=['inhibitory_slope','excitatory_slope','total_slope','share_offset_by_excitatory_loss'])
    tests=pd.DataFrame([dict(y=y,**ss.infer(d.dropna(subset=[y]),'slope',y)) for y in ['out_rate','in_rate','detected','inhibitory_per_cell','excitatory_per_cell','sites_per_cell']]
                       +[dict(y='in_rate vs out_rate',**ss.infer(d,'out_rate','in_rate'))])
    table.to_csv(OUT/'C_site_balance.csv')
    return f,table,tests[['y','n','rho','lo','hi','p']]


def validation(z,da):
    """Binomial counts per cell, beta overdispersion within cell, normal mouse intercept."""
    from scipy.special import expit,betaln,logsumexp,gammaln
    from scipy.optimize import minimize
    nodes,weights=np.polynomial.hermite.hermgauss(32)
    weights=np.log(weights/np.sqrt(np.pi))
    c=z.assign(pos=(z.q>0).astype(int)).groupby(CELL).pos.agg(['sum','size']).reset_index().merge(da[['animal','slope','level']])
    ids=c.animal.unique()
    rows=[]
    for key,cols in [('Shared',[]),('Slope',['slope']),('Amplitude',['level']),('Both',['slope','level'])]:
        for held in ids:
            train=c.animal!=held
            dataset=c.loc[train].drop_duplicates('animal')[cols]
            X=((c[cols]-dataset.mean())/dataset.std()).to_numpy()
            idx=pd.get_dummies(c.animal,dtype=float)
            train_mouse=idx.columns!=held
            k=c['sum'].values[:,None];n=c['size'].values[:,None]
            offset=gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)
            def likelihood(theta):
                logits=(theta[0]+X@theta[1:-2])[:,None]+np.exp(theta[-2])*np.sqrt(2)*nodes
                p=expit(logits).clip(1e-8,1-1e-8)
                t=np.exp(theta[-1])
                a,b=t*p,t*(1-p)
                ll=offset+betaln(k+a,n-k+b)-betaln(a,b)
                return logsumexp(idx.values.T@ll+weights,axis=1)
            def objective(theta):
                return -likelihood(theta)[train_mouse].sum()+.5*((theta[0]/2)**2+(theta[1:-2]**2).sum()+theta[-2]**2+(theta[-1]-2)**2)
            result=minimize(objective,np.r_[np.zeros(2+len(cols)),2.],method='L-BFGS-B',bounds=[(-6,6)]*(1+len(cols))+[(-4,2),(-3,7)])
            if not result.success:raise RuntimeError(result.message)
            theta=result.x
            eta=theta[0]+X[~train][0]@theta[1:-2]
            pred=expit(eta+np.exp(theta[-2])*np.sqrt(2)*nodes)@np.exp(weights)
            observed=(k[~train]/n[~train]).mean()
            rows.append([held,key,likelihood(theta)[~train_mouse][0],pred,observed])
    forecasts=pd.DataFrame(rows,columns=['animal','model','ll','predicted','observed'])
    forecasts.to_csv(OUT/'C_forecasts.csv',index=False)
    scores=forecasts.pivot(index='animal',columns='model',values='ll')
    gain=scores.sub(scores.Shared,axis=0)[['Slope','Amplitude','Both']]
    gain.to_csv(OUT/'C_validation.csv')
    f,axs=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for ax,v,title in zip(axs,[gain.sum(),gain.drop('SL456').sum()],['All held-out scores','Omit SL456 score only']):
        bars=ax.bar(v.index,v,color=[TEAL,ORANGE,PURPLE])
        ax.bar_label(bars,fmt='%+.2f',padding=3);ax.axhline(0,c='black',lw=.7)
        ax.margins(y=.23);ax.set(title=title,ylabel='Log score gain vs shared')
    return f,gain

def within_sign(z,da):
    a=z.assign(positive=z.q>0,abs_q=abs(z.q),abs_charge=abs(z.synaptic_charge_pc),absolute_contribution=abs(z.peak_contribution))
    c=a.groupby(CELL+['positive'])[['abs_q','abs_charge','absolute_contribution']].mean()
    d=c.groupby(level=['animal','positive']).mean().reset_index().merge(da[['animal','slope']])
    d.to_csv(OUT/'C_within_sign.csv',index=False)
    f,axes=plt.subplots(2,3,figsize=(12.4,7.2),layout='constrained')
    family=[]
    for row,key,label in zip(axes.T,['abs_q','abs_charge','absolute_contribution'],['|Net peak| (pA)','|Net charge| (pC)','|Contribution|']):
        for ax,(flag,g) in zip(row,d.groupby('positive')):
            family.append((ax,scatter(ax,g,key,'slope',TEAL if flag else ORANGE)))
            ax.set(title=('Positive' if flag else 'Negative')+f' sites · {len(g)} mice',ylabel='DA slope',xlabel=label)
    highlight_family(family)
    return f,d

def sensitivity_panel(tr):
    family=[]
    f,axes=plt.subplots(2,3,figsize=(12,6),layout='constrained')
    for ax,y,title in zip(axes.flat,['near1','near2','near3','positive_tail','negative_tail','variance'],
                           ['|SI| ≤ 0.1','|SI| ≤ 0.2','|SI| ≤ 0.3','SI > 0.7','SI < −0.7','SI variance']):
        x='absolute' if y.startswith('near') else 'slope'
        p=scatter(ax,tr,y,x)
        if y!='near2':family.append((ax,p))  # near2 belongs to H2 timing
        ax.set(title=title,ylabel='|DA slope|' if x=='absolute' else 'DA slope',
               xlabel='High-current fraction near zero' if x=='absolute' else ('Variance' if y=='variance' else 'Fraction'))
    highlight_family(family)
    return f

def visibility_example(v):
    """Show how one shared pool of sites could give both groups' sign counts with no switching.

    The pool holds as many sites of each sign as the group that shows the most of them. Each
    group then sees all of one sign and only part of the other.
    """
    p=v.groupby('trajectory').positive.mean().loc[['down','up']]
    seen=np.array([p,1-p]).T
    pool=seen.max(axis=0)
    np.testing.assert_allclose(seen/pool*pool,seen)
    names=['Inhibitory\ndominant','Excitatory\ndominant']
    fig,axes=plt.subplots(1,2,figsize=(10,3.9),layout='constrained',sharey=True)
    for ax,y,title in zip(axes,seen,['Low-slope mice','High-slope mice']):
        ax.bar(names,100*pool,color='#dde4eb',label='In the shared pool, not seen')
        bars=ax.bar(names,100*y,color=[TEAL,ORANGE],label='Seen in this group')
        for k,(a,b) in enumerate(zip(y,pool)):
            ax.text(k,100*a/2,f'{100*a:.0f}% of\nobserved sites',ha='center',va='center',color='white',fontsize=8.5)
            if b-a>1e-9:ax.text(k,100*(a+b)/2,f'{100*(1-a/b):.0f}% of this\nsign missed',ha='center',va='center',color='#4a5560',fontsize=8.5)
        ax.set_title(title)
    axes[0].set_ylabel('Sites, relative to those observed in a group (%)')
    axes[1].legend(frameon=False,fontsize=8,loc='upper right')
    fig.suptitle('What fixed signs would need: each group misses part of one polarity',fontsize=11)
    return fig

def spatial_example(z):
    """Pick by count before examining spatial patterns."""
    key,g=max(z[z.trajectory!='random'].groupby(LEVEL),key=lambda pair:len(pair[1]))
    xy=np.array([((g[f'spot_{k}1_px']+g[f'spot_{k}2_px'])/2)/(g[f'spot_{k}2_px']-g[f'spot_{k}1_px']+1).median() for k in ['x','y']]).T
    rng=np.random.default_rng(SEED)
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    sign=g.q.values>0
    for ax,s,title in zip(axs[:2],[sign,rng.permutation(sign)],['Observed','Shuffled polarity']):
        for mask,c,marker in [(s,TEAL,'o'),(~s,ORANGE,'^')]:
            ax.scatter(*xy[mask].T,c=c,s=12,marker=marker,lw=0)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.set(xlabel='Horizontal tiles',ylabel='Vertical tiles',title=title)
    i,j=np.triu_indices(len(g),1)
    use=pdist(xy)<=1.51
    def score(a):return (a[i[use]]==a[j[use]]).mean()
    null=[score(rng.permutation(sign)) for _ in range(999)]
    axs[2].hist(null,bins=18,color=GRAY,alpha=.6)
    axs[2].axvline(score(sign),c=TEAL,lw=2)
    axs[2].set(xlabel='Like-signed pairs ≤1.5 tiles',ylabel='Shuffles',title='Local agreement')
    fig.suptitle(f'{key[0]}    ·    cell {key[2]}    ·    depth {key[-1]}    ·    {len(g)} sites')
    print('Observed and mean shuffled agreement',score(sign),np.mean(null))
    return fig

def quality_yield(z):
    keys=LEVEL+['spot_idx']
    base=pd.read_csv(OUT/'all_hotspot_pretype_df.csv')
    base=base.merge(z[LEVEL].drop_duplicates(),on=LEVEL).merge(z[keys+['q']],on=keys,how='left',validate='1:1')
    q=pd.read_pickle(OUT/'sweep_qc_df.pkl').rename(columns={'depth':'final_depth'})
    # Context only. Median computed readouts over all sweeps, including excluded ones.
    context=q.groupby(LEVEL)[['Rs','Ibaseline_std']].median().reset_index()
    base['passed']=base.q.notna().astype(float)
    a=base.groupby(LEVEL).agg(rate=('passed','mean'),n=('n_sweeps','median')).reset_index().merge(context,on=LEVEL,how='left')
    a.to_csv(OUT/'C_quality_yield.csv',index=False)
    means=mouse_average(a,['final_depth','n','Rs','Ibaseline_std','rate'])
    fig,axs=plt.subplots(1,4,figsize=(13,3.2),layout='constrained')
    family=[]
    for ax,col,label in zip(axs,['final_depth','n','Rs','Ibaseline_std'],['Search depth','Repeats kept','Median computed Rs (MΩ)','Baseline SD (pA)']):
        ax.scatter(a[col],a.rate,c=GRAY,s=17,alpha=.32)
        family.append((ax,scatter(ax,means,col,'rate')))
        ax.set(xlabel=label,ylim=(-.02,1.22))
    highlight_family(family)
    axs[0].set_ylabel('Retained fraction')
    return fig,means


def annotate_test(ax, test):
    lo,hi=ax.get_ylim()
    ax.set_ylim(lo,hi+.18*(hi-lo))
    ax.text(.035,.97,ss.label(test),transform=ax.transAxes,va='top',fontsize=9,
            fontweight='bold' if test['p']<.05 else 'normal',color='#20354c')


def polarization(z,da):
    m,checks=ss.polarization_data(z,da,CELL)
    f,axes=plt.subplots(1,5,figsize=(15,3.6),layout='constrained')
    family=[]
    for ax,(k,label) in zip(axes,ss.POLAR.items()):
        family.append((ax,scatter(ax,m,k,'absolute')))
        ax.set(title=label,ylabel='|DA slope|')
        if k=='sd':
            for mouse in ['SL454','SL456']:
                r=m.loc[mouse]
                ax.annotate(mouse,(r[k],r.absolute),xytext=(7,-3) if mouse=='SL454' else (-28,8),textcoords='offset points',fontsize=8)
    highlight_family(family)
    return f,m,checks


def dispersion_plot(checks):
    f,ax=plt.subplots(figsize=(9,3.3),layout='constrained')
    ax.axvline(0,ls=':',c=GRAY)
    for i,row in checks.iterrows():
        color=ORANGE if i==len(checks)-1 else TEAL
        ax.plot([row.lo,row.hi],[i,i],lw=2,c=color)
        ax.scatter(row.rho,i,c=color,s=43)
        ax.text(1.05,i,ss.label(row),va='center',fontsize=9)
    ax.set(yticks=checks.index,yticklabels=[f'{r.check}  (n={r.n})' for r in checks.itertuples()],
           xlim=(-1.05,1.85),xticks=[-1,-.5,0,.5,1],xlabel='Spearman ρ with |DA slope|  ·  mouse bootstrap 95% interval')
    ax.invert_yaxis()
    return f


def local_summary(by_mouse,min_pairs=5):
    """Combine independent within-map permutations by draw before forming a mouse mean.

    Mice with fewer than min_pairs close pairs are drawn in gray and left out of the test.
    One pair can only agree or disagree, which makes that mouse's shuffles jump by 100 points.
    """
    by_mouse=by_mouse.copy()
    pairs=by_mouse.pop('pairs')
    sparse=by_mouse.index[pairs<min_pairs]
    everyone=by_mouse.sort_values('expected')
    m=everyone.drop(index=sparse)
    null=m.drop(columns=['observed','expected']).to_numpy()
    observed=m.observed.to_numpy()
    expected=m.expected.to_numpy()
    def pvalue(x,mu,sims):
        return (1+(np.abs(sims-mu)>=abs(x-mu)-1e-10).sum())/(len(sims)+1)
    p=pvalue(observed.mean(),expected.mean(),null.mean(0))
    excess=100*(observed-expected)
    boot=np.random.default_rng(SEED).choice(excess,(10000,len(m))).mean(1)
    ci=np.quantile(boot,[.025,.975])
    lo,hi=np.quantile(null,[.025,.975],axis=1)
    out=m[['observed','expected']].assign(null_low=lo,null_high=hi,excess_pp=excess,
        p=[pvalue(x,mu,v) for x,mu,v in zip(observed,expected,null)])
    out.to_csv(OUT/'C_local_summary.csv')
    f,(ax,b)=plt.subplots(1,2,figsize=(12,5.2),layout='constrained',width_ratios=[1.4,1])
    idx=np.arange(len(m))
    ax.hlines(idx,100*lo,100*hi,color='#c5cfd6',lw=5,label='95% of shuffles')
    ax.scatter(100*expected,idx,marker='|',color='black',s=100,label='Expected by chance')
    ax.scatter(100*observed,idx,color=TEAL,s=28,label='Observed',zorder=4)
    extra=everyone.loc[sparse]
    rows=len(m)+np.arange(len(extra))
    ax.scatter(100*extra.observed,rows,color=GRAY,s=28,zorder=4)
    ax.scatter(100*extra.expected,rows,marker='|',color=GRAY,s=100)
    names=[f'{k}  ({int(pairs[k])} pairs)' for k in m.index]+[f'{k}  ({int(pairs[k])}, not tested)' for k in extra.index]
    ax.set(yticks=np.r_[idx,rows],yticklabels=names,xlabel='Like-signed pairs within 1.5 tiles (%)',xlim=(-2,102))
    ax.legend(loc='lower left',bbox_to_anchor=(0,1),ncol=3,frameon=False)
    highlight(b,p)
    b.hist(100*(null.mean(0)-expected.mean()),bins=25,color=GRAY,alpha=.7)
    b.axvline(excess.mean(),c=TEAL,lw=2,label=f'Observed {excess.mean():+.1f} pp')
    b.legend(frameon=False)
    b.set(title=f'{len(m)} mice with ≥{min_pairs} pairs  ·  shuffle p = {p:.3f}',xlabel='Mean excess agreement across mice (pp)\nobserved minus chance',ylabel='Shuffles')
    print(f'{len(m)} mice. Observed {observed.mean():.1%}, expected {expected.mean():.1%}. '
          f'Mouse bootstrap 95% interval for excess {ci[0]:+.1f} to {ci[1]:+.1f} pp.')
    return f,out


def prediction_plot(forecasts,da):
    order=da.sort_values('slope').animal
    pred=forecasts.pivot(index='animal',columns='model',values='predicted').loc[order]
    obs=forecasts.groupby('animal')['observed'].first().loc[order]
    ll=forecasts.pivot(index='animal',columns='model',values='ll').loc[order]
    f,(a,b)=plt.subplots(1,2,figsize=(13,4),layout='constrained')
    a.scatter(order,obs,color='black',label='Observed',s=36)
    a.scatter(order,pred.Shared,color=GRAY,label='Shared',marker='s')
    a.scatter(order,pred.Slope,color=TEAL,label='Slope',marker='D')
    a.legend(frameon=False,ncol=3,loc='lower left',bbox_to_anchor=(0,1))
    a.set(ylabel='Positive fraction',ylim=(0,1.05))
    delta=ll.Slope-ll.Shared
    b.bar(order,delta,color=np.where(delta>0,TEAL,ORANGE))
    b.axhline(0,c='black',lw=.7)
    b.set(title='Did slope improve the held-out count prediction?',ylabel='Log score gain')
    for ax in (a,b):
        ax.tick_params(axis='x',labelrotation=45)
        ax.set_xlabel('Held-out mouse  ·  falling to rising DA')
    return f


def neighbor_strength(z,radius=1.51):
    """Does a site share its sign with close neighbors, by its strength decile in the map?

    Chance for a site is the share of the other sites in its map that carry its sign.
    """
    rows=[]
    for key,g in z.groupby(LEVEL):
        n=len(g)
        if n<4:continue
        xy=np.array([((g[f'spot_{k}1_px']+g[f'spot_{k}2_px'])/2)/(g[f'spot_{k}2_px']-g[f'spot_{k}1_px']+1).median() for k in ['x','y']]).T
        near=np.linalg.norm(xy[:,None]-xy[None],axis=2)<=radius
        np.fill_diagonal(near,False)
        sign=np.sign(g.q.values)
        same=sign[:,None]==sign[None]
        count=near.sum(1)
        observed=np.divide((near&same).sum(1),count,out=np.full(n,np.nan),where=count>0)
        chance=(same.sum(1)-1)/(n-1)
        rank=np.argsort(np.argsort(g.total_peak.values,kind='stable'),kind='stable')
        decile=np.minimum(10*rank//n,9)+1
        for d,o,c in zip(decile,observed,chance):
            if np.isfinite(o):rows.append([*key,d,o,c])
    d=pd.DataFrame(rows,columns=LEVEL+['decile','observed','chance'])
    d['excess']=d.observed-d.chance
    m=d.groupby(CELL+['decile'])[['observed','chance','excess']].mean().groupby(level=['animal','decile']).mean()
    m.to_csv(OUT/'C_neighbor_strength.csv')
    wide=m.excess.unstack()
    trend=[np.corrcoef(r.dropna().index,r.dropna())[0,1] if r.notna().sum()>2 else np.nan for _,r in wide.iterrows()]
    f,(a,b)=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    x=np.arange(1,11)
    for col,color,label,style in [('observed',TEAL,'Observed','o-'),('chance',GRAY,'Chance from sign counts','s--')]:
        v=m[col].unstack().reindex(columns=x)
        a.errorbar(x,100*v.mean(),yerr=100*v.sem(),fmt=style,color=color,label=label,capsize=3)
    a.set(xticks=x,xlabel='Strength decile within the map (1 weak → 10 strong)',ylabel='Close neighbors with the same sign (%)',
          title='Same-sign neighbors by site strength')
    a.legend(frameon=False)
    v=100*wide.reindex(columns=x)
    rng=np.random.default_rng(SEED)
    for k in x:
        y=v[k].dropna()
        b.scatter(k+rng.uniform(-.15,.15,len(y)),y,color=GRAY,s=13,alpha=.6)
    b.errorbar(x,v.mean(),yerr=v.sem(),fmt='D-',color=TEAL,capsize=3)
    b.axhline(0,c=GRAY,ls=':',lw=.8)
    b.set(xticks=x,xlabel='Strength decile within the map (1 weak → 10 strong)',ylabel='Observed − chance (pp)',
          title='Excess over chance  ·  dot = mouse')
    counts=m.observed.unstack().reindex(columns=x).notna().sum()
    for k in x:b.text(k,-.2,str(counts[k]),transform=b.get_xaxis_transform(),ha='center',fontsize=8,color='#4a5560')
    b.text(.3,-.2,'mice',transform=b.get_xaxis_transform(),ha='right',fontsize=8,color='#4a5560')
    slopes=pd.Series(trend,index=wide.index).dropna()
    print(f'Mean excess: weakest three deciles {v[[1,2,3]].mean().mean():+.1f} pp, strongest three {v[[8,9,10]].mean().mean():+.1f} pp. '
          f'Within-mouse trend with decile is positive in {(slopes>0).sum()} of {len(slopes)} mice.')
    return f,m


# ---------------------------------------------------------------------------
# H5 · signs from successful sweeps only

RESPONSE_MS=(5.,40.)
CONTROL_MS=(65.,100.)


def robust_sd(v):
    return 1.4826*np.median(abs(v-np.median(v)))


def sweep_peaks(rec,smooth_ms=1.,response=None):
    """Level each sweep on its pre-stimulus median, smooth it, and take its extremes.

    Returns time, the smoothed sweeps, and the inhibitory and excitatory peak of every sweep in the
    response window and in a control window of equal length with no stimulus. `response` replaces the
    response window only, for callers that select sweeps on a shorter window.
    """
    t=np.asarray(rec['time_ms'],float);y=np.asarray(rec['traces'],float)
    y=y-np.nanmedian(y[:,t<0],axis=1,keepdims=True)
    width=max(1,int(round(smooth_ms/np.median(np.diff(t)))))
    y=np.apply_along_axis(lambda v:np.convolve(v,np.ones(width)/width,mode='same'),1,y)
    lo,hi=RESPONSE_MS if response is None else response
    a=y[:,(t>=lo)&(t<=hi)];b=y[:,(t>=CONTROL_MS[0])&(t<=CONTROL_MS[1])]
    return t,y,a.max(1),-a.min(1),b.max(1),-b.min(1)


def trace(cache,r):
    return cache[(str(r.animal),str(r.results_folder),int(r.cell),int(r.search_idx),int(r.final_depth),int(r.spot_order))]


def sweep_events(z,sd=None,min_success=3,*,percentile=90.,select_ms=(5.,25.),export=True):
    """Classify every sweep as a success or a failure and take each site's sign from its successes.

    The yardstick is the peak of a sweep in a window with no stimulus. Within each map, a sweep
    is an inhibitory success if its inhibitory peak in `select_ms` exceeds the `percentile`th percentile
    of the no-stimulus inhibitory peaks pooled over the map's hotspots. Excitatory successes are defined
    the same way. Passing `sd` uses the median plus that many robust standard deviations instead.
    With the percentile rule the sweeps are preprocessed by `unified.py` and a crossing that only
    continues a pre-stimulus crossing of the same cutoff does not count, as in the default site table.
    A site is responsive if it has at least min_success successes. Its sign is the sign of the net
    peak of the mean of its successful sweeps. All QC sweeps of every site in `z` are classified, and
    the no-stimulus pool covers every hotspot of the map, including those not in `z`.
    """
    keys=LEVEL+['spot_idx']
    cache=pd.read_pickle(OUT/'qc_hotspot_trace_cache.pkl')
    pool=pd.read_csv(OUT/'hotspot_metrics_df.csv')
    pool=dict(list(pool.groupby(LEVEL)))
    def cut(v):
        return np.percentile(v,percentile) if sd is None else np.median(v)+sd*robust_sd(v)
    rows=[]
    import unified as un
    def peaks(r):
        if sd is not None:
            return sweep_peaks(trace(cache,r),response=select_ms)
        t,y=un.preprocess(trace(cache,r))
        return (t,y,*un.window_peaks(t,y,select_ms or RESPONSE_MS),*un.window_peaks(t,y,CONTROL_MS))
    for key,g in z.groupby(LEVEL):
        parts=[(r,*peaks(r)) for r in g.itertuples()]
        null=[peaks(r)[4:] for r in pool[key].itertuples()]
        null_out=np.concatenate([p[0] for p in null]);null_in=np.concatenate([p[1] for p in null])
        out_cut,in_cut=cut(null_out),cut(null_in)
        for r,t,y,h,e,hn,en in parts:
            outward,inward=h>out_cut,e>in_cut
            if sd is None:
                window=select_ms or RESPONSE_MS
                outward=un.fresh_crossing(t,y,out_cut,window)[2]
                inward=un.fresh_crossing(t,-y,in_cut,window)[2]
            hit=outward|inward
            row=dict(zip(keys,[r.animal,r.results_folder,r.cell,r.search_idx,r.final_depth,r.spot_idx]))
            lo,hi=select_ms or RESPONSE_MS
            row.update(select_lo=lo,select_hi=hi,sweeps=len(y),successes=int(hit.sum()),out_cut=out_cut,in_cut=in_cut,
                       out_rate=outward.mean(),in_rate=inward.mean(),
                       null_out_rate=(hn>out_cut).mean(),null_in_rate=(en>in_cut).mean(),
                       null_successes=int(((hn>out_cut)|(en>in_cut)).sum()),
                       out_mean_peak=h[outward].mean() if outward.any() else np.nan,
                       in_mean_peak=e[inward].mean() if inward.any() else np.nan)
            if hit.any():
                w=(t>=RESPONSE_MS[0])&(t<=RESPONSE_MS[1])
                mean=y[hit].mean(0)[w]
                row['q_success']=mean.max()+mean.min()
                row['positive_sweeps']=(h[hit]>e[hit]).mean()
            rows.append(row)
    a=z.merge(pd.DataFrame(rows),on=keys,validate='1:1')
    a['rate']=a.successes/a.sweeps
    a['null_rate']=a.null_successes/a.sweeps
    a['responsive']=a.successes>=min_success
    a['null_responsive']=a.null_successes>=min_success
    a['all_positive']=(a.q>0).astype(float)
    ok=a.responsive
    a['positive']=np.where(ok,a.q_success>0,np.nan)
    # A site is mixed when at least two successes have the minority sign. One stray event of
    # the other sign is what the background event rate produces, so it does not count.
    a['minority']=np.round(np.minimum(a.positive_sweeps,1-a.positive_sweeps)*a.successes)
    a['mixed']=np.where(ok,a.minority>=2,np.nan)
    a['lower']=np.where(ok,(a.mixed==0)&(a.q_success>0),np.nan)
    a['upper']=np.where(ok,~((a.mixed==0)&(a.q_success<0)),np.nan)
    a['flipped']=np.where(ok,np.sign(a.q)!=np.sign(a.q_success),np.nan)
    if export:
        # C_success_sites.csv is the all-hotspot 2 SD reference that notebook B's detector audit reads.
        # Only the legacy call rewrites it.
        legacy=sd==2. and select_ms is None
        a.drop(columns=[c for c in a if c.startswith('Unnamed')]).to_csv(
            OUT/('C_success_sites.csv' if legacy else 'C_event_sites.csv'),index=False)
    return a


def success_overview(a):
    """How often sites respond, and how the success criterion behaves where there is no stimulus."""
    f,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    ax=axs[0]
    bins=np.linspace(-.05,1.05,12)
    ax.hist(a.rate,bins=bins,color=TEAL,alpha=.75,label='Response window')
    ax.hist(a.null_rate,bins=bins,histtype='step',color='k',lw=1.4,label='No-stimulus window')
    ax.set(xlabel='Share of a site\'s sweeps that are successes',ylabel='Sites',title='1 · How often does a site respond?')
    ax.legend(frameon=False,fontsize=8)
    ax=axs[1]
    m=mouse_average(a,['out_rate','null_out_rate','in_rate','null_in_rate'])
    for j,(k,n,c,name) in enumerate([('out_rate','null_out_rate',TEAL,'Inhibitory'),('in_rate','null_in_rate',ORANGE,'Excitatory')]):
        for v in m.itertuples():ax.plot([j-.15,j+.15],[100*getattr(v,n),100*getattr(v,k)],color=c,alpha=.45,lw=1)
        ax.scatter(np.full(len(m),j-.15),100*m[n],color='k',s=14,zorder=3)
        ax.scatter(np.full(len(m),j+.15),100*m[k],color=c,s=22,zorder=3)
    ax.set(xticks=[0,1],xticklabels=['Inhibitory events','Excitatory events'],ylabel='Sweeps with an event (%)',xlim=(-.6,1.6),
           title='2 · Events with and without a stimulus')
    ax.text(.97,.96,'black = no-stimulus window\ncolor = response window\nline = one mouse',transform=ax.transAxes,ha='right',va='top',fontsize=8,color='#4a5560')
    ax=axs[2]
    k=np.arange(1,6)
    for col,c,name in [('successes',TEAL,'Response window'),('null_successes','k','No-stimulus window')]:
        ax.plot(k,[100*(a[col]>=i).mean() for i in k],'o-',color=c,label=name)
    ax.set(xticks=k,xlabel='Minimum number of successes required',ylabel='Sites that qualify (%)',ylim=(0,100),title='3 · How many sites are kept?')
    ax.legend(frameon=False,fontsize=8)
    signs=a.groupby(a.q>0).responsive.mean()
    r=a[a.responsive]
    print(f'{len(a)} sites, {int(a.sweeps.median())} sweeps each (median). Thresholds: inhibitory {a.out_cut.median():.1f} pA, excitatory {a.in_cut.median():.1f} pA (median over maps).')
    print(f'Sweeps with an inhibitory event: {a.out_rate.mean():.1%} after the stimulus, {a.null_out_rate.mean():.1%} without. '
          f'Excitatory: {a.in_rate.mean():.1%} after, {a.null_in_rate.mean():.1%} without.')
    print(f'Sites kept: {a.responsive.mean():.1%} ({a.null_responsive.mean():.1%} would qualify on no-stimulus windows). '
          f'Kept among sites the all-sweep mean calls positive: {signs.get(True,np.nan):.1%}; negative: {signs.get(False,np.nan):.1%}.')
    print(f'Among kept sites, {r.flipped.mean():.1%} have a different sign from the all-sweep mean, {(r.minority==1).mean():.1%} have one success of the minority sign, and {r.mixed.mean():.1%} have two or more (mixed).')
    return f


def bounds(a,da,*,export=True):
    """Sign counts from successful sweeps, and the least switching they require."""
    from itertools import combinations
    r=a[a.responsive]
    m=mouse_average(a,['rate','null_rate','responsive','all_positive','out_rate','in_rate','null_out_rate','null_in_rate']).join(
        mouse_average(r,['positive','lower','upper','flipped','out_mean_peak','in_mean_peak']))
    m=m.join(da.set_index('animal')[['slope']]).join(a.groupby('animal').trajectory.first())
    m['ambiguous']=m.upper-m.lower
    m.index.name='animal'
    if export:
        m.to_csv(OUT/'C_success_mice.csv')
    # A mouse with no responding site has no sign count and cannot enter the comparison.
    x=m.query("trajectory=='down'").dropna(subset=['positive']);y=m.query("trajectory=='up'").dropna(subset=['positive'])
    p,q=x.positive.mean(),y.positive.mean()
    rng=np.random.default_rng(SEED)
    def boot(g):
        return rng.choice(g.positive.values,(10000,len(g))).mean(1)
    signed=boot(y)-boot(x)
    pool=np.r_[x.positive,y.positive]
    delta=[pool.sum()/len(y)-(1/len(y)+1/len(x))*pool[list(i)].sum() for i in combinations(range(len(pool)),len(x))]
    perm=np.mean(abs(np.array(delta))>=abs(q-p)-1e-9)
    gap=max(0,y.lower.mean()-x.upper.mean(),x.lower.mean()-y.upper.mean())
    h=np.linspace(0,.6,601)
    out=pd.DataFrame({'hidden':h,'exact':np.maximum(0,(1-h)*abs(p-q)-h),'ambiguous':np.maximum(0,(1-h)*gap-h)})
    if export:
        out.to_csv(OUT/'C_bounds.csv',index=False)
    ci=np.quantile(signed,[.025,.975])
    summary=pd.DataFrame([dict(low_slope=p,high_slope=q,difference=q-p,boot_lo=ci[0],boot_hi=ci[1],permutation_p=perm,
                               minimum_switch=abs(q-p),maximum_switch=min(p+q,2-p-q),minimum_if_mixed_free=gap,
                               low_all_sweeps=x.all_positive.mean(),high_all_sweeps=y.all_positive.mean())])
    if export:
        summary.to_csv(OUT/'C_success_bounds.csv',index=False)
    f,axs=plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
    d=m.dropna(subset=['slope','positive']).reset_index()
    for v in d.itertuples():
        axs[0].plot([100*v.lower,100*v.upper],[v.slope]*2,color=GRAY,lw=2)
    scatter(axs[0],d.assign(positive=100*d.positive),'positive','slope')
    highlight(axs[1],perm)
    axs[0].set(ylabel='DA slope',xlabel='Inhibitory-dominant sites (% of responding sites)',title='1 · Share of positive sites per mouse')
    axs[0].locator_params(axis='x',nbins=5)
    axs[0].text(.97,.04,'dot = observed\nbar = range if mixed sites flip',transform=axs[0].transAxes,ha='right',fontsize=8,color='#4a5560')
    axs[1].hist(100*signed,bins=28,color=TEAL,alpha=.72)
    axs[1].axvline(0,c='black',ls=':',label='No difference')
    axs[1].axvline(100*(q-p),c=ORANGE,label=f'Observed: {100*q:.0f}% − {100*p:.0f}% = {100*(q-p):+.0f}% of sites')
    axs[1].legend(frameon=False,fontsize=8)
    axs[1].set(xlabel='% positive sites in high-slope mice minus % in low-slope mice',ylabel='Mouse bootstrap draws',title='2 · Is the group difference reliable?')
    for k,col,name in zip(['exact','ambiguous'],[TEAL,ORANGE],['Signs taken as observed','Mixed sites free to take either sign']):
        axs[2].plot(h*100,out[k]*100,label=name,color=col,lw=2.6)
    axs[2].set(xlabel='Sites assumed undetected in each group (%)',ylabel='Sites that must have switched (%)',title='3 · Minimum switching required')
    axs[2].legend(frameon=False,fontsize=8)
    return f,m,summary


def release_plot(m):
    """Evoked event rate and mean successful peak of each polarity against DA slope, one point per mouse."""
    d=m.dropna(subset=['slope']).reset_index()
    d['out_evoked']=d.out_rate-d.null_out_rate;d['in_evoked']=d.in_rate-d.null_in_rate
    f,axs=plt.subplots(1,4,figsize=(16,3.8),layout='constrained')
    family=[]
    for ax,k,title,unit,c in zip(axs,['out_evoked','in_evoked','out_mean_peak','in_mean_peak'],
            ['Inhibitory event rate','Excitatory event rate','Inhibitory mean peak','Excitatory mean peak'],
            ['Share of sweeps, above no-stimulus rate']*2+['Mean successful peak (pA)']*2,[TEAL,ORANGE,TEAL,ORANGE]):
        family.append((ax,scatter(ax,d,k,'slope',c)))
        ax.set(title=title,ylabel='DA slope',xlabel=unit)
    highlight_family(family)
    return f,d.set_index('animal')


def success_example(a,mouse='SL455',cell=2,n=3,window=(-10,60)):
    """Single sweeps of consistent and mixed sites from one cell.

    Consistent sites are the n with the largest net peak among sites whose successes all share
    one sign, taking the strongest of each sign first. Mixed sites are the n with the most
    successes among sites whose successes disagree.
    """
    cache=pd.read_pickle(OUT/'qc_hotspot_trace_cache.pkl')
    d=a[(a.animal==mouse)&(a.cell==cell)]
    assert len(d),f'no sites for {mouse} cell {cell}'
    r=d[d.responsive].assign(size=lambda v:abs(v.q_success))
    # Prefer sites with several successes, so one stray event does not stand for a site.
    one=r[(r.mixed==0)&(r.successes>=min(3,r.successes.max()))].sort_values('size',ascending=False)
    first=pd.concat([one[one.q_success>0].head(1),one[one.q_success<0].head(1)])
    sure=pd.concat([first,one.drop(first.index)]).head(n)
    unsure=r[r.mixed>0].sort_values(['successes','size'],ascending=False).head(n)
    f=plt.figure(figsize=(4.2*(n+1),7),layout='constrained')
    grid=f.add_gridspec(2,n+1)
    ax=f.add_subplot(grid[:,0])
    r=r.sort_values(['positive_sweeps','q_success']).reset_index(drop=True)
    for sign,color,name in [(True,TEAL,'Site sign +'),(False,ORANGE,'Site sign −')]:
        take=(r.q_success>0)==sign
        ax.scatter(r.index[take],100*r.positive_sweeps[take],color=color,s=22,label=name)
    shown=r[r.spot_idx.isin(sure.spot_idx)|r.spot_idx.isin(unsure.spot_idx)]
    take=r.mixed>0
    ax.scatter(r.index[take],100*r.positive_sweeps[take],s=46,marker='s',facecolors='none',edgecolors='#4a5560',lw=.9,label='Mixed site')
    ax.scatter(shown.index,100*shown.positive_sweeps,s=150,facecolors='none',edgecolors='k',lw=1.4,label='Shown at right')
    ax.set(xlabel='Responding sites of this cell, sorted',ylabel='Successful sweeps that are inhibitory dominant (%)',ylim=(-4,104),
           title=f'{mouse} cell {cell}  ·  {len(r)} of {len(d)} sites respond\n{100*(r.mixed>0).mean():.0f}% of those are mixed')
    ax.legend(frameon=False,fontsize=8,loc='upper left')
    for i,(rows,kind) in enumerate([(sure,'Consistent'),(unsure,'Mixed')]):
        for j,s in enumerate(rows.itertuples()):
            ax=f.add_subplot(grid[i,j+1])
            t,y,h,e,_,_=sweep_peaks(trace(cache,s),response=(s.select_lo,s.select_hi))
            keep=(t>=window[0])&(t<=window[1])
            hit=(h>s.out_cut)|(e>s.in_cut)
            ax.plot(t[keep],y[~hit][:,keep].T,color=GRAY,lw=.6,alpha=.55)
            for k in np.flatnonzero(hit):
                ax.plot(t[keep],y[k,keep],color=TEAL if h[k]>e[k] else ORANGE,lw=1,alpha=.85)
            ax.plot(t[keep],y[hit][:,keep].mean(0),color='k',lw=2)
            ax.axhline(0,color='k',lw=.5,ls=':');ax.axvline(0,color='k',lw=.5,ls=':')
            ax.set_title(f'{kind}  ·  net peak {s.q_success:+.1f} pA\n{int(hit.sum())} of {len(y)} sweeps succeed, {100*s.positive_sweeps:.0f}% inhibitory',fontsize=10)
            ax.set(xlabel='Time from stimulus (ms)',ylabel='Current (pA)' if j==0 else '')
            if i==0 and j==0:
                ax.plot([],[],color=GRAY,label='Failure');ax.plot([],[],color=TEAL,label='Inhibitory success')
                ax.plot([],[],color=ORANGE,label='Excitatory success');ax.plot([],[],color='k',lw=2,label='Mean of successes')
                ax.legend(frameon=False,fontsize=7.5)
    return f


def threshold_sensitivity(z,da,levels=(90.,92.5,95.,97.5),counts=(1,2,3)):
    """Repeat the group comparison over control-peak percentiles and minimum success counts."""
    rows=[]
    for sd in levels:
        for k in counts:
            a=sweep_events(z,percentile=sd,min_success=k,export=False)
            fig,m,t=bounds(a,da,export=False)
            plt.close(fig)
            t=t.iloc[0]
            rows.append(dict(percentile=sd,min_successes=k,sites_kept=a.responsive.mean(),kept_without_stimulus=a.null_responsive.mean(),
                             low_slope=t.low_slope,high_slope=t.high_slope,minimum_switch=t.minimum_switch,
                             minimum_if_mixed_free=t.minimum_if_mixed_free,permutation_p=t.permutation_p,
                             mice_with_sites=int(m.dropna(subset=['slope']).positive.notna().sum())))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'C_success_sensitivity.csv',index=False)
    return out


def example_currents(sites, examples=(('SL455',2,684), ('CM028',1,449))):
    """Export QC-retained repeats, their unsmoothed mean, and pointwise SEM."""
    cache = pd.read_pickle(OUT/'qc_hotspot_trace_cache.pkl')
    fig, axes = plt.subplots(1,len(examples),figsize=(5.4*len(examples),3.6),
                             layout='constrained',squeeze=False)
    for ax,(mouse,cell,spot) in zip(axes.flat,examples):
        rows = sites.query('animal==@mouse and cell==@cell and spot_idx==@spot')
        if len(rows) != 1:
            raise ValueError(f'Choose one current hotspot for {mouse} cell {cell}, spot {spot}')
        r = rows.iloc[0]
        rec = trace(cache,r)
        t, y = np.asarray(rec['time_ms']), np.asarray(rec['traces'])
        mean, sem = y.mean(0), y.std(0,ddof=1)/np.sqrt(len(y))
        prefix = f'{mouse}_cell{cell}_spot{spot}'
        data = pd.DataFrame(y.T, columns=[f'sweep_{i+1}_pA' for i in range(len(y))])
        data.insert(0,'time_ms',t)
        data.assign(mean_pA=mean,sem_pA=sem).to_csv(OUT/(prefix+'.csv'),index=False)
        color = TEAL if r.q>0 else ORANGE
        ax.axhline(0,lw=.7,color='#98a3af',ls=':')
        ax.axvline(0,lw=1.1,color='#3c91cd',ls='--')
        ax.fill_between(t,mean-sem,mean+sem,color=color,alpha=.20,lw=0)
        ax.plot(t,mean,color=color,lw=1.7)
        ax.set(xlim=(-15,65),ylim=(-15,15),xlabel='Time from stimulation (ms)',
               ylabel='Current (pA)', title=f'{mouse}  ·  cell {cell}  ·  depth {int(r.final_depth)}  ·  spot {spot}')
        ax.text(.98,.055,f'{len(y)} sweeps',ha='right',transform=ax.transAxes,fontsize=9)
    for suffix in ('pdf','svg','png'):
        fig.savefig(OUT/('C_example_currents.'+suffix),dpi=350,bbox_inches='tight')
    return fig
