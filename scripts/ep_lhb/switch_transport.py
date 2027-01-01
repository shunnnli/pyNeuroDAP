"""Partial current updates on a balanced coupling. Each row is a synthetic source site."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import matplotlib.pyplot as plt
from analysis import OUT
from sites import CELL

MODELS = ['M1','M1a','M1c','M2','M2a','M2c','M3','M3a','M3c','M4','M5','M5c','M6','M6a','M6c']
PRICES = ['Magnitude','Fraction','Both']
COLORS = ['#00796e','#7254ac','#c0582b']
RULES = {'M1':'M1 · inhibitory only','M1a':'M1a · inhibitory only, stop before zero','M1c':'M1c · inhibitory only, flexible fixed sign',
         'M2':'M2 · excitatory only','M2a':'M2a · excitatory only, stop before zero','M2c':'M2c · excitatory only, flexible fixed sign',
         'M3':'M3 · either one, per site','M3a':'M3a · either one, stop before zero','M3c':'M3c · either one, flexible fixed sign',
         'M4':'M4 · equal and opposite','M5':'M5 · equal and opposite, stop before zero','M5c':'M5c · equal and opposite, flexible fixed sign',
         'M6':'M6 · both freely (may cross)','M6a':'M6a · both freely, stop before zero',
         'M6c':'M6c · both currents, flexible fixed sign'}
PRICE_TITLES = {'Magnitude':'Magnitude\nshare of starting current moved','Fraction':'Fraction\nshare of sites changed beyond noise',
                'Both':'Both\nmagnitude + 0.1 × fraction'}
RESTRICTED = {'30–90%': (.30, .90), '40–60%': (.40, .60)}


def cloud(g, half=None, k=10, *, band=None):
    """Compress each polarity separately by weighted Lloyd iterations with deterministic seeds."""
    cols=['outward','inward'] if half is None else ['out'+str(half),'in'+str(half)]
    if half is not None:
        # Repeat halves need two retained sweeps.
        g=g.dropna(subset=cols)
    x=g[cols].to_numpy()
    w=1/g.groupby(CELL).cell.transform('size').to_numpy()
    w/=pd.Series(w,index=g.index).groupby(g.animal).transform('sum').values
    w/=w.sum()
    points=[]; mass=[]
    if band is not None:
        from mini_depth import band_weights
        # Rank the initial controls by I + E on retained sweeps.
        kwargs = {'ranges': {band[0]: RESTRICTED[band[0]]}} if band[0] in RESTRICTED else {}
        ranked = band_weights(g, **kwargs)
        fraction = ranked.loc[ranked.parity == 1, list(band)].sum(axis=1).to_numpy()
        mobile = []
    for sign in [-1,0,1]:
        take=np.sign(x[:,0]-x[:,1])==sign
        y,v=x[take],w[take]
        if not len(y):continue
        centers=[np.average(y,axis=0,weights=v)]
        for _ in range(min(k,len(y))-1):
            d=((y[:,None]-centers)**2).sum(2).min(1)*v
            if d.max()<1e-14:break
            centers.append(y[d.argmax()])
        for _ in range(30):
            idx=((y[:,None]-centers)**2).sum(2).argmin(1)
            groups=[idx==i for i in np.unique(idx)]
            updated=np.array([np.average(y[m],axis=0,weights=v[m]) for m in groups])
            if np.shape(centers)==updated.shape and np.allclose(centers,updated):break
            centers=updated
        points.extend(updated);mass.extend([v[m].sum() for m in groups])
        if band is not None:
            mobile.extend([(v[m] * fraction[take][m]).sum() for m in groups])
    if band is not None:
        # Split weight at each unchanged center, keeping the original compression.
        movable = np.asarray(mobile)
        weights = np.r_[movable, np.asarray(mass)-movable]
        keep = weights > 1e-14
        np.testing.assert_allclose(weights[keep].sum(), 1)
        return (np.tile(points,(2,1))[keep], weights[keep]), (np.arange(len(weights)) < len(points))[keep]
    return np.array(points),np.array(mass)

def project(x,y):
    """M6c joint current/SI optimum, approached from the starting side."""
    side=np.sign(x[:,0]-x[:,1])
    same=side==np.sign(y[:,0]-y[:,1])
    mid=y.mean(axis=1,keepdims=True)
    edge=mid*(1+side[:,None]*np.array([1e-10,-1e-10]))
    return np.where(same[:,None],y,edge)


def actions(x,y,model):
    if model not in MODELS:
        raise ValueError(model)
    d=y-x
    u=d*np.array([1,0]);v=d*np.array([0,1])
    reciprocal=(d[:,0]-d[:,1])*.5
    reciprocal=np.clip(reciprocal,-x[:,0],x[:,1])
    r=reciprocal[:,None]*[1,-1]
    opts={'M1':[u],'M2':[v],'M3':[u,v],'M4':[r],'M5':[r],'M6':[d]}
    yield x
    for step in opts[model[:2]]:
        start=x[:,0]-x[:,1]
        shift=step[:,0]-step[:,1]
        conflict=start*(start+shift)<=0
        if model.endswith('c'):
            # Minimize distance within the original sign domain. Use an
            # infinitesimal interior offset for strictly signed starts.
            side = np.sign(start)
            if model == 'M6c':
                yield project(x,y)
            elif model == 'M5c':
                # Fixed sum: SI is linear, current error piecewise linear.
                # All Pareto optima are mixtures of these breakpoints.
                total=x.sum(axis=1)
                mid=total/2
                lo=np.where(side>0,mid*(1+1e-10),0.)
                hi=np.where(side<0,mid*(1-1e-10),total)
                for a in [y[:,0],total-y[:,1],mid*(1+sign_index(y))]:
                    h=np.clip(a,lo,hi)
                    yield np.where((side==0)[:,None],x,np.c_[h,total-h])
            else:
                z=x+step
                k=0 if step is u else 1
                fixed=x[:,1-k]
                direction=side*(1 if k==0 else -1)
                boundary=fixed+direction*np.maximum(fixed,1e-8)*1e-10
                z[:,k]=np.where(conflict,boundary,y[:,k])
                yield np.where((side==0)[:,None],x,z)
            continue
        elif model.endswith('a') or model=='M5':
            factor=np.divide(-.99*start,shift,out=np.zeros_like(start),where=shift!=0)
            step=step*np.where(conflict,factor,1)[:,None]
        if model=='M6':
            factor=np.divide(-.99*start,shift,out=np.zeros_like(start),where=shift!=0)
            yield np.where(conflict[:,None], x+step*factor[:,None], y)
        yield y if model == "M6" else x+step

def sign_index(z):
    """Peak SI of (inhibitory, excitatory) points. A point with no current counts as balanced."""
    total=z.sum(1)
    return np.divide(z[:,0]-z[:,1],total,out=np.zeros(len(z)),where=total>0)

def edges(a,b,model,noise, *, movable=None):
    (x,w),(y,v)=a,b
    i,j=np.indices((len(x),len(y))).reshape(2,-1)
    xx,yy=x[i],y[j]
    opts=list(actions(xx,yy,model))
    if movable is not None:
        opts = [np.where(movable[i,None], z, xx) for z in opts]
    move=np.concatenate([np.abs(z-xx).sum(1) for z in opts])
    err=np.concatenate([np.abs(z-yy).sum(1) for z in opts])
    flip=np.concatenate([((z[:,0]-z[:,1])*(xx[:,0]-xx[:,1])<0) for z in opts]).astype(float)
    # Gap in SI between where a point lands and the target point it is paired with.
    # Averaged over the pairing it bounds the area between the two SI CDFs from above.
    si=np.concatenate([np.abs(sign_index(z)-sign_index(yy)) for z in opts])
    i,j=np.tile(i,len(opts)),np.tile(j,len(opts))
    e=np.arange(len(i))
    A=coo_matrix((np.ones(2*len(i)),(np.r_[i,j+len(x)],np.r_[e,e])),shape=(len(x)+len(y),len(i))).tocsr()
    return A,np.r_[w,v],err,move/(w@x.sum(1)),(move>noise).astype(float),flip,si

def solve(E,tol=None,price='Both',limit=1.,return_plan=False,si_tol=None):
    """Smallest pA mismatch (tol is None), or the cheapest plan within the tolerances.

    si_tol adds a second limit on the SI gap, so a plan cannot pass by parking sites
    just on the wrong side of I = E.
    """
    A,b,r,m,f,s,si=E
    if tol is None:
        loss=r
        ub=rhs=None
    else:
        loss={'Magnitude':m,'Fraction':f,'Both':m+.1*f}[price]+1e-5*(m+f+r+s)
        ub=np.array([r,s]);rhs=[tol,limit]
        if si_tol is not None:
            ub=np.vstack([ub,si]);rhs=[*rhs,si_tol]
    if tol is None:
        x=linprog(loss,A_eq=A,b_eq=b,method='highs-ds').x
    else:
        x=_transport_plan(A,b,loss,ub,rhs,allow_infeasible=True)
    if x is None:
        if return_plan: raise ValueError('No feasible plan for this example')
        return np.full(6,np.nan)
    summary=np.array([r,m,f,s,loss,si])@x
    return (summary,x) if return_plan else summary

def joint_floor(E,tol,si_tol, *, return_plan=False):
    """Smallest common multiple t of both tolerances that a rule can reach.

    Minimizes t subject to pA mismatch <= t * tol and SI gap <= t * si_tol.
    t <= 1 means the rule fits within repeat noise on both measures.
    """
    from scipy.sparse import hstack,csr_matrix
    A,b,r,m,f,s,si=E
    n=len(r)
    plan=_transport_plan(hstack([A,csr_matrix((len(b),1))]),b,np.r_[np.zeros(n),1.],
                         [np.r_[r,-tol],np.r_[si,-si_tol]],[0.,0.])
    x=plan[:-1]
    if return_plan: return plan[-1], x
    return plan[-1],r@x,si@x

def distance(a,b,with_si=False):
    A,bv,err,*_,si=edges(a,b,'M6',0)
    # Only the unchanged block measures raw calibration distance.
    n=len(a[1])*len(b[1])
    result=linprog(err[:n],A_eq=A[:,:n],b_eq=bv,method='highs-ds')
    if not result.success:raise RuntimeError(result.message)
    # The SI gap is read off the same pairing, so the two numbers are jointly attainable.
    return (result.fun,si[:n]@result.x) if with_si else result.fun

def fit(z,da):
    controls=z[z.trajectory=='random']
    source=cloud(controls)
    groups=dict(list(z.groupby('animal')))
    targets={m:cloud(g) for m,g in groups.items()}
    calibration=[]
    def both(pairs):
        return np.mean([distance(u,v,True) for u,v in pairs],axis=0)
    for m,g in groups.items():
        # A mouse needs a site with two retained sweeps to have repeat halves.
        if g.out0.notna().any(): calibration.append(('Repeat halves',m,*both([(cloud(g,0),cloud(g,1))])))
        cs=[cloud(h) for _,h in g.groupby(CELL)]
        if len(cs)>1: calibration.append(('Within mouse',m,*both(combinations(cs,2))))
        if m in controls.animal.values:
            calibration.append(('Control pairs',m,*both([(targets[m],targets[k]) for k in controls.animal.unique() if k!=m])))
        else:calibration.append(('Control to DA',m,*both([(source,targets[m])])))
    cal=pd.DataFrame(calibration,columns=['kind','mouse','distance','si_distance'])
    halves=cal[cal.kind=='Repeat halves']
    tol,si_tol=halves.distance.median(),halves.si_distance.median()
    noise=z.assign(error=abs(z.out0-z.out1)+abs(z.in0-z.in1)).groupby(CELL).error.median().groupby(level=0).median().median()
    rows=[]
    for m in da.animal:
        for model in MODELS:
            e=edges(source,targets[m],model,noise)
            ratio,_,si_floor=joint_floor(e,tol,si_tol)
            for price in PRICES:
                for cap in ([0,.025,.05,.1,.2,.4,.6,1.] if model=='M6' else [1.]):
                    rows.append([m,model,price,cap,ratio,si_floor,tol,si_tol,noise,*solve(e,tol,price,cap,si_tol=si_tol)])
    out=pd.DataFrame(rows,columns=['animal','model','price','cap','ratio','si_floor','tolerance','si_tolerance','noise',
                                   'error','magnitude','modified','crossed','cost','si_error']).merge(da[['animal','slope']])
    cal.to_csv(OUT/'C_calibration.csv',index=False)
    out.to_csv(OUT/'C_transport.csv',index=False)
    return cal,out

def overview(cal, res):
    """One minimum mismatch per mouse and rule, regardless of feasibility at 1."""
    d = res.query("price=='Both' and cap==1")
    order = d.sort_values('slope').animal.unique()
    x = d.pivot(index='model', columns='animal', values='ratio').loc[MODELS, order]
    if not np.isfinite(x.values).all():
        raise ValueError('Missing mouse mismatch scores')
    return mismatch_plot(x.T, x.index)


def restricted_overview(res, restricted, band='30–90%'):
    """Keep the full mouse grid and show how many mice fit under each rule."""
    order = res.sort_values('slope').animal.unique()
    d = restricted[restricted.band==band]
    x = d.pivot(index='animal', columns='model', values='ratio').loc[order, MODELS]
    counts = (restricted.assign(ok=restricted.ratio<=1+1e-6)
              .groupby(['model','band']).ok.sum().unstack())
    labels = [f"{m}\n{counts.at[m,'all']} → {counts.at[m,band]}" for m in MODELS]
    fig=mismatch_plot(x,labels)
    fig.axes[0].set_title(f'Only I + E ranks {band} can move   ·   mice within tolerance out of 10, all → restricted',pad=40)
    return fig


def energy_overview(d):
    """Compare best-match energy with the mismatch each rule actually attained."""
    fig,axs=plt.subplots(1,4,figsize=(16,7),layout='constrained',sharey=True)
    y=np.arange(len(MODELS))
    for ax,k,label in zip(axs, ['ratio',*PRICES], ['Minimum mismatch','Current moved','Weight changed > noise','Combined cost']):
        for band,offset,color in [('all',-.16,COLORS[0]),('30–90%',.16,COLORS[2])]:
            x=d[d.band==band].pivot(index='model',columns='animal',values=k).loc[MODELS]
            ax.errorbar(x.mean(axis=1), y+offset, xerr=x.sem(axis=1),fmt='o',ms=5,
                        color=color,capsize=2,label=band)
        ax.set(yticks=y,yticklabels=MODELS,title=label,xlim=(0,None))
        ax.grid(axis='y',alpha=.18)
        if k=='ratio':
            ax.axvline(1,ls='--',lw=1,c='gray')
        ax.set_xlabel({'ratio':'Mismatch / tolerance','Magnitude':'Fraction of starting I + E',
                       'Fraction':'Fraction of starting weight','Both':'Magnitude + 0.1 × fraction'}[k])
    axs[0].invert_yaxis()
    axs[0].legend(loc='lower right',frameon=False)
    fig.suptitle('Least cost at each rule’s best match   ·   mean ± SEM across mice')
    return fig


def mismatch_plot(x, labels):
    with plt.rc_context():   # importing the package can switch Matplotlib to a seaborn style; keep the caller's
        from pyNeuroDAP import plotScatterBar
    from matplotlib.colors import to_rgba
    fig, (ax, bar) = plt.subplots(2, 1, figsize=(15, 8.6), layout='constrained',
                                  height_ratios=[1.35,1])
    ax.imshow(x, cmap='RdBu_r', vmin=0, vmax=2, aspect='auto')
    for i, j in np.ndindex(x.shape):
        v = x.iat[i,j]
        ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=8,
                color='white' if abs(v-1)>.6 else '#172c3c')
    ax.set(yticks=range(len(x)),yticklabels=x.index, ylabel='Falling → rising DA slope',
           title='Minimum mismatch by mouse')
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.xaxis.tick_top()
    state = np.random.get_state()
    try:
        np.random.seed(666367)
        plotScatterBar(list(x.to_numpy().T), style='bar', ax=bar,
                       colors=[to_rgba(COLORS[0],.35)]*len(labels), scatter_size=23,
                       scatter_alpha=.82, error_bar_width=2)
    finally:
        np.random.set_state(state)
    for line in bar.lines:
        line.set_color('#162f44')
        line.set_markeredgecolor('#162f44')
    for col in bar.collections:
        if hasattr(col, 'set_segments'):
            col.set_color('#162f44')
    bar.set_xticks(range(len(labels)), labels, fontsize=9)
    bar.axhline(1, lw=1.1, ls='--', color='#333333')
    bar.set(xlim=ax.get_xlim(), ylim=(-.11, max(1,x.values.max())*1.12),
            ylabel='Mismatch / tolerance', title=f'Mean ± SEM across {len(x)} mice   ·   one dot per mouse')
    return fig

def frontiers(res):
    f,axs=plt.subplots(1,3,figsize=(13,4.3),layout='constrained')
    for ax,price,col in zip(axs,PRICES,COLORS):
        d=res.query("model=='M6' and price==@price")
        for _,g in d.groupby('animal'):
            ax.plot(100*g.cap,g.cost,'o-',c=col,ms=4,alpha=.6)
        top=d.groupby('animal').cost.max().idxmax()
        ax.annotate(top,(0,d[d.animal==top].cost.max()),xytext=(6,4),textcoords='offset points',fontsize=8)
        ax.set(title=PRICE_TITLES[price],xlabel='Share of mass allowed to cross zero (%)',ylabel='Cost of the cheapest M6 fit  ·  line = mouse',xscale='symlog',xticks=[0,2.5,5,10,20,40,100],xticklabels=['0','2.5','5','10','20','40','100'])
    return f

def comparison(res):
    f,axs=plt.subplots(1,3,figsize=(17,6),layout='constrained',sharey=True)
    for ax,price in zip(axs,PRICES):
        z=res[(res.price==price)&(res.cap==1)]
        d=z.pivot(index='model',columns='animal',values='cost').loc[MODELS,z.sort_values('slope').animal.unique()]
        ax.set_facecolor('#e2e5e8')
        im=ax.imshow(d,aspect='auto',cmap='YlGnBu',vmin=0,vmax=max(.1,np.nanmax(d.values)))
        f.colorbar(im,ax=ax,orientation='horizontal',shrink=.8,pad=.03).set_label('Cost of the cheapest fit within tolerance   ·   × = no fit')
        for i,j in np.ndindex(d.shape):
            v=d.iat[i,j]
            ax.text(j,i,'×' if np.isnan(v) else f'{v:.2f}',ha='center',va='center',
                    c='white' if v>.54*np.nanmax(d.values) else '#1c3546',fontsize=8)
        ax.set(yticks=np.arange(len(d)),yticklabels=[RULES[k] for k in d.index],xticks=np.arange(len(d.columns)),title=PRICE_TITLES[price])
        ax.set_xticklabels(d.columns,rotation=62,ha='right')
        ax.set_xlabel('Falling → rising DA')
    return f

def calibration_sensitivity(cal,res):
    f,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    d=res[(res.price=='Both')&(res.cap==1)]
    levels=cal.groupby('kind')[['distance','si_distance']].median()
    scale=levels.loc['Repeat halves']
    controls=cal[cal.kind=='Control pairs'].mouse
    cells=cal[(cal.kind=='Within mouse')&cal.mouse.isin(controls)][['distance','si_distance']].median()
    marks={'repeat halves':1.,'two cells of a control mouse':float((cells/scale).max()),'two controls':float((levels.loc['Control pairs']/scale).max())}
    for ax,models in zip(axes,[['M1','M1c','M2','M2c','M3','M3c'],['M4','M5','M5c','M6','M6a','M6c']]):
        for model,color in zip(models,COLORS+['#365395','#a07621','#ac4775']):
            vals=np.sort(d[d.model==model].ratio.values)
            ax.step(np.r_[0,vals,6],np.r_[0,np.arange(1,len(vals)+1),len(vals)],where='post',label=model,color=color)
        for (name,level),ls in zip(marks.items(),['--','-.',':']):
            ax.axvline(level,c='black',ls=ls,lw=1)
            ax.text(level,.03,' '+name,transform=ax.get_xaxis_transform(),fontsize=8,rotation=90,va='bottom')
        ax.set(xlabel='Tolerance, in multiples of the repeat-half level (current and SI together)',ylabel='Mice fitted (of 10)',xlim=(0,6))
        ax.legend(ncol=6,loc='lower left',bbox_to_anchor=(0,1),frameon=False)
    return f


def fitted_cloud(source,target,model,noise,tolerance,si_tol):
    """Recover the same minimum-mismatch transport plan used for the bars."""
    e=edges(source,target,model,noise)
    ratio,weights=joint_floor(e,tolerance,si_tol,return_plan=True)
    xx=np.repeat(source[0],len(target[0]),axis=0)
    yy=np.tile(target[0],(len(source[0]),1))
    options=list(actions(xx,yy,model))
    points=np.concatenate(options)
    keep=weights>0
    np.testing.assert_allclose(weights.sum(),1,atol=1e-7)
    actual=np.abs(points-np.tile(yy,(len(options),1))).sum(1)
    gap=np.abs(sign_index(points)-np.tile(sign_index(yy),len(options)))
    np.testing.assert_allclose(max(weights@actual/tolerance, weights@gap/si_tol),ratio,atol=1e-7)
    # Merge incoming mass before drawing bubbles, including in the separate layout.
    xy,idx=np.unique(points[keep],axis=0,return_inverse=True)
    return (xy,np.bincount(idx.ravel(),weights=weights[keep])),ratio


def example(z,res,mouse='SL456', *, overlay=False):
    """One mouse: start, target, and the best fit of a sign-preserving and a free rule."""
    source=cloud(z[z.trajectory=='random'])
    target=cloud(z[z.animal==mouse])
    table=res.query("animal==@mouse and price=='Both' and cap==1").set_index('model')
    tol,si_tol,noise=table.iloc[0][['tolerance','si_tolerance','noise']]
    sets={'Controls':source,mouse:target}
    for rule in ('M6c','M6'):
        sets[rule],ratio=fitted_cloud(source,target,rule,noise,tol,si_tol)
        np.testing.assert_allclose(ratio,table.loc[rule,'ratio'],atol=1e-6)
    colors=['#8998a6','#172637',COLORS[2],COLORS[0]]
    titles={'Controls':'Start · pooled controls',mouse:'Target · '+mouse,'M6c':'M6c · both currents free, sign kept','M6':'M6 · both currents free, may cross zero'}
    if overlay:
        fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.2), layout='constrained')
        maps = [(axes[0,0], ['Controls', mouse], f'Pooled controls and {mouse}'),
                (axes[0,1], ['M6c', 'M6'], 'Sign kept vs crossing allowed')]
        cdf, scores = axes[1]
    else:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.6), layout='constrained')
        maps = [(ax, [name], titles[name]) for ax, name in zip(axes[:, :2].flat, sets)]
        cdf, scores = axes[:, 2]
    palette = dict(zip(sets, colors))
    limit=max(points.max() for points, _ in sets.values())*1.05
    ticks=[t for t in [0,2,5,10,20,50,100] if t<limit]
    for ax, names, title in maps:
        ax.plot([0,limit],[0,limit],':',color='gray',lw=1)
        if not overlay and names[0] in ('M6c','M6'):
            y,v=target
            ax.scatter(y[:,0],y[:,1],s=v*1500,facecolors='none',edgecolors='#435369',lw=1)
        for name in names:
            x,w = sets[name]
            color = palette[name]
            ring = overlay and name == mouse
            ax.scatter(x[:,0], x[:,1], s=w*1500, label=name,
                       facecolors='none' if ring else color, edgecolors=color,
                       alpha=1 if ring else .7, lw=1.5 if ring else 0)
        if overlay:
            ax.legend(loc='upper left', bbox_to_anchor=(0,.90), frameon=False,
                      fontsize=9, scatterpoints=1, markerscale=.8)
        ax.set(xlabel='Inhibitory I (pA)',ylabel='Excitatory E (pA)',xlim=(0,limit),ylim=(0,limit),title=title)
        # Most mass sits below 20 pA. A symmetric-log axis keeps it visible beside the largest sites.
        ax.set_xscale('symlog',linthresh=2);ax.set_yscale('symlog',linthresh=2)
        ax.set_xticks(ticks,[str(t) for t in ticks]);ax.set_yticks(ticks,[str(t) for t in ticks])
        ax.text(.97,.05,'inhibitory dominant',transform=ax.transAxes,ha='right',fontsize=8,color='gray')
        ax.text(.03,.95,'excitatory dominant',transform=ax.transAxes,va='top',fontsize=8,color='gray')
    ax=cdf
    rows=[]
    for (name,(x,w)),color in zip(sets.items(),colors):
        si=sign_index(x)
        pos=w[si>0].sum()
        idx=np.argsort(si)
        ax.step(np.r_[-1,si[idx],1],np.r_[0,w[idx].cumsum(),1],where='post',color=color,
                ls='--' if name=='M6' else '-', lw=1.8,label=f'{name}  {pos:.0%} +')
        rows.append((name,pos))
    ax.axvline(0,c='gray',ls=':',lw=1)
    ax.set(xlabel='Peak SI',ylabel='Cumulative weight',title='Peak SI · M6 overlaps target')
    ax.legend(fontsize=7.5,loc='upper left',frameon=False)
    models=['M1c','M3c','M5c','M6a','M6c','M6']
    ax=scores
    vals=table.loc[models,'ratio']
    bars=ax.bar(models,vals,color=[COLORS[0] if v<=1+1e-6 else COLORS[2] for v in vals])
    ax.bar_label(bars,fmt='%.2f',padding=3)
    ax.axhline(1,ls='--',c='black',lw=1,label='Tolerance')
    ax.set(ylabel='Remaining mismatch ÷ tolerance',ylim=(0,max(vals.max(),1)*1.2),title='Best fit of six rules')
    ax.legend(frameon=False,fontsize=8)
    return fig,pd.DataFrame(rows,columns=['population','positive_share'])


def _transport_plan(A, b, cost, limits, rhs, *, allow_infeasible=False):
    """Solve the LP dual, with a variable per constraint instead of per edge.

    SciPy's HiGHS wrapper can be slow extracting bound marginals for thousands
    of columns. The dual inequality marginals give the original edge weights.
    """
    from scipy.sparse import vstack
    dual = linprog(-np.r_[b,rhs], A_ub=vstack([A, *limits]).T, b_ub=cost,
                   bounds=[(None,None)]*len(b)+[(None,0)]*len(rhs), method='highs-ds',
                   options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
    if allow_infeasible and dual.status==3:
        return None
    if not dual.success:
        raise RuntimeError(dual.message)
    x = -dual.ineqlin.marginals
    np.testing.assert_allclose(A@x,b,atol=1e-7)
    np.testing.assert_allclose(cost@x,-dual.fun,atol=1e-7)
    assert x.min()>=-1e-8 and np.all(np.array(limits)@x <= np.array(rhs)+1e-7)
    return x


def restricted_fit(z, da, res):
    """Minimize each energy proxy subject to the optimal joint mismatch for each rule."""
    controls = z[z.trajectory == 'random']
    targets = {m: cloud(z[z.animal == m]) for m in da.animal}
    tol, si_tol, noise = res.iloc[0][['tolerance', 'si_tolerance', 'noise']]
    rows = []
    for band in ['all', *RESTRICTED]:
        source, movable = (cloud(controls), None) if band == 'all' else cloud(controls, band=(band,))
        share = 1. if movable is None else source[1][movable].sum()
        np.testing.assert_allclose(share, 1 if band == 'all' else np.diff(RESTRICTED[band])[0])
        for model in MODELS:
            for animal, target in targets.items():
                e = edges(source, target, model, noise, movable=movable)
                from scipy.sparse import hstack, csr_matrix
                A,b,r,m,f,flip,gap = e
                plan = _transport_plan(hstack([A,csr_matrix((len(b),1))]), b,
                                       np.r_[np.zeros(len(r)),1.],
                                       [np.r_[r,-tol],np.r_[gap,-si_tol]], [0.,0.])
                ratio = plan[-1]
                current, si = r@plan[:-1], gap@plan[:-1]
                costs = {}
                for name,loss in zip(PRICES, (m,f,m+.1*f)):
                    x = _transport_plan(A,b,loss,[r,gap],(ratio+1e-8)*np.array([tol,si_tol]))
                    np.testing.assert_allclose(max(r@x/tol,gap@x/si_tol),ratio,atol=2e-6)
                    costs[name]=loss@x
                rows.append(dict(animal=animal, model=model, band=band,
                                 share=share, ratio=ratio, current=current, si=si, **costs))
    result = pd.DataFrame(rows).merge(da[['animal','slope']],validate='m:1')
    full=res.query("price=='Both' and cap==1").set_index(['animal','model']).ratio
    pairs=result.pivot(index=['animal','model'],columns='band',values='ratio')
    np.testing.assert_allclose(pairs['all'],full.loc[pairs.index],atol=1e-6)
    assert (pairs['30–90%'] >= pairs['all']-1e-6).all() and (pairs['40–60%'] >= pairs['30–90%']-1e-6).all()
    result.to_csv(OUT/'C_restricted.csv', index=False)
    return result
