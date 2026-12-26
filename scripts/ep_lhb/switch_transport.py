"""Partial current updates on a balanced coupling. Each row is a synthetic source site."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import matplotlib.pyplot as plt
from analysis import OUT
from sites import CELL

MODELS = ['M1','M1a','M1b','M2','M2a','M2b','M3','M3a','M3b','M4','M5','M5b','M6','M6a']
PRICES = ['Magnitude','Fraction','Both']
COLORS = ['#00796e','#7254ac','#c0582b']
RULES = {'M1':'M1 · inhibitory only','M1a':'M1a · inhibitory only, stop before zero','M1b':'M1b · inhibitory only, skip if crossing',
         'M2':'M2 · excitatory only','M2a':'M2a · excitatory only, stop before zero','M2b':'M2b · excitatory only, skip if crossing',
         'M3':'M3 · either one, per site','M3a':'M3a · either one, stop before zero','M3b':'M3b · either one, skip if crossing',
         'M4':'M4 · equal and opposite','M5':'M5 · equal and opposite, stop before zero','M5b':'M5b · equal and opposite, skip if crossing',
         'M6':'M6 · both freely (may cross)','M6a':'M6a · both freely, stop before zero'}
PRICE_TITLES = {'Magnitude':'Magnitude\nshare of starting current moved','Fraction':'Fraction\nshare of sites changed beyond noise',
                'Both':'Both\nmagnitude + 0.1 × fraction'}
def cloud(g, half=None, k=10):
    """Compress each polarity separately by weighted Lloyd iterations with deterministic seeds."""
    cols=['outward','inward'] if half is None else ['out'+str(half),'in'+str(half)]
    x=g[cols].to_numpy()
    w=1/g.groupby(CELL).cell.transform('size').to_numpy()
    w/=pd.Series(w,index=g.index).groupby(g.animal).transform('sum').values
    w/=w.sum()
    points=[]; mass=[]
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
    return np.array(points),np.array(mass)

def actions(x,y,model):
    """Candidate steps for each pair. Coordinates are (inhibitory, excitatory)."""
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
        if model.endswith('b'):
            step=step*(~conflict[:,None])
        elif model.endswith('a') or model=='M5':
            factor=np.divide(-.99*start,shift,out=np.zeros_like(start),where=shift!=0)
            step=step*np.where(conflict,factor,1)[:,None]
        if model=='M6':
            factor=np.divide(-.99*start,shift,out=np.zeros_like(start),where=shift!=0)
            yield x+step*np.where(conflict,factor,1)[:,None]
        yield x+step

def sign_index(z):
    """Peak SI of (inhibitory, excitatory) points. A point with no current counts as balanced."""
    total=z.sum(1)
    return np.divide(z[:,0]-z[:,1],total,out=np.zeros(len(z)),where=total>0)

def edges(a,b,model,noise):
    (x,w),(y,v)=a,b
    i,j=np.indices((len(x),len(y))).reshape(2,-1)
    xx,yy=x[i],y[j]
    opts=list(actions(xx,yy,model))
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
    res=linprog(loss,A_eq=A,b_eq=b,A_ub=ub,b_ub=rhs,method='highs-ds')
    if res.status==2:
        if return_plan:raise ValueError('No feasible plan for this example')
        return np.full(6,np.nan)
    if not res.success:raise RuntimeError(res.message)
    summary=np.array([r,m,f,s,loss,si])@res.x
    return (summary,res.x) if return_plan else summary

def joint_floor(E,tol,si_tol):
    """Smallest common multiple t of both tolerances that a rule can reach.

    Minimizes t subject to pA mismatch <= t * tol and SI gap <= t * si_tol.
    t <= 1 means the rule fits within repeat noise on both measures.
    """
    from scipy.sparse import hstack,csr_matrix
    A,b,r,m,f,s,si=E
    n=len(r)
    res=linprog(np.r_[np.zeros(n),1.],A_eq=hstack([A,csr_matrix((A.shape[0],1))]).tocsr(),b_eq=b,
                A_ub=np.array([np.r_[r,-tol],np.r_[si,-si_tol]]),b_ub=[0,0],method='highs-ds')
    if not res.success:raise RuntimeError(res.message)
    x=res.x[:n]
    return res.x[-1],r@x,si@x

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
        calibration.append(('Repeat halves',m,*both([(cloud(g,0),cloud(g,1))])))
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

def overview(cal,res):
    f,axs=plt.subplots(1,4,figsize=(20,5.8),layout='constrained',width_ratios=[1,1,1.5,.8])
    names={'Repeat halves':'Same mouse,\ntwo halves of its repeats','Within mouse':'Same mouse,\ntwo cells','Control pairs':'Two control mice','Control to DA':'Pooled controls\nvs one DA mouse'}
    tol,si_tol=res.tolerance.iloc[0],res.si_tolerance.iloc[0]
    for ax,col,limit,label,title in [(axs[0],'distance',tol,'Distance between two maps (pA per site)','1a · Current mismatch'),
                                      (axs[1],'si_distance',si_tol,'SI gap between two maps (SI units per site)','1b · Sign-index mismatch')]:
        for i,(kind,g) in enumerate(cal.groupby('kind',sort=False)):
            ax.scatter(g[col],np.arange(len(g))*.024+i-.14,s=20,color=COLORS[0],alpha=.65)
            ax.plot([g[col].median()]*2,[i-.2,i+.2],color='k',lw=2)
        unit=' pA' if col=='distance' else ''
        ax.axvline(limit,ls=':',c='k')
        ax.text(limit,.5,f' tolerance {limit:.2f}{unit}',transform=ax.get_xaxis_transform(),fontsize=8,rotation=90,va='center')
        ax.set(yticks=range(4),yticklabels=[names[k] for k in cal.kind.unique()] if col=='distance' else [],xlabel=label,title=title)
    axs[0].text(.98,.02,'dot = mouse  ·  tick = median',transform=axs[0].transAxes,ha='right',fontsize=8,color='gray')
    d=res.query("price=='Both' and cap==1")
    order=d.sort_values('slope').animal.unique()
    x=d.pivot(index='model',columns='animal',values='ratio').loc[MODELS,order]
    ax=axs[2]
    im=ax.imshow(x,cmap='RdBu_r',vmin=0,vmax=2,aspect='auto')
    ax.set(xticks=range(len(x.columns)),yticks=range(len(x)),yticklabels=[RULES[k] for k in x.index],title='2 · Best fit of each rule to each mouse')
    ax.set_xticklabels(x.columns,rotation=60,ha='right')
    ax.set_xlabel('Mice from falling to rising DA')
    bar=f.colorbar(im,ax=ax,orientation='horizontal',shrink=.8,pad=.08)
    bar.set_label('Remaining mismatch ÷ tolerance, larger of current and SI   (blue, below 1 = fits)')
    ax=axs[3]
    y=np.arange(len(x))
    both=x.le(1+1e-6).sum(axis=1)
    ax.barh(y,both,height=.7,color=COLORS[0])
    for k,v in enumerate(both):ax.text(v+.15,k,str(v),va='center',fontsize=8)
    ax.set(yticks=y,yticklabels=x.index,xlim=(0,len(x.columns)+1.5),xlabel='Mice fitted within tolerance (of 10)',title='3 · How many mice fit?')
    ax.invert_yaxis()
    return f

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
    for ax,models in zip(axes,[['M1','M2','M3','M3a','M3b'],['M4','M5','M5b','M6','M6a']]):
        for model,color in zip(models,COLORS+['#365395','#a07621']):
            vals=np.sort(d[d.model==model].ratio.values)
            ax.step(np.r_[0,vals,6],np.r_[0,np.arange(1,len(vals)+1),len(vals)],where='post',label=model,color=color)
        for (name,level),ls in zip(marks.items(),['--','-.',':']):
            ax.axvline(level,c='black',ls=ls,lw=1)
            ax.text(level,.03,' '+name,transform=ax.get_xaxis_transform(),fontsize=8,rotation=90,va='bottom')
        ax.set(xlabel='Tolerance, in multiples of the repeat-half level (current and SI together)',ylabel='Mice fitted (of 10)',xlim=(0,6))
        ax.legend(ncol=5,loc='lower left',bbox_to_anchor=(0,1),frameon=False)
    return f


def fitted_cloud(source,target,model,noise,tolerance,si_tol=None):
    """Recover the updated source coordinates, in the same block order as edges().

    With si_tol the plan is the cheapest one inside both tolerances. If none exists,
    fall back to the plan with the smallest joint mismatch.
    """
    e=edges(source,target,model,noise)
    try:
        summary,weights=solve(e,tolerance,return_plan=True,si_tol=si_tol)
    except ValueError:
        t=joint_floor(e,tolerance,si_tol)[0]*(1+1e-6)
        summary,weights=solve(e,t*tolerance,return_plan=True,si_tol=t*si_tol)
    xx=np.repeat(source[0],len(target[0]),axis=0)
    yy=np.tile(target[0],(len(source[0]),1))
    options=list(actions(xx,yy,model))
    points=np.concatenate(options)
    keep=weights>0
    np.testing.assert_allclose(weights.sum(),1,atol=1e-7)
    actual=np.abs(points-np.tile(yy,(len(options),1))).sum(1)
    np.testing.assert_allclose(weights@actual,summary[0],atol=1e-7)
    return (points[keep],weights[keep]),summary


def example(z,res,mouse='SL456'):
    """One mouse: start, target, and the best fit of a sign-preserving and a free rule."""
    source=cloud(z[z.trajectory=='random'])
    target=cloud(z[z.animal==mouse])
    table=res.query("animal==@mouse and price=='Both' and cap==1").set_index('model')
    tol,si_tol,noise=table.iloc[0][['tolerance','si_tolerance','noise']]
    sets={'Controls':source,mouse:target}
    sets['M6a'],_=fitted_cloud(source,target,'M6a',noise,tol,si_tol)
    sets['M6'],_=fitted_cloud(source,target,'M6',noise,tol,si_tol)
    colors=['#8998a6','#172637',COLORS[2],COLORS[0]]
    titles={'Controls':'Start · pooled controls',mouse:'Target · '+mouse,'M6a':'M6a · both currents free, sign kept','M6':'M6 · both currents free, may cross zero'}
    fig,axes=plt.subplots(2,3,figsize=(15,8.6),layout='constrained')
    limit=max(target[0].max(),source[0].max())*1.05
    ticks=[t for t in [0,2,5,10,20,50,100] if t<limit]
    for ax,(name,(x,w)),color in zip([axes[0,0],axes[0,1],axes[1,0],axes[1,1]],sets.items(),colors):
        ax.plot([0,limit],[0,limit],':',color='gray',lw=1)
        if name.startswith('M'):
            y,v=target
            ax.scatter(y[:,0],y[:,1],s=v*1500,facecolors='none',edgecolors='#435369',lw=1)
        ax.scatter(x[:,0],x[:,1],s=w*1500,color=color,alpha=.7,lw=0)
        ax.set(xlabel='Inhibitory I (pA)',ylabel='Excitatory E (pA)',xlim=(0,limit),ylim=(0,limit),title=titles[name])
        # Most mass sits below 20 pA. A symmetric-log axis keeps it visible beside the largest sites.
        ax.set_xscale('symlog',linthresh=2);ax.set_yscale('symlog',linthresh=2)
        ax.set_xticks(ticks,[str(t) for t in ticks]);ax.set_yticks(ticks,[str(t) for t in ticks])
        ax.text(.97,.05,'inhibitory dominant',transform=ax.transAxes,ha='right',fontsize=8,color='gray')
        ax.text(.03,.95,'excitatory dominant',transform=ax.transAxes,va='top',fontsize=8,color='gray')
    ax=axes[0,2]
    rows=[]
    for (name,(x,w)),color in zip(sets.items(),colors):
        si=sign_index(x)
        pos=w[si>0].sum()
        idx=np.argsort(si)
        ax.step(np.r_[-1,si[idx],1],np.r_[0,w[idx].cumsum(),1],where='post',color=color,
                lw=1.8,label=f'{name}  {pos:.0%} +')
        rows.append((name,pos))
    ax.axvline(0,c='gray',ls=':',lw=1)
    ax.set(xlabel='Peak SI',ylabel='Cumulative weight',title='SI distribution of each map')
    ax.legend(fontsize=7.5,loc='upper left',frameon=False)
    models=['M1','M3a','M4','M6a','M6']
    ax=axes[1,2]
    vals=table.loc[models,'ratio']
    bars=ax.bar(models,vals,color=[COLORS[0] if v<=1+1e-6 else COLORS[2] for v in vals])
    ax.bar_label(bars,fmt='%.2f',padding=3)
    ax.axhline(1,ls='--',c='black',lw=1,label='Tolerance')
    ax.set(ylabel='Remaining mismatch ÷ tolerance',ylim=(0,max(vals.max(),1)*1.2),title='Best fit of five rules')
    ax.legend(frameon=False,fontsize=8)
    return fig,pd.DataFrame(rows,columns=['population','positive_share'])
