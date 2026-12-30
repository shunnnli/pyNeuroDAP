"""Nested comparison at common current and SI tolerances for H4b."""
import numpy as np
import pandas as pd
from scipy.sparse import hstack
import matplotlib.pyplot as plt
import switch_transport as st
from analysis import OUT

PAIRS={'M1':'M1c','M2':'M2c','M3':'M3c','M4':'M5c','M6':'M6c'}
LABELS=['Inhibition','Excitation','Either','Reciprocal','Both free']


def contrast(fixed, free, tol, si_tol):
    """Keep every fixed option. Only add actual sign-crossing moves."""
    take=free[5]>0
    np.testing.assert_allclose(fixed[1],free[1])
    both=(hstack([fixed[0],free[0][:,take]],format='csr'),fixed[1],
          *[np.r_[a,b[take]] for a,b in zip(fixed[2:],free[2:])])
    row={}
    for label,e in [('fixed',fixed),('allowed',both)]:
        A,b,r,m,f,flip,gap=e
        row[label+'_score']=st.joint_floor(e,tol,si_tol)[0]
        for name,loss in [('movement',m),('fraction',f),('cost',m+.1*f),('crossing',flip)]:
            if label=='fixed' and name=='crossing':continue
            row[label+'_'+name]=np.nan
            if row[label+'_score']<=1+1e-8:
                plan=st._transport_plan(A,b,loss,[r,gap],[tol,si_tol])
                row[label+'_'+name]=max(0.,loss@plan)
    for k in ['score','movement','fraction','cost']:
        val=row['fixed_'+k]-row['allowed_'+k]
        if val < -1e-6: raise ValueError('Nested comparison failed')
        row[k]=0. if abs(val)<1e-8 else val
    return row


def compare(z,da,transport):
    tol,si_tol,noise=transport.iloc[0][['tolerance','si_tolerance','noise']]
    controls=z[z.trajectory=='random']
    rows=[]
    for band in ['All ranks','30–90%','Control']:
        src,mobile=(st.cloud(controls,band=(band,)) if band=='30–90%' else (st.cloud(controls),None))
        for mouse in (sorted(controls.animal.unique()) if band=='Control' else da.sort_values('slope').animal):
            if band=='Control':src=st.cloud(controls[controls.animal!=mouse])
            target=st.cloud(z[z.animal==mouse])
            for rule,keep in PAIRS.items():
                fixed,free=[st.edges(src,target,k,noise,movable=mobile) for k in (keep,rule)]
                rows.append(dict(animal=mouse,band=band,model=rule,**contrast(fixed,free,tol,si_tol)))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'C_paired_cost.csv',index=False)
    return d


def plot(d):
    fig,axs=plt.subplots(3,4,figsize=(16,9),layout='constrained',sharey='col',sharex=True)
    with plt.rc_context():
        from pyNeuroDAP import plotScatterBar
    from matplotlib.colors import to_rgba
    for i,(band,frame) in enumerate(d.groupby('band',sort=False)):
        for j,(k,title) in enumerate(zip(['score','movement','fraction','cost'],
                        ['Best mismatch','Current moved','Weight changed','Combined cost'])):
            ax=axs[i,j]
            scale=100 if j in (1,2) else 1
            ax.axhline(0,c='#748697',ls=':',lw=1)
            values = [g[k].dropna().to_numpy()*scale for _,g in frame.groupby('model',sort=False)]
            positions = [x for x,v in enumerate(values) if len(v)]
            col = ['#00796e','#8060ac','#62798c'][i]
            state = np.random.get_state()
            try:
                np.random.seed(666367 + i)
                plotScatterBar([values[x] for x in positions], positions=positions,
                               colors=[to_rgba(col,.42)]*len(positions), style='bar', ax=ax,
                               scatter_size=24, scatter_alpha=.85, error_bar_width=1.5)
            finally:
                np.random.set_state(state)
            for x,v in enumerate(values):
                if j==3 or not len(v):
                    ax.text(x,.97,f'{len(v)}/{frame.animal.nunique()}',transform=ax.get_xaxis_transform(),
                            ha='center',va='top',fontsize=9)
            if i==0:ax.set_title(title)
            unit=['Δ mismatch / tolerance','Δ percentage points','Δ percentage points','Δ combined cost'][j]
            ax.set_ylabel((band+'\n' if j==0 else '')+unit)
            ax.set(xticks=range(5),xticklabels=[f'{a}\n{b}' for a,b in zip(PAIRS,LABELS)],xlim=(-.5,4.5))
            ax.tick_params(axis='x',labelsize=8)
    for ax in axs[-1]:
        lo,hi=ax.get_ylim()
        ax.set_ylim(min(lo,-.06*hi),1.16*hi)
    fig.suptitle('Fixed sign minus switching allowed   ·   positive values favor allowing switches   ·   bar = mean ± SEM')
    return fig


def crossing(d):
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout='constrained',sharex=True)
    for ax,(band,f) in zip(axes,d.groupby('band',sort=False)):
        g=f[f.model=='M6']
        for i,r in enumerate(g.itertuples()):
            if pd.isna(r.allowed_crossing):
                ax.text(.2,i,'Neither fits',va='center',color='#586579')
                continue
            v=100*r.allowed_crossing
            color='#bb5729' if v>1e-6 else '#087c71'
            ax.hlines(i,0,v,color=color,lw=2)
            ax.scatter(v,i,s=36,c=color)
            if v>1e-6:ax.annotate(f'{v:.1f}%',(v,i),xytext=(7,-3),textcoords='offset points')
        ax.set(yticks=range(len(g)),yticklabels=g.animal,title=band,xlabel='Minimum crossing weight (%)')
        ax.set_ylim(len(g)-.45,-.55)
    axes[0].set_xlim(-.7,max(5,d.loc[d.model=='M6','allowed_crossing'].max()*125))
    return fig
