"""Notebook C, H4d–f. Best possible selective replacement of observed map weight."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import hstack, csr_matrix
import switch_transport as st
from analysis import OUT

FAMILY = ['M6','M6a','M6c']
COLORS = ['#687689','#c36322','#00796e']
ALL = st.MODELS


project = st.project


def problem(source, target, rule, tol, si_tol):
    """Add zero-error unmatched edges, one for each source/target combination."""
    A,b,r,_,_,_,g = st.edges(source,target,rule,0.)
    n = len(source[1])*len(target[1])
    # The extra block represents source mass hidden AND equal target mass revealed.
    # No physical sign change is attributed to that part of the pairing.
    A = hstack([A,A[:,:n]],format='csr')
    return (A,b,np.r_[r/tol,np.zeros(n)],np.r_[g/si_tol,np.zeros(n)],
            np.r_[np.zeros(len(r)),np.ones(n)])


def required(e):
    A,b,r,g,removed = e
    plan = st._transport_plan(A,b,removed,[r,g],[1.,1.])
    return max(0.,float(removed@plan))


def score(e, budget):
    A,b,r,g,removed = e
    if not 0 <= budget <= 1:
        raise ValueError('Visibility budget must be between 0 and 1')
    plan = st._transport_plan(hstack([A,csr_matrix((len(b),1))]),b,np.r_[np.zeros(len(r)),1.],
                              [np.r_[r,-1.],np.r_[g,-1.],np.r_[removed,0.]],[0.,0.,budget])
    return max(0.,float(plan[-1]))


def fit(sites, da, transport):
    controls=sites[sites.trajectory=='random']
    names=sorted(controls.animal.unique())
    start=st.cloud(controls)
    pools={m:st.cloud(controls[controls.animal!=m]) for m in names}
    tol,si_tol=transport.iloc[0][['tolerance','si_tolerance']]
    ref=transport.query("price=='Both' and cap==1").set_index(['animal','model']).ratio
    rows,curves,sensitivity=[],[],[]
    for m in [*da.sort_values('slope').animal,*names]:
        control=m in pools
        source=pools[m] if control else start
        target=st.cloud(sites[sites.animal==m])
        for rule in ALL:
            e=problem(source,target,rule,tol,si_tol)
            initial=score(e,0.)
            if not control:
                np.testing.assert_allclose(initial,ref.loc[m,rule],atol=1e-6)
            need=required(e) if initial>1+1e-8 else 0.
            row=dict(animal=m,control=control,model=rule,initial=initial,required=need)
            rows.append(row)
            grid=np.unique(np.r_[np.arange(0,.501,.025),need])
            values=[initial if h==0 else score(e,h) for h in grid]
            assert np.max(np.diff(values))<1e-6
            if need>0:
                np.testing.assert_allclose(values[list(grid).index(need)],1.,atol=1e-6)
            curves.extend(dict(**row,budget=h,ratio=v) for h,v in zip(grid,values))
        if not control:
            for omitted,sub in pools.items():
                e=problem(sub,target,'M6c',tol,si_tol)
                sensitivity.append(dict(animal=m,omitted=omitted,initial=score(e,0.),required=required(e)))
    summary,lines,checks=map(pd.DataFrame,[rows,curves,sensitivity])
    wide=summary.pivot(index='animal',columns='model',values='initial')
    assert (wide.M6c<=wide.M6a+1e-6).all()
    for label,frame in [('thresholds',summary),('curves',lines),('pools',checks)]:
        frame.to_csv(OUT/f'C_visibility_{label}.csv',index=False)
    return summary,lines,checks


def projection_figure(summary):
    fig,(ax,b)=plt.subplots(1,2,figsize=(13,4.6),width_ratios=[1,2],layout='constrained')
    x=np.array([[2.,8.]])
    y=np.array([[12.,4.]])
    cap=list(st.actions(x,y,'M6a'))[-1][0]
    boundary=project(x,y)[0]
    ax.fill_between([0,13],[0,13],13,color='#edf5f7')
    ax.plot([0,13],[0,13],':',color=COLORS[0])
    ax.plot(*np.vstack([x,y]).T,'--',color=COLORS[0],lw=1)
    ax.plot(*np.vstack([x,boundary]).T,color=COLORS[2],lw=1.4)
    for pt,name,c,offset in [(x[0],'Start',COLORS[2],(-10,10)),(y[0],'Target / M6',COLORS[0],(-68,-18)),
                              (cap,'M6a',COLORS[1],(-36,-14)),(boundary,'M6c limit',COLORS[2],(4,10))]:
        ax.scatter(*pt,s=45,c=c,zorder=3)
        ax.annotate(name,pt,xytext=offset,textcoords='offset points',color=c,fontsize=9)
    ax.set(xlim=(0,13),ylim=(0,13),xlabel='Inhibitory peak (pA)',ylabel='Excitatory peak (pA)',
           title='One hypothetical pairing')
    ax.set_aspect('equal')
    d=summary[~summary.control]
    names=d.animal.unique()
    for j,(rule,color) in enumerate(zip(FAMILY,COLORS)):
        y=d[d.model==rule].set_index('animal').loc[names,'initial']
        b.scatter(np.arange(len(y))+(j-1)*.17,y,s=32,color=color,label=rule)
    b.axhline(1,color='#334455',ls='--',lw=1)
    b.set(xticks=np.arange(len(names)),xticklabels=names,ylim=(-.09,3.05),
          title='All observed weight retained',ylabel='Minimum mismatch / tolerance',
          xlabel='DA mice from falling to rising slope')
    b.legend(ncol=4,loc='upper left',frameon=False)
    return fig


def curves(lines,control=False,family='M6'):
    """One panel per animal. Keep a separate threshold key so coincident curves remain readable."""
    groups={'M6':FAMILY,'M1':['M1','M1a','M1c'],'M2':['M2','M2a','M2c'],
            'M3':['M3','M3a','M3c'],'M4':['M4','M5','M5c']}
    rules=groups[family]
    d=lines[(lines.control==control)&lines.model.isin(rules)]
    names=d.animal.unique()
    rows=(len(names)+1)//2
    fig,axes=plt.subplots(rows,2,figsize=(14,2.65*rows),squeeze=False,layout='constrained')
    ymax=max(1.4,d.ratio.max()*1.11)
    for ax,animal in zip(axes.flat,names):
        ax.axhspan(0,1,color='#edf7f4')
        ax.axhline(1,color='#334455',ls=':',lw=1.1)
        for j,rule in enumerate(rules):
            g=d[(d.animal==animal)&(d.model==rule)].sort_values('budget')
            need=g.required.iloc[0]*100
            ax.plot(g.budget*100,g.ratio,color=COLORS[j],lw=[2,3,1.9,1.65][j],
                    ls=['-','-','--'][j],label=f'{rule}   {need:.1f}%')
            if need>0:
                ax.scatter(need,1,marker=['o','o','x'][j],s=44,color=COLORS[j],zorder=5)
        ax.set(xlim=(-.5,50),ylim=(-.09,ymax),title=animal,xticks=np.arange(0,51,10))
        ax.legend(title='Minimum needed',loc='center left',bbox_to_anchor=(1,.5),
                  frameon=False,fontsize=9,title_fontsize=9,labelcolor='linecolor',handlelength=1.7)
    for ax in list(axes.flat)[len(names):]:
        ax.axis('off')
    fig.supxlabel('Maximum visible map weight replaced (%)')
    fig.supylabel('Minimum mismatch / tolerance')
    return fig


def thresholds(summary):
    fig,axes=plt.subplots(2,1,figsize=(14,8),height_ratios=[2,1],layout='constrained')
    for ax,ctrl in zip(axes,[False,True]):
        d=summary[summary.control==ctrl]
        g=d.pivot(index='animal',columns='model',values='required').loc[d.animal.unique(),ALL]*100
        ax.imshow(g,aspect='auto',cmap='YlOrRd',vmin=0,vmax=30)
        for (i,j),v in np.ndenumerate(g.values):
            ax.text(j,i,f'{v:.1f}' if v else '0',va='center',ha='center',fontsize=9,
                    color='white' if v>18 else '#192f42' if v else '#858888')
        ax.set(xticks=range(len(ALL)),xticklabels=ALL,yticks=range(len(g)),yticklabels=g.index,
               title=('Held-out random controls' if ctrl else 'DA mice')+'   ·   minimum replacement (%)')
        ax.xaxis.tick_top()
        for k in [2.5,5.5,8.5,11.5]:
            ax.axvline(k,color='white',lw=2)
    return fig


def calibration(summary, checks):
    fig,(ax,b)=plt.subplots(1,2,figsize=(13,4.5),layout='constrained',width_ratios=[1.35,1])
    ctr=summary[summary.control]
    for j,(rule,color) in enumerate(zip(FAMILY,COLORS)):
        g=ctr[ctr.model==rule]
        ax.scatter(np.arange(len(g))+(j-1)*.15,g.initial,c=color,label=rule,s=38)
    ax.axhline(1,color='#334455',ls='--',lw=1)
    ax.set(xticks=range(len(g)),xticklabels=g.animal,ylim=(-.08,max(2.2,g.initial.max()*1.2)),
           title='Can four controls reproduce the fifth?',ylabel='Mismatch at zero replacement / tolerance')
    ax.legend(ncol=4,frameon=False,fontsize=9,loc='upper left')
    names=summary.loc[~summary.control,'animal'].unique()
    for i,omitted in enumerate(checks.omitted.unique()):
        r=checks[checks.omitted==omitted].set_index('animal').loc[names]
        b.scatter(100*r.required,np.arange(len(names))+(i-2)*.115,c='#8ea4b8',s=16,
                  label='Four controls' if not i else None)
    full=summary[(~summary.control)&(summary.model=='M6c')].set_index('animal').loc[names]
    b.scatter(100*full.required,np.arange(len(names)),marker='D',s=35,c=COLORS[2],label='Five controls')
    b.set(yticks=range(len(names)),yticklabels=names,xlabel='M6c minimum replacement (%)',
          title='Sensitivity to the starting pool')
    b.invert_yaxis()
    b.legend(frameon=False,fontsize=9,loc='upper right')
    return fig


def export_curves(lines):
    """Save all families without changing the notebook's current plot selection."""
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(OUT/'C_H4_visibility_curves.pdf') as pdf:
        for family in ['M6','M1','M2','M3','M4']:
            for ctrl in [False,True]:
                fig=curves(lines,control=ctrl,family=family)
                fig.suptitle(f"{family} family · {'Held-out controls' if ctrl else 'DA mice'}",
                             fontsize=15,fontweight='bold')
                pdf.savefig(fig)
                plt.close(fig)
