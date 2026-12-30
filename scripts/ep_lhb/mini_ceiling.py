"""Outward amplitude distributions in notebook D."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mini_depth import band_weights, paired_cdf_test
from mini_events import CELL, INK, GRAY, COLORS
from hotspot_dynamics import holm

BANDS = ['all','weak','intermediate','strong']
EDGES = np.r_[np.arange(0,121,4),np.inf]


def compare(sites, windows):
    d=windows.assign(parity=windows.sweep%2)
    by_cell=dict(list(d[d.kind=='baseline'].groupby(CELL)))
    ev=d[d.kind=='hotspot'].merge(band_weights(sites),on=CELL+['spot_idx','parity'],
                                    how='left',validate='m:1').assign(all=1.)
    assert ev[BANDS].notna().all().all()
    rows=[]
    for key,g in ev.groupby(CELL):
        b=by_cell[key]
        if b.positive.count()<20 or g.positive.count()<5:
            continue
        for band in BANDS:
            if band!='all' and (g.loc[g.positive.notna(),BANDS].sum()<=0).any():
                continue
            base=b['positive'].dropna().to_numpy()
            v=g.loc[g['positive'].notna(),['positive',band]]
            v=v[v[band]>0]
            x=v['positive'].to_numpy()
            w=v[band].to_numpy()/v[band].sum()
            rows.append(dict(zip(CELL,key),band=band,event_values=x,
                             event_weights=w,base_values=base,
                             hotspot=np.histogram(x,EDGES,weights=w)[0],
                             reference=np.histogram(base,EDGES)[0]/len(base),
                             tail=w@(x>=60),base_tail=(base>=60).mean()))
    records=pd.DataFrame(rows)
    stats=[]
    for band,g in records.groupby('band'):
        def avg(col):
            return pd.DataFrame(np.stack(g[col]),index=g.animal).groupby(level=0).mean().mean().values
        h,b=avg('hotspot'),avg('reference')
        stats.append(dict(band=band,**paired_cdf_test(g),
                          overlap=np.minimum(h,b).sum(),tail=avg('tail')[0],
                          baseline_tail=avg('base_tail')[0],hotspot=h,reference=b))
    t=pd.DataFrame(stats)
    t['holm']=holm(t.p)
    return t


def histograms(stats):
    fig,axes=plt.subplots(1,4,figsize=(16,3.7),layout='constrained',sharex=True,sharey=True)
    for j,ax in enumerate(axes):
        r=stats[stats.band==BANDS[j]].iloc[0]
        for v,c,name in [(r.reference,GRAY,'Spontaneous'),(r.hotspot,COLORS['positive'],'Hotspot')]:
            ax.bar(EDGES[:-1],100*v,width=4,align='edge',color=c,alpha=.55,label=name)
        ax.set(xlim=(0,124),xticks=[0,30,60,90,120],xticklabels=['0','30','60','90','120+'],
               title=f'{r.band.title()} · {r.mice} mice · {r.cells} cells\nOverlap {r.overlap:.0%}   p {r.p:.3f}   Holm {r.holm:.3f}')
        if j==0: ax.set_ylabel('Detections (%)')
        ax.set_xlabel('Outward amplitude (pA)')
        if r.holm<.05: ax.set_facecolor('#dbf4e9')
    axes[0].legend(frameon=False,fontsize=8)
    return fig


def examples(windows):
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    rows=[]
    for i,animal in enumerate(['CM020','SL455']):
        g=windows[(windows.animal==animal)&(windows.cell==2)]
        for j,sign in enumerate(['positive','negative']):
            ax=axes[i,j]
            for kind,col in [('baseline',GRAY),('hotspot',COLORS[sign])]:
                v=g.loc[g.kind==kind,sign].dropna().abs().sort_values().values
                rows.append(dict(animal=animal,cell=2,polarity=sign,kind=kind,n=len(v),
                                 median=np.median(v),p90=np.quantile(v,.9),p95=np.quantile(v,.95),
                                 maximum=v.max(),at_least_60=(v>=60).sum()))
                ax.step(np.r_[0,v],np.r_[0,100*np.arange(1,len(v)+1)/len(v)],where='post',
                        color=col,lw=2,label=f'{kind.title()} · n={len(v)} · median {np.median(v):.1f} pA')
            ax.set_xscale('symlog',linthresh=20)
            ax.set(xticks=[0,10,20,40,60,100,200,350],xticklabels=['0','10','20','40','60','100','200','350'],
                   xlim=(0,360),ylim=(0,104),ylabel='Detections ≤ amplitude (%)',
                   xlabel='Peak magnitude (pA)',title=f"{animal} cell 2 · {['Outward','Inward'][j]}")
            ax.legend(frameon=False,loc='lower right',fontsize=9)
    return fig,pd.DataFrame(rows)
