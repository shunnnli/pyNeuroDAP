"""Within-cell amplitude and repeat checks for the mini-event notebook."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from pyNeuroDAP.minis import bandpass_filter
from hotspot_dynamics import holm
from mini_events import CELL, SEED, SIGNS, COLORS, NAMES, INK, GRAY, baseline


def baseline_example(src, animal='SL455', cell=2, seconds=4, start=None):
    """Display true unfiltered samples and detected indices on both time scales."""
    r = src['info'].query('animal==@animal and cell==@cell').iloc[0]
    key = (animal, r.results_folder, cell)
    fs = r.fs
    raw = baseline(key)
    ev = src['baseline'].query('animal==@animal and cell==@cell').sort_values('sample')
    if start is None:
        # First complete block with events of both polarities. No amplitude selection.
        block = (ev['sample'] // round(seconds*fs)).astype(int)
        counts = ev.groupby(block).polarity.nunique()
        choices = counts.loc[(counts == 2) & ((counts.index+1)*seconds*fs <= len(raw))]
        start = seconds * (choices.index[0] if len(choices) else counts.idxmax())
    i = round(start*fs)
    j = min(i+round(seconds*fs), len(raw))
    if i < 0 or i >= j:
        raise ValueError('Choose a valid starting time in the baseline pool')
    events = ev[(ev['sample'] >= i) & (ev['sample'] < j)].copy()
    filtered = bandpass_filter(raw-np.nanmedian(raw), fs, src['config'])
    np.testing.assert_allclose(filtered[events['sample']], events.amplitude_pa, atol=1e-7)
    fig = plt.figure(figsize=(14, 7.6), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=[1.12, 1])
    top = fig.add_subplot(grid[0, :])
    top.plot(np.arange(i, j)/fs, raw[i:j], lw=.48, color=INK)
    top.set(title=f'{animal}  ·  cell {cell}  |  Raw baseline current', xlabel='Time in pooled baseline (s)',
            ylabel='Recorded current (pA)', xlim=(i/fs, j/fs))
    for col, sign in enumerate(SIGNS):
        ax = fig.add_subplot(grid[1, col])
        selected = events[events.polarity == sign]
        if selected.empty:
            ax.text(.5,.5,'No detection in this interval',ha='center',transform=ax.transAxes)
            continue
        color = COLORS[sign]
        ix = selected['sample'].to_numpy(int)
        top.scatter(ix/fs, raw[ix], s=52, c=color, marker='v' if col == 0 else '^',
                    edgecolor='white', lw=.6, zorder=3, label=f'{NAMES[sign]}  ·  {len(ix)}')
        # Avoid clipping a zoom at the edge of the displayed overview.
        full = selected[(selected['sample'] > i+.012*fs) & (selected['sample'] < j-.020*fs)]
        if full.empty:
            full = selected
        event = full.iloc[(full.amplitude_pa - selected.amplitude_pa.median()).abs().argmin()]
        p = int(event['sample'])
        k = np.arange(max(0,p-round(.012*fs)), min(len(raw),p+round(.020*fs)+1))
        x = (k-p)*1000/fs
        top.axvspan(k[0]/fs, k[-1]/fs, color=color, alpha=.12)
        ax.plot(x, raw[k]-np.nanmedian(raw), color=GRAY, lw=.75, alpha=.8, label='Raw, median removed')
        ax.plot(x, filtered[k], color=INK, lw=1, label='Detector input')
        ax.axhline(0, color=GRAY, lw=.75)
        ax.axvline(0, color=color, lw=.7, ls=':')
        ax.scatter(0, event.amplitude_pa, c=color, s=55, zorder=4)
        ax.set(title=f'{NAMES[sign]}  ·  {event.amplitude_pa:+.1f} pA at {p/fs:.4f} s',
               xlabel='Time from detected peak (ms)', ylabel='Current (pA)', xlim=(-12,20))
        ax.margins(y=.23)
        ax.legend(frameon=False, fontsize=8, loc='upper right', ncol=2)
    top.legend(loc='lower right', frameon=True, ncol=2)
    return fig


def paired_cells(src, windows, min_base=20, min_response=5, all_retests=False, latency=(1,30)):
    """All rows represent cells. Missing peaks and sweeps without detections stay distinct."""
    rows = []
    ref = src['info'].set_index(CELL)
    for key, block in windows.groupby(CELL):
        base = block[block.kind == 'baseline']
        stim = block[block.kind != 'baseline'] if all_retests else block[block.kind == 'hotspot']
        for sign, suffix in zip(SIGNS, ['min','max']):
            def peaks(frame):
                mask = frame[sign+'_ms'].between(*latency)
                return frame.loc[mask, sign].abs().values
            b, h = peaks(base), peaks(stim)
            original = ref.loc[key]
            row = dict(zip(CELL,key), polarity=sign,
                       original_base=abs(original[f'mini_{suffix}_pa']),
                       original_response=abs(original[f'hotspot_mini_{suffix}_pa']),
                       n_base=len(b), n_response=len(h), base_windows=len(base), stim_windows=len(stim),
                       base_rate=len(b)/len(base), stim_rate=len(h)/len(stim),
                       eligible=len(b)>=min_base and len(h)>=min_response)
            if len(b) and len(h):
                q = np.quantile(b,.9)
                row.update(base=np.median(b), response=np.median(h), q90=q,
                           ratio=np.median(h)/np.median(b), large_rate=np.mean(h>q),
                           base_large=np.mean(b>q))
            rows.append(row)
    return pd.DataFrame(rows)


def paired_test(values, reference=0):
    """Exact two-sided sign test and bootstrap median interval, one number per mouse."""
    v = np.asarray(values.dropna(),float)
    if not len(v):
        return dict(n=0, above=0, value=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    remove = np.isclose(v, reference, rtol=0, atol=1e-12)
    above = (v[~remove] > reference).sum()
    p = binomtest(above, (~remove).sum()).pvalue if not remove.all() else 1.
    idx = np.random.default_rng(SEED).integers(0,len(v),(10000,len(v)))
    lo, hi = np.quantile(np.median(v[idx],axis=1), [.025,.975])
    return dict(n=len(v), above=above, value=np.median(v), lo=lo, hi=hi, p=p)


def mouse_effects(cells):
    g = cells.copy()
    g['original_ratio'] = g.original_response/g.original_base
    g['excess_pp'] = 100*(g.stim_rate-g.base_rate)
    g['large_excess_pp'] = 100*(g.large_rate-g.base_large)
    g.loc[~g.eligible, ['ratio','large_excess_pp']] = np.nan
    return g.groupby(['polarity','animal'])[['original_ratio','excess_pp','ratio','large_excess_pp']].median().reset_index()


def results(mice):
    tests=[]
    for sign, g in mice.groupby('polarity'):
        for metric in ['original_ratio','excess_pp','ratio','large_excess_pp']:
            tests.append(dict(polarity=sign, metric=metric,
                              **paired_test(g[metric], 1 if 'ratio' in metric else 0)))
    table=pd.DataFrame(tests)
    for _, group in table.groupby('metric'):
        table.loc[group.index,'holm'] = holm(group.p)
    return table


def site_checks(windows, min_base=20):
    """Repeated large successes at one coordinate versus independent draws from that cell."""
    rows=[]
    for key, g in windows.groupby(CELL):
        for sign in SIGNS:
            base = g.loc[g.kind=='baseline', sign].abs().dropna().values
            if len(base)<min_base:
                continue
            q = np.quantile(base,.9)
            p = (base>q).mean()
            for spot, v in g[g.kind=='hotspot'].groupby('spot_idx'):
                y = v[sign].dropna().abs().values
                n = len(y)
                # Probability of at least 2 large draws among n detected events.
                null = 1-(1-p)**n-n*p*(1-p)**(n-1) if n >= 2 else 0.
                rows.append(dict(zip(CELL,key), polarity=sign, spot_idx=spot,
                                 detected=n, sweeps=len(v), large=(y>q).sum(), null=null,
                                 ratio=np.median(y)/np.median(base) if n else np.nan))
    return pd.DataFrame(rows)


def repeated_mice(checks):
    d=checks[checks.detected>=2].copy()
    d['observed'] = d.large >= 2
    c=d.groupby(CELL+['polarity'])[['observed','null']].mean()
    m=c.groupby(level=['animal','polarity']).mean().reset_index()
    m['excess_pp']=100*(m.observed-m.null)
    return m


def sensitivity(src, windows):
    rows=[]
    for name, opts in [('Primary',{}),('≥10 responses',{'min_response':10}),
                       ('≥40 baseline events',{'min_base':40}),
                       ('Peak at 5–25 ms',{'latency':(5,25)}),
                       ('All re-tests',{'all_retests':True})]:
        cells = paired_cells(src, windows, **opts)
        for sign, g in mouse_effects(cells).groupby('polarity'):
            rows.append(dict(check=name,polarity=sign,
                             cells=sum(cells.eligible & (cells.polarity==sign)),
                             **paired_test(g.ratio,1)))
    return pd.DataFrame(rows)


def pair_scatter(ax, d, sign, x, y, header):
    g=d.dropna(subset=[x,y])
    color = COLORS[sign]
    maxval=max(g[x].max(),g[y].max())*1.05
    ax.plot([0,maxval],[0,maxval],ls='--',color=GRAY,lw=1.2,label='Equal medians')
    ax.scatter(g[x],g[y],color=color,s=35,alpha=.76,edgecolors='white',lw=.6)
    ax.set(xlim=(0,maxval),ylim=(0,maxval),xlabel='Baseline median |peak| (pA)',
           ylabel='Hotspot median |peak| (pA)',title=header)
    ax.text(.96,.065,f'{len(g)} cells  ·  {g.animal.nunique()} mice',ha='right',transform=ax.transAxes,fontsize=9)
    ax.set_aspect('equal', adjustable='box')


def paired_figure(cells):
    fig,axes=plt.subplots(2,3,figsize=(13.6,8.4),layout='constrained')
    for row,sign in zip(axes,SIGNS):
        g=cells[cells.polarity==sign]
        name=NAMES[sign]
        pair_scatter(row[0],g,sign,'original_base','original_response',name+'  ·  source method')
        pair_scatter(row[1],g[g.eligible],sign,'base','response',name+'  ·  matched windows')
        ax=row[2]
        data=g[g.eligible].groupby('animal').ratio.median().sort_values()
        ax.axvline(1,ls='--',lw=1,color=GRAY)
        ax.hlines(np.arange(len(data)),1,data.values,color=COLORS[sign],alpha=.45,lw=1.4)
        ax.scatter(data.values,np.arange(len(data)),color=COLORS[sign],s=26)
        t=paired_test(data,1)
        ax.set(yticks=np.arange(len(data)),yticklabels=data.index,xlabel='Hotspot / baseline median |peak|',
               title=f"{name}  ·  median {t['value']:.2f}×  (n = {t['n']})")
        ax.tick_params(axis='y',labelsize=8)
        ax.set_xlim(left=0)
    return fig


def timing_figure(windows,mice):
    fig, axes = plt.subplots(2, 2, figsize=(12,6.6),layout='constrained',width_ratios=[1.5,1])
    edges = np.arange(0,31,2)
    for row,sign in zip(axes,SIGNS):
        color=COLORS[sign]
        for name,tone,label in [('baseline',GRAY,'Pseudo-stimulus'),('hotspot',color,'Hotspot')]:
            group=windows[windows.kind==name]
            rates=pd.DataFrame([dict(animal=key[0],**{str(i):v for i,v in enumerate(
                100*np.histogram(d[sign+'_ms'].dropna(),edges)[0]/len(d))})
                for key,d in group.groupby(CELL)]).groupby('animal').mean()
            x=(edges[1:]+edges[:-1])/2
            y=rates.mean().values
            sem=rates.sem().values
            row[0].fill_between(x,y-sem,y+sem,color=tone,alpha=.2,lw=0)
            row[0].plot(x,y,'o-',ms=4,lw=1.6,c=tone,label=label)
        row[0].set(title=NAMES[sign]+'  ·  peak timing',ylabel='Windows with a peak (%)',
                   xlabel='Peak time from real or pseudo onset (ms)',xlim=(0,30))
        row[0].legend(frameon=False,fontsize=9)
        ax=row[1]
        g=mice[mice.polarity==sign].sort_values('excess_pp')
        ax.axhline(0,c=GRAY,ls=':',lw=1)
        ax.bar(np.arange(len(g)),g.excess_pp,color=color,alpha=.85)
        ax.set(xticks=np.arange(len(g)),xticklabels=g.animal,ylabel='Hotspot − baseline (pp)',
               title=f'{NAMES[sign]}  ·  median excess {g.excess_pp.median():+.1f} pp')
        ax.tick_params(axis='x',labelrotation=60,labelsize=8)
    return fig


def distributions(windows,cells):
    fig, axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    grouped=dict(list(windows.groupby(CELL)))
    for ax, sign in zip(axes,SIGNS):
        keys=cells[(cells.polarity==sign)&cells.eligible][CELL].itertuples(index=False,name=None)
        x=np.geomspace(.2,8,220)
        values=[]
        for key in keys:
            g=grouped[key]
            ref=g.loc[g.kind=='baseline',sign].abs().median()
            for kind in ('baseline','hotspot'):
                v=np.sort(g.loc[g.kind==kind,sign].dropna().abs().values/ref)
                values.append((key[0],kind,np.searchsorted(v,x,side='right')/len(v)))
        for kind,tone,label in [('baseline',GRAY,'Spontaneous'),('hotspot',COLORS[sign],'Hotspot')]:
            df=pd.DataFrame([v for _,k,v in values if k==kind],index=[a for a,k,v in values if k==kind])
            m=df.groupby(level=0).mean()
            avg,se=m.mean().values,m.sem().values
            ax.plot(x,avg,c=tone,lw=2,label=label)
            ax.fill_between(x,avg-se,avg+se,color=tone,alpha=.18,lw=0)
        ax.axvline(1,ls=':',c=INK,lw=.9)
        ax.set(xscale='log',ylim=(-.02,1.04),xlim=(.25,8),xlabel='|Peak| / cell baseline median',
               ylabel='Cumulative fraction',title=NAMES[sign]+'  ·  matched detections')
        ax.set_xticks([.25,.5,1,2,4,8],labels=['0.25','0.5','1','2','4','8'])
        ax.legend(frameon=False,loc='lower right')
    return fig


def repeat_figure(checks, m):
    fig, axes=plt.subplots(2,2,figsize=(13,7.8),layout='constrained')
    for row,sign in zip(axes,SIGNS):
        color=COLORS[sign]
        g=checks[checks.polarity==sign]
        a=row[0]
        counts=g.detected.clip(upper=5).value_counts().reindex(range(6),fill_value=0)
        bars=a.bar(range(6),counts,color=[GRAY,GRAY]+[color]*4,alpha=.84)
        a.bar_label(bars,padding=3,fontsize=9)
        a.set(xticks=range(6),xticklabels=['0','1','2','3','4','≥5'],ylim=(0,counts.max()*1.18),
              xlabel='Detected sweeps per hotspot',ylabel='Hotspots',title=NAMES[sign]+'  ·  repeat coverage')
        a=row[1]
        v=m[m.polarity==sign].sort_values('excess_pp')
        i=np.arange(len(v))
        a.vlines(i,100*v.null,100*v.observed,color='#b5c3ce',lw=2)
        a.scatter(i,100*v.null,color=INK,marker='_',s=100,lw=2,label='One-draw expectation')
        a.scatter(i,100*v.observed,color=color,s=32,label='Observed')
        a.set(xticks=i,xticklabels=v.animal,ylim=(-5,115),ylabel='Sites with ≥2 large events (%)',
              title=NAMES[sign]+'  ·  sites with ≥2 detections')
        a.tick_params(axis='x',labelrotation=45,labelsize=8)
        a.legend(ncol=2,frameon=False,fontsize=8,loc='upper left')
    return fig


def sensitivity_figure(tests):
    fig,axes=plt.subplots(1,2,figsize=(13.6,4.1),layout='constrained',sharex=True)
    limit=tests.hi.max()
    for ax,sign in zip(axes,SIGNS):
        g=tests[tests.polarity==sign]
        ax.axvline(1,c=GRAY,ls='--',lw=1)
        for i,r in enumerate(g.itertuples()):
            ax.hlines(i,r.lo,r.hi,color=COLORS[sign],lw=2)
            ax.scatter(r.value,i,c=COLORS[sign],s=38)
            ax.text(limit*1.04,i,f'{r.value:.2f}×',va='center',fontsize=9)
        ax.set(yticks=range(len(g)),yticklabels=[f'{r.check}  ({r.cells} cells, {r.n} mice)' for r in g.itertuples()],
               title=NAMES[sign],xlabel='Median ratio  ·  mouse bootstrap 95% interval',xlim=(0,limit*1.3))
        ax.invert_yaxis()
    return fig


def equivalence(mice, factors=(1.1, 1.25, 1.5, 2)):
    """Two one-sided exact sign tests per margin, counting boundary ties against inclusion."""
    rows = []
    for sign, g in mice.groupby('polarity'):
        ratios = g.ratio.dropna()
        n = len(ratios)
        if not n:
            raise ValueError('No eligible mice for ' + sign)
        for factor in factors:
            lower = binomtest((ratios > 1/factor).sum(), n, .5, alternative='greater').pvalue
            upper = binomtest((ratios < factor).sum(), n, .5, alternative='greater').pvalue
            rows.append(dict(polarity=sign, n=n, factor=factor, p_lower=lower,
                             p_upper=upper, p=max(lower, upper)))
    result = pd.DataFrame(rows)
    result['holm'] = holm(result.p)
    return result


def margin_figure(margins):
    from matplotlib.colors import ListedColormap
    table = margins.pivot(index='polarity', columns='factor', values='holm').loc[list(SIGNS)]
    fig, ax = plt.subplots(figsize=(10.5, 2.6), layout='constrained')
    ax.imshow(table.values < .05, cmap=ListedColormap(['#f0f3f6', '#bde4d5']),
              aspect='auto', vmin=0, vmax=1)
    for (i, j), value in np.ndenumerate(table.values):
        label = 'p < 0.001' if value < .001 else f'p = {value:.3f}'
        ax.text(j, i, label, ha='center', va='center', color=INK,
                weight='bold' if value < .05 else 'normal')
    ax.set(xticks=range(len(table.columns)),
           xticklabels=[f'{f:g}×   ({1/f:.2f}–{f:.2f})' for f in table.columns],
           yticks=[0, 1], yticklabels=[NAMES[s] for s in SIGNS],
           title='Is the median ratio inside the range?   ·   Green indicates Holm p < 0.05',
           xlabel='Allowed factor and corresponding ratio range')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    return fig


def excess_by_size(windows, min_base=20):
    """Rate differences per window, preserving misses and negative excesses."""
    rows = []
    for key, g in windows.groupby(CELL):
        baseline_rows = g[g.kind == 'baseline']
        stim_rows = g[g.kind == 'hotspot']
        for sign in SIGNS:
            ref = baseline_rows[sign].abs().dropna()
            if len(ref) < min_base:
                continue
            edges = np.r_[0., ref.quantile([.25, .5, .75]).values, np.inf]
            for start in (1, 15):
                def rates(frame):
                    peaks = frame.loc[frame[sign+'_ms'].between(start, 30), sign].abs()
                    return 100*np.histogram(peaks, bins=edges)[0]/len(frame)
                b, h = rates(baseline_rows), rates(stim_rows)
                if not b.sum():
                    continue
                delta = h - b
                expected = delta.sum()*b/b.sum()
                for i in range(4):
                    rows.append(dict(zip(CELL, key), polarity=sign, start=start,
                                     quartile=i+1, excess=delta[i], expected=expected[i]))
    return pd.DataFrame(rows)


def excess_figure(data):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 6.6), layout='constrained', sharey='row')
    for row, sign in zip(axes, SIGNS):
        for ax, start in zip(row, (1, 15)):
            d = data[(data.polarity == sign) & (data.start == start)]
            mice = d.groupby(['animal', 'quartile'])[['excess', 'expected']].mean()
            summary = mice.groupby(level='quartile').mean()
            se = mice.groupby(level='quartile').excess.sem()
            x = np.arange(4)
            ax.axhline(0, color=GRAY, lw=.85)
            ax.bar(x, summary.excess, yerr=se, capsize=3, color=COLORS[sign], alpha=.8,
                   label='Observed excess', error_kw={'lw': 1.1})
            ax.scatter(x, summary.expected, marker='_', s=480, lw=2, color=INK,
                       label='Expected from baseline sizes', zorder=4)
            ax.set(title=f'{NAMES[sign]}  ·  {start}–30 ms  ·  {d.animal.nunique()} mice',
                   xticks=x, xticklabels=['Q1  ·  smallest', 'Q2', 'Q3', 'Q4  ·  largest'],
                   ylabel='Hotspot − baseline (pp)')
            ax.margins(y=.16)
    fig.legend([axes[0,0].collections[-1], axes[0,0].containers[-1], axes[1,0].containers[-1]],
               ['Expected from baseline sizes', 'Inward excess', 'Outward excess'],
               ncol=3, loc='outside lower center', frameon=False)
    return fig
