"""Full mean and response-conditioned Figure 5 analyses in notebook B."""
import numpy as np
import pandas as pd
import intermediate_maps as im
from analysis import OUT
from release_bands import training_peaks, partitions, sw, source
import unified as un

TITLES = {
    "sum_full": "All sweeps   ·   rank by I + E",
    "net_full": "All sweeps   ·   rank by absolute net contribution",
    "sum_splits": "All balanced splits   ·   rank by I + E, score opposite repeats",
    "net_hits": "Successful sweeps only   ·   rank by absolute net contribution",
    "sum_hits": "Successful sweeps only   ·   rank by I + E",
    "sum_matched": "All sweeps at sites with ≥1 success   ·   rank by I + E",
    "sum_rank_hits": "Rank on successful sweeps   ·   score all sweeps at the same sites",
    "sum_hits3": "Successful sweeps only   ·   sites with ≥3 successes",
}


def collect(rows, dec, rule, animal, cell, strength, q, si):
    # Each row is one full map or one directed partition of the map.
    n = q.shape[1]
    if not n:
        return
    assert np.isfinite(q+si+strength).all()
    net = q / abs(q).sum(axis=1, keepdims=True)
    drive = np.einsum("fn,fnd->fd",net,im.weights(strength,10))
    np.testing.assert_allclose(drive.sum(1), net.sum(1), atol=1e-10)
    dec.append([rule,animal,cell,*drive.mean(0)])
    bins = im.weights(strength)
    for name, b in im.BANDS.items():
        w = bins[:,:,b]
        a = w * 5/n
        mu = (a*si).sum(1)
        sd = np.sqrt((a*(si-mu[:,None])**2).sum(1))
        rows.append([rule,animal,cell,name,(w*net).sum(1).mean(),
                     50*((np.sign(q)+1)*a).sum(1).mean(),
                     sd.mean() if n>=10 else np.nan,mu.mean()])


def run(sites,traces,percentile=None,select_ms=None,minimum=1):
    """`percentile` replaces the saved H5 cutoffs with that percentile of each map's control peaks, per direction.

    `select_ms` is the window a sweep must cross in to count as a success (default: the full response window).
    With `percentile`, successes and their values follow the default pipeline of `unified.py`: one
    preprocessing, crossings separate from pre-stimulus events, single-sample peaks of the smoothed mean.
    The all-sweep and split rules keep the source measurements of the original site table.
    `minimum` is the number of successes a site needs to enter the success-based rules.
    """
    # Match the original QC hotspot IDs before considering any sweep-level successes.
    keys = [*im.LEVEL, "spot_idx", "spot_order"]
    original = pd.read_csv(OUT / "sites.csv")
    original = original[original.animal.isin(traces) & original.is_hotspot]
    pd.testing.assert_frame_equal(original[keys].sort_values(keys).reset_index(drop=True),
                                  sites[keys].sort_values(keys).reset_index(drop=True))
    ns,_ = source()
    cache = pd.read_pickle(OUT/'qc_hotspot_trace_cache.pkl')
    rows,dec,details = [],[],[]
    for key,g in sites.groupby(im.LEVEL):
        m,_,c,_,_ = key
        n=int(g.n_sweeps.iloc[0])
        masks=np.array([a for a,_ in partitions(n)])
        assert np.array_equal(masks[1::2],~masks[::2])
        net,total,sign,hits=[],[],[],[]
        if percentile is not None:
            pooled=[un.window_peaks(*un.preprocess(sw.trace(cache,r)),un.CONTROL_MS) for r in g.itertuples()]
            cuts=[np.percentile(np.concatenate([p[k] for p in pooled]),percentile) for k in (0,1)]
        for r in g.itertuples():
            rec=sw.trace(cache,r)
            t,y=rec["time_ms"],rec["traces"]
            _,_,outward,inward,_,_=sw.sweep_peaks(rec,response=select_ms)
            out_cut,in_cut=(r.out_cut,r.in_cut) if percentile is None else cuts
            hit=(outward>out_cut)|(inward>in_cut)
            assert percentile is not None or select_ms is not None or hit.sum()==r.successes
            if percentile is not None:
                smooth=un.preprocess(rec)
                hit=un.kept(*smooth,out_cut,in_cut,select_ms or sw.RESPONSE_MS)
            # Slot 0 = all repeats. Slot 1 is masked below if no success.
            use=np.vstack([np.ones(n,bool),hit if hit.any() else np.ones(n,bool),masks])
            q=training_peaks(rec,use,ns)
            z=use.astype(float) @ y[:,(t>=0)&(t<=50)] / use.sum(1)[:,None]
            i,e=abs(z.max(1)),abs(z.min(1))
            si=(i-e)/(i+e)
            np.testing.assert_allclose([q[0],(i+e)[0],si[0]],[r.q,r.total_peak,r.peak_SI],atol=1e-8)
            if percentile is not None and hit.any():
                i1,e1,q1=un.measure_masks(smooth[0],smooth[1],hit)
                q[1],i[1],e[1]=q1[0],i1[0],e1[0]
                si=(i-e)/(i+e)
            net.append(q)
            total.append(i+e)
            sign.append(si)
            hits.append(hit.sum())
            details.append([m,c,r.spot_idx,n,hit.sum(),q[0],(i+e)[0],si[0],
                            *( [q[1],(i+e)[1],si[1]] if hit.any() else [np.nan]*3 )])
        q,u,si=[np.array(v).T for v in (net,total,sign)]
        hits=np.array(hits)
        for rule,rank,score,least in [
            ('sum_full',0,0,0),('net_full',0,0,0),('sum_matched',0,0,minimum),
            ('sum_rank_hits',1,0,minimum),('sum_hits',1,1,minimum),('net_hits',1,1,minimum),('sum_hits3',1,1,3)]:
            keep=hits>=least
            strength=q if rule.startswith('net_') else u
            collect(rows,dec,rule,m,c,strength[[rank]][:,keep],q[[score]][:,keep],si[[score]][:,keep])
        other=np.arange(len(masks)) ^ 1
        collect(rows,dec,'sum_splits',m,c,u[2:],q[2:][other],si[2:][other])
    mice,tests,heat=im.summarize_scores(rows,dec,traces)
    detail=pd.DataFrame(details,columns=['animal','cell','spot_idx','sweeps','hits','q','sum','si',
                                         'q_hit','sum_hit','si_hit'])
    detail["is_hotspot"] = True
    detail["scorable"] = detail.hits.gt(0)
    denom = detail.groupby(["animal","cell"]).q_hit.transform(lambda x: x.abs().sum())
    detail["contribution_hit"] = detail.q_hit / denom
    for name,frame in [('mice',mice),('tests',tests),('heat',heat),('sites',detail)]:
        frame.to_csv(OUT/f'B_sweeps_{name}.csv',index=False)
    return mice,tests,heat,detail
