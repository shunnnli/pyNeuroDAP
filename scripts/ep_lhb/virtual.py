"""Virtual fixed-sign experiments for H6 in notebook C.

A latent input is a pair of event processes at one site: inhibitory events and excitatory
events, each with a probability per sweep, a list of sizes and latencies, and a unitary
waveform. Its sign is the sign of its noise-free expected waveform under C's peak definition.
A virtual sweep is the events that occur plus a stretch of the same cell's own baseline
recording. Everything downstream is the real pipeline (`unified.py`): sweeps are levelled and
smoothed, retained when a peak in the selection window exceeds the percentile cut of the cell's own
no-stimulus peaks and is not the tail of a pre-stimulus event, the mean of the retained sweeps gives
I and E, and an input with no retained sweep is missing from its map.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

import crossing as cx
import mini_events as me
import switch_transport as st
from analysis import OUT
from sites import CELL, LEVEL
from switching import CONTROL_MS, robust_sd
import retained
import unified as un

RESPONSE_MS = retained.SELECT_MS  # sweeps are selected on this window

DT = .1
T = np.round(np.arange(1301) * DT - 30, 1)
PRE = (T >= un.BASELINE_MS[0]) & (T <= un.BASELINE_MS[1])  # baseline of the unified preprocessing
EARLY = (T >= un.PRESTIM_MS[0]) & (T <= un.PRESTIM_MS[1])
ONSET = (T >= un.ONSET_MS[0]) & (T <= un.ONSET_MS[1])
WIN = slice(300, 801)  # 0 to 50 ms, the peak window of C
RESP = (T >= RESPONSE_MS[0]) & (T <= RESPONSE_MS[1])
CTRL = (T >= CONTROL_MS[0]) & (T <= CONTROL_MS[1])
R0, C0 = int(np.flatnonzero(RESP)[0]), int(np.flatnonzero(CTRL)[0])
KERNEL = (100, 400)  # samples kept before and after an event's peak
PCT, MIN_SUCCESS = retained.PERCENTILE, 3
GRADED = 50  # samples of smoothing for the graded remainder, 5 ms
CAP = np.log(4.)  # largest within-sign change of a rate or a size in the plasticity nulls


def smooth(y, width=10):
    """The 1 ms moving mean of switching.sweep_peaks, for any stack of sweeps."""
    pad = np.pad(y, [(0, 0)] * (y.ndim - 1) + [(width // 2 + 1, width - width // 2 - 1)])
    c = np.cumsum(pad, axis=-1)
    return (c[..., width:] - c[..., :-width]) / width


def sweep_stats(y):
    """`unified.preprocess` on a stack of sweeps, with peaks in the response, pre-stimulus and no-stimulus windows."""
    y = y - np.median(y[..., PRE], axis=-1, keepdims=True)
    s = smooth(y)
    s = s - np.median(s[..., PRE], axis=-1, keepdims=True)
    a, b, e = s[..., RESP], s[..., CTRL], s[..., EARLY]
    return SimpleNamespace(level=y, smooth=s, inh=a.max(-1), exc=-a.min(-1), t_inh=a.argmax(-1) + R0, t_exc=a.argmin(-1) + R0,
                           null_inh=b.max(-1), null_exc=-b.min(-1), pre_inh=e.max(-1), pre_exc=-e.min(-1),
                           onset=np.median(s[..., ONSET], axis=-1))


def counted(s, out_cut, in_cut):
    """Outward and inward crossings that count under `unified.fresh_crossing`."""
    hit_i = (s.inh > out_cut) & (~(s.pre_inh > out_cut) | (s.inh - s.onset > out_cut))
    hit_e = (s.exc > in_cut) & (~(s.pre_exc > in_cut) | (s.exc + s.onset > in_cut))
    return hit_i, hit_e


def cut(v):
    return np.percentile(v, PCT)


def build(z, cap_artifacts=None):
    """Estimate the latent inputs, the unitary waveforms and the background of every cell."""
    z = z.reset_index(drop=True)
    # All QC sweeps of every retained site, so that failures are modelled.
    cache = pd.read_pickle(retained.FULL_CACHE)
    sweeps = [np.asarray(cache[k]["traces"], np.float32) for k in z[cx.KEYS].itertuples(index=False, name=None)]
    for k in z[cx.KEYS].head(3).itertuples(index=False, name=None):
        np.testing.assert_allclose(cache[k]["time_ms"], T, atol=1e-6)
    stats = [sweep_stats(y) for y in sweeps]
    n = np.array([len(y) for y in sweeps])
    cell_id = z.groupby(CELL, sort=False).ngroup().to_numpy()
    cells = z.groupby(CELL, sort=False).first().index.tolist()
    # Success cuts per map, exactly as in the retained-sweep rule: the no-stimulus pool covers every
    # hotspot of the map, including those with no retained sweep.
    frame = pd.read_csv(OUT / "hotspot_metrics_df.csv")
    _, pooled = retained.detect(frame, cache)
    pooled = {tuple(r): pooled[i] for i, r in zip(frame.index, frame[cx.KEYS].itertuples(index=False, name=None))}
    out_cut, in_cut = np.array([pooled[k] for k in z[cx.KEYS].itertuples(index=False, name=None)]).T
    hit_i, hit_e = map(list, zip(*[counted(s, a, b) for s, a, b in zip(stats, out_cut, in_cut)]))
    k_i, k_e = np.array([h.sum() for h in hit_i]), np.array([h.sum() for h in hit_e])
    both = np.array([(a & b).sum() for a, b in zip(hit_i, hit_e)])
    null_i = np.array([(s.null_inh > c).mean() for s, c in zip(stats, out_cut)])
    null_e = np.array([(s.null_exc > c).mean() for s, c in zip(stats, in_cut)])
    # Unitary waveforms: clear events, aligned on their peak and scaled to unit size.
    kernels = {}
    for name, hits, sign, cuts in [("inh", hit_i, 1, out_cut), ("exc", hit_e, -1, in_cut)]:
        parts = []
        for s, h, c in zip(stats, hits, cuts):
            amp = getattr(s, name)
            when = getattr(s, "t_" + name)
            for j in np.flatnonzero(h & (amp > 2 * c)):
                parts.append(sign * s.level[j, when[j] - KERNEL[0]:when[j] + KERNEL[1] + 1] / amp[j])
        u = np.median(np.stack(parts), axis=0)
        u = u - u[:30].mean()
        u[-50:] *= np.cos(np.linspace(0, np.pi / 2, 50)) ** 2
        u[:30] *= np.sin(np.linspace(0, np.pi / 2, 30)) ** 2
        kernels[name] = (sign * u / u[KERNEL[0]]).astype(np.float32)
        kernels[name + "_events"] = len(parts)
    # Event lists per site: size and peak time of every success. Empty lists borrow the cell's pool.
    events = {}
    for name, hits in [("inh", hit_i), ("exc", hit_e)]:
        own = [np.c_[getattr(s, name)[h], getattr(s, "t_" + name)[h]] for s, h in zip(stats, hits)]
        pooled = {c: np.concatenate([own[j] for j in np.flatnonzero(cell_id == c)]) for c in range(len(cells))}
        everything = np.concatenate(own)
        events[name] = [e if len(e) else (pooled[c] if len(pooled[c]) else everything) for e, c in zip(own, cell_id)]
    # Rates: corrected for the cell's no-stimulus rate, because spontaneous events arrive with the background.
    p = {}
    cell_null = {}
    for name, k, null in [("inh", k_i, null_i), ("exc", k_e, null_e)]:
        rate = np.zeros(len(z))
        base = np.zeros(len(z))
        for c in range(len(cells)):
            i = np.flatnonzero(cell_id == c)
            rate[i] = k[i] / n[i]
            base[i] = np.average(null[i], weights=n[i])
        p[name] = np.clip((rate - base) / (1 - base), 0, 1)
        cell_null[name] = base
    # Dependence between the two event types, per cell, between independent (0) and maximal overlap (1).
    rho = np.zeros(len(cells))
    for c in range(len(cells)):
        i = np.flatnonzero(cell_id == c)
        a, b = k_i[i] / n[i], k_e[i] / n[i]
        excess = (both[i] / n[i] - a * b).sum()
        room = (np.minimum(a, b) - a * b).sum() if excess > 0 else (a * b - np.maximum(0, a + b - 1)).sum()
        rho[c] = np.clip(excess / room, -1, 1) if room > 0 else 0.
    # Noise-free expected waveform of each component in the peak window.
    def expected(name, kernel):
        out = np.zeros((len(z), WIN.stop - WIN.start), np.float32)
        for j, (e, prob) in enumerate(zip(events[name], p[name])):
            if prob > 0:
                trace = np.zeros(len(T) + sum(KERNEL) + 1, np.float32)
                for amp, when in e:
                    start = int(when)  # trace is padded by KERNEL[0] in front
                    trace[start:start + len(kernel)] += amp * kernel
                out[j] = prob * trace[KERNEL[0]:KERNEL[0] + len(T)][WIN] / len(e)
        return out
    mu = {(a, b): expected(a, kernels[b]) for a in ("inh", "exc") for b in ("inh", "exc")}
    baseline = [me.baseline(key).astype(np.float32) for key in cells]
    # Graded remainder: what the recorded mean waveform holds beyond the detected events, such as
    # responses too small to count as successes. It is smoothed and shrunk by how much a noise-only
    # mean of the same cell and repeat count would leave, so background is not put in twice.
    rng = np.random.default_rng(cx.seeds(cx.SEED, 1, 19)[0])
    recorded = np.stack([y[:, WIN].mean(0) for y in sweeps])
    rest = smooth(recorded - mu["inh", "inh"] - mu["exc", "exc"], GRADED)
    keep = np.zeros(len(z))
    for c in range(len(cells)):
        for count in np.unique(n[cell_id == c]):
            i = np.flatnonzero((cell_id == c) & (n == count))
            b = baseline[c]
            seg = b[rng.integers(0, len(b) - len(T), 200 * count)[:, None] + np.arange(len(T))]
            seg = (seg - np.median(seg[:, PRE], axis=1, keepdims=True))[:, WIN].reshape(200, count, -1).mean(1)
            floor = (smooth(seg, GRADED) ** 2).mean()
            keep[i] = np.maximum(0, 1 - floor / np.maximum((rest[i] ** 2).mean(1), 1e-12))
    rest = (rest * keep[:, None]).astype(np.float32)
    limit = None
    if cap_artifacts is not None:
        rng = np.random.default_rng(cx.SEED)
        limit = []
        for b in baseline:
            seg = b[rng.integers(0, len(b) - len(T), 2000)[:, None] + np.arange(len(T))]
            size = np.ptp(seg, axis=1)
            limit.append(np.median(size) + cap_artifacts * robust_sd(size))
    whole = mu["inh", "inh"] + mu["exc", "exc"] + rest
    latent = np.sign(np.abs(whole.max(1)) - np.abs(whole.min(1)))
    full = np.array([peaks(y) for y in sweeps]).sum(1)
    table = z[cx.KEYS + ["spot_idx", "trajectory", "outward", "inward", "peak_SI"]].assign(
        cell_id=cell_id, n=n, out_cut=out_cut, in_cut=in_cut, full_sum=full, p_inh=p["inh"], p_exc=p["exc"], k_inh=k_i, k_exc=k_e, both=both,
        amp_inh=[e[:, 0].mean() for e in events["inh"]], amp_exc=[e[:, 0].mean() for e in events["exc"]],
        null_inh=cell_null["inh"], null_exc=cell_null["exc"], graded=keep, latent=latent)
    mice = {a: [g.index.to_numpy() for _, g in d.groupby(CELL, sort=False)] for a, d in table.groupby("animal")}
    controls = sorted(table.loc[table.trajectory == "random", "animal"].unique())
    G = SimpleNamespace(z=table, events=events, kernels=kernels, mu=mu, rest=rest, rho=rho, baseline=baseline, limit=limit,
                        mice=mice, controls=controls)
    return G, sweeps


# ---------------------------------------------------------------------------------------------
# Latent maps
# ---------------------------------------------------------------------------------------------
def design(G, animal):
    """The recorded layout of one mouse: its cells, the sites in each and their repeat counts."""
    return [G.z.n.to_numpy()[rows] for rows in G.mice[animal]]


def virtual_mouse(G, layout, parent, rng, name, share=None, repeats=1.):
    """Fill a recorded layout with latent inputs drawn from one parent mouse.

    Each layout cell takes a random cell of the parent and each site a random latent input of
    that cell, with replacement. `share` sets the probability that a drawn input is inhibitory
    dominant, which models sign-selective loss or emergence without changing any input's sign.
    """
    rows = []
    signs = G.z.latent.to_numpy()
    everything = np.concatenate(G.mice[parent])
    for c, counts in enumerate(layout):
        pool = G.mice[parent][rng.integers(len(G.mice[parent]))]
        if share is None:
            pick = pool[rng.integers(0, len(pool), len(counts))]
        else:
            want = np.where(rng.random(len(counts)) < share, 1, -1)
            pick = np.empty(len(counts), int)
            for s in (1, -1):
                # Fall back to the whole parent mouse, then to any input, when a sign is absent.
                source = next((v for v in (pool[signs[pool] == s], everything[signs[everything] == s], pool) if len(v)))
                pick[want == s] = source[rng.integers(0, len(source), int((want == s).sum()))]
        rows.append(pd.DataFrame(dict(animal=name, cell=c, parent=pick, n=np.maximum(2, np.round(counts * repeats)).astype(int))))
    out = pd.concat(rows, ignore_index=True)
    for col in ("rate_inh", "size_inh", "rate_exc", "size_exc"):
        out[col] = 1.
    return out.assign(rho_shift=0., swapped=False, results_folder=0)


def waveform(G, v):
    """Noise-free expected waveform of every virtual input in the peak window."""
    i, swap = v.parent.to_numpy(), v.swapped.to_numpy()[:, None]
    p_i, p_e = probabilities(G, v)
    base_i, base_e = G.z.p_inh.to_numpy()[i], G.z.p_exc.to_numpy()[i]
    # After a swap the inhibitory process drives the excitatory waveform and the reverse.
    gain_i = np.divide(p_i, np.where(swap[:, 0], base_e, base_i), out=np.zeros(len(v)), where=np.where(swap[:, 0], base_e, base_i) > 0) * v.size_inh.to_numpy()
    gain_e = np.divide(p_e, np.where(swap[:, 0], base_i, base_e), out=np.zeros(len(v)), where=np.where(swap[:, 0], base_i, base_e) > 0) * v.size_exc.to_numpy()
    inh = np.where(swap, G.mu["exc", "inh"][i], G.mu["inh", "inh"][i])
    exc = np.where(swap, G.mu["inh", "exc"][i], G.mu["exc", "exc"][i])
    return gain_i[:, None] * inh + gain_e[:, None] * exc + graded(G, v)


def graded(G, v):
    """The graded remainder of every virtual input. Its outward part follows the inhibitory
    changes and its inward part the excitatory ones. A switched input has it inverted."""
    r = G.rest[v.parent.to_numpy()] * np.where(v.swapped.to_numpy(), -1, 1)[:, None]
    up = (v.rate_inh * v.size_inh).to_numpy()[:, None]
    down = (v.rate_exc * v.size_exc).to_numpy()[:, None]
    return np.maximum(r, 0) * up + np.minimum(r, 0) * down


def probabilities(G, v):
    """Event probabilities of the inhibitory and excitatory process after any rate change."""
    i, swap = v.parent.to_numpy(), v.swapped.to_numpy()
    base_i, base_e = G.z.p_inh.to_numpy()[i], G.z.p_exc.to_numpy()[i]
    return (np.clip(np.where(swap, base_e, base_i) * v.rate_inh.to_numpy(), 0, 1),
            np.clip(np.where(swap, base_i, base_e) * v.rate_exc.to_numpy(), 0, 1))


def latent_sign(G, v):
    w = waveform(G, v)
    return np.sign(np.abs(w.max(1)) - np.abs(w.min(1)))


def plasticity(G, v, change, rng=None):
    """Within-sign plasticity. change[sign] = log factors for (rate_inh, size_inh, rate_exc, size_exc, rho).

    Every factor is applied in full unless that would move the expected waveform across I = E.
    Such an input receives the largest share of the change that keeps its sign, found by
    bisection, so true switching is zero by construction.
    """
    start = latent_sign(G, v)
    cols = ["rate_inh", "size_inh", "rate_exc", "size_exc"]
    logs = np.zeros((len(v), 4))
    shift = np.zeros(len(v))
    for s, values in change.items():
        logs[start == s] = np.clip(values[:4], -CAP, CAP)
        shift[start == s] = values[4]
    lo, hi = np.zeros(len(v)), np.ones(len(v))
    out = v.copy()
    for step in range(24):
        frac = hi if step == 0 else (lo + hi) / 2
        out[cols] = np.exp(logs * frac[:, None])
        ok = latent_sign(G, out) == start
        if step == 0:
            lo = np.where(ok, 1., 0.)
            hi = np.ones(len(v))
            if ok.all():
                break
        else:
            lo, hi = np.where(ok, frac, lo), np.where(ok, hi, frac)
    out[cols] = np.exp(logs * lo[:, None])
    out["rho_shift"] = shift
    assert (latent_sign(G, out) == start).all()  # no latent input changes sign
    return out


def switch(G, v, level, direction, rng):
    """Known switching: chosen inputs exchange their inhibitory and excitatory processes.

    Only inputs whose expected waveform really changes sign are eligible, so the realised
    switching weight is exact. Returns the new table and the realised weight per mouse.
    """
    v = v.reset_index(drop=True)
    start = latent_sign(G, v)
    flipped = latent_sign(G, v.assign(swapped=True))
    out = v.copy()
    realised = {}
    for animal, g in v.groupby("animal"):
        idx = g.index.to_numpy()
        w = cx.site_weights(g)
        parts = {"Inhibitory to excitatory": [(1, level)], "Excitatory to inhibitory": [(-1, level)],
                 "Balanced": [(1, level / 2), (-1, level / 2)]}[direction]
        picked = np.concatenate([cx.choose(w, (start[idx] == s) & (flipped[idx] == -s), share, rng) for s, share in parts]).astype(int)
        out.loc[idx[picked], "swapped"] = True
        realised[animal] = float(w[picked].sum())
    after = latent_sign(G, out)
    assert (after[out.swapped.to_numpy()] == -start[out.swapped.to_numpy()]).all()
    assert (after[~out.swapped.to_numpy()] == start[~out.swapped.to_numpy()]).all()
    return out, realised


# ---------------------------------------------------------------------------------------------
# Virtual recordings
# ---------------------------------------------------------------------------------------------
def background(G, cell, count, rng):
    """Stretches of the cell's own baseline recording, levelled like a sweep."""
    b = G.baseline[cell]
    seg = b[rng.integers(0, len(b) - len(T), count)[:, None] + np.arange(len(T))]
    if G.limit is not None:
        for _ in range(5):
            bad = np.ptp(seg, axis=1) > G.limit[cell]
            if not bad.any():
                break
            seg[bad] = b[rng.integers(0, len(b) - len(T), int(bad.sum()))[:, None] + np.arange(len(T))]
    return seg - np.median(seg[:, PRE], axis=1, keepdims=True)


def simulate(G, v, rng, noise=True, flags=None):
    """Sweeps of every virtual input: events of each process plus same-cell background.

    Returns a list with one (n, time) array per input. With noise=False the background is zero,
    which is used to check event bookkeeping.
    """
    parent = v.parent.to_numpy()
    host = G.z.cell_id.to_numpy()[parent]
    p_i, p_e = probabilities(G, v)
    rho = np.clip(G.rho[host] + v.rho_shift.to_numpy(), -1, 1)
    independent = p_i * p_e
    joint = np.where(rho >= 0, independent + rho * (np.minimum(p_i, p_e) - independent),
                     independent + rho * (independent - np.maximum(0, p_i + p_e - 1)))
    counts = v.n.to_numpy()
    size_i, size_e, swap = v.size_inh.to_numpy(), v.size_exc.to_numpy(), v.swapped.to_numpy()
    sweeps = [None] * len(v)
    steady = graded(G, v).astype(np.float32)
    pad = np.zeros(len(T) + sum(KERNEL) + 1, np.float32)
    for cell in np.unique(host):
        rows = np.flatnonzero(host == cell)
        total = int(counts[rows].sum())
        stack = background(G, cell, total, rng) if noise else np.zeros((total, len(T)), np.float32)
        u = rng.random(total)
        at = 0
        for j in rows:
            y = stack[at:at + counts[j]]
            y[:, WIN] += steady[j]
            draw = u[at:at + counts[j]]
            at += counts[j]
            # One uniform number per sweep gives both events with the required joint probability.
            has_i = draw < p_i[j]
            has_e = (draw < joint[j]) | ((draw >= p_i[j]) & (draw < p_i[j] + p_e[j] - joint[j]))
            for name, has, size, kernel in [("inh", has_i, size_i[j], G.kernels["inh"]), ("exc", has_e, size_e[j], G.kernels["exc"])]:
                if has.any():
                    source = G.events[("exc" if name == "inh" else "inh") if swap[j] else name][parent[j]]
                    chosen = source[rng.integers(0, len(source), int(has.sum()))]
                    for row, (amp, when) in zip(np.flatnonzero(has), chosen):
                        pad[:] = 0
                        pad[int(when):int(when) + len(kernel)] = amp * size * kernel
                        y[row] += pad[KERNEL[0]:KERNEL[0] + len(T)]
            sweeps[j] = y
            if flags is not None:
                flags[j] = (has_i, has_e)
    return sweeps


def peaks(y):
    m = y[:, WIN].mean(0)
    return abs(m.max()), abs(m.min())


def retained_sweeps(v, sweeps, cuts=None):
    """Retained-sweep mask of every input. Cuts default to the percentile of each cell's own no-stimulus peaks."""
    s = sweep_stats(np.concatenate(sweeps))
    site = np.repeat(np.arange(len(v)), [len(y) for y in sweeps])
    if cuts is None:
        cell = v.groupby(CELL, sort=False).ngroup().to_numpy()[site]
        a, b = np.zeros(len(site)), np.zeros(len(site))
        for c in np.unique(cell):
            k = cell == c
            a[k], b[k] = cut(s.null_inh[k]), cut(s.null_exc[k])
    else:
        a, b = np.asarray(cuts[0])[site], np.asarray(cuts[1])[site]
    return s, site, a, b


def measure(v, sweeps, cuts=None):
    """C's measurements on virtual sweeps: I and E peaks of the mean retained sweep, and of its halves.

    An input with no retained sweep has no measurement. Halves need two retained sweeps.
    `full_sum` is I + E of the mean of all sweeps, which the hotspot re-detection rule uses.
    """
    s, site, a, b = retained_sweeps(v, sweeps, cuts)
    hit = np.logical_or(*counted(s, a, b))
    rows, at = [], 0
    for raw in sweeps:
        k = hit[at:at + len(raw)]
        y = s.smooth[at:at + len(raw)][k]  # values are read from the preprocessed sweeps
        at += len(raw)
        rows.append([*(peaks(y) if len(y) else (np.nan, np.nan)),
                     *(peaks(y[0::2]) if len(y) > 1 else (np.nan, np.nan)),
                     *(peaks(y[1::2]) if len(y) > 1 else (np.nan, np.nan)), int(k.sum())])
    r = np.array(rows)
    full = np.array([peaks(y) for y in sweeps]).sum(1)
    return v.assign(outward=r[:, 0], inward=r[:, 1], out0=r[:, 2], in0=r[:, 3], out1=r[:, 4], in1=r[:, 5],
                    kept_sweeps=r[:, 6].astype(int), full_sum=full)


def tolerances(maps):
    """The repeat-half tolerances and site noise of st.fit, recomputed for a set of virtual mice."""
    d = [st.distance(st.cloud(g, 0), st.cloud(g, 1), True) for g in maps if g.out0.notna().any()]
    noise = pd.concat(maps).assign(e=lambda h: abs(h.out0 - h.out1) + abs(h.in0 - h.in1)).groupby(CELL).e.median().groupby(level=0).median().median()
    tol, si_tol = np.median(np.array(d), axis=0)
    return float(tol), float(si_tol), float(noise)


# ---------------------------------------------------------------------------------------------
# Null models
# ---------------------------------------------------------------------------------------------
QUANTITIES = ["rate_inh", "size_inh", "rate_exc", "size_exc", "rho"]
NULLS = {"A": "A · control resampling", "B": "B · fixed-sign plasticity", "C": "C · most favourable fixed sign"}


def class_summary(G, animal):
    """Mean latent rates and sizes of one mouse, by latent sign. Cells count equally."""
    rows = {}
    d = G.z[G.z.animal == animal]
    rho = np.mean([G.rho[c] for c in d.cell_id.unique()])
    for s in (1, -1):
        g = d[d.latent == s]
        if len(g) < 5:
            rows[s] = [np.nan] * 4 + [rho]
            continue
        by_cell = g.groupby("cell_id")
        size = lambda name: g[g["p_" + name] > 0].groupby("cell_id")["amp_" + name].mean().mean()
        rows[s] = [by_cell.p_inh.mean().mean(), size("inh"), by_cell.p_exc.mean().mean(), size("exc"), rho]
    nonzero = d[d.latent != 0]
    share = (nonzero.latent > 0).groupby(nonzero.cell_id).mean().mean()
    return rows, share


def changes(G, da):
    """Log ratio of every DA mouse's latent class means to the control mean. Used only by nulls B and C."""
    control = {s: np.nanmean([class_summary(G, c)[0][s] for c in G.controls], axis=0) for s in (1, -1)}
    rows = []
    for animal, slope in zip(da.animal, da.slope):
        own, share = class_summary(G, animal)
        row = dict(animal=animal, slope=slope, share=share)
        for s in (1, -1):
            with np.errstate(divide="ignore", invalid="ignore"):
                logs = np.log(np.array(own[s][:4]) / control[s][:4])
            for q, v in zip(QUANTITIES, [*logs, own[s][4] - control[s][4]]):
                row[f"{q}{s:+d}"] = v if np.isfinite(v) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def predicted(table, animal, rng=None):
    """Change predicted for one mouse from a line fitted to the other DA mice against DA slope.

    With rng the training mice are resampled first, which carries parameter uncertainty into the
    simulation. The mouse itself never enters its own prediction.
    """
    train = table[table.animal != animal]
    if rng is not None:
        train = train.iloc[rng.integers(0, len(train), len(train))]
    x0 = table.loc[table.animal == animal, "slope"].iloc[0]
    out = {}
    for s in (1, -1):
        values = []
        for q in QUANTITIES:
            y = train[f"{q}{s:+d}"]
            ok = y.notna()
            if ok.sum() < 3 or train.slope[ok].nunique() < 2:
                values.append(0.)
                continue
            b, a = np.polyfit(train.slope[ok], y[ok], 1)
            values.append(float(np.clip(a + b * x0, -CAP, CAP)))
        out[s] = values
    return out


def own_change(table, animal):
    row = table[table.animal == animal].iloc[0]
    return {s: [0. if np.isnan(row[f"{q}{s:+d}"]) else float(np.clip(row[f"{q}{s:+d}"], -CAP, CAP)) for q in QUANTITIES] for s in (1, -1)}


def detection_cut(G, quantile=.95, draws=200, seed=cx.SEED):
    """Per cell and repeat count: the I + E peak that noise-only maps exceed in 5% of cases."""
    rng = np.random.default_rng(cx.seeds(seed, 1, 20)[0])
    counts = sorted({int(v) for v in G.z.n.unique()} | {5, 20})
    out = np.zeros((len(G.baseline), max(counts) + 1))
    for cell in range(len(G.baseline)):
        for n in counts:
            y = background(G, cell, draws * n, rng)[:, WIN].reshape(draws, n, -1).mean(1)
            out[cell, n] = np.quantile(np.abs(y.max(1)) + np.abs(y.min(1)), quantile)
    return out


def experiment(G, da, table, spec, seed):
    """One complete virtual experiment, analysed exactly like the recorded one.

    spec keys: null (A, B or C), selection (conditioned or redetect), disjoint (bool), repeats,
    level and direction of known switching. Returns one row per target mouse.
    """
    rng = np.random.default_rng(seed)
    null, level = spec.get("null", "A"), spec.get("level", 0.)
    repeats = spec.get("repeats", 1.)
    parents = list(G.controls)
    if spec.get("disjoint"):
        # No control mouse parents both the source pool and a target.
        order = rng.permutation(G.controls)
        parents, target_parents = list(order[:3]), list(order[3:])
    else:
        target_parents = parents
    maps = [virtual_mouse(G, design(G, c), rng.choice(parents), rng, f"control{i}", repeats=repeats) for i, c in enumerate(G.controls)]
    for k, animal in enumerate(da.animal):
        share = table.loc[table.animal == animal, "share"].iloc[0] if null == "C" else None
        v = virtual_mouse(G, design(G, animal), rng.choice(target_parents), rng, f"target{k}", share=share, repeats=repeats)
        if null == "B":
            v = plasticity(G, v, predicted(table, animal, rng))
        elif null == "C":
            v = plasticity(G, v, own_change(table, animal))
        maps.append(v)
    v = pd.concat(maps, ignore_index=True)
    before = latent_sign(G, v.assign(rate_inh=1., size_inh=1., rate_exc=1., size_exc=1.))
    realised = {}
    if level:
        targets = v.animal.str.startswith("target")
        changed, realised = switch(G, v[targets], level, spec["direction"], rng)
        v = pd.concat([v[~targets], changed], ignore_index=True)
    truth = latent_sign(G, v)
    switched = truth != before
    if not level:
        assert not switched.any()  # the null has exactly zero true switching before any noise is added
    if "gains" in spec:
        if null != "A" or level:
            raise ValueError("Shared gains are a sensitivity check for null A only")
        sweeps = shared_sweeps(G, v, rng, spec["gains"])
    else:
        sweeps = simulate(G, v, rng)
    v = measure(v, sweeps).assign(truth=truth, switched=switched)
    v["wrong"] = np.sign(v.outward - v.inward) != v.truth
    # An input enters its map only with a retained sweep, as in the recordings.
    kept = v.outward.notna().to_numpy()
    if spec.get("selection", "conditioned") == "redetect":
        host = G.z.cell_id.to_numpy()[v.parent.to_numpy()]
        kept &= v.full_sum.to_numpy() > spec["cut"][host, np.minimum(v.n.to_numpy(), spec["cut"].shape[1] - 1)]
    groups = {a: g for a, g in v[kept].groupby("animal") if len(g) >= 2}
    tol, si_tol, noise = tolerances(list(groups.values()))
    controls = [a for a in groups if a.startswith("control")]
    rows = []

    def fit(name, label, kind, source):
        share = kept[(v.animal == name).to_numpy()].mean()
        if name not in groups or not source:  # a map with no detected site is missing, not zero
            return dict(animal=label, kind=kind, realised=np.nan, wrong=np.nan, kept=share, fixed_score=np.nan,
                        allowed_score=np.nan, feasible=False, crossing=np.nan)
        g = groups[name]
        w = cx.site_weights(g)
        return dict(animal=label, kind=kind, realised=float(w @ g.switched), wrong=float(w @ g.wrong), kept=share,
                    **cx._safe(st.cloud(pd.concat([groups[a] for a in source])), st.cloud(g), tol, si_tol, noise))
    for k, animal in enumerate(da.animal):
        rows.append(fit(f"target{k}", animal, "DA", controls))
    for i, c in enumerate(G.controls):
        rows.append(fit(f"control{i}", c, "Control", [a for a in controls if a != f"control{i}"]))
    return pd.DataFrame(rows).assign(tolerance=tol, si_tolerance=si_tol, noise=noise)


# ---------------------------------------------------------------------------------------------
# Predictive checks
# ---------------------------------------------------------------------------------------------
FITTED = {"rate_inh": "Inhibitory success rate (% of sweeps)", "rate_exc": "Excitatory success rate (% of sweeps)",
          "both": "Sweeps with both successes (%)", "amp_inh": "Inhibitory success peak (pA)",
          "amp_exc": "Excitatory success peak (pA)", "lat_inh": "Inhibitory peak latency (ms)", "lat_exc": "Excitatory peak latency (ms)"}
CHECKS = {"null_rate": "No-stimulus success rate (% of sweeps)", "inhibitory": "Mean-waveform I peak (pA)",
          "excitatory": "Mean-waveform E peak (pA)", "share_inh": "Inhibitory-dominant sites (%)", "abs_si": "Mean |peak SI|",
          "split": "Even and odd halves disagree in sign (% of sites)", "yield3": "Sites with ≥3 successes (%)"}


def summarise(v, sweeps, cuts=None):
    """Mouse-level summaries of sweeps and maps. Sites count equally in a cell, cells in a mouse."""
    s, site, a, b = retained_sweeps(v, sweeps, cuts)
    hit_i, hit_e = counted(s, a, b)
    null = ((s.null_inh > a) | (s.null_exc > b)).astype(float)
    count = np.bincount(site, minlength=len(v))
    measured = v.outward.notna().to_numpy()
    halves = (v.out0.notna() & v.out1.notna()).to_numpy()

    def per_site(x, where=None):
        if where is None:
            return np.bincount(site, weights=x, minlength=len(v)) / count
        total = np.bincount(site[where], minlength=len(v))
        return np.divide(np.bincount(site[where], weights=x[where], minlength=len(v)), total, out=np.full(len(v), np.nan), where=total > 0)
    d = v[CELL].assign(
        rate_inh=100 * per_site(hit_i), rate_exc=100 * per_site(hit_e), both=100 * per_site(hit_i & hit_e),
        amp_inh=per_site(s.inh, hit_i), amp_exc=per_site(s.exc, hit_e),
        lat_inh=per_site(T[s.t_inh], hit_i), lat_exc=per_site(T[s.t_exc], hit_e), null_rate=100 * per_site(null),
        inhibitory=v.outward.to_numpy(), excitatory=v.inward.to_numpy(),
        share_inh=np.where(measured, 100. * (v.outward > v.inward).to_numpy(), np.nan),
        abs_si=np.abs(cx.signed_index(v.outward, v.inward)).to_numpy(),
        split=np.where(halves, 100. * (np.sign(v.out0 - v.in0) != np.sign(v.out1 - v.in1)).to_numpy(), np.nan),
        yield3=100. * (np.bincount(site, weights=hit_i | hit_e, minlength=len(v)) >= MIN_SUCCESS))
    return d.groupby(CELL).mean().groupby(level=0).mean()


def own_map(G, animals=None):
    """Every recorded site as its own latent input, in the recorded layout."""
    z = G.z if animals is None else G.z[G.z.animal.isin(animals)]
    v = pd.DataFrame(dict(animal=z.animal.to_numpy(), cell=z.cell_id.to_numpy(), parent=z.index.to_numpy(), n=z.n.to_numpy()))
    for col in ("rate_inh", "size_inh", "rate_exc", "size_exc"):
        v[col] = 1.
    return v.assign(rho_shift=0., swapped=False, results_folder=0)


def observed_summary(G, sweeps):
    cuts = (G.z.out_cut.to_numpy(), G.z.in_cut.to_numpy())
    v = measure(own_map(G), sweeps, cuts)
    np.testing.assert_allclose(v.outward, G.z.outward, rtol=1e-4, atol=1e-4)
    return summarise(v, sweeps, cuts)


def predictive_draw(G, da, table, seed):
    """One simulated cohort under each checking mode."""
    rng = np.random.default_rng(seed)
    out = []
    own = own_map(G)
    for mode in ("Own inputs", "Held out · null A", "Held out · null B"):
        if mode == "Own inputs":
            v = own
        else:
            maps = []
            for animal in [*da.animal, *G.controls]:
                parents = [c for c in G.controls if c != animal]
                m = virtual_mouse(G, design(G, animal), rng.choice(parents), rng, animal)
                if mode.endswith("B") and animal not in G.controls:
                    m = plasticity(G, m, predicted(table, animal, rng))
                maps.append(m)
            v = pd.concat(maps, ignore_index=True)
        sweeps = simulate(G, v, rng)
        out.append(summarise(measure(v, sweeps), sweeps).reset_index().assign(mode=mode))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------------------------
VARIANTS = {"Conditioned on detection": {}, "Re-detected above noise": {"selection": "redetect"},
            "Disjoint parent mice": {"disjoint": True}}
RECOVERY_LEVELS = (.02, .05, .10, .20, .30, .50, 1.0)


def stamp(G, **settings):
    return cx.fingerprint(G.z.rename(columns={"n": "n_sweeps"}), dict(settings, kernel=KERNEL, percentile=PCT, rule=retained.RULE, cap=CAP, response_ms=RESPONSE_MS, control_ms=CONTROL_MS,
                          limit=None if G.limit is None else np.round(G.limit, 3).tolist()))


def validate(G, da, table, sims=200, seed=cx.SEED, refresh=False, name="C_H6b_predictive"):
    def build_table():
        parts = cx.parallel(predictive_draw, cx.seeds(seed, sims, 21), G, da, table)
        return pd.concat([p.assign(sim=i) for i, p in enumerate(parts)], ignore_index=True)
    return cx.cached(name, stamp(G, analysis="H6b", null_metric="either", sims=sims, seed=seed), build_table, refresh)


def run(G, da, table, specs, sims, seed, stream):
    """Run labelled experiment settings. specs maps a label tuple to an experiment spec."""
    parts = []
    for j, (label, spec) in enumerate(specs.items()):
        out = cx.parallel(experiment, cx.seeds(seed, sims, stream * 1000 + j), G, da, table, spec)
        parts.append(pd.concat([o.assign(sim=i) for i, o in enumerate(out)], ignore_index=True).assign(**label_columns(label)))
    return pd.concat(parts, ignore_index=True)


def label_columns(label):
    return dict(zip(("null", "variant", "direction", "level", "repeats"), label))


def null_tests(G, da, table, cuts, sims=1000, seed=cx.SEED, refresh=False, name="C_H6c_null", only=None):
    """H6c. Complete zero-switching experiments under each null and selection variant."""
    specs = {}
    for null in NULLS:
        for variant, extra in VARIANTS.items():
            if (variant == "Disjoint parent mice" and null != "A") or (only and (null, variant) not in only):
                continue
            specs[null, variant, "None", 0., 1.] = dict(null=null, **extra, **({"cut": cuts} if extra.get("selection") else {}))
    return cx.cached(name, stamp(G, analysis="H6c null", sims=sims, seed=seed, specs=sorted(map(str, specs))),
                     lambda: run(G, da, table, specs, sims, seed, 22), refresh)


def recovery(G, da, table, cuts, sims=100, seed=cx.SEED, refresh=False):
    """H6c. Known switching injected into the control-resampling null, with noise and selection.

    Every direction is run at every level with the recorded repeat counts. Repeat count and
    re-detection are varied for one direction at four levels, each with its own level-0 runs.
    """
    specs = {}
    for direction in cx.DIRECTIONS:
        for level in RECOVERY_LEVELS:
            specs["A", "Conditioned on detection", direction, level, 1.] = dict(null="A", level=level, direction=direction)
    main = "Excitatory to inhibitory"
    for level in (0., .10, .30, 1.0):
        for repeats in (.5, 2.):
            specs["A", "Conditioned on detection", main if level else "None", level, repeats] = dict(null="A", level=level, direction=main, repeats=repeats)
        if level:
            specs["A", "Re-detected above noise", main, level, 1.] = dict(null="A", level=level, direction=main, selection="redetect", cut=cuts)
    return cx.cached("C_H6c_recovery", stamp(G, analysis="H6c recovery", sims=sims, seed=seed, specs=sorted(map(str, specs))),
                     lambda: run(G, da, table, specs, sims, seed, 23), refresh)


def tail(sim, observed):
    """Upper-tail fraction with the +1 rule and a 95% Clopper-Pearson interval for its Monte Carlo error."""
    from scipy.stats import beta
    sim = np.asarray(sim, float)
    sim = sim[np.isfinite(sim)]
    k, n = int((sim >= observed - 1e-12).sum()), len(sim)
    lo = beta.ppf(.025, k, n - k + 1) if k else 0.
    hi = beta.ppf(.975, k + 1, n - k) if k < n else 1.
    return dict(p=(1 + k) / (1 + n), at_least=k, sims=n, low=lo, high=hi)


def shared_gains(template, sweeps):
    """Empirical nonnegative amplitudes of one mixed template, preserving its expectation."""
    # A descriptive sensitivity check. Baseline noise also contributes to the projections.
    t = np.asarray(template, float)
    y = np.asarray(sweeps, float)
    if not np.any(t):
        return np.ones(len(y))
    projected = np.maximum(0., (y[:, WIN] - np.median(y[:, PRE], axis=1)[:, None]) @ t)
    return projected / projected.mean() if projected.any() else np.ones(len(y))


def shared_sweeps(G, v, rng, gains, noise=True):
    """One gain for the full expected response per repeat. Used only for null A."""
    templates = waveform(G, v)
    parents = v.parent.to_numpy()
    hosts = G.z.cell_id.to_numpy()[parents]
    counts = v.n.to_numpy()
    sweeps = [None] * len(v)
    for host in np.unique(hosts):
        rows = np.flatnonzero(hosts == host)
        total = counts[rows].sum()
        stack = background(G, host, total, rng) if noise else np.zeros((total, len(T)), np.float32)
        start = 0
        for j in rows:
            end = start + counts[j]
            choices = gains[parents[j]]
            gain = choices[rng.integers(len(choices), size=counts[j])]
            stack[start:end, WIN] += gain[:, None] * templates[j]
            sweeps[j] = stack[start:end]
            start = end
    return sweeps


def shared_null(G, sweeps, da, sims=200, seed=cx.SEED, refresh=False):
    """Repeat null A with one mixed template. Same parent draws as the first sims in A."""
    import hashlib
    templates = waveform(G, own_map(G))
    gains = [shared_gains(t, y) for t, y in zip(templates, sweeps)]
    h = hashlib.sha256()
    for a in [templates, *gains, *G.baseline]:
        h.update(np.ascontiguousarray(a).tobytes())
    specs = {('A', 'Shared gain', 'None', 0., 1.): dict(null='A', gains=gains)}
    key = stamp(G, analysis='shared gain v1', seed=seed, sims=sims, inputs=h.hexdigest(), order=list(da.animal))
    return cx.cached('C_H6_shared', key, lambda: run(G, da, None, specs, sims, seed, 22), refresh)
