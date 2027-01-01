"""Robustness of the minimum sign-crossing requirement in H4 (H4d–H4f).

Every analysis here re-runs one optimisation: the smallest transport weight that has to
cross I = E for the flexible fixed-sign rule (M6c) plus M6's crossing moves to bring the
source map inside both tolerances. Maps are rebuilt from the QC sweeps, so sweeps, cells
and control mice can be resampled.
"""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.sparse import hstack

import switch_transport as st
from analysis import OUT
from sites import CELL

SEED = 666367
WINDOW = (0.0, 50.0)
KEYS = ["animal", "results_folder", "cell", "search_idx", "final_depth", "spot_order"]
ZERO = 1e-6  # crossing weights below this are numerical zero


def load_traces(z):
    """Retained sweeps of every site in the peak window, in the row order of z."""
    import retained
    cache = retained.cache()
    out = []
    for key in z[KEYS].itertuples(index=False, name=None):
        rec = cache[key]
        t = np.asarray(rec["time_ms"], float)
        y = np.asarray(rec["traces"], float)[:, (t >= WINDOW[0]) & (t <= WINDOW[1])]
        if not np.isfinite(y).all():
            raise ValueError(f"Non-finite sweep at {key}")
        out.append(y)
    return out


def peaks(y, weights):
    """Inhibitory and excitatory peak of weighted mean waveforms. One row of weights per map."""
    mean = np.atleast_2d(weights) @ y
    return np.abs(mean.max(1)), np.abs(mean.min(1))


def verify(z, traces):
    """The rebuilt full-repeat and alternate-half peaks must equal the stored ones."""
    full, even, odd = [], [], []
    for y in traces:
        n = len(y)
        w = np.zeros((3, n))
        w[0] = 1 / n
        w[1, 0::2] = 1 / len(range(0, n, 2))
        w[2, 1::2] = 1 / max(1, len(range(1, n, 2)))
        i, e = peaks(y, w)
        if n < 2:
            # A single retained sweep has no repeat halves.
            i[1:], e[1:] = np.nan, np.nan
        full.append((i[0], e[0])), even.append((i[1], e[1])), odd.append((i[2], e[2]))
    np.testing.assert_allclose(np.array(full), z[["outward", "inward"]].to_numpy(), atol=1e-8)
    np.testing.assert_allclose(np.array(even), z[["out0", "in0"]].to_numpy(), atol=1e-8)
    np.testing.assert_allclose(np.array(odd), z[["out1", "in1"]].to_numpy(), atol=1e-8)
    return True


def minimum(source, target, tol, si_tol, noise, full=False):
    """Smallest crossing weight that lets the source reach the target within both tolerances.

    Returns the fixed-sign score (best mismatch over tolerance for M6c), whether a fit exists
    once crossing is allowed, and the minimum crossing weight. The weight is NaN when no fit
    exists even with crossing, which is different from zero.
    """
    fixed = st.edges(source, target, "M6c", noise)
    row = dict(fixed_score=st.joint_floor(fixed, tol, si_tol)[0], allowed_score=np.nan)
    if row["fixed_score"] <= 1 + 1e-8 and not full:
        return dict(row, feasible=True, crossing=0.0)
    free = st.edges(source, target, "M6", noise)
    take = free[5] > 0
    np.testing.assert_allclose(fixed[1], free[1])
    # Every fixed-sign option is kept. Only M6's actual crossing moves are added.
    both = (hstack([fixed[0], free[0][:, take]], format="csr"), fixed[1],
            *[np.r_[a, b[take]] for a, b in zip(fixed[2:], free[2:])])
    A, b, err, _, _, flip, gap = both
    row["allowed_score"] = st.joint_floor(both, tol, si_tol)[0]
    if row["allowed_score"] > 1 + 1e-8:
        return dict(row, feasible=False, crossing=np.nan)
    plan = st._transport_plan(A, b, flip, [err, gap], [tol, si_tol])
    return dict(row, feasible=True, crossing=max(0.0, float(flip @ plan)))


def frame(animal, cell, inhibitory, excitatory):
    """Minimal site table that st.cloud can compress. Replicate ids keep duplicate draws apart."""
    d = pd.DataFrame({"animal": animal, "cell": cell, "outward": inhibitory, "inward": excitatory})
    for k in CELL:
        if k not in d:
            d[k] = 0
    return d


def observed(z, da, transport):
    """Minimum crossing for every DA mouse from the pooled controls, and for each control from the others."""
    tol, si_tol, noise = transport.iloc[0][["tolerance", "si_tolerance", "noise"]]
    controls = z[z.trajectory == "random"]
    pool = st.cloud(controls)
    rows = []
    for mouse in da.sort_values("slope").animal:
        rows.append(dict(animal=mouse, kind="DA", **minimum(pool, st.cloud(z[z.animal == mouse]), tol, si_tol, noise, full=True)))
    for mouse in sorted(controls.animal.unique()):
        src = st.cloud(controls[controls.animal != mouse])
        rows.append(dict(animal=mouse, kind="Control", **minimum(src, st.cloud(z[z.animal == mouse]), tol, si_tol, noise, full=True)))
    return pd.DataFrame(rows).merge(da[["animal", "slope"]], how="left")


def fingerprint(z, settings):
    """Short hash of the inputs and settings, so a cached run is reused only when both match."""
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(z[KEYS + ["outward", "inward", "n_sweeps"]], index=False).values.tobytes())
    h.update(json.dumps(settings, sort_keys=True, default=float).encode())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------------------------------------
# Resampling machinery shared by H4d, H4e and H4f
# ---------------------------------------------------------------------------------------------
import os
import time
from pathlib import Path
from types import SimpleNamespace

from joblib import Parallel, delayed


def prepare(z, transport, traces=None):
    """Bundle the sites, their sweeps and the tolerances of the current run.

    traces is read from the QC sweep cache unless given, which the synthetic tests do.
    """
    z = z.reset_index(drop=True)
    traces = load_traces(z) if traces is None else traces
    verify(z, traces)
    n = np.array([len(y) for y in traces])
    stacks, slot = {}, np.zeros(len(z), int)
    for k in np.unique(n):
        rows = np.flatnonzero(n == k)
        stacks[int(k)] = np.stack([traces[i] for i in rows])
        slot[rows] = np.arange(len(rows))
    cells = {a: [g.index.to_numpy() for _, g in d.groupby(CELL)] for a, d in z.groupby("animal")}
    tol, si_tol, noise = (float(v) for v in transport.iloc[0][["tolerance", "si_tolerance", "noise"]])
    controls = sorted(z.loc[z.trajectory == "random", "animal"].unique())
    return SimpleNamespace(z=z, n=n, stacks=stacks, slot=slot, cells=cells, controls=controls,
                           tol=tol, si_tol=si_tol, noise=noise)


def gather(P, rows, pick):
    """Peaks of the mean of chosen sweeps. pick(m, k) returns sweep indices, one row per site."""
    rows = np.asarray(rows)
    inh, exc = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for k in np.unique(P.n[rows]):
        take = np.flatnonzero(P.n[rows] == k)
        idx = pick(len(take), int(k))
        if idx.shape[1] == 0:
            continue
        y = np.take_along_axis(P.stacks[int(k)][P.slot[rows[take]]], idx[:, :, None], axis=1).mean(1)
        inh[take], exc[take] = np.abs(y.max(1)), np.abs(y.min(1))
    return inh, exc


def resampled(P, rows, rng):
    """Whole sweeps drawn with replacement at the original repeat count. I and E stay paired."""
    return gather(P, rows, lambda m, k: rng.integers(0, k, (m, k)))


def split(P, rows, rng, size=None):
    """One random pair of disjoint halves per site. Odd counts leave out one random sweep."""
    order = {}

    def half(j):
        def pick(m, k):
            if (m, k) not in order:
                order[m, k] = rng.random((m, k)).argsort(1)
            h = k // 2 if size is None else min(size, k // 2)
            return order[m, k][:, j * h:(j + 1) * h]
        return pick
    return (*gather(P, rows, half(0)), *gather(P, rows, half(1)))


def draw_map(P, animals, rng, sweeps=True):
    """Resample cells within each listed mouse, then sweeps within each site.

    A mouse listed twice becomes two replicate mice and a cell drawn twice two replicate cells,
    so the equal mouse, cell and site weights keep their multiplicity.
    """
    rows, animal, cell = [], [], []
    for i, name in enumerate(animals):
        groups = P.cells[name]
        for j, c in enumerate(rng.integers(0, len(groups), len(groups))):
            rows.append(groups[c])
            animal.append(np.full(len(groups[c]), f"{name}#{i}"))
            cell.append(np.full(len(groups[c]), j))
    rows = np.concatenate(rows)
    inh, exc = resampled(P, rows, rng) if sweeps else (P.z.outward.to_numpy()[rows], P.z.inward.to_numpy()[rows])
    return frame(np.concatenate(animal), np.concatenate(cell), inh, exc).assign(row=rows)


def recalibrate(P, frames, rng):
    """Repeat-half tolerances and site noise of resampled mice, from random halves of their own sweeps."""
    dist, noise = [], []
    for f in frames:
        o0, i0, o1, i1 = split(P, f.row.to_numpy(), rng)
        h = f.assign(out0=o0, in0=i0, out1=o1, in1=i1)
        if not np.isfinite(o0 + o1).any():
            continue  # no site of this mouse has two retained sweeps
        dist.append(st.distance(st.cloud(h, 0), st.cloud(h, 1), True))
        noise.append(h.assign(e=abs(h.out0 - h.out1) + abs(h.in0 - h.in1)).groupby(CELL).e.median().median())
    d = np.median(np.array(dist), axis=0)
    return float(d[0]), float(d[1]), float(np.median(noise))


def _safe(source, target, tol, si_tol, noise):
    try:
        return minimum(source, target, tol, si_tol, noise)
    except RuntimeError as error:  # a solver failure is recorded, never read as zero
        return dict(fixed_score=np.nan, allowed_score=np.nan, feasible=False, crossing=np.nan, error=str(error)[:60])


def draw_maps(P, da_mice, rng):
    """The shared resampled control pool and one resampled map per target mouse."""
    pool = draw_map(P, rng.choice(P.controls, len(P.controls)), rng)
    return pool, {m: draw_map(P, [m], rng) for m in [*da_mice, *P.controls]}


def source_without(P, held_out, rng):
    """A resampled control pool that never contains the held-out animal."""
    others = [c for c in P.controls if c != held_out]
    return draw_map(P, rng.choice(others, len(others)), rng)


def bootstrap_draw(P, da_mice, seed):
    """One hierarchical bootstrap experiment: controls, every target mouse and the sensitivity fits."""
    rng = np.random.default_rng(seed)
    pool, frames = draw_maps(P, da_mice, rng)
    pool = st.cloud(pool)
    targets = {m: st.cloud(f) for m, f in frames.items()}
    # Source without one control. It serves that control as a held-out target and the omit-one check.
    without = {h: st.cloud(source_without(P, h, rng)) for h in P.controls}
    new = recalibrate(P, list(frames.values()), rng)
    rows = []
    for m in da_mice:
        rows.append(dict(animal=m, kind="DA", setting="Fixed tolerance", **_safe(pool, targets[m], P.tol, P.si_tol, P.noise)))
        rows.append(dict(animal=m, kind="DA", setting="Recalibrated tolerance", **_safe(pool, targets[m], *new)))
        for h in P.controls:
            rows.append(dict(animal=m, kind="DA", setting=f"Without {h}", **_safe(without[h], targets[m], P.tol, P.si_tol, P.noise)))
    for h in P.controls:
        rows.append(dict(animal=h, kind="Control", setting="Fixed tolerance", **_safe(without[h], targets[h], P.tol, P.si_tol, P.noise)))
        rows.append(dict(animal=h, kind="Control", setting="Recalibrated tolerance", **_safe(without[h], targets[h], *new)))
    return pd.DataFrame(rows).assign(tolerance=new[0], si_tolerance=new[1], noise=new[2])


def parallel(function, seeds, *args, jobs=-2):
    """Run one seeded task per draw. Results do not depend on the number of workers."""
    here = str(Path(__file__).parent)
    if here not in os.environ.get("PYTHONPATH", ""):
        os.environ["PYTHONPATH"] = here + os.pathsep + os.environ.get("PYTHONPATH", "")
    return Parallel(n_jobs=jobs, batch_size=8)(delayed(function)(*args, s) for s in seeds)


def seeds(seed, n, stream):
    """Independent child seeds. Each analysis has its own stream so draws never collide."""
    return np.random.SeedSequence([seed, stream]).spawn(n)


def cached(name, stamp, build, refresh=False):
    """Reuse a saved table only when its input and settings fingerprint matches."""
    data, meta = OUT / f"{name}.csv", OUT / f"{name}.json"
    if not refresh and data.exists() and meta.exists() and json.loads(meta.read_text())["fingerprint"] == stamp:
        return read(data)
    start = time.time()
    table = build()
    table.to_csv(data, index=False)
    meta.write_text(json.dumps(dict(fingerprint=stamp, seconds=round(time.time() - start, 1), rows=len(table))))
    return read(data)  # the fresh table is read back so both paths return identical types


def read(path):
    """Only empty cells are missing. Labels such as "None" stay text."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def runtime(name):
    return json.loads((OUT / f"{name}.json").read_text())["seconds"]


def bootstrap(P, da, draws=1000, seed=SEED, refresh=False):
    """H4d. Per-mouse minimum crossing in every hierarchical bootstrap experiment."""
    mice = list(da.sort_values("slope").animal)
    stamp = fingerprint(P.z, dict(analysis="H4d", draws=draws, seed=seed, tol=P.tol, si=P.si_tol, noise=P.noise, mice=mice))

    def build():
        parts = parallel(bootstrap_draw, seeds(seed, draws, 1), P, mice)
        return pd.concat([p.assign(draw=i) for i, p in enumerate(parts)], ignore_index=True)
    return cached("C_H4d_bootstrap", stamp, build, refresh)


# ---------------------------------------------------------------------------------------------
# H4e. Repeat noise as a negative control
# ---------------------------------------------------------------------------------------------
SI_EDGES = np.array([0, .1, .2, .35, .5, .75, 1.0000001])
COUNTS = (1, 2, 3, 4, 5)


def signed_index(inh, exc):
    return (inh - exc) / (inh + exc)


def _halves(y, order, k):
    """I and E of two disjoint means of k sweeps, for every row of sweep orders."""
    out = []
    for part in (order[:, :k], order[:, k:2 * k]):
        w = np.zeros((len(order), y.shape[0]))
        np.put_along_axis(w, part, 1 / k, axis=1)
        mean = w @ y
        out += [np.abs(mean.max(1)), np.abs(mean.min(1))]
    return out


def split_site(y, splits, rng):
    """Random disjoint halves of one site's sweeps.

    Sign disagreement is scored only where both halves have a sign. A half with I exactly equal
    to E is an exact tie and is counted separately. Disagreement binned by distance from SI zero
    uses half A for the bin and half B for the test, so the bin never sees the sweeps that score it.
    """
    n = len(y)
    h = n // 2
    order = rng.random((splits, n)).argsort(1)
    row = dict(n=n, per_half=h)
    for k in COUNTS:
        if k > h:
            continue
        ia, ea, ib, eb = _halves(y, order, k)
        a, b = np.sign(ia - ea), np.sign(ib - eb)
        valid = (a != 0) & (b != 0)
        row[f"disagree_{k}"] = (a != b)[valid].mean() if valid.any() else np.nan
        if k == h:
            sa, sb = signed_index(ia, ea), signed_index(ib, eb)
            row.update(disagree=row[f"disagree_{k}"], ties=int((~valid).sum()), si_a=sa[0], si_b=sb[0],
                       mean_abs_si=np.abs(np.r_[sa, sb]).mean())
            where = np.digitize(np.abs(sa), SI_EDGES) - 1
            for j in range(len(SI_EDGES) - 1):
                row[f"bin_n_{j}"] = int((valid & (where == j)).sum())
                row[f"bin_x_{j}"] = int((valid & (where == j) & (a != b)).sum())
    if h == 0:
        return row  # one retained sweep cannot be split
    # First against last repeats. The middle sweep is left out when the count is odd.
    first, last = np.arange(h)[None], np.arange(n - h, n)[None]
    i0, e0, i1, e1 = _halves(y, np.c_[first, last], h)
    row.update(si_first=signed_index(i0, e0)[0], si_last=signed_index(i1, e1)[0],
               drift_disagree=float(np.sign(i0 - e0)[0] != np.sign(i1 - e1)[0]))
    return row


def split_repeats(P, splits=1000, seed=SEED, refresh=False):
    """H4e. Sign disagreement between random halves of the same recording, for every site."""
    stamp = fingerprint(P.z, dict(analysis="H4e sites", splits=splits, seed=seed, edges=SI_EDGES.tolist()))

    def build():
        rng = np.random.default_rng(seeds(seed, 1, 2)[0])
        rows = [split_site(P.stacks[int(P.n[i])][P.slot[i]], splits, rng) for i in range(len(P.z))]
        return pd.concat([P.z[KEYS + ["spot_idx", "outward", "inward", "peak_SI"]], pd.DataFrame(rows)], axis=1)
    t = cached("C_H4e_split_sites", stamp, build, refresh)
    # Strength is ranked on all repeats, which include the sweeps that are split. It is labelled as such.
    t["strength"] = (t.outward + t.inward).groupby([t[c] for c in CELL]).rank(pct=True)
    return t


def half_map_task(P, animal, size, n, seed):
    """Minimum crossing between two half maps of one mouse, for n random splits."""
    rng = np.random.default_rng(seed)
    rows = np.concatenate(P.cells[animal])
    # Only sites with two or more retained sweeps have halves.
    rows = rows[P.n[rows] >= 2]
    z = P.z.iloc[rows]
    out = []
    if not len(rows):
        return pd.DataFrame(out)
    for _ in range(n):
        ia, ea, ib, eb = split(P, rows, rng, size)
        a = st.cloud(frame(z.animal.to_numpy(), z.cell.to_numpy(), ia, ea).assign(results_folder=z.results_folder.to_numpy()))
        b = st.cloud(frame(z.animal.to_numpy(), z.cell.to_numpy(), ib, eb).assign(results_folder=z.results_folder.to_numpy()))
        raw = (np.sign(ia - ea) != np.sign(ib - eb))
        w = (1 / z.groupby(CELL).cell.transform("size")).to_numpy()
        w = w / z.groupby(CELL).ngroups  # sites equal within cell, cells equal within mouse
        out.append(dict(animal=animal, per_half=size or 0, raw=float(w @ raw), **_safe(a, b, P.tol, P.si_tol, P.noise)))
    return pd.DataFrame(out)


def half_maps(P, splits=1000, seed=SEED, sizes=(1, 2, 3, None), refresh=False):
    """H4e. The H4 minimum crossing fitted between two half maps of the same mouse.

    per_half = 0 means balanced halves of all available repeats. Smaller values use at most that
    many sweeps per half, which gives the repeat-count curve.
    """
    stamp = fingerprint(P.z, dict(analysis="H4e maps", splits=splits, seed=seed, sizes=[s or 0 for s in sizes],
                                  tol=P.tol, si=P.si_tol))

    def build():
        tasks = [(a, s) for a in P.cells for s in sizes]
        ss = seeds(seed, len(tasks), 3)
        here = str(Path(__file__).parent)
        if here not in os.environ.get("PYTHONPATH", ""):
            os.environ["PYTHONPATH"] = here + os.pathsep + os.environ.get("PYTHONPATH", "")
        parts = Parallel(n_jobs=-2)(delayed(half_map_task)(P, a, s, splits, q) for (a, s), q in zip(tasks, ss))
        return pd.concat(parts, ignore_index=True)
    return cached("C_H4e_half_maps", stamp, build, refresh)


# ---------------------------------------------------------------------------------------------
# H4f. Known switching as a positive control
# ---------------------------------------------------------------------------------------------
LEVELS = (0, .02, .05, .10, .20, .30, .40, .50)  # the last two go past the planned range to look for a threshold
DIRECTIONS = ("Inhibitory to excitatory", "Excitatory to inhibitory", "Balanced")


def site_weights(g):
    """Map weights of H4: mice equal, cells equal within mouse, sites equal within cell."""
    w = 1 / g.groupby(CELL).cell.transform("size").to_numpy()
    w = w / pd.Series(w, index=g.index).groupby(g.animal).transform("sum").to_numpy()
    return w / w.sum()


def choose(weights, eligible, target, rng):
    """Random eligible sites whose summed weight comes closest to the target."""
    order = rng.permutation(np.flatnonzero(eligible))
    total = np.cumsum(weights[order])
    stop = 0 if target <= 0 else int(np.abs(np.r_[0, total] - target).argmin())
    return order[:stop]


SELECTIONS = ("Any site", "Strongly signed sites")


def inject(g, level, direction, rng, selection="Any site"):
    """Swap the I and E peaks of chosen sites. Every chosen site changes its dominant sign.

    Returns the changed table and the realised weight that switched, which can differ a little
    from the requested level because weight comes in whole sites. "Strongly signed sites" draws
    only from the third of sites of each sign with the largest |I - E|.
    """
    w = site_weights(g)
    sign = np.sign(g.outward - g.inward).to_numpy()
    if selection == "Strongly signed sites":
        gap = np.abs(g.outward - g.inward)
        sign = np.where(gap >= gap.groupby(sign).transform(lambda v: v.quantile(2 / 3)).to_numpy(), sign, 0)
    elif selection != "Any site":
        raise ValueError(selection)
    start = np.sign(g.outward - g.inward).to_numpy()
    parts = {"Inhibitory to excitatory": [(1, level)], "Excitatory to inhibitory": [(-1, level)],
             "Balanced": [(1, level / 2), (-1, level / 2)]}[direction]
    picked = np.concatenate([choose(w, sign == s, share, rng) for s, share in parts]).astype(int)
    out = g.copy()
    cols = [out.columns.get_loc("outward"), out.columns.get_loc("inward")]
    out.iloc[picked, cols] = g.iloc[picked][["inward", "outward"]].to_numpy()
    after = np.sign(out.outward - out.inward).to_numpy()
    assert (after[picked] == -start[picked]).all() and (np.delete(after, picked) == np.delete(start, picked)).all()
    return out, float(w[picked].sum()), picked


def injection(P, da=None, reps=50, seed=SEED, refresh=False):
    """H4f. Inject a known switching weight into the pooled control map and refit H4.

    The source is the recorded control map and the target the same map with chosen sites switched,
    so nothing but the injected switch separates them.
    """
    stamp = fingerprint(P.z, dict(analysis="H4f", reps=reps, seed=seed, levels=LEVELS, selections=SELECTIONS, tol=P.tol, si=P.si_tol))

    def build():
        rng = np.random.default_rng(seeds(seed, 1, 4)[0])
        g = P.z[P.z.animal.isin(P.controls)]
        source = st.cloud(g)
        rows = []
        for selection in SELECTIONS:
            for direction in DIRECTIONS:
                for level in LEVELS:
                    for rep in range(reps if level else 1):
                        target, realised, picked = inject(g, level, direction, rng, selection)
                        rows.append(dict(selection=selection, direction=direction, level=level, rep=rep, realised=realised,
                                         **_safe(source, st.cloud(target), P.tol, P.si_tol, P.noise)))
        return pd.DataFrame(rows)
    return cached("C_H4f_injection", stamp, build, refresh)
