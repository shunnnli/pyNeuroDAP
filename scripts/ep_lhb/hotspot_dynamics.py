"""Mouse-level strength, repeat-split sensitivity and DMD timing analyses."""

from collections import Counter
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from analysis import SEED, loo_mae, window_scan
from sites import CELL, LEVEL, held_tails, mice, summarize


def paired_maps(s, da):
    m = mice(summarize(s)).merge(
        range_scores(s)
        .groupby("animal")
        .mean(numeric_only=True)
        .drop(columns="cell", errors="ignore"),
        on="animal",
        validate="1:1",
    )
    p = m.merge(da, on="animal", validate="1:1")
    assert (p.group == p.task).all()
    p["old_supported"] = p.direction * p.old_level < 0
    for col in ["B", *RANGES]:
        p["mismatch_" + col] = (
            p.old_supported & (p.direction * p.level < 0) & (p.direction * p[col] > 0)
        )
    return p


def dmd_windows(p, traces, span=31, permutations=1999):
    """Triangular support so that every displayed window fits the fixed cohort."""
    results = []
    groups = [k for k in RANGES if k in p]
    for col in groups:
        result = window_scan(
            p,
            traces,
            widths=range(10, span + 1),
            offsets=range(span - 9),
            max_span=span,
            target=col,
            permutations=permutations,
        )
        result["tail"] = col
        # Correct across strength groups in addition to the joint window search.
        result["p_scan"] = (len(groups) * result.p_scan).clip(upper=1)
        results.append(result)
    return pd.concat(results, ignore_index=True)


def signed_profiles(z, sign="peak_SI"):
    """Display the signed contribution, preserving resolution near zero."""
    edges = np.array([0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.00001])
    idx = np.searchsorted(edges, abs(z.peak_contribution), side="right") - 1
    z = z.assign(band=np.sign(z.peak_contribution) * (idx + 1))
    return (
        z.groupby(["group", *CELL, "band"])[[sign, "peak_contribution"]]
        .mean()
        .groupby(level=["group", "animal", "band"])
        .mean()
        .reset_index()
    )


def folds(s):
    """Score in the opposite sweep half, ordered by the first half's absolute peak."""
    for key, g in s.dropna(subset=["q0", "q1"]).groupby(LEVEL):
        if len(g) < 2:
            continue
        for j in [0, 1]:
            order = np.argsort(abs(g[f"q{j}"].to_numpy()), kind="stable")
            q = g[f"q{1 - j}"].to_numpy()[order]
            if abs(q).sum() > 0:
                yield key, q


def rank_profiles(s):
    """Four disjoint bins with at least one site per bin, scored on held-out repeats."""
    rows = []
    for key, q in folds(s):
        if len(q) < 4:
            continue
        # Use rank midpoints so unequal bins do not always favor the weak end.
        bins = np.floor(4 * (np.arange(len(q)) + 0.5) / len(q)).astype(int)
        for j in range(4):
            subset = q[bins == j]
            rows.append(
                dict(
                    zip(LEVEL, key),
                    quartile=j + 1,
                    contribution=subset.sum() / abs(q).sum(),
                    balance=subset.sum() / abs(subset).sum()
                    if abs(subset).sum()
                    else np.nan,
                )
            )
    return (
        pd.DataFrame(rows)
        .groupby([*CELL, "quartile"])[["contribution", "balance"]]
        .mean()
        .groupby(level=["animal", "quartile"])
        .mean()
        .reset_index()
    )


def rank_correlations(df, by="quartile", value="contribution", repeats=2000):
    rng = np.random.default_rng(SEED)
    rows = []
    for k, g in df.groupby(by):
        a = g.sort_values("animal")[[value, "level", "slope"]].to_numpy()
        idx = np.vstack(
            [np.arange(len(g)), rng.integers(len(g), size=(repeats, len(g)))]
        )
        ranked = rankdata(a[idx], axis=1)
        ranked -= ranked.mean(axis=1, keepdims=True)
        with np.errstate(invalid="ignore"):
            ranked /= np.linalg.norm(ranked, axis=1, keepdims=True)
        for j, target in enumerate(["amplitude", "slope"], 1):
            cor = (ranked[:, :, 0] * ranked[:, :, j]).sum(1)
            lo, hi = np.nanquantile(cor[1:], [0.025, 0.975])
            rows.append(
                {
                    by: k,
                    "target": target,
                    "rho": cor[0],
                    "lo": lo,
                    "hi": hi,
                    "mice": len(a),
                }
            )
    return pd.DataFrame(rows)


def removal_scan(s, paired, steps=range(0, 81, 10), draws=500):
    """Recompute remaining balance, comparing to equal-count random deletion.

    A common random ordering per site is used across sweep halves and thresholds.
    """
    rng = np.random.default_rng(SEED)
    data = paired.sort_values("animal")
    parts = {}
    permutations = {}
    steps = list(steps)
    for key, q in folds(s[s.animal.isin(data.animal)]):
        n = len(q)
        if key not in permutations:
            permutations[key] = rng.random((draws, n)).argsort(axis=1)
        # Reconstruct original site order for a common deletion across folds.
        parts.setdefault(key, []).append(q)
    if len({key[:3] for key in parts}) != len(parts):
        raise ValueError("Expected one retained search level per cell")
    cell_results = []
    ids = []
    # q0 and q1 in original spot order let each random draw delete identical sites.
    for key, g in (
        s[s.animal.isin(data.animal)].dropna(subset=["q0", "q1"]).groupby(LEVEL)
    ):
        if key not in parts:
            continue
        qs = parts[key]
        if len(qs) != 2:
            raise ValueError("Both sweep halves required")
        n = len(g)
        remove = np.minimum(
            n - 1, np.floor(n * np.asarray(steps) / 100 + 0.5).astype(int)
        )
        scores = []
        for j, q in enumerate(qs):
            random = g[f"q{1 - j}"].to_numpy()[permutations[key]]
            ordered = np.vstack([q, q[::-1], random])
            sums = np.cumsum(ordered, axis=1)[:, n - remove - 1]
            totals = np.cumsum(abs(ordered), axis=1)[:, n - remove - 1]
            scores.append(
                np.divide(
                    sums, totals, out=np.full_like(sums, np.nan), where=totals > 0
                )
            )
        ids.append(key[0])
        cell_results.append(np.nanmean(scores, axis=0))
    cell_results = np.array(cell_results)
    values = np.stack(
        [np.nanmean(cell_results[np.array(ids) == m], axis=0) for m in data.animal]
    )
    ranks = rankdata(values, axis=0)
    ranks -= ranks.mean(0)
    ranks /= np.linalg.norm(ranks, axis=0)
    rows = []
    for col, label in [("slope", "slope"), ("level", "amplitude")]:
        y = rankdata(data[col])
        y -= y.mean()
        corr = np.tensordot(y / np.linalg.norm(y), ranks, axes=(0, 0))
        lo, med, hi = np.quantile(corr[2:], [0.025, 0.5, 0.975], axis=0)
        for i, pct in enumerate(steps):
            rows.append(
                dict(
                    percent=pct,
                    target=label,
                    remove_strong=corr[0, i],
                    remove_weak=corr[1, i],
                    random=med[i],
                    lo=lo[i],
                    hi=hi[i],
                    **{
                        "p_" + label: min(
                            1.0,
                            2
                            * (
                                1
                                + min(
                                    np.sum(corr[2:, i] <= obs + 1e-10),
                                    np.sum(corr[2:, i] >= obs - 1e-10),
                                )
                            )
                            / (draws + 1),
                        )
                        for label, obs in zip(["strong", "weak"], corr[:2, i])
                    },
                )
            )
    return pd.DataFrame(rows)


def threshold_predictions(s, paired, percentages=range(5, 51, 5)):
    rows = []
    for pct in percentages:
        tails = held_tails(s, pct / 100, cap_half=True)
        g = paired[["animal", "level", "slope", "B"]].merge(
            tails, on="animal", validate="1:1"
        )
        if len(g) != len(paired):
            raise ValueError("Threshold changed paired cohort")
        for target in ["level", "slope"]:
            y = g[target].values
            for name, cols in [
                ("Mean only", []),
                ("All sites", ["B"]),
                ("Strong", ["strong"]),
                ("Weak", ["weak"]),
                ("Both", ["strong", "weak"]),
            ]:
                rows.append(
                    dict(
                        percent=pct,
                        target=target,
                        model=name,
                        mae=loo_mae(g[cols], y),
                        mice=len(g),
                    )
                )
    return pd.DataFrame(rows)


def decile_profiles(s):
    """Integrate each site's rank interval over ten equal-mass bins, including sparse maps."""
    rows = []
    for key, q in folds(s):
        site = np.linspace(0, 1, len(q) + 1)
        for i in range(10):
            weight = np.diff(np.clip(site, i / 10, (i + 1) / 10)) * len(q)
            rows.append(
                dict(
                    zip(LEVEL, key),
                    decile=i + 1,
                    contribution=weight @ q / abs(q).sum(),
                )
            )
    return (
        pd.DataFrame(rows)
        .groupby([*CELL, "decile"])
        .contribution.mean()
        .groupby(level=["animal", "decile"])
        .mean()
        .reset_index()
    )


def holm(values):
    p = np.asarray(values)
    idx = np.argsort(p)
    out = np.empty_like(p, dtype=float)
    out[idx] = np.minimum(1, np.maximum.accumulate(p[idx] * np.arange(len(p), 0, -1)))
    return out


@lru_cache(maxsize=64)
def _rank_null(a, b):
    """Count exact permutation dot products by subset, including tied ranks."""
    counts = {0: Counter({0: 1})}
    for x in a:
        next_counts = {}
        for mask, totals in counts.items():
            for j, y in enumerate(b):
                bit = 1 << j
                if mask & bit:
                    continue
                dest = next_counts.setdefault(mask | bit, Counter())
                for total, count in totals.items():
                    dest[total + x * y] += count
        counts = next_counts
    return counts[(1 << len(a)) - 1]


def exact_rank_p(x, y):
    """Two-sided exact Spearman test. Scaling centered ranks by two keeps ties exact."""
    if len(x) != len(y) or not np.isfinite([x, y]).all():
        raise ValueError("Expected complete paired ranks")
    a, b = (np.rint(2 * rankdata(v) - len(v) - 1).astype(int) for v in (x, y))
    observed = abs(a @ b)
    null = _rank_null(tuple(sorted(a.tolist())), tuple(sorted(b.tolist())))
    return sum(c for k, c in null.items() if abs(k) >= observed) / sum(null.values())


def profile_tests(s):
    """Per-mouse exact sign flip of cell-level rank associations, treating cells as units."""
    from itertools import product

    rows = []
    for mouse, g in s.groupby("animal"):
        for metric in ["hotspot_sign", "peak_contribution"]:
            vals = np.array(
                [
                    c.percent.corr(c[metric], method="spearman")
                    for _, c in g.groupby(CELL)
                ]
            )
            vals = vals[np.isfinite(vals)]
            if not len(vals):
                continue
            null = np.array(list(product([-1, 1], repeat=len(vals)))) @ vals
            rows.append(
                dict(
                    animal=mouse,
                    metric=metric,
                    cells=len(vals),
                    rho=vals.mean(),
                    p=np.mean(abs(null) >= abs(vals.sum()) - 1e-10),
                )
            )
    result = pd.DataFrame(rows)
    result["adjusted"] = holm(result.p)
    return result


def timed_deciles(profiles, traces, span=31, widths=(10, 20)):
    """Complete chronological windows with exact rank p values for small mouse cohorts."""
    from analysis import slope

    cells = profiles.pivot(index="animal", columns="decile", values="contribution")
    if cells.isna().any().any():
        raise ValueError("Expected complete decile profiles")
    rows = []
    for width in widths:
        for lag in range(span - width + 1):
            mice = [m for m in cells.index if len(traces[m]) >= width + lag]
            n = len(mice)
            if n < 3:
                continue
            y = np.array([slope(traces[m][-width - lag : -lag or None]) for m in mice])
            for decile, x in cells.loc[mice].items():
                if x.nunique() == 1 or np.ptp(y) == 0:
                    continue
                rho = np.corrcoef(rankdata(x), rankdata(y))[0, 1]
                p = exact_rank_p(x, y)
                rows.append(
                    dict(width=width, offset=lag, decile=decile, mice=n, rho=rho, p=p)
                )
    return pd.DataFrame(rows)


def tail_audit(s):
    """Separate the effect of reranking across repeats from signed cancellation."""
    rows = []
    for key, g in s.dropna(subset=["q0", "q1"]).groupby(LEVEL):
        if len(g) < 2:
            continue
        k = int(np.ceil(len(g) * 0.1))
        for rank, score, method in [
            ("q", "q", "full"),
            ("q0", "q1", "split"),
            ("q1", "q0", "split"),
        ]:
            order = np.argsort(abs(g[rank].to_numpy()), kind="stable")
            q = g[score].to_numpy()[order]
            if abs(q).sum() == 0:
                continue
            c = q / abs(q).sum()
            rows.append(
                dict(
                    zip(LEVEL, key),
                    method=method,
                    weak=c[:k].sum(),
                    strong=c[-k:].sum(),
                    weak_mass=abs(c[:k]).sum(),
                    strong_mass=abs(c[-k:]).sum(),
                )
            )
    return (
        pd.DataFrame(rows)
        .groupby([*CELL, "method"])[["weak", "strong", "weak_mass", "strong_mass"]]
        .mean()
        .groupby(level=["animal", "method"])
        .mean()
        .reset_index()
    )


RANGES = {"strong": (0.8, 1.0), "intermediate": (0.4, 0.6), "weak": (0.0, 0.2)}


def range_scores(s, *, peak_sign=False, full=False):
    """Fractional rank boundaries, identical to aggregating the specified deciles."""
    rows = []
    cols = ["q"] if full or peak_sign else ["q0", "q1"]
    for key, g in s.dropna(subset=cols).groupby(LEVEL):
        n = len(g)
        edges = np.linspace(0, 1, n + 1)
        for rank in cols:
            order = np.argsort(abs(g[rank].to_numpy()), kind="stable")
            q = g[cols[-1 - cols.index(rank)]].to_numpy()[order]
            if not abs(q).sum():
                continue
            row = dict(zip(LEVEL, key))
            for name, (lo, hi) in RANGES.items():
                weight = n * np.diff(np.clip(edges, lo, hi))
                if peak_sign:
                    row[name] = np.average(g.peak_SI.to_numpy()[order], weights=weight)
                else:
                    row[name] = (weight @ q) / abs(q).sum()
                    row[name + "_mass"] = (weight @ abs(q)) / abs(q).sum()
            rows.append(row)
    return (
        pd.DataFrame(rows)
        .groupby(CELL)
        .mean(numeric_only=True)
        .drop(columns=["search_idx", "final_depth"], errors="ignore")
        .reset_index()
    )


def range_predictions(p):
    rows = []
    for target in ["level", "slope"]:
        for label, cols in [
            ("Mean only", []),
            ("All sites", ["B"]),
            *[(k.title(), [k]) for k in RANGES],
            ("Three together", list(RANGES)),
        ]:
            rows.append(
                dict(target=target, model=label, mae=loo_mae(p[cols], p[target]))
            )
    return pd.DataFrame(rows)


def terminal_map(profiles, traces):
    """Exact Spearman tests by terminal length for the ten contribution deciles."""
    from analysis import slope

    wide = profiles.pivot(index="animal", columns="decile", values="contribution")
    rows = []
    for width in range(10, 32):
        g = wide.loc[[m for m in wide.index if len(traces[m]) >= width]]
        for measure, func in [("amplitude", np.mean), ("slope", slope)]:
            values = [func(traces[m][-width:]) for m in g.index]
            for k, x in g.items():
                rows.append(
                    dict(
                        width=width,
                        measure=measure,
                        decile=k,
                        mice=len(g),
                        rho=np.corrcoef(rankdata(x), rankdata(values))[0, 1],
                        p=exact_rank_p(x, values),
                    )
                )
    out = pd.DataFrame(rows)
    out["adjusted"] = holm(out.p)
    return out


def random_range_draws(s, cache, ns, draws=1000, seed=SEED):
    """Random balanced bipartitions shared within each search level, scored both ways."""
    rng = np.random.default_rng(seed)
    frames = []
    for key, g in s[s.group.isin(["reward", "punish"])].groupby(LEVEL):
        records = [cache[ns["hotspot_trace_key"](row)] for row in g.to_dict("records")]
        n = len(records[0]["traces"])
        if n < 2 or any(len(r["traces"]) != n for r in records):
            raise ValueError(f"Unmatched repeats in {key}")
        # One random ordering per draw. Reuse peak calculations for repeated subsets.
        masks = rng.random((draws, n)).argsort(axis=1) < n // 2
        unique, idx = np.unique(np.vstack([masks, ~masks]), axis=0, return_inverse=True)
        peaks = np.array(
            [
                [
                    ns["get_synaptic_peak"](r["traces"][mask], r["time_ms"])
                    for r in records
                ]
                for mask in unique
            ]
        )
        if not np.isfinite(peaks).all() or np.any(abs(peaks).sum(1) == 0):
            raise ValueError(f"Invalid split peak in {key}")
        halves = peaks[idx.ravel()].reshape(2, draws, len(g))
        order = np.argsort(abs(halves), axis=-1, kind="stable")
        scores = np.take_along_axis(halves[::-1], order, axis=-1)
        scores /= abs(scores).sum(axis=-1, keepdims=True)
        edges = np.linspace(0, 1, len(g) + 1)
        data = {
            name: (scores @ (len(g) * np.diff(np.clip(edges, lo, hi)))).mean(axis=0)
            for name, (lo, hi) in RANGES.items()
        }
        frames.append(
            pd.DataFrame(dict(zip(LEVEL, key)), index=range(draws)).assign(
                group=g.group.iloc[0], draw=np.arange(1, draws + 1), **data
            )
        )
    cells = pd.concat(frames).groupby(["group", *CELL, "draw"])[list(RANGES)].mean()
    return cells.groupby(level=["group", "animal", "draw"]).mean().reset_index()


def reversal_splits(s, draws=1000, seed=SEED):
    """Recalculate signed peaks directly from retained traces using the DMD source."""
    from dmd_source import source, OUT

    ns, _ = source()
    return random_range_draws(
        s, pd.read_pickle(OUT / "qc_hotspot_trace_cache.pkl"), ns, draws, seed
    )


def agreement_rates(draws):
    aligned = draws[list(RANGES)].mul(
        draws.group.map({"reward": 1, "punish": -1}), axis=0
    )
    return (
        aligned.gt(0).groupby([draws.group, draws.animal]).mean() * 100
    ).reset_index()
