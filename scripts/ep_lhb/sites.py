"""DMD analyses at -35 mV. Use cells within mouse as the aggregation unit."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from dmd_source import OUT, source

CELL = ["animal", "results_folder", "cell"]
LEVEL = CELL + ["search_idx", "final_depth"]


def site_metrics(frame, cache, ns):
    """Odd/even splits keep the same repeat assignments across co-stimulated spots."""
    rows = []
    for row in frame.to_dict("records"):
        record = cache[ns["hotspot_trace_key"](row)]
        y, t = record["traces"], record["time_ms"]
        peak = ns["get_synaptic_peak"]
        q = peak(y, t)
        if not np.isclose(q, row["peak_amplitude_pa"]):
            raise ValueError("Cached peak mismatch")
        yc = ns["baseline_corrected_sweeps"](y, t)
        resp = (t >= 5) & (t <= 50)
        ctrl = (t >= 55) & (t <= 100)
        a = yc[:, resp]
        b = yc[:, ctrl]
        extra = {"q": q, "charge": row["synaptic_charge_pc"], "n": len(y)}
        extra["peak_SI"] = ns["get_synaptic_sign_idx"](y, t, mode="peak")
        if len(y) >= 2:
            for j in (0, 1):
                extra[f"q{j}"] = peak(y[j::2], t)
                extra[f"area{j}"] = abs(a[j::2].mean(0)).mean()
            extra["agree"] = float(extra["q0"] * extra["q1"] > 0)
            extra["drift"] = peak(y[len(y) // 2 :], t) - peak(y[: len(y) // 2], t)
        if len(y) >= 8 and b.shape[1] >= a.shape[1] * 0.95:
            # Exploratory Kim-style component co-occurrence at the measured mixed potential.
            def components(v):
                return -v.min(1), v.max(1)

            e, h = components(a)
            en, hn = components(b)
            E = e > np.quantile(en, 0.95)
            outward = h > np.quantile(hn, 0.95)
            extra["joint_excess"] = (E & outward).mean() - E.mean() * outward.mean()
            extra["null_joint"] = (
                np.mean(
                    [np.mean(E & np.roll(outward, j)) for j in range(1, len(outward))]
                )
                - E.mean() * outward.mean()
            )
            for name, x, mask in [("I_given_E", h, E), ("E_given_I", e, outward)]:
                if mask.any() and not mask.all():
                    extra[name] = x[mask].mean() - x[~mask].mean()
            for name, x, z in [
                ("cofluct", e, h),
                ("control", en, hn),
                ("success", e[E | outward], h[E | outward]),
            ]:
                if len(x) >= 5 and x.std() * z.std() > 0:
                    extra[name] = np.corrcoef(x, z)[0, 1]
        rows.append({**row, **extra})
    return pd.DataFrame(rows)


def summarize(s):
    rows = []
    for key, g in s.groupby(CELL):
        q = g.q.to_numpy()
        w = abs(q).sum()
        if w == 0:
            continue
        p = (q[q != 0] > 0).mean()
        row = dict(zip(CELL, key))
        row.update(
            group=g.group.iloc[0],
            spots=len(q),
            W=w,
            avg_size=w / len(q),
            B=q.sum() / w,
            pI=p,
            weight=q.sum() / w - (2 * p - 1),
            net=q.sum(),
            opposing=1 - abs(q.sum() / w),
            agree=g.agree.mean(),
            charge_disagree=(g.q * g.charge < 0).mean(),
            positive=q[q > 0].sum(),
            negative=-q[q < 0].sum(),
            mixed_reliable=bool(
                ((g.q > 0) & (g.agree == 1)).any()
                and ((g.q < 0) & (g.agree == 1)).any()
            ),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def split(s, metric="q", top=None):
    """Compare top quartile (or fixed K) and remainder. Same denominator per cell per fold."""
    parts = []
    for _, g in s.dropna(subset=["q0", "q1"]).groupby(LEVEL):
        k = int(np.ceil(len(g) / 4)) if top is None else top
        if len(g) <= k:
            continue
        for j in (0, 1):
            rank = rankdata(abs(g[f"{metric}{j}"]), method="ordinal")
            q = g[f"q{1 - j}"].to_numpy()
            h = g[CELL + ["group"]].copy()
            h["fold"] = j
            h["rank"] = (rank - 1) / (len(g) - 1)
            h["strong"] = rank > len(g) - k
            h["current"] = q
            h["pI"] = (q > 0).astype(float)
            h["other_rank"] = (rankdata(abs(g[f"{metric}{1 - j}"])) - 1) / (len(g) - 1)
            parts.append(h)
    rows = []
    if not parts:
        return pd.DataFrame()
    for key, g in pd.concat(parts).groupby(CELL + ["fold"]):
        w = g.current.abs().sum()
        if w <= 0:
            continue
        row = dict(zip(CELL + ["fold"], key))
        row.update(
            group=g.group.iloc[0],
            sites=len(g),
            rank_stability=g["rank"].corr(g.other_rank),
            rank_effect=np.polyfit(g["rank"], g.pI, 1)[0],
            held_balance=g.current.sum() / w,
        )
        for name, sub in [("strong", g[g.strong]), ("rest", g[~g.strong])]:
            row[name] = sub.current.sum() / w
            row[name + "_pI"] = sub.pI.mean()
            row[name + "_drive"] = sub.current.abs().sum() / w
            row[name + "_net"] = sub.current.sum()
        assert np.isclose(row["strong"] + row["rest"], row["held_balance"])
        rows.append(row)
    return (
        pd.DataFrame(rows)
        .groupby(CELL + ["group"], as_index=False)
        .mean(numeric_only=True)
    )


def mice(c):
    return (
        c.groupby(["animal", "group"], as_index=False)
        .mean(numeric_only=True)
        .drop(columns="cell")
    )


def contrast(c):
    m = mice(c)
    m = m[m.group.isin(["reward", "punish"])]
    rows = []
    for omit in ["none", *m.animal]:
        g = m[m.animal != omit].groupby("group").mean(numeric_only=True)
        if len(g) != 2:
            continue
        delta = g.loc["reward"] - g.loc["punish"]
        rows.append(dict(omit=omit, **delta.to_dict()))
    return pd.DataFrame(rows)


def bounds(p, q):
    """m is hypothetical hidden mass of each target population, e is observed sign error."""
    rows = []
    for m in np.arange(0, 0.61, 0.025):
        for e in (0, 0.05, 0.1, 0.2):

            def interval(a):
                return (1 - m) * max(0, a - e), (1 - m) * min(1, a + e) + m

            lower, h = interval(p)
            u, v = interval(q)
            rows.append(dict(hidden=m, error=e, lower=max(0, lower - v, u - h)))
    return pd.DataFrame(rows)


def fixed_sign(s):
    """Exact counterexample for pooled observations with an unbounded hidden population."""
    counts = (
        s[s.group.isin(["reward", "punish"])]
        .groupby("group")
        .q.agg(positive=lambda x: sum(x > 0), negative=lambda x: sum(x < 0))
    )
    for sign in ["positive", "negative"]:
        counts[sign + "_pool"] = counts[sign].max()
        counts[sign + "_visibility"] = counts[sign] / counts[sign + "_pool"]
    return counts


if __name__ == "__main__":
    ns, _ = source()
    cache = pd.read_pickle(OUT / "qc_hotspot_trace_cache.pkl")
    frame = pd.read_csv(OUT / "hotspot_metrics_df.csv")
    sites = site_metrics(frame, cache, ns)
    sites.to_csv(OUT / "sites.csv", index=False)
    print(summarize(sites).groupby("group").spots.agg(["size", "sum"]))


def sensitivity(s):
    from scipy.spatial.distance import cdist

    isolated = pd.Series(False, index=s.index)
    for _, g in s.groupby(LEVEL):
        xy = g[["spot_x1_px", "spot_y1_px"]].values
        step = (g[["spot_x2_px", "spot_y2_px"]].values - xy + 1).mean(0)
        dist = cdist(xy / step, xy / step, "chebyshev")
        np.fill_diagonal(dist, np.inf)
        isolated.loc[g.index] = dist.min(axis=1) > 1.05
    subsets = {
        "all": s,
        "agree": s[s.agree == 1],
        "charge z ≥ 2": s[s.charge_excess_z >= 2],
        "depth ≥ 4": s[s.final_depth >= 4],
        "isolated": s[isolated],
    }
    out = []
    for key, a in subsets.items():
        if a.empty:
            continue
        m = mice(summarize(a))
        m = m[m.group != "random"]
        g = m.groupby("group").mean(numeric_only=True)
        if len(g) < 2:
            continue
        out.append(
            dict(
                filter=key,
                mice=len(m),
                sites=len(a[a.group != "random"]),
                delta_B=g.loc["reward", "B"] - g.loc["punish", "B"],
                delta_p=g.loc["reward", "pI"] - g.loc["punish", "pI"],
            )
        )
    return pd.DataFrame(out)


def population(c, B=4000):
    """Bootstrap independent mice, keeping each mouse's observed cell mix fixed."""
    m = mice(c)
    rng = np.random.default_rng(666367)

    def sample(group):
        v = m[m.group == group].pI.values
        return rng.choice(v, (B, len(v))).mean(1)

    diff = sample("reward") - sample("punish")
    return np.quantile(diff, [0.025, 0.5, 0.975])


def equal_yield(s, B=500):
    rng = np.random.default_rng(666367)
    groups = s[s.group != "random"].groupby(["group", "animal"])
    k = groups.size().min()
    delta = 0
    for task in ["reward", "punish"]:
        draws = []
        for (g, _), a in groups:
            if g != task:
                continue
            values = a.q.values > 0
            draws.append(
                np.array(
                    [rng.choice(values, k, replace=False).mean() for _ in range(B)]
                )
            )
        delta += np.mean(draws, axis=0) * (1 if task == "reward" else -1)
    return k, np.quantile(delta, [0.025, 0.5, 0.975])


def rank_contrast(frame, da):
    """Compare slopes of two simultaneously fitted, standardized components within mice."""
    d = mice(frame).merge(da, on="animal", validate="1:1")
    rows = []
    for omit in ["none", *d.animal]:
        g = d[d.animal != omit]
        for y in ["level", "slope", "old_level", "evoked", "evoked_slope", "abs_level"]:
            x = g[["strong", "rest"]].values
            if y == "abs_level":
                x = abs(x)
            values = g[y].values
            x = (x - x.mean(0)) / x.std(0)
            b = np.linalg.lstsq(x, (values - values.mean()) / values.std(), rcond=None)[
                0
            ]
            rows.append(
                dict(
                    omit=omit,
                    target=y,
                    mice=len(g),
                    strong=b[0],
                    rest=b[1],
                    difference=b[0] - b[1],
                )
            )
    return pd.DataFrame(rows)


def conditional_switch(s):
    """Bootstrap two conditional sign-fraction scenarios with cell-then-mouse weighting.

    Ambiguous sites retain their place in the denominator. Assigning all ambiguity
    adversarially gives a lower limit before allowing any unseen inputs.
    """
    a = s[s.group.isin(["reward", "punish"])].copy()
    a["sureI"] = ((a.q0 > 0) & (a.q1 > 0)).astype(float)
    a["possibleI"] = 1 - ((a.q0 < 0) & (a.q1 < 0)).astype(float)
    a["point"] = (a.q > 0).astype(float)
    v = (
        a.groupby(["group"] + CELL)[["sureI", "possibleI", "point"]]
        .mean()
        .groupby(level=[0, 1])
        .mean()
    )
    rng = np.random.default_rng(666367)

    def samples(task):
        x = v.loc[task].values
        return x[rng.integers(len(x), size=(4000, len(x)))].mean(1)

    R, P = samples("reward"), samples("punish")
    rows = []
    for hidden in (0, 0.05, 0.10, 0.2, 0.3):
        for label, lo, hi in [("point", 2, 2), ("split-ambiguous", 0, 1)]:
            diff = np.maximum(R[:, lo] - P[:, hi], P[:, lo] - R[:, hi])
            bound = np.maximum(0, (1 - hidden) * diff - hidden)
            r, p = v.loc["reward"].mean().values, v.loc["punish"].mean().values
            rows.append(
                dict(
                    signs=label,
                    hidden=hidden,
                    bound=max(
                        0, (1 - hidden) * max(r[lo] - p[hi], p[lo] - r[hi]) - hidden
                    ),
                    boot_lo=np.quantile(bound, 0.025),
                    boot_hi=np.quantile(bound, 0.975),
                )
            )
    return v, pd.DataFrame(rows)


def joint_state(s):
    """Descriptive resampling support for a polarity mismatch, not a posterior probability."""
    from analysis import OUT
    import h5py

    rng = np.random.default_rng(666367)
    rows = []
    info = pd.read_csv(OUT / "patch_sessions.csv")
    for m, g in s[s.group != "random"].groupby("animal"):
        if set(info.loc[(info.animal == m) & info.available, "which"]) != {
            "patch",
            "previous",
        }:
            continue
        sign = 1 if g.group.iloc[0] == "reward" else -1
        samples = {}
        for r in info[info.animal == m].itertuples():
            with h5py.File(OUT / "cache" / ("analysis_" + r.session + ".mat")) as f:
                d = f["analysis"]

                def texts(k):
                    return [
                        "".join(map(chr, f[ref][()].ravel()))
                        for ref in d[k][()].ravel()
                    ]

                i = list(zip(texts("event"), texts("name"))).index(
                    ("Stim only", "dLight")
                )

                def item(k):
                    return f[d[k][()].ravel()[i]]

                hi, lo = [item(k)["data"][1, :] for k in ("stageMax", "stageMin")]
                y = np.where(abs(hi) >= abs(lo), hi, lo)[-20:]
                x = item("data")[()].T[-20:]
                t = item("timestamp")[()].ravel()
                v = x[:, (t >= 0) & (t < 0.5)].mean(1) - x[
                    :, (t >= -0.5) & (t < 0)
                ].mean(1)
                starts = rng.integers(len(y), size=(2000, 5))
                idx = ((starts[:, :, None] + np.arange(4)) % len(y)).reshape(2000, 20)[
                    :, : len(y)
                ]
                samples[r.which] = [y[idx].mean(1), v[idx].mean(1)]
        # Resample cells with replacement and use a shared sweep half for each cell.
        by_cell = []
        for _, group in g.groupby(CELL):
            by_cell.append(
                [group[q].sum() / group[q].abs().sum() for q in ["q0", "q1"]]
            )
        a = np.asarray(by_cell)
        b = a[
            rng.integers(len(a), size=(2000, len(a))),
            rng.integers(2, size=(2000, len(a))),
        ].mean(1)

        def mismatch(i):
            return np.mean(
                (samples["previous"][i] * sign < 0)
                & (samples["patch"][i] * sign < 0)
                & (b * sign > 0)
            )

        rows.append(
            dict(
                animal=m,
                cells=len(a),
                new_bias=np.mean(b * sign > 0),
                old_peak_new_bias=mismatch(0),
                old_local_new_bias=mismatch(1),
            )
        )
    return pd.DataFrame(rows)


def strength_profiles(s, sign="peak_SI"):
    """Decile ranks and relative contribution address different questions."""
    z = s.copy()
    # Strength is I + E of the retained-sweep mean. Magnitude stays the share of absolute net drive.
    z["magnitude"] = z.peak_contribution.abs()
    groups = z.groupby(CELL)
    z["percent"] = 100 * z.total_peak / groups.total_peak.transform("max")
    z["bin"] = np.minimum(9, np.floor(z.percent / 10)) * 10 + 5
    n = groups.magnitude.transform("size")
    rank = groups.total_peak.rank(method="first")
    k = np.ceil(0.1 * n)
    z["tail"] = np.select(
        [(n >= 2) & (rank <= k), (n >= 2) & (rank > n - k)],
        ["Bottom", "Top"],
        default="",
    )
    net = groups.peak_contribution.transform("sum")
    for name, reference in [("whole", net), ("others", net - z.peak_contribution)]:
        z[name] = np.where(
            np.isclose(reference, 0) | np.isclose(z[sign], 0) | z[sign].isna(),
            np.nan,
            (reference * z[sign] > 0).astype(float),
        )

    def average(frame, key):
        return (
            frame.groupby(["group", *CELL, key])[[sign, "whole", "others"]]
            .mean()
            .groupby(level=["group", "animal", key])
            .mean()
            .reset_index()
        )

    return z, average(z[z["tail"] != ""], "tail"), average(z, "bin")


def held_tails(s, fraction=0.10, *, cap_half=False):
    """Choose equal numbers of extremes on one repeat half and score on the other."""
    parts = []
    for key, g in s.dropna(subset=["q0", "q1"]).groupby(LEVEL):
        k = int(np.ceil(fraction * len(g)))
        if cap_half:
            k = min(k, len(g) // 2)
        if k == 0 or 2 * k > len(g):
            continue
        for j in (0, 1):
            order = np.argsort(abs(g[f"q{j}"].to_numpy()), kind="stable")
            q = g[f"q{1 - j}"].to_numpy()[order]
            if abs(q).sum() == 0:
                continue
            parts.append(
                dict(
                    zip(LEVEL, key),
                    weak=q[:k].sum() / abs(q).sum(),
                    strong=q[-k:].sum() / abs(q).sum(),
                )
            )
    return (
        pd.DataFrame(parts)
        .groupby(CELL)[["strong", "weak"]]
        .mean()
        .groupby(level="animal")
        .mean()
        .reset_index()
    )


def tail_tests(data, repeats=4000):
    """Paired mouse bootstrap of signed rank-correlation differences."""
    from scipy.stats import rankdata

    rng = np.random.default_rng(666367)
    idx = rng.integers(len(data), size=(repeats, len(data)))

    def rho(x, y):
        a, b = [rankdata(data[col].to_numpy()[idx], axis=1) for col in (x, y)]
        a -= a.mean(1, keepdims=True)
        b -= b.mean(1, keepdims=True)
        with np.errstate(invalid="ignore"):
            return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))

    rows = []
    for target, first, second in [
        ("slope", "strong", "weak"),
        ("level", "weak", "strong"),
    ]:
        diff = rho(first, target) - rho(second, target)
        low, high = np.nanquantile(diff, [0.025, 0.975])
        r = data[["strong", "weak", target]].corr("spearman")[target]
        rows.append(
            dict(
                target=target,
                mice=len(data),
                strong=r.strong,
                weak=r.weak,
                predicted_advantage=r[first] - r[second],
                lo=low,
                hi=high,
            )
        )
    return pd.DataFrame(rows)
