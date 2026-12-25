"""Mouse-level EP/LHb trajectory and terminal-slice analyses. Only read local exports."""

from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.stats import spearmanr, t
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parents[2] / "Results/ep_lhb"
REV = "SL206 SL343 SL344 SL345 SL353 SL354 SL355 SL207 SL213 SL253 SL342 SL044".split()
VAL = {"reward": 1, "punish": -1}
SEED = 666367


def slope(y):
    y = np.asarray(y, float)
    x = np.arange(len(y)) - (len(y) - 1) / 2
    return x @ y / (x @ x) if len(y) > 2 else np.nan


def features(y):
    """Descriptive trial slopes and uncertainty. No centered smoothing for split estimates."""
    y = np.asarray(y, float)
    if len(y) < 3 or not np.isfinite(y).all():
        raise ValueError("Expected at least three consecutive finite amplitudes")
    z = y[-20:]
    x = np.arange(len(z)) - (len(z) - 1) / 2
    b = slope(z)
    resid = z - z.mean() - x * b
    # Small-sample working SE plus a lag-2 sandwich check.
    se = np.sqrt(resid @ resid / (len(z) - 2) / (x @ x))
    u = x * resid
    hac = np.sqrt(
        max(0, u @ u + 2 * sum((1 - k / 3) * (u[:-k] @ u[k:]) for k in (1, 2)))
    ) / (x @ x)
    smooth = pd.Series(y).rolling(5, min_periods=1, center=True).mean().values
    return dict(
        n=len(y),
        mean_DA=y.mean(),
        level=z.mean(),
        last5=z[-5:].mean(),
        first5=y[:5].mean(),
        slope=b,
        se=se,
        hac=hac,
        paper=slope(smooth[-21:]),
        smooth20=slope(smooth[-20:]),
        split=slope(z[:-5]) if len(z) == 20 else np.nan,
        low=b - t.ppf(0.975, len(z) - 2) * se,
        high=b + t.ppf(0.975, len(z) - 2) * se,
        abs_slope=abs(b),
        abs_level=abs(z.mean()),
        noise_corrected_sq=b * b - se * se,
    )


def shrink(df):
    """Moment-based normal random-effects sensitivity. A zero variance estimate pools all."""
    y = df.slope
    tau2 = max(0, y.var() - df.se.pow(2).mean())
    w = tau2 / (tau2 + df.se**2)
    return y.mean() + w * (y - y.mean())


def whole():
    cells = pd.read_csv(OUT / "whole.csv").rename(columns={"Animal": "animal"})
    cells["total"] = cells.I + cells.E
    cells["net"] = cells.I - cells.E
    cells["SI"] = cells.net / cells.total
    m = cells.groupby("animal")[["SI", "E", "I", "net", "total", "Analyze"]].mean()
    m["ratio"] = m.net / m.total
    m["cells"] = cells.groupby("animal").size()
    controls = m.loc[
        cells.loc[cells.Task.str.lower().eq("random"), "animal"].unique()
    ].copy()
    rows = []
    traces = {}
    with h5py.File(OUT / "cache/DAtrend_20250702_stim-withLick.mat") as f:
        d = f["DAtrend"]
        for i in range(len(d["animal"])):

            def item(key):
                return f[d[key][i, 0]]

            def txt(key):
                return "".join(map(chr, item(key)[()].ravel()))

            mouse = txt("animal")
            amp = item("amp")
            a = amp["raw"][()].ravel()
            traces[mouse] = a
            feat = features(a)
            # MATLAB indexes both ends inclusively, clipping starts at the first trial.
            last = amp["slopeMap/smoothed/map"][-1, :]
            offsets = np.arange(15, 41)
            feat["recent"] = last[np.maximum(0, len(a) - 1 - offsets)].mean()
            feat["literal"] = last[np.maximum(0, len(a) - offsets)].mean()
            assert np.isclose(
                feat["paper"], amp["slopeMap/smoothed/map"][-1, max(0, len(a) - 21)]
            )
            rows.append(
                dict(
                    animal=mouse,
                    task=txt("task").lower(),
                    reversal=mouse in REV,
                    lick_slope=slope(item("lick")["raw"][()].ravel()[-20:]),
                    **feat,
                )
            )
    da = pd.DataFrame(rows)
    d = da.merge(m.reset_index(), validate="1:1", how="left")
    assert d.SI.notna().all()
    d["direction"] = d.task.map(VAL)
    d["pooled_slope"] = shrink(d)
    d["bias"] = d.SI - controls.SI.mean()
    return d, controls, traces


def assoc(d, pairs, B=1000):
    """Spearman effects and percentile bootstrap with mice as units."""
    assert d.animal.is_unique
    rng = np.random.default_rng(SEED)
    out = []
    for a, b in pairs:
        z = d[[a, b]].dropna().values
        if len(z) < 3:
            continue
        x, y = z.T
        idx = rng.integers(len(x), size=(B, len(x)))

        def ranked(v):
            v = pd.DataFrame(v).rank(axis=1).values
            return v - v.mean(axis=1, keepdims=True)

        u, v = ranked(x[idx]), ranked(y[idx])
        with np.errstate(invalid="ignore"):
            boot = (u * v).sum(axis=1) / np.sqrt(
                (u * u).sum(axis=1) * (v * v).sum(axis=1)
            )
        lower, h = np.nanquantile(boot, [0.025, 0.975])
        out.append(
            dict(x=a, y=b, mice=len(x), rho=spearmanr(x, y).statistic, lo=lower, hi=h)
        )
    return pd.DataFrame(out)


def compare(d, target, models, adjust=(), *, ridge=True):
    """Equal-mouse held-out error, with paired error differences vs first model."""
    assert d.animal.is_unique
    a = d.dropna(subset=list({target, *adjust, *sum(models.values(), [])}))
    if len(a) < 5:
        return pd.DataFrame()
    y = a[target].values
    rows = []
    for label, cols in models.items():
        X = a[list(adjust) + cols].values
        pred = []
        for i in range(len(a)):
            keep = np.arange(len(a)) != i
            if X.shape[1]:
                model = make_pipeline(
                    StandardScaler(), Ridge(alpha=1) if ridge else LinearRegression()
                )
                pred.append(model.fit(X[keep], y[keep]).predict(X[[i]])[0])
            else:
                pred.append(y[keep].mean())
        err = np.abs(y - pred)
        if not rows:
            ref = err
        rows.append(
            dict(
                model=label,
                n=len(y),
                rmse=np.mean(err**2) ** 0.5,
                mae=err.mean(),
                delta_mae=(err - ref).mean(),
                wins=int(sum(err < ref)),
            )
        )
    return pd.DataFrame(rows)


def matched(d, trend="split"):
    """Nearest non-reused, same-task opposite-slope pairs with similar final five."""
    d = d.assign(trend=d[trend])
    pairs = []
    for task, g in d.groupby("task"):
        for a in g[g.trend > 0].itertuples():
            for b in g[g.trend < 0].itertuples():
                pairs.append(
                    dict(
                        task=task,
                        up=a.animal,
                        down=b.animal,
                        gap=abs(a.last5 - b.last5),
                        up_DA=a.last5,
                        down_DA=b.last5,
                        delta_SI=a.SI - b.SI,
                        delta_trend=a.trend - b.trend,
                    )
                )
    used = set()
    keep = []
    for row in sorted(pairs, key=lambda r: r["gap"]):
        if row["gap"] > 0.5 * d.last5.std() or {row["up"], row["down"]} & used:
            continue
        used.update([row["up"], row["down"]])
        keep.append(row)
    return pd.DataFrame(keep)


def test_static(d, traces, B=500):
    """Residual resampling under fitted static levels with correlated local trial noise."""
    rng = np.random.default_rng(SEED)
    # Empirical endpoint as level. Preserve each mouse's SI and the shared trend/level window.
    sims = []
    for m in d.animal:
        z = traces[m][-20:]
        x = np.arange(len(z)) - (len(z) - 1) / 2
        r = z - z.mean() - slope(z) * x
        starts = rng.integers(len(z), size=(B, 5))
        y = z.mean() + r[((starts[:, :, None] + np.arange(4)) % len(z)).reshape(B, -1)]
        sims.append(y @ x / (x @ x))
    a = pd.DataFrame(np.array(sims)).rank().values
    b = d.SI.rank().values
    return np.array([np.corrcoef(col, b)[0, 1] for col in a.T])


def plateau(d, b):
    """Sensitivity grid for equivalence, based on repeated same-task endpoint variability."""
    same = b[b.task == b.previous_task]
    scale = (same.end - same.previous_end).abs().median()
    rows = []
    for factor in [0.5, 1, 2]:
        margin = scale * factor
        flat = (d.low * 19 > -margin) & (d.high * 19 < margin)
        retained = d.level.abs() > scale
        a = d[flat & retained]
        rows.append(
            dict(
                margin=margin,
                flat=flat.sum(),
                retained=len(a),
                abs_bias=a.bias.abs().mean(),
                animals=", ".join(a.animal),
            )
        )
    return pd.DataFrame(rows)


def trajectory_groups(values):
    """Match groupEIbyDA, sorting clusters by mean slope across mice."""
    from sklearn.cluster import KMeans

    model = KMeans(n_clusters=3, n_init=100, random_state=SEED).fit(
        np.asarray(values)[:, None]
    )
    return np.array(["down", "stable", "up"])[
        model.cluster_centers_.ravel().argsort().argsort()[model.labels_]
    ]


def stable_cells(w, control):
    table = w[["animal", "recent", "literal", "cells"]].copy()
    table["cluster"] = trajectory_groups(w.recent)
    table["literal_cluster"] = trajectory_groups(w.literal)
    cells = pd.read_csv(OUT / "whole.csv").rename(columns={"Animal": "animal"})
    cells["SI"] = (cells.I - cells.E) / (cells.I + cells.E)
    cells["group"] = cells.animal.map(table.set_index("animal").cluster)
    cells["total"] = cells.I + cells.E
    cells.loc[cells.animal.isin(control.index), "group"] = "random"
    return table, cells[cells.group.isin(["stable", "random"])].copy()


def standardized_effects(frame, terms, repeats=3000):
    """Standardize X and SI, resampling complete mice within task and reversal strata."""
    data = frame[terms + ["SI"]].to_numpy(float)
    rng = np.random.default_rng(SEED)

    def fit(v):
        z = (v - v.mean(axis=0)) / v.std(axis=0)
        return np.linalg.lstsq(z[:, :-1], z[:, -1], rcond=None)[0]

    groups = list(frame.groupby(["direction", "reversal"]).indices.values())
    indices = np.hstack([rng.choice(g, (repeats, len(g))) for g in groups])
    bounds = np.quantile([fit(data[i]) for i in indices], [0.025, 0.975], axis=0)
    return pd.DataFrame(dict(term=terms, beta=fit(data), lo=bounds[0], hi=bounds[1]))


def loo_mae(x, y):
    """OLS leave-one-out MAE via the PRESS identity. Each row represents one mouse."""
    x = np.asarray(x, float)
    x = np.column_stack([np.ones(len(x)), x])
    y = np.asarray(y, float)
    if np.linalg.matrix_rank(x) < x.shape[1]:
        return np.nan
    Q = np.linalg.qr(x, mode="reduced")[0]
    denom = 1 - (Q**2).sum(axis=1)
    if np.min(denom) < 1e-9:
        return np.nan
    return np.mean(abs(y - Q @ (Q.T @ y)) / denom)


def window_scan(
    w,
    traces,
    widths=range(10, 41),
    offsets=range(21),
    permutations=1999,
    *,
    max_span=None,
    target="SI",
):
    """Same-day raw EP amplitudes, fit in chronological order, one SI per mouse.

    Permute SI labels jointly across the entire scan, using the smallest nominal
    two-sided p in each shuffle to account for all lengths, offsets, measures and
    cohorts. This tests marginal association assuming exchangeability of mice.
    """
    from scipy.stats import rankdata
    from scipy.special import stdtr

    if not w.animal.is_unique:
        raise ValueError("Each mouse must have a single terminal observation")
    widths, offsets = list(widths), list(offsets)
    limit = max_span if max_span is not None else max(widths) + max(offsets)
    if min(widths) < 3 or min(offsets) < 0 or max(widths) > limit:
        raise ValueError("Invalid scan extent")
    lengths = np.array([len(traces[m]) for m in w.animal])
    if (lengths >= limit).sum() < 5:
        raise ValueError("Too few mice for this fixed cohort")
    # Prepend missing values so that the last column always represents the last trial.
    a = np.full((len(w), limit), np.nan)
    for i, m in enumerate(w.animal):
        y = np.array(traces[m][-limit:])
        a[i, -len(y) :] = y
    rng = np.random.default_rng(SEED)
    si = w[target].to_numpy()
    shuffled = np.vstack([si, *[rng.permutation(si) for _ in range(permutations)]])
    task = w.direction.to_numpy()
    best = np.ones(permutations + 1)
    rows = []

    def unit(v):
        r = rankdata(v, axis=1)
        r -= r.mean(1, keepdims=True)
        norm = np.linalg.norm(r, axis=1, keepdims=True)
        return np.divide(r, norm, out=np.zeros_like(r), where=norm > 0)

    for cohort in ["available", "fixed"]:
        by_size = {}
        for width in widths:
            for lag in offsets:
                if width + lag > limit:
                    continue
                need = limit if cohort == "fixed" else lag + width
                by_size.setdefault(need, []).append((width, lag))
        for need, windows in by_size.items():
            keep = lengths >= need
            n = int(keep.sum())
            y = si[keep]
            t = task[keep]
            reference = loo_mae(t, y)
            features = []
            for width, lag in windows:
                block = a[keep, limit - width - lag : limit - lag]
                x = np.arange(width) - (width - 1) / 2
                features.extend([block.mean(axis=1), block @ x / (x @ x)])
            correlations = unit(shuffled[:, keep]) @ unit(np.asarray(features)).T

            def nominal(r):
                return 2 * stdtr(
                    n - 2, -abs(r) * np.sqrt((n - 2) / np.maximum(1e-15, 1 - r * r))
                )

            ps = nominal(correlations[0])
            best = np.minimum(best, nominal(np.max(abs(correlations), axis=1)))
            for k, f in enumerate(features):
                width, lag = windows[k // 2]
                rows.append(
                    dict(
                        cohort=cohort,
                        width=width,
                        offset=lag,
                        mice=n,
                        measure=["amplitude", "slope"][k % 2],
                        rho=correlations[0, k],
                        p=ps[k],
                        baseline=reference,
                        mae=loo_mae(np.c_[t, f], y),
                    )
                )
    scan = pd.DataFrame(rows)
    scan["p_scan"] = (1 + np.searchsorted(np.sort(best[1:]), scan.p, side="right")) / (
        permutations + 1
    )
    return scan
