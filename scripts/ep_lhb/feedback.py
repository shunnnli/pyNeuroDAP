"""H6. Keep the randomized omission contrast independent of the DA prediction analysis."""

import numpy as np
import pandas as pd
from analysis import SEED, OUT
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Conservative primary pool. Separate potentially manipulated cohorts for sensitivity.
EXCLUDE = ["SL271", "SL316", "SL317", "SL352", "SL353", "SL354", "SL355", "SL448"]
BASE = [
    "direction",
    "pair",
    "peak",
    "pre",
    "preEarly",
    "progress",
    "pastDA",
    "prior_outcome",
    "history",
    "nBaselineLicks",
    "nAnticipatoryLicks",
    "log_gap",
    "amount",
    "physical_delay",
]


def prepare(c, expanded=False):
    d = c[c.direction.notna()].copy()
    if not expanded:
        d = d[~d.animal.isin(EXCLUDE)].copy()
    d = d.merge(
        pd.read_csv(OUT / "delivery.csv"),
        on=["session", "trial", "CueTime"],
        how="left",
        validate="1:1",
    )
    d["clock"] = d.clock.eq(True)
    d["mismatch"] = (
        d.clock & d.omitted.notna() & (d.ttl_delay.isna() != d.omitted.eq(1))
    )
    d.loc[d.mismatch, "omitted"] = np.nan
    # Preserve all cues until after exact adjacency and past-only predictors are formed.
    d = d.sort_values(["animal", "session", "trial"])
    d["pair"] = d.event.eq("Pair").astype(float)
    d["progress"] = np.log1p(d.trial)
    d["physical_delay"] = d.ttl_delay
    d["received"] = (1 - d.omitted) * d.direction
    d.loc[d.event.eq("Tone"), "received"] = (
        d.loc[d.event.eq("Tone"), "isReward"]
        - d.loc[d.event.eq("Tone"), "isPunishment"]
    )
    g = d.groupby(["animal", "session"])
    for col in [
        "trial",
        "peak",
        "event",
        "evoked",
        "pre",
        "nAnticipatoryLicks",
        "CueTime",
    ]:
        d["next_" + col] = g[col].shift(-1)
    d["adjacent"] = d.next_trial.eq(d.trial + 1) & d.NextCue.eq(d.next_CueTime)
    d["prior_outcome"] = g.received.shift().fillna(0)
    d["pastDA"] = g.peak.transform(lambda x: x.shift().ewm(span=8).mean()).fillna(0)
    d["history"] = (
        d.groupby(["animal", "session", "event"])
        .received.transform(lambda x: x.shift().ewm(span=10).mean())
        .fillna(0)
    )
    d["surprise"] = d.received - d.history
    d["later_EP"] = d.next_event.isin(["Stim", "Pair"]) & d.adjacent
    d["target"] = d.next_event.eq("Stim") & d.adjacent
    d["overlap"] = d.ttl_delay.lt(0.5)
    d["next_overlap"] = g.overlap.shift(-1).eq(True)
    d["clean_window"] = ~(d.overlap | d.next_overlap)
    d["mixed"] = (d.task.eq("reward") & d.isPunishment.eq(1)) | (
        d.task.eq("punish") & d.isReward.eq(1)
    )
    d["next_lick"] = d.next_nAnticipatoryLicks
    d["log_gap"] = np.log1p((d.ITI - d.ttl_delay).clip(lower=0))
    return d[d.event.isin(["Stim", "Pair"])].copy()


def omission(d, measure="next_peak", require_clock=True):
    """Within-session/cue mean differences, then equal-session means within mouse."""
    z = d[d.target & d.omitted.notna()].copy()
    if require_clock:
        z = z[z.clock]
    ix = ["task", "event", "animal", "session"]
    deltas = (
        z.groupby(ix + ["omitted"])[measure]
        .mean()
        .unstack()
        .reindex(columns=[0.0, 1.0])
        .dropna()
    )
    m = (
        (deltas[1] - deltas[0])
        .groupby(level=[0, 1, 2])
        .mean()
        .rename("effect")
        .reset_index()
    )
    rng = np.random.default_rng(SEED)
    rows = []
    for (task, event), a in m.groupby(["task", "event"]):
        y = a.effect.to_numpy()
        boot = rng.choice(y, (4000, len(y))).mean(1)
        lo, hi = np.quantile(boot, [0.025, 0.975]) if len(y) >= 3 else (np.nan, np.nan)
        rows.append(
            dict(task=task, event=event, mice=len(y), delta=y.mean(), lo=lo, hi=hi)
        )
    return m, pd.DataFrame(rows)


def fit(train, test, cols, target):
    model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    weights = 1 / train.groupby("animal").animal.transform("size")
    model.fit(train[cols], train[target], ridge__sample_weight=weights / weights.mean())
    return model.predict(test[cols]), model


def delivered(d):
    # Delivered outcomes are aligned to Water/Airpuff, not to the capped OutcomeTime.
    z = (
        d[
            d.clean_window
            & d.omitted.eq(0)
            & d.ttl_delay.ge(0.5)
            & d.clock
            & (d.ITI - d.ttl_delay > 1)
        ]
        .dropna(subset=BASE + ["outcome"])
        .copy()
    )
    z["shifted"] = z.groupby(["animal", "session"]).outcome.shift(3)
    z["shifted"] = z.shifted.fillna(0)
    return z


def forecast(z, secondary=False):
    """Cross-fitted residuals via Frisch-Waugh style nested prediction on each outer fold."""
    out = []
    target = "later_EP" if secondary else "target"
    base = BASE + ["surprise"]
    for m in z.animal.unique():
        train = z[z.animal != m].copy()
        test = z[z.animal == m].copy()
        if not test[target].any():
            continue
        test["r"] = test.outcome - fit(train, test, base, "outcome")[0]
        # First-stage training residuals use other animals only (five grouped folds).
        codes = pd.factorize(train.animal, sort=True)[0] % 5
        for fold in np.unique(codes):
            idx = codes == fold
            train.loc[idx, "r"] = (
                train.loc[idx, "outcome"]
                - fit(train[~idx], train[idx], base, "outcome")[0]
            )
        tr = train[train[target]].copy()
        te = test[test[target]].copy()
        cols = base.copy()
        if secondary:
            for frame in [tr, te]:
                frame["next_pair"] = frame.next_event.eq("Pair").astype(int)
            cols += ["next_pair"]
        for y in ["next_peak", "next_evoked", "next_pre", "next_lick"]:
            a = tr.dropna(subset=[y])
            for key, extra in [
                ("base", []),
                ("feedback", ["r"]),
                ("lag3", ["shifted"]),
            ]:
                pred, model = fit(a, te, cols + extra, y)
                te[y + "_" + key] = pred
                if key == "feedback":
                    te[y + "_beta"] = model[-1].coef_[-1] / model[0].scale_[-1]
        out.append(te)
    return pd.concat(out)


def errors(pred):
    rows = []
    for m, g in pred.groupby("animal"):
        for y in ["next_peak", "next_evoked", "next_pre", "next_lick"]:
            row = dict(animal=m, outcome=y, n=len(g), beta=g[y + "_beta"].iloc[0])
            for k in ["base", "feedback", "lag3"]:
                row[k] = abs(g[y] - g[y + "_" + k]).mean()
            row["gain"] = row["base"] - row["feedback"]
            rows.append(row)
    return pd.DataFrame(rows)


def endpoint(z):
    rows = []
    for m in z.animal.unique():
        g = z[(z.animal == m) & (z.source == "terminal")].sort_values("cue_s").copy()
        if g.empty:
            continue
        tr = z[z.animal != m]
        r = g.outcome - fit(tr, g, BASE + ["surprise"], "outcome")[0]
        # Last recorded cue-to-outcome clock, time in seconds.
        t = g.cue_s + g.ttl_delay
        rows.append(
            dict(
                animal=m,
                n_outcomes=len(g),
                recent=np.average(r, weights=np.exp((t - t.max()) / 300)),
                last10=r.tail(10).mean(),
                early10=r.head(10).mean(),
            )
        )
    return pd.DataFrame(rows)


def adjusted(d):
    """Forecast next cue conditional on pre-outcome covariates via within-stratum residualization."""
    v = ["peak", "pre", "pastDA", "history", "progress", "nBaselineLicks"]
    x = d[d.target & d.omitted.notna()].dropna(subset=v + ["next_peak"]).copy()
    ix = ["animal", "session", "event"]
    x = x[x.groupby(ix).omitted.transform("nunique") == 2]
    out = []
    for (task, event), a in x.groupby(["task", "event"]):
        cols = ["next_peak", "omitted"] + v
        w = a[cols] - a.groupby(ix)[cols].transform("mean")

        def beta(frame):
            return np.linalg.lstsq(frame.values[:, 1:], frame.values[:, 0], rcond=None)[
                0
            ][0]

        delete = [beta(w[a.animal != m]) for m in a.animal.unique()]
        out.append(
            dict(
                task=task,
                event=event,
                n=len(a),
                beta=beta(w),
                delete_min=min(delete),
                delete_max=max(delete),
            )
        )
    return pd.DataFrame(out)


def forward(z):
    """Last-session prediction per mouse from strictly earlier calendar dates."""
    rows = []
    for m, g in z.groupby("animal"):
        if g.date.nunique() < 2:
            continue
        day = g.date.max()
        train = z[z.date < day]
        test = g[(g.date == day) & g.target]
        if test.empty or train.animal.nunique() < 3:
            continue
        base = BASE + ["surprise"]
        train = train[train.target]
        if len(train) < 100:
            continue
        row = dict(animal=m, n=len(test))
        for label, extra in [("base", []), ("outcome", ["outcome"])]:
            preds, _ = fit(train, test, base + extra, "next_peak")
            row[label] = abs(test.next_peak - preds).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def conditional_null(d, B=2000):
    """Shuffle labels within session and cue, fixing the eligible subset and omission count."""
    rng = np.random.default_rng(SEED)
    z = d[d.target & d.clock & d.omitted.notna()]
    rows = []
    for (task, event), a in z.groupby(["task", "event"]):
        samples = []
        for m, g in a.groupby("animal"):
            sessions = []
            for _, f in g.groupby("session"):
                y = f.next_peak.values
                n = int(f.omitted.sum())
                if n == 0 or n == len(y):
                    continue
                perm = rng.permuted(np.broadcast_to(y, (B, len(y))), axis=1)
                observed = (
                    f[f.omitted == 1].next_peak.mean()
                    - f[f.omitted == 0].next_peak.mean()
                )
                sessions.append(
                    np.r_[observed, perm[:, :n].mean(1) - perm[:, n:].mean(1)]
                )
            if sessions:
                samples.append(np.mean(sessions, axis=0))
        if not samples:
            continue
        v = np.mean(samples, axis=0)
        rows.append(
            dict(
                task=task,
                event=event,
                n=len(samples),
                observed=v[0],
                null_lo=np.quantile(v[1:], 0.025),
                null_hi=np.quantile(v[1:], 0.975),
                p_shuffle=(1 + sum(abs(v[1:]) >= abs(v[0]))) / (B + 1),
            )
        )
    return pd.DataFrame(rows)


OUTCOMES = ["water", "puff", "water_omission", "puff_omission"]


def stim_intervals(c, d):
    """Adjacent Stim-only endpoints in each retained session, including intervening cues.

    Count deliveries by their actual flags. Only classify omissions on EP trials
    with a resolved task, a checked delivery clock and consistent non-delivery.
    """
    key = ["animal", "session", "trial", "CueTime"]
    z = c.merge(
        d[key + ["clock", "omitted", "mismatch"]],
        on=key,
        how="left",
        suffixes=("_raw", ""),
        validate="1:1",
    )
    z = z[z.session.isin(d.session)].sort_values(key).copy()
    z["water"] = z.isReward.eq(1)
    z["puff"] = z.isPunishment.eq(1)
    ep = z.event.isin(["Stim", "Pair"])
    checked = z.clock.eq(True) & z.mismatch.eq(False)
    for task, label in zip(["reward", "punish"], OUTCOMES[2:]):
        z[label] = ep & checked & z.omitted.eq(1) & z.task.eq(task)
    unknown = ep & (
        ~checked
        | (~z[OUTCOMES].any(axis=1))
        | (
            z.omitted.isna()
            & ~((z.water & z.task.eq("punish")) | (z.puff & z.task.eq("reward")))
        )
    )
    unknown |= z[["isReward", "isPunishment"]].isna().any(axis=1)
    z["outcome"] = [
        "unknown"
        if bad
        else "+".join(k for k, b in zip(OUTCOMES, flags) if b) or "neutral"
        for bad, flags in zip(unknown, z[OUTCOMES].to_numpy())
    ]
    rows = []
    for (mouse, session), g in z.groupby(["animal", "session"]):
        trials = list(g.itertuples())
        ix = np.flatnonzero(g.event.eq("Stim"))
        for i, j in zip(ix, ix[1:]):
            a, b = trials[i], trials[j]
            mid = trials[i + 1 : j]
            complete = all(
                x.trial + 1 == y.trial and x.NextCue == y.CueTime
                for x, y in zip(trials[i:j], trials[i + 1 : j + 1])
            )
            known = all(x.outcome != "unknown" for x in mid)
            valid = complete and known and np.isfinite(a.peak) and np.isfinite(b.peak)
            counts = {k: sum(int(getattr(t, k)) for t in mid) for k in OUTCOMES}
            rows.append(
                dict(
                    animal=mouse,
                    session=session,
                    task=b.task,
                    previous=a.trial,
                    current=b.trial,
                    previous_outcome=a.outcome,
                    previous_peak=a.peak,
                    current_peak=b.peak,
                    delta=b.peak - a.peak,
                    complete=complete,
                    known=known,
                    valid=valid,
                    gap=len(mid),
                    sequence=" > ".join(t.event + " " + t.outcome for t in mid)
                    or "adjacent",
                    **counts,
                )
            )
    return pd.DataFrame(rows)


def scenario_means(frame, by):
    """Average intervals within session, then sessions within mouse and bootstrap mice."""
    rows = []
    rng = np.random.default_rng(SEED)
    for key, g in frame.groupby(by):
        means = g.groupby(["animal", "session"]).delta.mean().groupby(level=0).mean()
        lo, hi = (
            np.quantile(
                rng.choice(means.to_numpy(), (2000, len(means))).mean(1), [0.025, 0.975]
            )
            if len(means) >= 3
            else (np.nan, np.nan)
        )
        rows.append(
            dict(
                **dict(zip(by, key if isinstance(key, tuple) else [key])),
                intervals=len(g),
                mice=len(means),
                mean_delta=means.mean(),
                lo=lo,
                hi=hi,
            )
        )
    return pd.DataFrame(rows)


def with_feedback(w, outcomes):
    """Keep the cue trend separate from outcome residuals. Match mice by ID only."""
    out = w.merge(outcomes, on="animal", validate="1:1", suffixes=("_cue", ""))
    if len(out) != len(outcomes):
        raise ValueError("Missing terminal SI for at least one feedback mouse")
    return out


def matched_histories(valid):
    """Within identical intervening cue sequences compare any omission with all delivered."""
    v = valid[valid.sequence.str.contains("Pair ")].copy()
    v["cue_order"] = v.sequence.map(
        lambda s: "-".join(x.split()[0] for x in s.split(" > "))
    )
    v["any_omission"] = (v.water_omission + v.puff_omission) > 0
    means = (
        v.groupby(
            [
                "task",
                "animal",
                "session",
                "previous_outcome",
                "cue_order",
                "any_omission",
            ]
        )
        .delta.mean()
        .unstack()
        .reindex(columns=[False, True])
        .dropna()
    )
    diff = (means[True] - means[False]).rename("delta")
    by_session = diff.groupby(level=["task", "animal", "session"]).mean().reset_index()
    return scenario_means(by_session, ["task"]).rename(
        columns={"intervals": "sessions", "mean_delta": "omitted_minus_delivered"}
    )
