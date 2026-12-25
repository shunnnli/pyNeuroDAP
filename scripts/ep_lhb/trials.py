"""Session identity, event matching, DA retention and brief reversal estimates."""

import numpy as np
import pandas as pd
import h5py
from analysis import OUT, features, VAL, slope


def load_events():
    frames = []
    for name, pattern in [
        ("long", "combined_animals_with*.csv"),
        ("terminal", "combined_animals_2025*.csv"),
        ("dmd", "analysis_20*.csv"),
    ]:
        for p in sorted(OUT.glob(pattern)):
            d = pd.read_csv(p)
            if name == "dmd":
                d.session = p.stem.removeprefix("analysis_")
            d["source"] = name
            d.event = d.event.str.replace(" only", "", regex=False)
            d.task = d.task.str.lower().str.split().str[0]
            # A combined file sometimes stores extra segments with no distinct session ID.
            # Recover segments only with consistent matches to an independently labeled event.
            ids = ["animal", "task", "TrialNumber", "CueTime"]
            labeled = d.dropna(subset=["session"]).drop_duplicates(ids + ["session"])
            ref = labeled[~labeled.duplicated(ids, False)].set_index(ids).session
            for _, g in d[d.session.isna()].groupby(
                ["animal", "task", "event", "segment"]
            ):
                matches = ref.reindex(pd.MultiIndex.from_frame(g[ids])).dropna()
                if len(matches) >= 2 and matches.nunique() == 1:
                    d.loc[g.index, "session"] = matches.iloc[0]
            frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["trial"] = d.TrialNumber
    d["cue_s"] = d.CueTime / 1e4
    d["date"] = pd.to_datetime(d.session.str[:8], errors="coerce")
    d["direction"] = d.task.map(VAL)
    return d


KEY = ["animal", "session", "trial", "CueTime"]


def cue_table(d):
    # Keep the official terminal DA stream separately even if trial labels cannot be linked.
    d = d[d.session.notna() & (d.trial > 0) & (d.trial == d.recordedTrial)].copy()
    cues = d[d.event.isin(["Stim", "Pair", "Tone"])].copy()
    cues = cues[
        (cues.isStim == cues.event.ne("Tone")) & (cues.isTone == cues.event.ne("Stim"))
    ]
    cues = cues.drop_duplicates(KEY + ["event", "peak"])
    cues = cues[~cues.duplicated(KEY[:3], False)]
    physical = d[d.event.isin(["Airpuff", "Water"])].drop_duplicates(
        KEY + ["event", "evoked"]
    )
    physical = physical[~physical.duplicated(KEY, False)]
    outcomes = physical[KEY + ["event", "evoked", "peak"]].rename(
        columns={"event": "physical", "evoked": "outcome", "peak": "outcome_peak"}
    )
    cues = cues.merge(outcomes, on=KEY, how="left", validate="1:1")
    is_r = cues.task.eq("reward")
    present = np.where(is_r, cues.isReward, cues.isPunishment)
    other = np.where(is_r, cues.isPunishment, cues.isReward)
    cues["amount"] = np.where(is_r, cues.RewardSize, cues.PunishSize)
    cues["delay"] = cues.OutcomeTime / 1e4
    cues["omitted"] = np.where(
        (other == 0) & (present == 0) & cues.physical.isna() & (cues.amount == 0),
        1.0,
        np.where((other == 0) & (present == 1) & (cues.amount > 0), 0.0, np.nan),
    )
    correct = cues.physical == np.where(is_r, "Water", "Airpuff")
    cues.loc[~correct | cues.omitted.ne(0), ["outcome", "outcome_peak"]] = np.nan
    return cues.sort_values(["animal", "session", "trial"]).reset_index(drop=True)


def history(d):
    idx = pd.read_csv(OUT / "inventory.csv")
    idx = idx.drop_duplicates(["animal", "session"])
    info = d.dropna(subset=["session"])[["animal", "session", "task"]].drop_duplicates()
    assert not info.duplicated(["animal", "session"]).any()
    z = idx.merge(info, on=["animal", "session"], how="outer", suffixes=("_folder", ""))
    z.task = z.task.fillna(z.task_folder)
    z.date = pd.to_datetime(z.session.str[:8], errors="coerce")
    z = z[z.animal.isin(info.animal)].sort_values(
        ["animal", "date", "start", "session"]
    )
    z["ambiguous_day"] = z.duplicated(["animal", "date"], False) & z.start.isna()
    z["previous_session"] = z.groupby("animal").session.shift()
    z["previous_task"] = z.groupby("animal").task.shift()
    z["prior_sessions"] = z.groupby("animal").cumcount()
    z["since_change"] = (
        z.groupby(["animal", z.task.ne(z.previous_task).cumsum()]).cumcount() + 1
    )
    z["gap"] = (z.date - z.groupby("animal").date.shift()).dt.days
    return z


def boundaries(c, h):
    rows = []
    for (animal, session), g in c.groupby(["animal", "session"]):
        s = g[g.event == "Stim"]
        if s.empty:
            continue
        rows.append(
            dict(
                animal=animal,
                session=session,
                task=g.task.iloc[0],
                n=len(s),
                first=s.peak.iloc[0],
                first5=s.peak.head(5).mean(),
                end=s.peak.tail(10).mean(),
                early=s.evoked.head(5).mean(),
                late=s.evoked.tail(10).mean(),
                first_trial=s.trial.iloc[0],
                first_event=g.event.iloc[0],
                first_cue=g.peak.iloc[0],
                first_id=g.trial.iloc[0],
            )
        )
    z = pd.DataFrame(rows).merge(
        h[["animal", "session", "previous_session", "gap", "ambiguous_day"]], how="left"
    )
    prior = z[
        ["animal", "session", "task", "end", "late", "n", "ambiguous_day"]
    ].rename(columns=lambda x: "previous_" + x if x != "animal" else x)
    z = z.merge(prior, on=["animal", "previous_session"], validate="m:1")
    z = z[
        ~z.ambiguous_day
        & ~z.previous_ambiguous_day
        & z.task.isin(VAL)
        & z.previous_task.isin(VAL)
    ]
    z["transition"] = z.previous_task + " → " + z.task
    z["direction"] = z.task.map(VAL)
    z["old_direction"] = z.previous_task.map(VAL)
    return z.sort_values(["animal", "session"])


def carryover(b, target="first5", previous="previous_end"):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    x = b.copy()
    x["gap_log"] = np.log1p(x.gap)
    x["two_back"] = x.groupby("animal")[previous].shift()
    rows = []
    for cols in [[], [previous], ["two_back"]]:
        for held in x.animal.unique():
            train = x[x.animal != held]
            test = x[x.animal == held]
            v = ["direction", "old_direction", "gap_log"] + cols
            pred = (
                make_pipeline(StandardScaler(), Ridge(alpha=1))
                .fit(train[v].fillna(0), train[target])
                .predict(test[v].fillna(0))
            )
            rows.append(
                dict(
                    animal=held,
                    model=cols[0] if cols else "task_gap",
                    mae=np.mean(abs(test[target].values - pred)),
                )
            )
    return pd.DataFrame(rows).pivot(index="animal", columns="model", values="mae")


def patch_da(*, return_traces=False):
    """Stage order survives dropped windows. Never infer a trial ID for a dropped window."""
    rows = []
    traces = {}
    for r in pd.read_csv(OUT / "patch_sessions.csv").itertuples():
        if not r.available:
            continue
        with h5py.File(OUT / "cache" / ("analysis_" + r.session + ".mat")) as f:
            a = f["analysis"]

            def values(key):
                return ["".join(map(chr, f[z][()].ravel())) for z in a[key][()].ravel()]

            ids = [
                i
                for i, pair in enumerate(zip(values("event"), values("name")))
                if pair == ("Stim only", "dLight")
            ]
            if len(ids) != 1:
                raise ValueError(r.session)

            def obj(key):
                return f[a[key][()].ravel()[ids[0]]]

            hi, lo = [obj(k)["data"][1, :] for k in ["stageMax", "stageMin"]]
            y = np.where(abs(hi) >= abs(lo), hi, lo)
            if r.which == "patch":
                traces[r.animal] = y.copy()
            x = obj("data")[()].T
            t = obj("timestamp")[()].ravel()
            ev = x[:, (t >= 0) & (t < 0.5)].mean(1) - x[:, (t >= -0.5) & (t < 0)].mean(
                1
            )
            rows.append(
                dict(
                    animal=r.animal,
                    session=r.session,
                    task=r.task,
                    which=r.which,
                    minutes=r.seconds / 60,
                    evoked=ev[-20:].mean(),
                    evoked_slope=slope(ev[-20:]),
                    aligned=len(y) == obj("trialInfo")["trialNumber"].size,
                    **features(y),
                )
            )
    d = pd.DataFrame(rows)
    prev = (
        d[d.which == "previous"][["animal", "task", "level", "evoked", "n"]]
        .set_index("animal")
        .add_prefix("old_")
    )
    z = d[d.which == "patch"].join(prev, on="animal")
    assert (z.old_task != z.task).all()
    z["direction"] = z.task.map(VAL)
    return (z, traces) if return_traces else z


def prefixes(c, patch, whole):
    """Match on clock since recording onset or EP count. Keep patches at the real endpoint."""
    rows = []
    for r in whole[whole.reversal].itertuples():
        a = c[
            (c.source == "terminal")
            & (c.animal == r.animal)
            & c.event.isin(["Stim", "Pair"])
        ]
        if a.session.nunique() != 1:
            continue
        s = a[a.event == "Stim"]
        for p in patch[patch.task == r.task].itertuples():
            for clock, z in [
                ("minutes", s[s.cue_s <= 60 * p.minutes]),
                ("EP-only", s.iloc[: p.n]),
            ]:
                if (
                    len(z) < 5
                    or len(z) >= len(s)
                    or (clock == "EP-only" and len(z) != p.n)
                ):
                    continue
                f = features(z.peak)
                rows.append(
                    dict(
                        whole=r.animal,
                        animal=p.animal,
                        task=r.task,
                        clock=clock,
                        n=len(z),
                        prefix_level=f["level"],
                        prefix_slope=f["slope"],
                        se=f["se"],
                        final_level=s.peak.tail(20).mean(),
                        final_slope=slope(s.peak.values[-20:]),
                    )
                )
    return pd.DataFrame(rows)
