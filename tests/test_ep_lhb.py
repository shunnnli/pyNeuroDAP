"""Synthetic checks. Network access and the experiment files are unnecessary."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ep_lhb"))
import analysis as ep
import sites as dm
import feedback as fb
from trials import cue_table


def test_separate_windows_and_smoothing():
    y = np.arange(30, dtype=float)
    f = ep.features(y)
    assert f["slope"] == pytest.approx(1)
    assert f["paper"] == pytest.approx(
        ep.slope(
            pd.Series(y).rolling(5, center=True, min_periods=1).mean().values[-21:]
        )
    )
    y[-5:] += 50
    assert ep.features(y)["split"] == pytest.approx(1)
    assert ep.features(y)["last5"] == pytest.approx(77)
    assert np.isnan(ep.features(y[:14])["split"])


def test_mouse_weights_and_bounds():
    df = pd.DataFrame(
        dict(
            animal=["r", "r", "p"],
            group=["reward", "reward", "punish"],
            cell=[1, 2, 1],
            spots=[1, 100, 5],
            pI=[1, 0, 0.5],
        )
    )
    np.testing.assert_allclose(dm.mice(df).pI, 0.5)
    a = dm.bounds(0.8, 0.2)
    assert a.iloc[0].lower == pytest.approx(0.6)
    assert (a.query("hidden>=.4").lower == 0).all()
    assert (dm.bounds(0.3, 0.3).lower == 0).all()


def test_rank_is_scored_on_held_out_half():
    data = pd.DataFrame(
        {
            "animal": "A",
            "cell": 1,
            "results_folder": "folder",
            "group": "reward",
            "search_idx": 1,
            "final_depth": 3,
            "q0": [10, 1, 2, 3],
            "q1": [-1, 2, 3, 10],
        }
    )
    split = dm.split(data).iloc[0]
    assert split.strong == pytest.approx((-1 + 3) / 32)
    assert split.strong + split.rest == pytest.approx(split.held_balance)
    assert dm.split(data, top=5).empty


def test_adjacency_omission_and_gap(tmp_path, monkeypatch):
    monkeypatch.setattr(fb, "OUT", tmp_path)
    rows = []
    for i, kind in [(1, "Pair"), (2, "Stim"), (4, "Stim"), (5, "Tone"), (6, "Stim")]:
        rows.append(
            dict(
                animal="M1",
                session="A",
                trial=i,
                recordedTrial=i,
                CueTime=i * 100000,
                OutcomeTime=5000,
                NextCue=(i + 1) * 100000,
                task="reward",
                direction=1,
                ITI=10,
                peak=i,
                evoked=i,
                pre=0,
                nAnticipatoryLicks=0,
                isReward=0,
                isPunishment=0,
                RewardSize=0,
                PunishSize=0,
                isStim=int(kind != "Tone"),
                isTone=int(kind != "Stim"),
                event=kind,
            )
        )
    z = pd.DataFrame(rows)
    c = cue_table(z)
    clock = c[["session", "trial", "CueTime"]].copy()
    clock["clock"] = True
    clock["ttl_delay"] = np.nan
    clock.loc[clock.trial == 4, "ttl_delay"] = 0.5
    clock.to_csv(tmp_path / "delivery.csv", index=False)
    v = fb.prepare(c)
    assert v[v.target].trial.tolist() == [1]
    assert v.iloc[0].omitted == 1
    assert np.isnan(v.iloc[0].outcome)
    assert v[v.trial == 4].omitted.isna().all()


def test_duplicate_animals_do_not_leak_into_validation():
    with pytest.raises(AssertionError):
        ep.compare(
            pd.DataFrame({"animal": ["a", "a"], "SI": [0.3, -0.4]}), "SI", {"null": []}
        )


def test_ambiguous_sites_retain_denominator():
    z = pd.DataFrame(
        dict(
            group=["reward", "reward", "punish", "punish"],
            animal=["r", "r", "p", "p"],
            cell=1,
            results_folder="a",
            q=[1, 1, -1, -1],
            q0=[1, -1, -1, 1],
            q1=[1, 1, -1, -1],
        )
    )
    tab, intervals = dm.conditional_switch(z)
    assert tab.loc[("reward", "r"), "sureI"] == 0.5
    assert intervals.iloc[0]["bound"] == 1
    assert intervals.iloc[1]["bound"] == 0


def test_paper_groups_are_ordered_by_slope():
    v = np.array([0.001, -1.1, 0.89, -0.01, -0.94, 1.02])
    assert list(ep.trajectory_groups(v)) == [
        "stable",
        "down",
        "up",
        "stable",
        "down",
        "up",
    ]


def test_feedback_merge_uses_mouse_only():
    w = pd.DataFrame({"animal": ["a", "b"], "recent": [-2, 5]})
    result = fb.with_feedback(w, pd.DataFrame({"animal": ["b"], "recent": [0.1]}))
    assert result.recent.tolist() == [0.1]
    assert result.recent_cue.tolist() == [5]


def test_decile_rank_is_distinct_from_relative_magnitude():
    s = pd.DataFrame(
        dict(
            animal="A",
            cell=1,
            results_folder="f",
            group="reward",
            peak_contribution=[-0.1, -0.1, 0.8],
            total_peak=[1.0, 1.0, 8.0],
            peak_SI=[-0.2, -0.1, 0.9],
            search_idx=1,
            final_depth=2,
            q0=[10, 1, 2],
            q1=[-1, 2, 7],
        )
    )
    sites, tails, _ = dm.strength_profiles(s)
    assert sites.percent.tolist() == [12.5, 12.5, 100]
    assert tails.peak_SI.tolist() == [-0.2, 0.9]
    assert sites.others.iloc[-1] == 0 and sites.whole.iloc[-1] == 1
    result = dm.held_tails(s).iloc[0]
    assert result.strong == pytest.approx((-0.1 + 2 / 13) / 2)
    assert result.weak == pytest.approx((0.2 + 10 / 13) / 2)


def test_intervening_outcomes_exclude_both_endpoints_and_flag_gaps():
    c = pd.DataFrame(
        dict(
            animal="A",
            session="s",
            task="reward",
            trial=[1, 2, 3, 4, 5, 6, 8],
            CueTime=[10, 20, 30, 40, 50, 60, 80],
            NextCue=[20, 30, 40, 50, 60, 70, 90],
            peak=[-3, 8, 4, 3, -1, -2, 1],
            event=["Stim", "Pair", "Tone", "Pair", "Stim", "Stim", "Stim"],
            isReward=[1, 0, 0, 1, 1, 1, 1],
            isPunishment=0,
            omitted=[0, 1, 1, 0, 0, 0, 0],
        )
    )
    d = c[c.event != "Tone"].assign(clock=True, mismatch=False)
    v = fb.stim_intervals(c, d)
    assert v.valid.tolist() == [True, True, False]
    assert v.delta.tolist() == [2, -1, 3]
    assert v.water.tolist() == [1, 0, 0]
    assert v.water_omission.tolist() == [1, 0, 0]
    assert v.sequence.iloc[0] == "Pair water_omission > Tone neutral > Pair water"
    assert v.previous_outcome.iloc[0] == "water"
    d.loc[d.trial == 2, "clock"] = False
    assert not fb.stim_intervals(c, d).valid.iloc[0]


def test_history_matching_keeps_order_and_previous_outcome():
    v = pd.DataFrame(
        dict(
            animal="m",
            session="s",
            task="punish",
            previous_outcome=["puff", "puff", "puff", "puff_omission"],
            sequence=[
                "Pair puff",
                "Pair puff_omission",
                "Tone neutral > Pair puff",
                "Pair puff",
            ],
            delta=[-1, 0.5, 42, 45],
            water_omission=0,
            puff_omission=[0, 1, 0, 0],
        )
    )
    assert fb.matched_histories(v).omitted_minus_delivered.tolist() == [1.5]


def test_window_scan_exact_endpoints_and_prediction():
    # Distinct trace lengths expose clipping, backward slopes and cohort drift.
    from scipy.stats import spearmanr

    rng = np.random.default_rng(181)
    data = pd.DataFrame(
        {
            "animal": list("abcdefghi"),
            "direction": [1, -1, 1, -1, 1, -1, 1, -1, 1],
            "SI": rng.normal(size=9),
        }
    )
    traces = {m: rng.normal(size=7 if i < 2 else 10) for i, m in enumerate(data.animal)}
    z = ep.window_scan(
        data, traces, widths=[5, 7], offsets=[0, 1, 2, 3], permutations=39
    )
    assert z[z.cohort == "fixed"].mice.eq(7).all()
    assert z.query("cohort=='available' and width==7 and offset==0").mice.eq(9).all()
    assert z.query("cohort=='available' and width==7 and offset==1").mice.eq(7).all()
    values = data.assign(raw=[ep.slope(traces[m][-7:-2]) for m in data.animal])
    row = z.query(
        "cohort=='available' and measure=='slope' and width==5 and offset==2"
    ).iloc[0]
    assert row.rho == pytest.approx(spearmanr(values.SI, values.raw).statistic)
    test = ep.compare(values, "SI", {"combined": ["raw"]}, ["direction"], ridge=False)
    assert row.mae == pytest.approx(test.mae.iloc[0])
    assert (z.p_scan.between(1 / 40, 1)).all()
    assert np.isnan(ep.loo_mae(np.ones(5), np.arange(5)))


def test_strength_windows_and_disjoint_odd_tails():
    import hotspot_dynamics as hd

    s = pd.DataFrame(
        {
            "animal": "a",
            "cell": 1,
            "results_folder": "f",
            "search_idx": 1,
            "final_depth": 2,
            "q0": [10, 1, 2, 3, 4],
            "q1": [-1, 2, 3, 10, 4],
            "q": [-1, 2, 3, 10, 4],
            "total_peak": [10, 1, 2, 3, 4],
        }
    )
    v = dm.held_tails(s, 0.5, cap_half=True).iloc[0]
    assert v.strong == pytest.approx(((-1 + 4) / 20 + (3 + 4) / 20) / 2)
    assert v.weak == pytest.approx(((2 + 3) / 20 + (10 + 1) / 20) / 2)
    bins = hd.rank_profiles(s)
    assert set(bins.quartile) == {1, 2, 3, 4}
    # Ranked by I + E and scored on the same sweeps, the four bins hold every site once.
    assert bins.contribution.sum() == pytest.approx(18 / 20)


def test_dmd_scan_and_random_deletion_control():
    import hotspot_dynamics as hd

    rng = np.random.default_rng(71)
    mice = list("abcdefgh")
    paired = pd.DataFrame(
        dict(
            animal=mice,
            direction=[1, -1] * 4,
            strong=rng.normal(size=8),
            weak=rng.normal(size=8),
            slope=rng.normal(size=8),
            level=rng.normal(size=8),
        )
    )
    traces = {m: rng.normal(size=12 if i else 10) for i, m in enumerate(mice)}
    scan = hd.dmd_windows(paired, traces, span=12, permutations=19)
    assert (scan.width + scan.offset <= 12).all()
    assert scan.query("cohort=='fixed'").mice.eq(7).all()
    assert set(scan["tail"]) == {"strong", "weak"}
    s = pd.DataFrame(
        dict(
            animal=np.repeat(mice, 5),
            cell=1,
            results_folder="A",
            search_idx=1,
            final_depth=2,
            q0=rng.normal(size=40),
            q1=rng.normal(size=40),
            q=rng.normal(size=40),
            total_peak=rng.uniform(1, 9, size=40),
        )
    )
    removals = hd.removal_scan(s, paired, steps=[0, 50], draws=20)
    ref = removals[removals.percent == 0]
    for col in ["remove_strong", "remove_weak", "hi", "lo"]:
        np.testing.assert_allclose(ref[col], ref.random)


def test_sign_source_and_rank_mass():
    import hotspot_dynamics as hd

    s = pd.DataFrame(
        dict(
            animal="a",
            group="reward",
            results_folder="x",
            cell=1,
            search_idx=1,
            final_depth=2,
            q=[1.0, 2.0, 3.0, 4.0],
            total_peak=[1.0, 2.0, 3.0, 4.0],
            peak_contribution=[0.1, 0.2, 0.3, 0.4],
            hotspot_sign=[-0.99, 0.4, 0.5, 0.7],
            peak_SI=[0.1, 0.2, 0.3, 0.4],
        )
    )
    sites, tail, _ = dm.strength_profiles(s, sign="hotspot_sign")
    assert tail.hotspot_sign.iloc[0] == -0.99
    assert sites.whole.iloc[0] == 0
    d = hd.decile_profiles(s)
    assert len(d) == 10
    assert d.contribution.sum() == pytest.approx(1)
    assert d.contribution.iloc[2] == pytest.approx(0.06)


def test_exact_rank_and_multiplicity():
    import hotspot_dynamics as hd

    x = np.arange(5)
    assert hd.exact_rank_p(x, -x) == pytest.approx(2 / 120)
    assert hd.exact_rank_p(np.arange(10), np.arange(10)) == pytest.approx(2 / 3628800)
    # Four permutations within tied pairs for each direction.
    assert hd.exact_rank_p([1, 1, 2, 2], [1, 1, 2, 2]) == pytest.approx(8 / 24)
    np.testing.assert_allclose(
        hd.holm([0.04, 0.01, 0.03, 0.9]), [0.09, 0.04, 0.09, 0.9]
    )


def test_timed_decile_complete_windows_and_exact_p():
    import hotspot_dynamics as hd

    profiles = pd.DataFrame(
        dict(animal=list("abcde"), decile=1, contribution=np.arange(5))
    )
    traces = {m: np.arange(5 if i else 4) * i for i, m in enumerate("abcde")}
    z = hd.timed_deciles(profiles, traces, span=5, widths=(4,))
    assert z.mice.tolist() == [5, 4]
    np.testing.assert_allclose(z.p, [2 / 120, 2 / 24])
    np.testing.assert_allclose(z.rho, 1)


def test_large_inward_peak_is_strong_and_retains_sign():
    data = pd.DataFrame(
        dict(
            animal="A",
            results_folder="x",
            cell=1,
            search_idx=1,
            final_depth=2,
            q0=[-12, 3, 1],
            q1=[-8, 4, 2],
        )
    )
    result = dm.held_tails(data).iloc[0]
    assert result.strong == pytest.approx((-8 / 14 - 12 / 16) / 2)
    assert result.weak == pytest.approx((2 / 14 + 1 / 16) / 2)


def test_repeat_reranking_can_reverse_magnitude():
    import hotspot_dynamics as hd

    s = pd.DataFrame(
        dict(
            animal="x",
            cell=1,
            results_folder="y",
            search_idx=1,
            final_depth=2,
            q=[-5, 5, 7, -4],
            q0=[-9, 5, 8, -4],
            q1=[-2, 5, 6, -4],
        )
    )
    z = hd.tail_audit(s).set_index("method")
    assert z.loc["full", "weak_mass"] < z.loc["full", "strong_mass"]
    assert z.loc["split", "weak_mass"] > z.loc["split", "strong_mass"]
    assert abs(z.loc["split", "strong"]) < z.loc["split", "strong_mass"]
    np.testing.assert_allclose(
        z.loc["split", ["strong", "weak"]].to_numpy(float),
        dm.held_tails(s)[["strong", "weak"]].iloc[0],
    )


def test_strength_ranges_match_deciles_and_handle_small_maps():
    import hotspot_dynamics as hd

    s = pd.DataFrame(
        dict(
            animal="A",
            cell=1,
            results_folder="f",
            search_idx=1,
            final_depth=2,
            q0=[-9.0, 1.0, 2.0, 3.0],
            q1=[-8.0, 1.0, 2.0, 4.0],
            q=[-8.0, 1.0, 2.0, 4.0],
            total_peak=[8.0, 1.0, 2.0, 4.0],
            peak_SI=[-1.0, 1.0, 0.4, 0.3],
        )
    )
    d = hd.decile_profiles(s).set_index("decile")
    scores = hd.range_scores(s).iloc[0]
    for name, idx in [
        ("strong", [9, 10]),
        ("intermediate", [5, 6]),
        ("weak", [1, 2]),
    ]:
        assert scores[name] == pytest.approx(d.loc[idx, "contribution"].sum())
    assert hd.range_scores(s, peak_sign=True).iloc[0].strong == pytest.approx(-1.0)


def test_balanced_random_agreement():
    import hotspot_dynamics as hd

    s = pd.DataFrame(
        dict(
            animal=["a"] * 4 + ["b"] * 4,
            group=["reward"] * 4 + ["punish"] * 4,
            cell=1,
            results_folder="folder",
            search_idx=1,
            final_depth=2,
            idx=range(8),
        )
    )
    cache = {
        i: dict(
            traces=np.tile(np.array([1.0, 2.0, 3.0]), (1, 1)).T * (i % 4 + 1),
            time_ms=None,
        )
        for i in range(8)
    }
    ns = dict(
        hotspot_trace_key=lambda r: r["idx"], get_synaptic_peak=lambda y, t: y.mean()
    )
    first = hd.random_range_draws(s, cache, ns, draws=20)
    pd.testing.assert_frame_equal(first, hd.random_range_draws(s, cache, ns, draws=20))
    assert len(first) == 40
    rates = hd.agreement_rates(first).set_index("animal")
    assert rates.loc["a", "weak"] == 100 and rates.loc["b", "strong"] == 0
    assert (
        first.strong.gt(first.intermediate).all()
        and first.intermediate.gt(first.weak).all()
    )


def test_drive_bins_include_empty_cells_and_weight_cells_equally(tmp_path, monkeypatch):
    import trajectory_tests as tt

    monkeypatch.setattr(tt, "OUT", tmp_path)
    d = pd.DataFrame(dict(animal=["a"]*3, results_folder="folder",
                          cell=[1, 1, 2], bin=[5, 95, 95], magnitude=[.05, .95, 1],
                          peak_SI=[.2, -.4, 1]))
    fig, drive = tt.drive_panel(d)
    assert len(fig.axes) == 3
    tt.plt.close(fig)
    assert drive.loc["a", 5] == pytest.approx(2.5)
    assert drive.loc["a", 95] == pytest.approx(97.5)
    assert drive.loc["a", 55] == 0
    both = pd.concat([d.assign(trajectory="up", group="reward"), d.assign(animal="b", trajectory="down", group="punish"),
                      d.assign(animal="c", trajectory="random", group="random")])
    fig, grouped = tt.drive_panel(both)
    legends = [[x.get_text() for x in fig.axes[i].get_legend().get_texts()] for i in (0, 3)]
    tt.plt.close(fig)
    assert legends == [["Random (1)", "DA decrease (1)", "DA increase (1)"], ["Random (1)", "Reward (1)", "Punish (1)"]]
    pd.testing.assert_frame_equal(grouped.loc[["a"]], drive)


def test_si_spread_needs_two_sites_and_weights_cells_equally():
    import trajectory_tests as tt

    d = pd.DataFrame(dict(animal=["a"]*7, results_folder="folder", cell=[1, 1, 1, 2, 2, 2, 2],
                          bin=[5, 5, 95, 5, 5, 5, 95], peak_SI=[-1, 1, .5, 0, 0, 0, .3]))
    spread = tt.si_spread(d)
    assert spread.loc["a", 5] == pytest.approx(np.sqrt(2) / 2)   # mean of SD sqrt(2) and SD 0
    assert np.isnan(spread.loc["a", 95]) and np.isnan(spread.loc["a", 55])


def test_trajectory_spread_is_centered_and_singleton_is_descriptive():
    import trajectory_tests as tt

    d = pd.DataFrame(dict(trajectory=["random", "random", "stable", "stable", "down", "down", "up"],
                          animal=list("abcdefg"), value=[-.25, .25, .25, .75, -.75, -.25, 1], weight=1.0))
    m = tt.moments(d, .5)
    stats = tt.spread_stats(m).set_index("trajectory")
    assert stats.loc["stable", "sd"] == stats.loc["random", "sd"]
    assert stats.loc["down", "negative"] == .5
    assert np.isnan(stats.loc["up", "adj_sd"])


def test_rank_thirds_and_ties():
    import organization as org

    assert list(org.ranked(np.arange(10))) == ["down"]*3 + ["stable"]*4 + ["up"]*3
    tied = org.ranked([-2, -1, -1, 0, 1, 2])
    assert tied[1] == tied[2]
    with pytest.raises(ValueError):
        org.ranked([0, np.nan, 1])


def test_organization_cancellation_and_strength_rank(tmp_path, monkeypatch):
    import organization as org
    import retained

    monkeypatch.setattr(org, "OUT", tmp_path)
    monkeypatch.setattr(retained, "CACHE", tmp_path / "qc_hotspot_trace_cache.pkl")
    d = pd.DataFrame(dict(animal="m", results_folder="f", cell=1, search_idx=2,
                          final_depth=3, spot_order=[0, 1], peak_SI=[.5, -.5],
                          peak_contribution=[.5, -.5], total_peak=[4., 4.],
                          trajectory="stable"))
    cache = {("m", "f", 1, 2, 3, i): dict(time_ms=np.array([0, 50, 60]),
             traces=np.tile(np.array([-1, 3, 100]) * sign, (2, 1)))
             for i, sign in enumerate([1, -1])}
    pd.to_pickle(cache, tmp_path / "qc_hotspot_trace_cache.pkl")
    da = pd.DataFrame([dict(animal="m", level=1, slope=0, evoked=1, abs_level=1)])
    _, cells, mice = org.organization(d, da)
    assert cells.balance.iloc[0] == 0
    assert mice.loc["m", "polarization"] == mice.loc["m", "cancellation"] == .5
    assert mice.loc["m", "mid_difference"] == pytest.approx(0)
    # Equal I + E. The first-listed site takes the lower rank, so the stronger site is the negative one.
    _, cells, mice = org.organization(d, da)
    assert cells.peak_SI.iloc[0] == 0
    assert mice.loc["m", "strong_difference"] == pytest.approx(-2)
    assert mice.loc["m", "weak_difference"] == pytest.approx(2)
    assert mice.loc["m", "mid_difference"] == pytest.approx(0)


def test_h3_equal_cell_and_mouse_weighting():
    import redistribution as rd

    sites = pd.DataFrame(dict(animal="m", results_folder="r", trajectory="up",
                               cell=[1, 1, 2], outward=[2., 2., 6.], inward=1.))
    for j in range(2):
        sites[f"out{j}"] = sites.outward
        sites[f"in{j}"] = sites.inward
        for prefix in ("strong_", "mid_", "weak_"):
            sites[f"{prefix}fraction{j}"] = .2
    data = rd.samples(sites)
    assert data.band.nunique() == 4
    for _, g in data.groupby("band"):
        assert g.w.sum() == pytest.approx(1)
        assert g.w @ g.I == pytest.approx(4)


def test_rank_quintiles_sparse_cells():
    import redistribution as rd

    cells = np.array([0, 1, 1, 1])
    weights = rd.rank_weights(np.array([5, -4, 2, 1]), cells)
    np.testing.assert_allclose(weights[0], .2)
    np.testing.assert_allclose(weights[1:].sum(0), .6)
    assert weights[1, 4] == pytest.approx(.6)


@pytest.mark.parametrize("model", ["M1a","M1c","M2a","M2c","M3a","M3c","M5","M5c","M6a","M6c"])
def test_c_transport_actions_preserve_current_polarity(model):
    from switch_transport import actions
    start = np.array([[3.,5.],[5.,3.],[4.,4.],[1.,8.]])
    target = np.array([[7.,1.],[1.,7.],[8.,2.],[6.,1.]])
    for end in actions(start,target,model):
        np.testing.assert_array_equal(np.sign(np.diff(start)), np.sign(np.diff(end)))
        assert np.all(end>=0)

def test_flexible_models_respect_component_constraints():
    from switch_transport import actions
    x=np.array([[2.,8.],[4.,7.]])
    y=np.array([[12.,4.],[3.,5.]])
    for model in ['M1c','M2c','M3c','M5c','M6c']:
        for z in actions(x,y,model):
            assert (z[:,0]<z[:,1]).all()
            if model=='M1c': np.testing.assert_allclose(z[:,1],x[:,1])
            if model=='M2c': np.testing.assert_allclose(z[:,0],x[:,0])
            if model=='M3c': assert (z==x).any(axis=1).all()
            if model=='M5c': np.testing.assert_allclose(z.sum(1),x.sum(1))
    np.testing.assert_allclose(list(actions(x,y,'M6c'))[-1],[[8,8],[3,5]])


def test_c_transport_cannot_switch_if_forbidden():
    import switch_transport as st
    source = np.array([[2.,6.]]), np.ones(1)
    target = np.array([[6.,2.]]), np.ones(1)
    e = st.edges(source,target,"M6",.5)
    assert np.isnan(st.solve(e,0.,limit=0)).all()
    np.testing.assert_allclose(st.solve(e,0.)[:4],[0,1,1,1])
    fixed=st.edges(source,target,"M6a",.5)
    assert st.solve(fixed)[0]==pytest.approx(4.04)
    assert st.solve(e,4.04,limit=0)[0]==pytest.approx(4.04)
    assert st.distance(source,target)==pytest.approx(8.)
    assert st.solve(e,8.)[4]==pytest.approx(8e-5,abs=1e-7)


def test_c_balancing_unequal_yield():
    import switch_transport as st
    g=pd.DataFrame(dict(animal=["a","a","b","b","b"],results_folder="r",
                        cell=[1,2,1,1,1],outward=[3.,3.,1.,1.,1.],inward=[1.,1.,4.,4.,4.]))
    x,w=st.cloud(g)
    np.testing.assert_allclose(w,[.5,.5])
    assert st.distance((x,w),(x,w))==pytest.approx(0.)


def test_c_transport_crossing_relaxation():
    import switch_transport as st
    x=np.array([[1.,5.],[2.,6.]])
    y=np.array([[5.,1.],[3.,4.]])
    mass=np.array([.6,.4])
    e=st.edges((x,mass),(y,mass),"M6",2.)
    obj=[st.solve(e,3.5,limit=k)[4] for k in [0,.1,.5,1]]
    assert np.all(np.diff(obj)<=1e-6)


def test_calibration_distance_never_uses_updated_sites():
    import switch_transport as st
    before=(np.array([[1.,2.],[3.,1.]]),np.array([.5,.5]))
    after=(np.array([[2.,3.],[4.,2.]]),np.array([.5,.5]))
    assert st.distance(before,after)==pytest.approx(2)
    assert st.distance(after,before)==pytest.approx(2)


def test_band_restriction_preserves_source_geometry_and_fixed_weight():
    import switch_transport as st
    g = pd.DataFrame(dict(animal=['a']*5,results_folder='r',cell=1,
                          q=[1,2,3,4,-5],spot_idx=range(5),total_peak=[3.,4.,5.,6.,7.],
                          outward=[2.,3.,4.,5.,1.],inward=[1.,1.,1.,1.,6.]))
    for band, share in [(('strong',),.2),(('strong','intermediate'),.4),(('30–90%',),.6),(('40–60%',),.2)]:
        source, mobile = st.cloud(g,band=band)
        assert source[1][mobile].sum() == pytest.approx(share)
        assert st.distance(source, st.cloud(g)) == pytest.approx(0)
        target = (np.array([[10.,1.]]), np.ones(1))
        edges = st.edges(source,target,'M6',0,movable=mobile)
        frozen = np.abs(source[0][~mobile]-target[0]).sum(1) @ source[1][~mobile]
        assert st.solve(edges)[0] == pytest.approx(frozen)
        assert st.solve(st.edges(source,target,'M6',0))[0] == pytest.approx(0)


def test_m6_example_matches_target_area_and_location():
    from switch_transport import fitted_cloud

    source = (np.array([[1.1, 8.3], [15.2, 1.7]]), np.array([.4, .6]))
    target = (np.array([[3.2, 2.1], [6.7, 1.3]]), np.array([.8, .2]))
    (points, weights), ratio = fitted_cloud(source, target, "M6", 3., 2.4, .18)
    assert ratio == pytest.approx(0)
    np.testing.assert_allclose(points, target[0])
    np.testing.assert_allclose(weights, target[1])


def test_site_balance_preserves_mouse_pairing(monkeypatch, tmp_path):
    import switching as sw
    import matplotlib.pyplot as plt

    monkeypatch.setattr(sw, 'OUT', tmp_path)
    d = pd.DataFrame(dict(animal=list('abcdef'), slope=np.arange(6.),
                          out_rate=[.1,.2,.4,.3,.5,.6]))
    d['in_rate'] = .75-d.out_rate
    d['detected'] = d.out_rate+d.in_rate
    for k in ['inhibitory_per_cell','excitatory_per_cell','sites_per_cell']:
        d[k] = np.arange(6)
    fig, _, tests = sw.site_balance(d)
    plt.close(fig)
    assert tests.set_index('y').loc['in_rate vs out_rate','rho'] == pytest.approx(-1)


def test_energy_at_best_match(tmp_path, monkeypatch):
    import switch_transport as st

    monkeypatch.setattr(st, 'OUT', tmp_path)
    monkeypatch.setattr(st, 'MODELS', ['M6'])
    z = pd.DataFrame(dict(animal=['a','b'],results_folder='r',cell=1,
                          q=[1.,4.],spot_idx=1,trajectory=['random','up'],total_peak=[3.,6.],
                          outward=[2.,5.],inward=[1.,1.]))
    da = pd.DataFrame(dict(animal=['b'], slope=[.1]))
    res = pd.DataFrame(dict(animal=['b'], model='M6',price='Both',cap=1,
                            tolerance=1.,si_tolerance=1.,noise=2.,ratio=0.))
    d = st.restricted_fit(z,da,res)
    np.testing.assert_allclose(d.ratio,[0,1.2,2.4],atol=1e-7)
    np.testing.assert_allclose(d.Both,[1.1,.66,.22],atol=1e-7)


def test_visibility_free_sign_domain_and_minimum_replacement():
    import visibility as vis
    x=np.array([[2.,8.]])
    y=np.array([[12.,4.]])
    np.testing.assert_allclose(vis.project(x,y),[[8.,8.]])
    np.testing.assert_allclose(vis.project(x,x),x)
    # One opposite-sign edge. L1 gap 8/4 = 2, SI gap 0.5/0.5 = 1.
    e=vis.problem((x,np.ones(1)),(y,np.ones(1)),'M6c',4.,.5)
    assert vis.required(e)==pytest.approx(.5)
    for h in (0.,.25,.5,1.):
        assert vis.score(e,h)==pytest.approx(2*(1-h))
    with pytest.raises(ValueError):
        vis.score(e,1.01)


def test_visibility_selective_replacement_and_order():
    import visibility as vis
    source=(np.array([[1.,3.],[3.,1.]]),np.array([.75,.25]))
    target=(np.array([[2.,4.],[4.,2.]]),np.array([.25,.75]))
    problems={k:vis.problem(source,target,k,1.,1.) for k in vis.FAMILY}
    assert vis.required(problems['M6'])==pytest.approx(0.)
    assert vis.score(problems['M6c'],0)==pytest.approx(1.)
    assert vis.score(problems['M6c'],.25)==pytest.approx(.5)
    for h in [0,.1,.5]:
        assert vis.score(problems['M6c'],h)<=vis.score(problems['M6a'],h)+1e-7


def test_cost_contrast_separates_infeasible_and_zero():
    from paired_cost import contrast
    import switch_transport as st
    a=(np.array([[1.,3.]]),np.ones(1))
    b=(np.array([[3.,1.]]),np.ones(1))
    e,f=[st.edges(a,b,k,0.) for k in ('M6c','M6')]
    r=contrast(e,f,1.,1.)
    assert np.isnan(r['cost'])
    assert r['allowed_crossing']==pytest.approx(.5)
    r=contrast(e,f,5.,2.)
    assert r['cost']==pytest.approx(0.)
    assert r['allowed_crossing']==pytest.approx(0.)
