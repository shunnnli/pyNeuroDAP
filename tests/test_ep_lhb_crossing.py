"""Synthetic checks for the H4d–H4f and H6 helpers of notebook C."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ep_lhb"))
import crossing as cx  # noqa: E402
import switch_transport as st  # noqa: E402
import virtual as vt  # noqa: E402

TOL = dict(tol=.5, si_tol=.05, noise=.5)


def cloud(points, weights=None):
    points = np.asarray(points, float)
    w = np.full(len(points), 1 / len(points)) if weights is None else np.asarray(weights, float)
    return points, w


def toy(sites=6, sweeps=6, seed=0):
    """Three mice with coded sweeps: sweep i of a site peaks at 2**i, so a mean reveals its members."""
    rng = np.random.default_rng(seed)
    rows, traces = [], []
    for animal, kind in [("C1", "random"), ("C2", "random"), ("D1", "reward")]:
        for cell in (1, 2):
            for spot in range(sites):
                n = sweeps - (spot == 0)  # one site per cell has an odd count
                y = np.zeros((n, 501))
                y[:, 100] = 2. ** np.arange(n)
                y[:, 300] = -rng.uniform(.1, .4, n)
                traces.append(y)
                rows.append(dict(animal=animal, results_folder="r", cell=cell, search_idx=0, final_depth=1, spot_order=spot,
                                 trajectory=kind, n_sweeps=n))
    z = pd.DataFrame(rows)
    for name, pick in [("", slice(None)), ("0", slice(0, None, 2)), ("1", slice(1, None, 2))]:
        peaks = np.array([cx.peaks(y, np.full((1, len(y[pick])), 1 / len(y[pick])) @ np.eye(len(y))[pick]) for y in traces])[:, :, 0]
        z["outward" if not name else "out" + name], z["inward" if not name else "in" + name] = peaks[:, 0], peaks[:, 1]
    transport = pd.DataFrame([dict(tolerance=TOL["tol"], si_tolerance=TOL["si_tol"], noise=TOL["noise"])])
    return cx.prepare(z, transport, traces)


def members(value, k):
    """Decode which sweeps formed a mean of k coded sweeps."""
    return {i for i in range(12) if int(round(value * k)) >> i & 1}


def test_identical_maps_need_no_crossing():
    a = cloud([[20, 2], [2, 20], [5, 4]])
    r = cx.minimum(a, a, **TOL, full=True)
    assert r["feasible"] and r["crossing"] == 0 and r["fixed_score"] < 1e-8


@pytest.mark.parametrize("share", [.25, .5, 1.])
def test_known_opposite_sign_shift_is_recovered(share):
    source = cloud([[20, 2]])
    target = cloud([[20, 2], [2, 20]], [1 - share, share]) if share < 1 else cloud([[2, 20]])
    r = cx.minimum(source, target, **TOL)
    assert r["feasible"] and r["fixed_score"] > 1
    # The tolerance can absorb a little of the shift, never more than the shift itself.
    assert share - .05 <= r["crossing"] <= share + 1e-9


def test_solver_failure_is_missing_not_zero(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("no solution")
    monkeypatch.setattr(st, "_transport_plan", fail)
    r = cx._safe(cloud([[20, 2]]), cloud([[2, 20]]), **TOL)
    assert not r["feasible"] and np.isnan(r["crossing"])


def test_split_halves_are_disjoint_and_balanced():
    P = toy()
    rng = np.random.default_rng(1)
    rows = np.arange(len(P.z))
    for _ in range(20):
        ia, _, ib, _ = cx.split(P, rows, rng)
        for a, b, n in zip(ia, ib, P.n):
            first, second = members(a, n // 2), members(b, n // 2)
            assert len(first) == len(second) == n // 2 and not first & second
            assert len(first | second) == n - n % 2  # an odd count leaves exactly one sweep out


def test_split_site_leaves_no_sweep_in_both_halves():
    y = np.zeros((7, 501))
    y[:, 100] = 2. ** np.arange(7)
    order = np.random.default_rng(2).random((50, 7)).argsort(1)
    ia, _, ib, _ = cx._halves(y, order, 3)
    assert all(not members(a, 3) & members(b, 3) for a, b in zip(ia, ib))


def test_duplicate_draws_keep_their_weight():
    P = toy()
    f = cx.draw_map(P, ["C1", "C1", "D1"], np.random.default_rng(3), sweeps=False)
    assert f.animal.nunique() == 3 and f.groupby("animal").cell.nunique().eq(2).all()
    w = cx.site_weights(f)
    np.testing.assert_allclose(pd.Series(w).groupby(f.animal.str.split("#").str[0].to_numpy()).sum().loc[["C1", "D1"]], [2 / 3, 1 / 3])
    np.testing.assert_allclose(st.cloud(f)[1].sum(), 1)


def test_resampled_sweeps_keep_count_and_pairing():
    P = toy()
    inh, exc = cx.resampled(P, np.arange(len(P.z)), np.random.default_rng(4))
    # Every resampled mean is a mean of n whole sweeps of that site.
    for value, n in zip(inh, P.n):
        assert np.isclose(value * n, round(value * n)) and 0 < value * n <= n * 2 ** (n - 1)
    assert (exc > 0).all()


def test_held_out_control_is_excluded_from_its_source():
    P = toy()
    rng = np.random.default_rng(5)
    for held in P.controls:
        for _ in range(10):
            f = cx.source_without(P, held, rng)
            assert held not in set(P.z.animal.to_numpy()[f.row])


def polar_sites(n=40):
    half = n // 2
    return pd.DataFrame(dict(animal="m", results_folder="r", cell=np.arange(n) % 2, outward=[20.] * half + [2.] * half,
                             inward=[2.] * half + [20.] * half))


@pytest.mark.parametrize("direction", cx.DIRECTIONS[:2])
def test_injected_switch_changes_only_the_chosen_sites(direction):
    g = polar_sites()
    out, realised, picked = cx.inject(g, .3, direction, np.random.default_rng(6))
    assert np.isclose(realised, .3) and len(picked) == 12
    changed = np.sign(out.outward - out.inward) != np.sign(g.outward - g.inward)
    assert set(np.flatnonzero(changed)) == set(picked)


def test_positive_control_recovers_strong_switches():
    g = polar_sites()
    out, realised, _ = cx.inject(g, .3, "Inhibitory to excitatory", np.random.default_rng(7))
    r = cx.minimum(st.cloud(g), st.cloud(out), **TOL)
    assert realised - .05 <= r["crossing"] <= realised + 1e-9
    balanced, _, _ = cx.inject(g, .3, "Balanced", np.random.default_rng(7))
    assert cx.minimum(st.cloud(g), st.cloud(balanced), **TOL)["crossing"] == 0  # mirror-image switches cancel


def toy_generator(seed=0):
    """A tiny latent population: five control mice and two DA mice, two cells each."""
    rng = np.random.default_rng(seed)
    kernel = np.exp(-np.arange(-vt.KERNEL[0], vt.KERNEL[1] + 1) ** 2 / 800.).astype(np.float32)
    kernels = dict(inh=kernel, exc=-kernel, inh_events=1, exc_events=1)
    rows, events = [], dict(inh=[], exc=[])
    animals = [f"C{i}" for i in range(5)] + ["D0", "D1"]
    for a in animals:
        for cell in (1, 2):
            for spot in range(8):
                strong = spot % 2 == 0
                rows.append(dict(animal=a, results_folder="r", cell=cell, trajectory="random" if a.startswith("C") else "reward",
                                 n=6, p_inh=.6 if strong else .15, p_exc=.15 if strong else .6))
                events["inh"].append(np.array([[20. if strong else 8., 500 + spot]]))
                events["exc"].append(np.array([[8. if strong else 20., 520 + spot]]))
    z = pd.DataFrame(rows)
    z["cell_id"] = z.groupby(["animal", "cell"], sort=False).ngroup()
    z["amp_inh"], z["amp_exc"], z["both"] = [e[0, 0] for e in events["inh"]], [e[0, 0] for e in events["exc"]], 0

    def expected(name, k):
        out = np.zeros((len(z), 501), np.float32)
        for j, e in enumerate(events[name]):
            trace = np.zeros(len(vt.T) + sum(vt.KERNEL) + 1, np.float32)
            trace[int(e[0, 1]):int(e[0, 1]) + len(k)] = e[0, 0] * k
            out[j] = z["p_" + name][j] * trace[vt.KERNEL[0]:vt.KERNEL[0] + len(vt.T)][vt.WIN]
        return out
    mu = {(a, b): expected(a, kernels[b]) for a in ("inh", "exc") for b in ("inh", "exc")}
    whole = mu["inh", "inh"] + mu["exc", "exc"]
    z["latent"] = np.sign(np.abs(whole.max(1)) - np.abs(whole.min(1)))
    cells = z.cell_id.nunique()
    G = SimpleNamespace(z=z, events=events, kernels=kernels, mu=mu, rest=np.zeros_like(whole), rho=np.zeros(cells),
                        baseline=[rng.normal(0, .5, 20000).astype(np.float32) for _ in range(cells)], limit=None,
                        mice={a: [g.index.to_numpy() for _, g in d.groupby("cell", sort=False)] for a, d in z.groupby("animal")},
                        controls=animals[:5])
    da = pd.DataFrame(dict(animal=["D0", "D1"], slope=[-.05, .05]))
    return G, da


def test_plasticity_never_changes_a_latent_sign():
    G, _ = toy_generator()
    v = vt.own_map(G)
    start = vt.latent_sign(G, v)
    assert set(start) == {1., -1.}
    # A change large enough to flip every input if it were applied in full.
    push = {1: [-vt.CAP, -vt.CAP, vt.CAP, vt.CAP, 0.], -1: [vt.CAP, vt.CAP, -vt.CAP, -vt.CAP, 0.]}
    out = vt.plasticity(G, v, push)
    assert (vt.latent_sign(G, out) == start).all()
    assert (out.rate_inh[start == 1] < 1).all() and (out.rate_inh[start == 1] > np.exp(-vt.CAP)).all()  # cut short, not skipped


def test_known_switch_flips_exactly_the_chosen_inputs():
    G, _ = toy_generator()
    v = vt.own_map(G, ["D0"])
    start = vt.latent_sign(G, v)
    out, realised = vt.switch(G, v, .25, "Inhibitory to excitatory", np.random.default_rng(8))
    after = vt.latent_sign(G, out)
    assert np.isclose(realised["D0"], .25)
    assert (after[out.swapped] == -start[out.swapped]).all() and (after[~out.swapped] == start[~out.swapped]).all()
    assert (start[out.swapped] == 1).all()


def test_noise_free_sweeps_average_to_the_expected_waveform():
    G, _ = toy_generator()
    v = vt.own_map(G, ["C0"]).assign(n=4000)
    sweeps = vt.simulate(G, v.iloc[:2], np.random.default_rng(9), noise=False)
    expected = vt.waveform(G, v.iloc[:2])
    for y, w in zip(sweeps, expected):
        np.testing.assert_allclose(y[:, vt.WIN].mean(0), w, atol=.6)


@pytest.mark.parametrize("null", ["A", "B", "C"])
def test_null_experiments_have_zero_true_switching(null):
    G, da = toy_generator()
    r = vt.experiment(G, da, vt.changes(G, da), dict(null=null), 10)
    assert len(r) == 7 and (r.realised == 0).all() and r.crossing.notna().all()


def test_injected_experiment_reports_its_true_switching():
    G, da = toy_generator()
    r = vt.experiment(G, da, vt.changes(G, da), dict(null="A", level=.25, direction="Excitatory to inhibitory"), 11)
    np.testing.assert_allclose(r[r.kind == "DA"].realised, .25)
    assert (r[r.kind == "Control"].realised == 0).all()


def test_tail_fraction_uses_the_plus_one_rule():
    t = vt.tail(np.r_[np.zeros(99), .2], .1)
    assert np.isclose(t["p"], 2 / 101) and t["at_least"] == 1 and t["low"] < 1 / 100 < t["high"]
    assert np.isclose(vt.tail(np.zeros(999), .1)["p"], 1 / 1000)


def test_no_stimulus_rate_counts_each_sweep_with_either_peak_once():
    v = pd.DataFrame(dict(animal=['M'], results_folder=['r'], cell=[1]))
    y = np.zeros((10, len(vt.T)))
    y[[0,2], 1020:1040] = 5
    y[[1,2], 1120:1140] = -5
    y[:, 400:420] = 2
    # Fixed cuts isolate the counting from the percentile rule.
    cuts = (np.array([1.]), np.array([1.]))
    m = vt.measure(v, [y], cuts)
    assert m.kept_sweeps.iloc[0] == 10 and m.outward.iloc[0] == pytest.approx(2)
    d = vt.summarise(m, [y], cuts)
    assert d.loc['M','null_rate'] == pytest.approx(30)
    # With no retained sweep the input has no measurement.
    assert vt.measure(v, [y], (np.array([9.]), np.array([9.]))).outward.isna().all()


def test_shared_gain_scales_both_parts_of_the_response_together():
    G, _ = toy_generator()
    v = vt.own_map(G).iloc[[0]]
    mean = vt.waveform(G, v)[0]
    y = np.zeros((6, len(vt.T)))
    y[:,vt.WIN] = np.arange(6)[:,None] * mean
    gains = vt.shared_gains(mean, y)
    np.testing.assert_allclose(gains, np.arange(6)/2.5)
    s = vt.shared_sweeps(G, v, np.random.default_rng(42), [gains], noise=False)[0]
    for row in s[:,vt.WIN]:
        assert any(np.allclose(row, mean * g) for g in gains)
    assert np.all(s[:,vt.PRE] == 0)
