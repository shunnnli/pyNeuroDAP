"""Checks for the unified preprocessing and the kept-sweep rule."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/ep_lhb'))
import unified as un

T = np.round(np.arange(-30, 100.05, .1), 1)


def bump(center, height, width=4.):
    return height * np.exp(-.5 * ((T - center) / width) ** 2)


def test_preprocess_leaves_a_zero_baseline_and_smooths_single_samples():
    y = np.zeros((2, len(T))) + 7.
    y[0, np.searchsorted(T, 10.)] += 100.
    t, out = un.preprocess(dict(time_ms=T, traces=y))
    base = (t >= un.BASELINE_MS[0]) & (t <= un.BASELINE_MS[1])
    np.testing.assert_allclose(np.median(out[:, base], axis=1), 0, atol=1e-12)
    # A one-sample spike of 100 pA is spread over the 1 ms boxcar.
    assert out[0].max() == 10. and abs(out[1]).max() < 1e-9
    assert np.array_equal(un.preprocess(dict(time_ms=T, traces=y), smooth_ms=0)[1][1], np.zeros(len(T)))


def test_kept_discounts_the_tail_of_a_prestimulus_event_but_keeps_a_separate_peak():
    select = (5., 25.)
    response = bump(12, 20)
    tail = 30 * np.exp(-(T + 5) / 40) * (T >= -5)       # starts before the stimulus and decays through it
    quiet = np.zeros(len(T))
    y = np.vstack([response, tail, tail + response, quiet, -response, -tail])
    mask = un.kept(T, y, 10., 10., select)
    assert mask.tolist() == [True, False, True, False, True, False]
    # The plain rule would have kept both tails.
    plain = (un.window_peaks(T, y, select)[0] > 10) | (un.window_peaks(T, y, select)[1] > 10)
    assert plain.tolist() == [True, True, True, False, True, True]


def test_measure_reads_single_samples_in_two_windows():
    mean = bump(3, 8) - bump(20, 5)
    i, e, net = un.measure(T, mean)
    assert np.isclose(i, mean.max()) and np.isclose(e, -mean.min())
    inside = (T >= 5) & (T <= 50)
    assert np.isclose(net, mean[inside].max() + mean[inside].min()) and net < i - e
    # I and E are |maximum| and |minimum|, as in the source peak sign index.
    assert un.measure(T, -np.ones(len(T)) - bump(10, 5))[0] == 1
    y = np.vstack([mean, 3 * mean, 0 * mean])
    np.testing.assert_allclose(un.measure_masks(T, y, [[True, True, False]])[0], [2 * mean.max()])

