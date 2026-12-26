"""Cross-fitting invariants for notebook C, using synthetic sweeps only."""
import sys
from pathlib import Path
from math import comb

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/ep_lhb'))
import release_bands as rb


@pytest.mark.parametrize('n', [2, 3, 6, 9, 10])
def test_partitions_balance_and_reverse(n):
    splits = list(rb.partitions(n))
    assert len(splits) == comb(n, n//2) * (1 + n % 2)
    assert len({tuple(a) for a, _ in splits}) == len(splits)
    for i, (rank, score) in enumerate(splits):
        np.testing.assert_array_equal(rank, ~score)
        np.testing.assert_array_equal(rank, splits[i ^ 1][1])
        assert abs(rank.sum() - score.sum()) <= 1


def test_absolute_strength_and_fractional_boundaries():
    w = rb.weights([-8, 3, 1, -2])
    np.testing.assert_allclose(w, [[1, 0, 0, 0], [0, .5, 0, .5], [0, 0, 1, 0]])
    for n in [4, 5, 7, 10, 230]:
        q = np.arange(1., n+1)
        np.testing.assert_allclose(rb.weights(q).sum(axis=1), 1.)
        np.testing.assert_allclose(rb.weights(-q), rb.weights(q))


def test_ranking_sweeps_cannot_change_held_out_detector():
    test = np.array([False, True]*3)
    peaks = np.zeros((4, 3, 6))
    peaks[0, 0, test] = [4., 6., 8.]
    peaks[1, 1, test] = [5., 0., 0.]
    scores = rb.held_out(peaks, test)
    # Training sweeps include the no-stimulus windows. Changing them must have no effect.
    peaks[:, :, ~test] = 100.
    np.testing.assert_allclose(scores, rb.held_out(peaks, test))
    np.testing.assert_allclose(scores[:, :2], [[1, 0], [0, 1/3], [0, 0]])
    assert scores[0, 2] == 6.
    assert np.isnan(scores[1, 3])


def test_omissions_retain_unplotted_ranks_and_pair_by_mouse():
    rates = np.array([.2, .1, 0., .3, .5])
    data = pd.DataFrame({'animal': 'X', 'slope': .1, 'band': ['all', *rb.BANDS],
                         'out_evoked': [rates.mean(), rates[4], rates[2], rates[0]]})
    row = rb.rate_comparisons(data).iloc[0]
    assert row['strong − weak'] == pytest.approx(.3)
    assert row['omit strong'] == pytest.approx(rates[:-1].mean())
    assert row['omit intermediate'] == pytest.approx(np.delete(rates, 2).mean())
    assert row['omit weak'] == pytest.approx(rates[1:].mean())
