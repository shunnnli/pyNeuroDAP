"""Notebook D tests on synthetic segments, with no external recordings."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/ep_lhb'))
from mini_windows import filter_windows, score
from mini_comparison import site_checks, paired_test
from pyNeuroDAP.minis import MiniDetectionConfig, bandpass_filter


def test_padded_filter_matches_source_and_does_not_leak_between_windows():
    cfg = MiniDetectionConfig()
    x = np.random.default_rng(12).standard_normal((3,1201))
    result = filter_windows(x,10000,cfg)
    expected = bandpass_filter(x[0],10000,cfg)
    np.testing.assert_allclose(result[0],expected-np.median(expected[:191]))
    x[1:] *= 10000
    np.testing.assert_allclose(filter_windows(x,10000,cfg)[0],result[0])


@pytest.mark.parametrize('polarity,sign', [('negative',-1),('positive',1)])
def test_decay_fits_within_sweep_and_sign_is_preserved(polarity,sign):
    t = np.arange(1201)/10-20
    y = np.where(t>=12, sign*18*np.exp(-(t-12)/11), 0)
    detected = score(np.array([y, y*.05]), 10000, MiniDetectionConfig(), polarity, 4)
    np.testing.assert_allclose(detected[0],[sign*18,12])
    assert np.isnan(detected[1]).all()
    with pytest.raises(ValueError):
        score(y[None,:500], 10000, MiniDetectionConfig(), polarity, 4)


def test_recurrence_conditions_on_observed_event_count():
    x = np.r_[np.arange(1,101), 95, 100, np.nan, 60]
    frame = pd.DataFrame(dict(animal='X', results_folder='Y', cell=1, spot_idx=0,
                              kind=['baseline']*100+['hotspot']*4, negative=-x, positive=x))
    s = site_checks(frame)
    assert (s.detected==3).all() and (s.large==2).all()
    np.testing.assert_allclose(s.null, 3*.1**2*.9+.1**3)
    assert paired_test(pd.Series([1.,1.]),1)['p']==1


def test_equivalence_needs_both_boundaries_and_penalizes_ties():
    from mini_comparison import equivalence
    values = pd.DataFrame({'polarity': ['negative']*12, 'ratio': np.ones(12)})
    assert equivalence(values, (1.25,)).holm.iloc[0] == 2**-12
    for ratio in [.8, 1.25, 2.]:
        assert equivalence(values.assign(ratio=ratio), (1.25,)).holm.iloc[0] == 1.


def test_excess_uses_all_windows_and_preserves_total_difference():
    from mini_comparison import excess_by_size
    x = np.r_[np.arange(1,21), np.repeat(np.nan, 20), 25., 27., 1., np.nan]
    rows = pd.DataFrame(dict(animal='X', results_folder='Y', cell=1,
                             kind=['baseline']*40+['hotspot']*4, negative=-x, positive=x,
                             negative_ms=20., positive_ms=20.))
    g = excess_by_size(rows).query('start==1 and polarity=="positive"')
    np.testing.assert_allclose(g.excess, [12.5, -12.5, -12.5, 37.5])
    np.testing.assert_allclose(g.expected, 6.25)
    assert g.expected.sum() == g.excess.sum()
