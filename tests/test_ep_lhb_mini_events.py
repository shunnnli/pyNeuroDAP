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


def test_peak_audit_checks_each_possible_start_and_window_blocking():
    from mini_audit import candidate_reason
    a = np.array([0., 3., 8., 2., 4., 1., 2., 0.])
    assert candidate_reason(a, 2, 5, 2, 2, [2]) == ('Selected', 2)
    assert candidate_reason(a, 2, 5, 2, 2, [0]) == ('Earlier window occupied', 1)
    a[5:7] = 5.
    assert candidate_reason(a, 2, 5, 2, 2, [0])[0] == 'Recovery reversed'


def test_depth_inference_counts_mice_and_requires_multiple_depths():
    from mini_depth import cell_depth, depth_tests, METRICS
    sites = pd.DataFrame(dict(animal=['x','x','x','y','y','z'], results_folder='r',
                              cell=[1,1,2,1,2,1], final_depth=[2,2,3,2,4,3]))
    for col in METRICS:
        sites[col] = [1, 3, 4, 0, 8, 20]
    f, t = depth_tests(cell_depth(sites))
    assert set(f.animal) == {'x','y'}
    np.testing.assert_allclose(t.slope, 3)
    np.testing.assert_allclose(t.p, .5)
    with pytest.raises(ValueError):
        cell_depth(sites.assign(final_depth=[2,3,3,2,4,3]))


def test_rank_weights_use_summed_peaks_for_both_parities_and_split_ties():
    from mini_depth import band_weights
    sites = pd.DataFrame(dict(animal='x', results_folder='r', cell=1, spot_idx=range(5),
                              total_peak=[9,9,4,3,1]))
    weights = band_weights(sites)
    for parity in (0, 1):
        np.testing.assert_allclose(weights.query('parity==@parity').strong, [.5,.5,0,0,0])
        np.testing.assert_allclose(weights.query('parity==@parity').weak, [0,0,0,0,1])
    np.testing.assert_allclose(weights.groupby('parity')[['strong','intermediate','weak']].sum(), 1)


def test_histograms_keep_tails_and_balance_cells_and_mice():
    from mini_depth import hist, mean_histograms
    a, b = hist([3.]), hist([80., 110.])
    assert b[-1] == 1.
    records = pd.DataFrame(dict(animal=['x','x','y'], polarity='positive', panel='test',
                                hotspot=[a, a, b], reference=[b, b, b],
                                hotspot_n=[1,1,2], reference_n=2))
    merged = mean_histograms(records)
    np.testing.assert_allclose(merged.overlap, .5)
    np.testing.assert_allclose(merged.hotspot.sum(), 1.)


def test_paired_cdf_uses_unbinned_values_and_one_swap_per_mouse():
    from mini_depth import paired_cdf_test
    # Both values fall in the histogram's overflow bin. Three distinct mice
    # and perfect separation give two equally extreme assignments out of eight.
    frame = pd.DataFrame(dict(animal=['a', 'a', 'b', 'c'],
                              event_values=[np.array([60.])] * 4,
                              base_values=[np.array([55., 55.])] * 4))
    result = paired_cdf_test(frame)
    assert result['mice'] == 3 and result['p'] == .25
    np.testing.assert_allclose(result['statistic'], .5)
    same = paired_cdf_test(frame.assign(event_values=frame.base_values))
    assert same['p'] == 1 and same['statistic'] == 0


def test_uncapped_outward_recovers_large_peak():
    from dataclasses import replace
    cfg = MiniDetectionConfig(ipsc_max_amplitude_pa=60.)
    t = np.arange(1201)/10-20
    y = np.where(t>=12, 85*np.exp(-(t-12)/11), 0)[None,:]
    assert np.isnan(score(y,10000,cfg,'positive',4)).all()
    free = replace(cfg, ipsc_max_amplitude_pa=np.inf)
    np.testing.assert_allclose(score(y,10000,free,'positive',4), [[85,12]])
    assert cfg.ipsc_max_amplitude_pa==60.


def test_outward_band_analysis_uses_all_peaks():
    from mini_ceiling import compare
    rows, sites = [], []
    for animal in ('a','b'):
        key=dict(animal=animal,results_folder='r',cell=1)
        for spot in range(5):
            sites.append(dict(**key,spot_idx=spot,total_peak=spot+1))
            for sweep in range(2):
                rows.append(dict(**key,spot_idx=spot,sweep=sweep,kind='hotspot',
                                 positive=85 if spot==4 else 10))
        for sweep in range(20):
            rows.append(dict(**key,spot_idx=-1,sweep=sweep,kind='baseline',positive=10))
    result=compare(pd.DataFrame(sites),pd.DataFrame(rows)).set_index('band')
    assert len(result)==4
    assert result.loc['strong','tail']==pytest.approx(1.)
    assert result.loc['all','tail']==pytest.approx(.2)
