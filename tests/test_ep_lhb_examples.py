"""Figure data checks for the DMD examples."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ep_lhb"))
import map_examples as maps
import organization as org


def test_examples_follow_absolute_rank_and_stay_in_one_map():
    rows = np.arange(230)
    d = pd.DataFrame(dict(animal="M", results_folder="r", cell=2, search_idx=3, final_depth=5,
                          spot_idx=rows, spot_row=rows//32, spot_col=rows%32,
                          peak_contribution=(-1.)**rows*(1+rows), peak_SI=np.sin(rows)))
    selected = maps.representatives(d.sample(frac=1, random_state=42))
    np.testing.assert_equal(selected.spot_idx.to_numpy()//23, np.arange(10))
    with pytest.raises(ValueError):
        maps.representatives(d.assign(cell=rows%2))


def test_cdf_partitions_use_only_behavior_and_preserve_controls():
    names = list("abcdef")
    d = pd.DataFrame(dict(animal=names+["control"],group=["reward"]*6+["random"]))
    traces = {k: np.r_[np.arange(10)*(-i),np.arange(10)*(i-2)] for i,k in enumerate(names)}
    groups = org.cdf_groups(d, traces).set_index("animal")
    assert groups.loc["control","original_km"] == "random"
    assert groups.loc["control","trajectory"] == "random"
    assert groups.loc["control","raw10_third"] == "random"
    np.testing.assert_allclose(groups.loc[names,"raw10"],np.arange(6)-2)
    assert list(groups.loc[names,"raw10_third"]) == ["down"]*2+["stable"]*2+["up"]*2


def test_cdf_permutations_keep_mice_together_with_ties_and_unequal_map_sizes():
    # Each task has a distinct value shared by two mice.
    rows = [(task, mouse, k, 1.) for k, task in enumerate(['random', 'reward', 'punish'])
            for mouse in [2*k, 2*k+1] for _ in range(1+mouse)]
    d = pd.DataFrame(rows, columns=['group', 'animal', 'peak_contribution', 'weight'])
    result = org._cdf_permutation(d, ['random', 'reward', 'punish'])
    assert result['allocations'] == 90
    assert result['p'] == pytest.approx(6/90)
    result = org._cdf_permutation(d, ['random', 'reward'])
    assert result['allocations'] == 6
    assert result['p'] == pytest.approx(2/6)
    d['peak_contribution'] = 0
    assert org._cdf_permutation(d, ['random', 'reward', 'punish'])['p'] == 1


def test_task_distances_and_tail_permutations():
    from itertools import combinations
    from scipy.stats import wasserstein_distance
    import task_tails as tt

    rows = [(group, group+str(i), x) for group, offset in zip(
        ['random', 'reward', 'punish'], [0, .1, -.1])
        for i in range(5) for x in [offset]*i + [-.05,.05]]
    d = pd.DataFrame(rows, columns=['group','animal','peak_contribution'])
    result, nulls = tt.compare(d, draws=99, include_mice=True)
    assert len(result) == 18
    assert result.p.between(0, 1).all() and (result.holm >= result.p).all()
    for left,right in tt.PAIRS:
        pair = d[d.group.isin([left,right])]
        values = pair.peak_contribution
        def stats(mask):
            x, y = values[mask], values[~mask]
            return [wasserstein_distance(x,y), 100*((x<-.05).mean()-(y<-.05).mean()),
                    100*((x>.05).mean()-(y>.05).mean())]
        reference = np.array([stats(pair.animal.isin(ids))
                              for ids in combinations(pair.animal.unique(),5)])
        for j,metric in enumerate(tt.METRICS):
            observed = stats(pair.group.eq(left))[j]
            actual = result.query('first == @left and second == @right and metric == @metric')
            np.testing.assert_allclose(actual.observed, observed)
            np.testing.assert_allclose(sorted(nulls[left,right,metric,'Mice']),
                                       sorted(reference[:,j]), atol=1e-12)
            assert len(nulls[left,right,metric,'Hotspots']) == 99

    sites_only, draws = tt.compare(d, draws=99, tails=False)
    assert len(sites_only) == 3 and set(sites_only.shuffle) == {'Hotspots'}
    for key, values in draws.items():
        np.testing.assert_array_equal(values, nulls[key])
