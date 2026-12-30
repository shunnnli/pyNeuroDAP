"""Checks for the all-repeat and success-conditioned Figure 5 readouts."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/ep_lhb'))
from sweep_ranking import collect


def test_ranking_alone_keeps_net_normalization_and_uses_scored_signs():
    rows, dec = [], []
    rank = np.arange(1.,11.)[None,:]
    q = np.array([[1.,2.,3.,4.,5.,6.,7.,8.,-9.,10.]])
    si = np.array([[0.,0.,0.,0.,0.,0.,0.,0.,-.3,.5]])
    collect(rows, dec, 'test', 'mouse', 1, rank, q, si)
    np.testing.assert_allclose(dec[0][3:], q[0]/55)
    np.testing.assert_allclose(rows[0][4:],[1/55,50,.4,.1])
    collect(rows, dec, 'test', 'mouse', 1, rank[:,::-1], q, si)
    np.testing.assert_allclose(rows[3][4:],[3/55,100,0,0])


def test_small_map_is_missing_for_spread_only():
    rows, dec = [], []
    x = np.array([[1.,2.,3.,4.]])
    collect(rows, dec, 'test', 'mouse', 1, x, x, x/4)
    assert len(rows)==3 and all(np.isnan(r[6]) for r in rows)
    np.testing.assert_allclose(sum(dec[0][3:]),1.)


def test_audit_cutoffs_follow_the_chosen_rule():
    import sweep_audit as audit

    v = np.r_[np.arange(100.), 1000.]
    np.testing.assert_allclose(audit._cutoffs(v, [95., 99.], "percentile").ravel(), np.percentile(v, [95, 99]))
    sd = audit._cutoffs(v, np.array([0., 2.]), "sd").ravel()
    assert sd[0] == np.median(v) and sd[1] == pytest.approx(np.median(v) + 2 * audit.sw.robust_sd(v))
    assert audit._tag("sd") == "" and audit._tag("percentile") == "_percentile"
    with pytest.raises(ValueError):
        audit._tag("mad")
    with pytest.raises(ValueError):
        audit.audit(100, method="percentile")
