import numpy as np
import pytest

from phantom.analytics.fdr import benjamini_hochberg, bh_adjusted_p_values


def test_bh_step_up_procedure():
    p = np.array([0.001, 0.01, 0.04, 0.20, 0.80])
    selected = benjamini_hochberg(p, q=0.05)
    np.testing.assert_array_equal(selected, [True, True, False, False, False])


def test_bh_adjusted_p_values_are_monotone_in_sorted_order():
    p = np.array([0.04, 0.001, 0.20, 0.01])
    qvals = bh_adjusted_p_values(p)
    order = np.argsort(p)
    assert np.all(np.diff(qvals[order]) >= -1e-12)
    assert np.all((qvals >= 0) & (qvals <= 1))


def test_bh_rejects_invalid_p_values():
    with pytest.raises(ValueError):
        benjamini_hochberg([0.1, 1.2])
