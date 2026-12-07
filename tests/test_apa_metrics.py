import numpy as np
import pytest
from scipy.stats import pearsonr

from neurobranch.apa.metrics import trial_hierarchical_pearson


def test_hierarchical_pearson_weights_sessions_equally_with_ragged_trials():
    y = np.arange(5, dtype=float)[:, None]
    mixed = np.array([3, 0, 4, 2, 1], dtype=float)[:, None]
    mask = np.array([True, True, False, True, False])[:, None]
    ref = pearsonr(y[mask], mixed[mask]).statistic
    result = trial_hierarchical_pearson([
        [(y, y, None), (mixed, y, mask), (np.full_like(y, .1), y, None)],
        [(-y[:3], y[:3], None)],
        [(y, y, np.zeros_like(y, dtype=bool))],
    ])
    assert result["pearson"] == pytest.approx(((1 + ref) / 2 - 1) / 2)
    assert result["per_session"][2] is None
    assert result["neurons_defined"] == result["trials_defined"] == 3
    assert result["sessions_defined"] == 2


def test_hierarchical_pearson_rejects_nonfinite_unmasked_values():
    target = np.arange(3, dtype=float)[:, None]
    predicted = target.copy()
    predicted[1] = np.nan
    mask = np.array([[True], [False], [True]])
    assert trial_hierarchical_pearson([[(predicted, target, mask)]])["pearson"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="nonfinite"):
        trial_hierarchical_pearson([[(predicted, target, None)]])
