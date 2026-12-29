"""Tests for exception handling in the base featurizer classes."""
import numpy as np
import pytest

from deepchem.feat.base_classes import (ComplexFeaturizer,
                                        MaterialCompositionFeaturizer,
                                        MaterialStructureFeaturizer)

BASE_CLASSES = [
    ComplexFeaturizer, MaterialCompositionFeaturizer,
    MaterialStructureFeaturizer
]


def _make_featurizer(base_class, error):
    """Create a featurizer which raises `error` on its second datapoint."""

    class RaisingFeaturizer(base_class):

        def __init__(self):
            self.n_calls = 0

        def _featurize(self, datapoint, **kwargs):
            self.n_calls += 1
            if self.n_calls == 2:
                raise error
            return np.ones(1)

    return RaisingFeaturizer()


def _skip_if_missing_pymatgen(base_class):
    if base_class is not ComplexFeaturizer:
        pytest.importorskip("pymatgen")


@pytest.mark.parametrize("base_class", BASE_CLASSES)
@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_exit_signals_are_not_swallowed(base_class, error):
    """Test that a user can interrupt a running featurization."""
    _skip_if_missing_pymatgen(base_class)
    featurizer = _make_featurizer(base_class, error)
    with pytest.raises(error):
        featurizer.featurize(["C", "N", "O"])
    assert featurizer.n_calls == 2


def test_failed_datapoint_is_still_skipped():
    """Test that an ordinary error only affects its own datapoint."""
    featurizer = _make_featurizer(ComplexFeaturizer, ValueError)
    features = featurizer.featurize(["C", "N", "O"])
    assert featurizer.n_calls == 3
    assert features.shape == (3, 1)
    assert features[1] == 0
