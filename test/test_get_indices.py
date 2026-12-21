import numpy as np
import pytest

from otkerneldesign.GreedySupportPoints import GreedySupportPoints
from otkerneldesign.KernelHerding import KernelHerding


def _make(cls, candidates):
    obj = cls.__new__(cls)
    obj._candidate_set = np.asarray(candidates)
    return obj


@pytest.fixture(params=[GreedySupportPoints, KernelHerding])
def cls(request):
    return request.param


@pytest.fixture
def candidates():
    return np.random.default_rng(0).uniform(size=(200, 2))


def test_exact_subset_returns_its_indices(cls, candidates):
    obj = _make(cls, candidates)
    assert obj.get_indices(candidates[[3, 10, 42]].tolist()) == [3, 10, 42]


def test_point_perturbed_within_tolerance_is_matched(cls, candidates):
    obj = _make(cls, candidates)
    perturbed = candidates[[3, 10]] * (1.0 + 1.0e-15)
    assert obj.get_indices(perturbed.tolist()) == [3, 10]


def test_point_outside_tolerance_is_rejected(cls, candidates):
    obj = _make(cls, candidates)
    with pytest.raises(ValueError, match="not in the candidate set"):
        obj.get_indices((candidates[[3]] + 1.0e-6).tolist())


def test_duplicate_candidates_are_reported(cls, candidates):
    obj = _make(cls, np.vstack([candidates, candidates[[5]]]))
    with pytest.raises(ValueError, match="duplicates"):
        obj.get_indices(candidates[[5]].tolist())


def test_non_two_dimensional_sample_is_rejected(cls, candidates):
    obj = _make(cls, candidates)
    with pytest.raises(ValueError, match="Not a sample"):
        obj.get_indices([0.1, 0.2])
