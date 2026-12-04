import numpy as np
import pytest
from src.weather import corrupt

clear = dict(alpha=0.0, dropout=0.0, sigma=0.0, scatter=0.0)


def test_maximum_scatter_replaces_in_front_with_bounded_energy():
    p = np.tile([20.0, 0.0, 0.0, 1.0], (400, 1))
    out, source, false = corrupt(p, dict(clear, scatter=1), 1)
    assert false.all() and len(np.unique(source)) == len(source) == len(p)
    assert np.all((0.25 <= out[:, 0]) & (out[:, 0] < 20))
    assert np.all((0.01 <= out[:, 3]) & (out[:, 3] <= 0.12))


def test_radial_noise_statistical_scale():
    p = np.tile([12.0, 16.0, 0.0, 0.5], (12000, 1))
    q, idx, false = corrupt(p, dict(clear, sigma=0.1), 27)
    offset = np.linalg.norm(q[:, :3], axis=1) - 20
    assert abs(offset.mean()) < 0.005 and 0.096 < offset.std() < 0.104
    assert not false.any()
    np.testing.assert_allclose(q[:, 1] / q[:, 0], 4 / 3)


def test_range_and_intensity_change_loss():
    p = np.repeat(
        [[2.0, 0.0, 0.0, 1.0], [55.0, 0.0, 0.0, 1.0], [55.0, 0.0, 0.0, 0.0]],
        3000,
        axis=0,
    )
    _, idx, _ = corrupt(p, dict(clear, dropout=1), 111)
    counts = np.bincount(idx // 3000, minlength=3)
    assert counts[0] > counts[1] > counts[2]


@pytest.mark.parametrize(
    "field,value", [("sigma", -1), ("scatter", 1.1), ("alpha", float("nan"))]
)
def test_invalid_component(field, value):
    with pytest.raises(ValueError):
        corrupt(np.ones((4, 4)), dict(clear, **{field: value}), 0)
