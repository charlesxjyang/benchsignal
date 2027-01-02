"""The country outlines behind the maps."""
import numpy as np
import pytest

from paper.analysis.figures import LABEL
from paper.analysis.worldmap import ISO, equal_earth, outlines, unwrap


def test_every_country_with_a_label_has_an_outline_that_contains_it():
    world = dict(outlines())
    for c, (lon, lat, *_) in LABEL.items():
        points = np.vstack(world[ISO[c]])
        assert points[:, 0].min() <= lon <= points[:, 0].max() and points[:, 1].min() <= lat <= points[:, 1].max()


def test_antarctica_is_left_out():
    assert "010" not in dict(outlines())


def test_outlines_that_cross_the_180th_meridian_stay_in_one_piece():
    assert unwrap(np.array([[179, 10], [-179, 11]])).tolist() == [[179, 10], [pytest.approx(181), 11]]
    assert all(np.abs(np.diff(r[:, 0])).max() < 180 for _, rings in outlines() for r in rings)


def test_equal_earth_is_centered_and_symmetric():
    assert equal_earth([[0, 0]])[0].tolist() == [0, 0]
    assert np.allclose(equal_earth([[50, 30]]), -equal_earth([[-50, -30]]))
