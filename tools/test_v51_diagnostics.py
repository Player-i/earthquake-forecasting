import numpy as np
from tools.check_v51_grid import count_on_grid
from tools.check_v51_locations import jitter


def test_coordinates_do_not_move_when_future_repeats_are_appended():
    initial = np.array([[-122., 32.], [-114., 37.], [-117.1, 34.1]])
    full = np.vstack([initial, initial, [-125., 33.]])
    moved = jitter(full)
    np.testing.assert_array_equal(moved[:len(initial)], jitter(initial))
    np.testing.assert_array_equal(moved[-1], full[-1])
    assert ((moved[:-1] >= [-122., 32.]) & (moved[:-1] <= [-114., 37.])).all()
    assert count_on_grid(initial[:, 1], initial[:, 0]) == 3
    assert count_on_grid(moved[:-1, 1], moved[:-1, 0]) == 0
    assert not np.array_equal(moved[0], moved[3])
