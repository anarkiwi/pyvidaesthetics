"""Independent response selection examples."""

# pylint: disable=missing-function-docstring
import pytest
from pyvidaesthetics import exploration as ex

ROWS = [[0], [2], [10]]


def test_selection():
    assert ex.farthest_first(ROWS, [[0]], 3).tolist() == [2, 1, 0]
    assert ex.repeat_priority(ROWS).tolist() == [2, 0, 1]
    assert ex.repeat_priority(ROWS, [[0], [9], [9]]).tolist() == [1, 2, 0]
    assert ex.score(ROWS, [[0], [2], [9]], 1, [2]) == {
        "additions": [2],
        "diversity": 9,
        "novelty": 9,
        "coverage_error": 1,
        "repeat_error": 1,
        "identified": 1,
    }


@pytest.mark.parametrize("paired,baseline", [(True, 1), (False, 2)])
def test_revisits(paired, baseline):
    result = ex.repeat_errors(([[4], [0]], [[0], [0]], [[0], [0]], [[0], [0]]), [0], paired=paired)
    assert result == {
        "baseline": baseline,
        "uniform": baseline / 2,
        "selective": 0,
        "all": 0,
        "improved": 1,
        "worsened": 0,
    }


def test_invalid():
    with pytest.raises(ValueError):
        ex.repeat_priority([[0]])
    with pytest.raises(ValueError):
        ex.repeat_priority(ROWS, [[1]])
    with pytest.raises(ValueError):
        ex.farthest_first(ROWS, [[0]], 4)
    with pytest.raises(ValueError):
        ex.score(ROWS, ROWS, 1, [1, 1])
    with pytest.raises(ValueError):
        ex.score(ROWS, ROWS, 0, [1])
