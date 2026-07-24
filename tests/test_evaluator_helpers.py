import numpy as np
from gambitt import evaluator as ev


def mask_of(*ranks):
    m = 0
    for r in ranks:
        m |= 1 << r
    return m


def test_highest_bit():
    m = np.array([mask_of(0), mask_of(0, 5, 12), 0], dtype=np.int64)
    assert list(ev.highest_bit(m)) == [0, 12, -1]


def test_top_k_from_mask():
    m = np.array([mask_of(12, 9, 4, 1, 0)], dtype=np.int64)
    assert list(ev.top_k_from_mask(m, 3)[0]) == [12, 9, 4]


def test_top_k_pads_with_zero_when_short():
    m = np.array([mask_of(7)], dtype=np.int64)
    assert list(ev.top_k_from_mask(m, 3)[0]) == [7, 0, 0]


def test_straight_high_detects_broadway():
    m = np.array([mask_of(8, 9, 10, 11, 12)], dtype=np.int64)
    assert ev.straight_high(m)[0] == 12


def test_straight_high_detects_wheel():
    # A2345 -> rank alto é o 5 (índice 3)
    m = np.array([mask_of(12, 0, 1, 2, 3)], dtype=np.int64)
    assert ev.straight_high(m)[0] == 3


def test_straight_high_prefers_the_highest():
    # 456789 contém 45678 e 56789; vence o 9 (índice 7)
    m = np.array([mask_of(2, 3, 4, 5, 6, 7)], dtype=np.int64)
    assert ev.straight_high(m)[0] == 7


def test_straight_high_absent():
    m = np.array([mask_of(12, 10, 8, 6, 4)], dtype=np.int64)
    assert ev.straight_high(m)[0] == -1


def test_highest_with_count():
    counts = np.zeros((1, 13), dtype=np.int64)
    counts[0, 3] = 2
    counts[0, 9] = 2
    counts[0, 11] = 1
    assert ev.highest_with_count(counts, 2)[0] == 9
    excl = np.array([9], dtype=np.int64)
    assert ev.highest_with_count(counts, 2, exclude=excl)[0] == 3
    assert ev.highest_with_count(counts, 4)[0] == -1
