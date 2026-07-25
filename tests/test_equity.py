import numpy as np
import pytest
from gambitt import cards, equity, ranges


def test_matrix_loads_and_is_zero_sum():
    m = equity.matrix()
    assert m.shape == (169, 169)
    assert np.allclose(m + m.T, 1.0, atol=1e-9)


def test_hand_vs_hand_accepts_notation():
    assert equity.hand_vs_hand("AA", "KK") > 0.75
    assert equity.hand_vs_hand("KK", "AA") < 0.25
    assert abs(equity.hand_vs_hand("AA", "AA") - 0.5) < 1e-9


def test_hand_vs_range_against_single_class():
    hand = (cards.parse_card("Ah"), cards.parse_card("Ad"))
    w = ranges.parse_range("KK")
    assert abs(equity.hand_vs_range(hand, w) - equity.hand_vs_hand("AA", "KK")) < 1e-9


def test_hand_vs_range_removes_blockers():
    """Segurando AsKs, o range AA do vilão perde os combos com o ás de espadas."""
    hand = (cards.parse_card("As"), cards.parse_card("Ks"))
    w = ranges.parse_range("AA")
    assert ranges.combo_count(w, dead=hand) == 3.0
    val = equity.hand_vs_range(hand, w)
    assert 0.0 < val < 0.2


def test_hand_vs_range_rejects_empty_range():
    hand = (cards.parse_card("As"), cards.parse_card("Ah"))
    with pytest.raises(ValueError):
        equity.hand_vs_range(hand, ranges.parse_range(""))


def test_hand_vs_range_rejects_range_emptied_by_blockers():
    """AA contra AA: as quatro cartas do herói matam todos os combos restantes."""
    hand = (cards.parse_card("As"), cards.parse_card("Ah"))
    w = np.zeros(169)
    w[cards.hand_class_index("AA")] = 1.0
    dead = [cards.parse_card("Ad"), cards.parse_card("Ac")]
    with pytest.raises(ValueError):
        equity.hand_vs_range(hand, w, dead=dead)


def test_class_ordering_is_a_permutation_led_by_aces():
    order = equity.class_ordering()
    assert sorted(order) == list(range(169))
    assert order[0] == cards.hand_class_index("AA")
    assert order[-1] in (cards.hand_class_index("32o"), cards.hand_class_index("72o"))


def test_availability_matrix_matches_brute_force_on_a_sample():
    A = equity.availability_matrix()
    i = cards.hand_class_index("AKs")
    j = cards.hand_class_index("AA")
    combos_i = cards.expand_class(i)
    total = 0
    for a in combos_i:
        total += sum(1 for b in cards.expand_class(j) if b[0] not in a and b[1] not in a)
    assert abs(A[i, j] - total / len(combos_i)) < 1e-9


def test_availability_of_full_range_is_1225():
    """Fixadas as duas cartas do herói, sobram C(50,2) = 1225 combos."""
    A = equity.availability_matrix()
    assert np.allclose(A.sum(axis=1), 1225.0)
