import numpy as np
import pytest
from gambitt import cards, ranges


def test_parse_single_classes():
    w = ranges.parse_range("AA, AKs")
    assert w[cards.hand_class_index("AA")] == 1.0
    assert w[cards.hand_class_index("AKs")] == 1.0
    assert w.sum() == 2.0


def test_parse_pair_plus():
    w = ranges.parse_range("TT+")
    for c in ["TT", "JJ", "QQ", "KK", "AA"]:
        assert w[cards.hand_class_index(c)] == 1.0
    assert w[cards.hand_class_index("99")] == 0.0
    assert w.sum() == 5.0


def test_parse_suited_plus():
    w = ranges.parse_range("ATs+")
    for c in ["ATs", "AJs", "AQs", "AKs"]:
        assert w[cards.hand_class_index(c)] == 1.0
    assert w[cards.hand_class_index("A9s")] == 0.0
    assert w.sum() == 4.0


def test_parse_dash_range():
    w = ranges.parse_range("JJ-88")
    for c in ["88", "99", "TT", "JJ"]:
        assert w[cards.hand_class_index(c)] == 1.0
    assert w.sum() == 4.0
    w2 = ranges.parse_range("AJs-A8s")
    assert w2.sum() == 4.0
    assert w2[cards.hand_class_index("A9s")] == 1.0


def test_parse_weight():
    w = ranges.parse_range("AKo:0.5")
    assert w[cards.hand_class_index("AKo")] == 0.5


def test_parse_empty_is_all_zeros():
    assert ranges.parse_range("").sum() == 0.0
    assert ranges.parse_range("   ").sum() == 0.0


def test_parse_rejects_bad_input():
    for bad in ["AKs:2.0", "AJs-A8o", "AJs-KTs", "ZZ", "AKs-", "-AKs", "A+", "+", "-", "--", "22-", "A", ":0.5"]:
        with pytest.raises(ValueError):
            ranges.parse_range(bad)


def test_full_range_has_1326_combos():
    w = np.ones(169)
    assert ranges.combo_count(w) == 1326.0


def test_blockers_remove_combos():
    w = ranges.parse_range("AA")
    assert ranges.combo_count(w) == 6.0
    # segurando um ás, sobram 3 combos de AA
    ace = cards.parse_card("As")
    assert ranges.combo_count(w, dead=[ace]) == 3.0


def test_blockers_remove_with_two_hero_cards():
    # full range with two hero cards: 1326 - 101 = 1225
    w = np.ones(169)
    hero1 = cards.parse_card("As")
    hero2 = cards.parse_card("Ks")
    assert ranges.combo_count(w, dead=[hero1, hero2]) == 1225.0


def test_to_combos_respects_weight():
    w = ranges.parse_range("AKs:0.25")
    combos = ranges.to_combos(w)
    assert len(combos) == 4
    assert all(weight == 0.25 for _, weight in combos)


def test_range_str_roundtrip():
    text = "AA, KK, AKs, AKo:0.5"
    w = ranges.parse_range(text)
    assert np.allclose(ranges.parse_range(ranges.range_str(w)), w)


def test_top_percent_bounds():
    ordering = list(range(169))
    assert ranges.combo_count(ranges.top_percent(100.0, ordering)) == 1326.0
    assert ranges.combo_count(ranges.top_percent(0.0, ordering)) == 0.0


def test_top_percent_is_monotonic():
    ordering = list(range(169))
    prev = -1.0
    for pct in [5.0, 10.0, 25.0, 50.0, 80.0]:
        n = ranges.combo_count(ranges.top_percent(pct, ordering))
        assert n > prev
        prev = n
