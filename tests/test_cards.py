import pytest
import numpy as np
from gambitt import cards


def test_parse_card_roundtrip_all_52():
    for c in range(52):
        assert cards.parse_card(cards.card_str(c)) == c


def test_parse_card_known_values():
    assert cards.parse_card("2c") == 0
    assert cards.parse_card("As") == 51
    assert cards.card_rank(cards.parse_card("As")) == 12
    assert cards.card_suit(cards.parse_card("As")) == 3


def test_parse_card_rejects_garbage():
    for bad in ["", "A", "Xs", "Ax", "Ass"]:
        with pytest.raises(ValueError):
            cards.parse_card(bad)


def test_hand_class_known_indices():
    assert cards.hand_class_index("AA") == 0
    assert cards.hand_class_index("AKs") == 1
    assert cards.hand_class_index("AKo") == 13
    assert cards.hand_class_index("77") == 98


def test_hand_class_order_insensitive():
    assert cards.hand_class_index("AKs") == cards.hand_class_index("KAs")
    assert cards.hand_class_index("t9O") == cards.hand_class_index("9To")


def test_hand_class_str_roundtrip_all_169():
    for idx in range(169):
        assert cards.hand_class_index(cards.hand_class_str(idx)) == idx


def test_hand_class_rejects_bad_suffix():
    with pytest.raises(ValueError):
        cards.hand_class_index("AAs")      # par não aceita sufixo
    with pytest.raises(ValueError):
        cards.hand_class_index("AK")       # não-par exige sufixo
    with pytest.raises(ValueError):
        cards.hand_class_index("AKx")


def test_expand_class_sizes():
    assert len(cards.expand_class(cards.hand_class_index("AA"))) == 6
    assert len(cards.expand_class(cards.hand_class_index("AKs"))) == 4
    assert len(cards.expand_class(cards.hand_class_index("AKo"))) == 12


def test_expand_class_covers_exactly_1326_combos():
    seen = set()
    for idx in range(169):
        for c1, c2 in cards.expand_class(idx):
            assert c1 != c2
            seen.add(frozenset((c1, c2)))
    assert len(seen) == 1326


def test_combo_class_index_inverts_expand():
    for idx in range(169):
        for c1, c2 in cards.expand_class(idx):
            assert cards.combo_class_index(c1, c2) == idx


# Testes de cobertura: validação de índice de classe (Fix Round 1)

def test_expand_class_rejects_out_of_range():
    """expand_class deve rejeitar índices fora do intervalo 0..168."""
    with pytest.raises(ValueError):
        cards.expand_class(-1)
    with pytest.raises(ValueError):
        cards.expand_class(169)


def test_hand_class_str_rejects_out_of_range():
    """hand_class_str deve rejeitar índices fora do intervalo 0..168."""
    with pytest.raises(ValueError):
        cards.hand_class_str(-1)
    with pytest.raises(ValueError):
        cards.hand_class_str(169)


def test_expand_class_rejects_non_integral():
    """expand_class deve rejeitar tipos não-integrais com ValueError."""
    with pytest.raises(ValueError):
        cards.expand_class("x")
    with pytest.raises(ValueError):
        cards.expand_class(1.5)


def test_hand_class_str_rejects_non_integral():
    """hand_class_str deve rejeitar tipos não-integrais com ValueError."""
    with pytest.raises(ValueError):
        cards.hand_class_str("x")
    with pytest.raises(ValueError):
        cards.hand_class_str(1.5)


def test_expand_class_returns_plain_int_cards():
    """expand_class deve retornar tuplas de int puros, nunca float ou numpy scalars."""
    for idx in (0, 1, 84, 168):  # pares, suited, offsuit
        for c1, c2 in cards.expand_class(idx):
            assert isinstance(c1, int) and not isinstance(c1, bool)
            assert isinstance(c2, int) and not isinstance(c2, bool)


def test_expand_class_accepts_numpy_int64():
    """expand_class deve aceitar np.int64 e comportar-se identicamente ao int puro."""
    idx_plain = 5
    idx_numpy = np.int64(5)
    result_plain = cards.expand_class(idx_plain)
    result_numpy = cards.expand_class(idx_numpy)
    assert result_plain == result_numpy


def test_hand_class_str_accepts_numpy_int64():
    """hand_class_str deve aceitar np.int64 e comportar-se identicamente ao int puro."""
    idx_plain = 5
    idx_numpy = np.int64(5)
    result_plain = cards.hand_class_str(idx_plain)
    result_numpy = cards.hand_class_str(idx_numpy)
    assert result_plain == result_numpy


def test_combo_class_index_rejects_repeated_card():
    """combo_class_index deve rejeitar uma carta repetida com ValueError."""
    with pytest.raises(ValueError):
        cards.combo_class_index(0, 0)
