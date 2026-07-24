import numpy as np
from gambitt import cards
from gambitt import evaluator as ev
from tests.naive_eval import naive_eval7


def hand(*names):
    return [cards.parse_card(n) for n in names]


def val(*names):
    return ev.eval7(hand(*names))


def test_category_ordering_is_respected():
    straight_flush = val("As", "Ks", "Qs", "Js", "Ts", "2c", "3d")
    quads = val("9s", "9h", "9d", "9c", "As", "Kd", "2c")
    boat = val("9s", "9h", "9d", "Ac", "As", "Kd", "2c")
    flush = val("As", "Js", "9s", "5s", "3s", "Kd", "2c")
    straight = val("9s", "8h", "7d", "6c", "5s", "Kd", "2c")
    trips = val("9s", "9h", "9d", "Ac", "Ks", "Qd", "2c")
    two_pair = val("9s", "9h", "Ad", "Ac", "Ks", "Qd", "2c")
    pair = val("9s", "9h", "Ad", "Kc", "Qs", "Jd", "2c")
    high = val("9s", "7h", "Ad", "Kc", "Qs", "Jd", "2c")
    ordered = [high, pair, two_pair, trips, straight, flush, boat, quads, straight_flush]
    assert ordered == sorted(ordered)
    assert len(set(ordered)) == 9


def test_wheel_is_the_weakest_straight():
    wheel = val("As", "2h", "3d", "4c", "5s", "Kd", "9c")
    six_high = val("2h", "3d", "4c", "5s", "6d", "Kd", "9c")
    assert wheel < six_high


def test_quads_kicker_is_the_highest_remaining_card():
    """Com 7 cartas o kicker não é o próximo item da ordem por contagem."""
    strong = val("9s", "9h", "9d", "9c", "As", "2d", "2h")
    weak = val("9s", "9h", "9d", "9c", "Ks", "2d", "2h")
    assert strong > weak


def test_two_pair_kicker_ignores_the_third_pair():
    """Três pares em 7 cartas: o kicker é a carta solta alta, não o par baixo."""
    strong = val("Ks", "Kh", "Qs", "Qh", "3s", "3h", "Ad")
    weak = val("Ks", "Kh", "Qs", "Qh", "3s", "3h", "4d")
    assert strong > weak


def test_flush_uses_only_the_suited_cards():
    a = val("As", "Qs", "9s", "5s", "3s", "Kd", "Jc")
    b = val("As", "Qs", "9s", "5s", "2s", "Kd", "Jc")
    assert a > b


def test_identical_hands_tie():
    assert val("As", "Ks", "Qd", "Jc", "9h", "3s", "2d") == val(
        "Ah", "Kh", "Qs", "Jd", "9c", "3h", "2c"
    )


def test_matches_naive_evaluator_on_random_hands():
    rng = np.random.default_rng(20260724)
    deck = np.arange(52)
    hands = np.array([rng.choice(deck, size=7, replace=False) for _ in range(1500)])
    fast = ev.eval7_batch(hands)
    for i in range(0, len(hands), 2):
        a, b = hands[i], hands[i + 1]
        na, nb = naive_eval7(list(a)), naive_eval7(list(b))
        # bool(...) evita TypeError do numpy 2.x ao subtrair numpy.bool_:
        # quando o desempate decide a comparação, o rich-compare de listas
        # devolve o numpy.bool_ bruto do elemento divergente (numpy int64
        # vazado de `list(a)`), não um bool nativo do Python.
        expected = bool(na > nb) - bool(na < nb)
        got = bool(fast[i] > fast[i + 1]) - bool(fast[i] < fast[i + 1])
        assert got == expected, f"divergência em {list(a)} vs {list(b)}"
