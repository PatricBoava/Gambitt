import pytest
from gambitt import sidepot


def test_layers_splits_uneven_all_ins():
    # BTN 20, SB 8, BB 15 — o caso canônico do spec
    ls = sidepot.layers([20.0, 8.0, 15.0])
    assert ls == [
        (24.0, (0, 1, 2)),   # 8 x 3, todos disputam
        (14.0, (0, 2)),      # 7 x 2, BTN e BB
        (5.0, (0,)),         # 5 x 1, devolvido ao BTN
    ]


def test_layers_conserve_the_whole_pot():
    for commits in ([20.0, 8.0, 15.0], [10.0, 10.0, 10.0], [1.0, 5.0, 3.0], [7.0, 7.0, 2.0]):
        assert abs(sum(p for p, _ in sidepot.layers(commits)) - sum(commits)) < 1e-9


def test_equal_stacks_make_one_layer():
    assert sidepot.layers([10.0, 10.0, 10.0]) == [(30.0, (0, 1, 2))]


def test_folded_players_contribute_without_being_eligible():
    # BTN dá shove 20, SB folda tendo postado 0.5, BB folda tendo postado 1
    ls = sidepot.layers([20.0, 0.5, 1.0], folded=[1, 2])
    assert all(el == (0,) for _, el in ls)
    assert abs(sum(p for p, _ in ls) - 21.5) < 1e-9


def test_zero_commit_players_are_absent_from_layers():
    ls = sidepot.layers([10.0, 0.0, 10.0])
    for _, eligible in ls:
        assert 1 not in eligible


def test_distribute_gives_whole_pot_to_the_best_hand():
    payouts = sidepot.distribute([10.0, 10.0, 10.0], [1, 3, 2])
    assert payouts == [0.0, 30.0, 0.0]


def test_short_all_in_wins_main_pot_and_runner_up_takes_the_side():
    # SB (curto, 8) tem a melhor mão; BB (15) é o segundo; BTN (20) o pior
    payouts = sidepot.distribute([20.0, 8.0, 15.0], [1, 3, 2])
    assert payouts == [5.0, 24.0, 14.0]
    assert abs(sum(payouts) - 43.0) < 1e-9


def test_ties_split_each_layer_independently():
    # BTN e BB empatam; SB curto perde
    payouts = sidepot.distribute([20.0, 8.0, 15.0], [2, 1, 2])
    assert abs(payouts[1]) < 1e-9
    assert abs(payouts[0] + payouts[2] - 43.0) < 1e-9
    assert abs(payouts[0] - (12.0 + 7.0 + 5.0)) < 1e-9   # metade de 24, metade de 14, e os 5 de volta
    assert abs(payouts[2] - (12.0 + 7.0)) < 1e-9


def test_folded_player_never_receives_anything():
    payouts = sidepot.distribute([20.0, 0.5, 1.0], [5, None, None])
    assert payouts == [21.5, 0.0, 0.0]


def test_distribute_conserves_the_pot_on_every_ranking():
    commits = [20.0, 8.0, 15.0]
    for ranks in ([1, 2, 3], [3, 2, 1], [2, 2, 2], [1, 3, 3], [3, 1, 1]):
        assert abs(sum(sidepot.distribute(commits, ranks)) - sum(commits)) < 1e-9


def test_rejects_invalid_input():
    with pytest.raises(ValueError):
        sidepot.distribute([10.0, -1.0], [1, 2])
    with pytest.raises(ValueError):
        sidepot.distribute([10.0, 10.0], [1])
    with pytest.raises(ValueError):
        sidepot.distribute([10.0, 10.0], [None, None])   # ninguém disputa
    with pytest.raises(ValueError):
        sidepot.layers([10.0, 10.0], folded=[5])          # assento inexistente
    with pytest.raises(ValueError):
        sidepot.layers([10.0, 10.0], folded=[-1])         # negativo nunca aliasa


def test_layer_of_dead_money_only_fails_loudly():
    # Commits/ranks inconsistentes: quem foldou é quem mais comprometeu, o que
    # não sai de uma sequência legal de apostas. A camada de 7bb acima do maior
    # commit vivo não tem dono, e inventar uma devolução daria número errado.
    with pytest.raises(ValueError, match="sem jogador elegível"):
        sidepot.distribute([10.0, 3.0, 3.0], [None, 5, 3])


def test_order_code_rejects_malformed_input():
    with pytest.raises(ValueError):
        sidepot.order_code((0, 1), 3)          # order menor que k
    with pytest.raises(ValueError):
        sidepot.order_code((0, 1, 2, 0), 3)    # order maior que k
    with pytest.raises(ValueError):
        sidepot.order_code((0, 3, 1), 3)       # dígito fora de [0, k)
    with pytest.raises(ValueError):
        sidepot.decode_order(27, 3)            # código == k**k, fora de faixa
    with pytest.raises(ValueError):
        sidepot.decode_order(-1, 3)
    with pytest.raises(ValueError):
        # 1.5 satisfaz `0 <= o < k`; sem checagem de tipo o int() truncava para
        # 1 em silêncio e devolvia código válido para um padrão inexistente
        sidepot.order_code((1.5, 0, 0), 3)


def test_accepts_numpy_integer_seats():
    """`icm` e `equity3` já aceitam escalar numpy; assentos circulam entre os
    três módulos e uma convenção divergente aqui viraria erro espúrio."""
    import numpy as np
    assert sidepot.layers([10.0, 10.0, 10.0], folded=[np.int64(1)]) == [(30.0, (0, 2))]
    assert sidepot.order_code((np.int64(0), np.int64(1)), 2) == 2


def test_order_code_round_trips():
    for k in (2, 3):
        seen = set()
        for order in _all_orders(k):
            code = sidepot.order_code(order, k)
            assert sidepot.decode_order(code, k) == tuple(order)
            seen.add(code)
        assert len(seen) == len(list(_all_orders(k)))   # códigos distintos


def _all_orders(k):
    """Todos os padrões de ranking de k jogadores, incluindo empates."""
    from itertools import product
    out = []
    for strengths in product(range(k), repeat=k):
        order = tuple(sum(1 for o in strengths if o > s) for s in strengths)
        if order not in out:
            out.append(order)
    return out


def test_order_code_fits_the_declared_space():
    for k in (2, 3):
        for order in _all_orders(k):
            assert 0 <= sidepot.order_code(order, k) < k ** k
