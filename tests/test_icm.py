import pytest
from gambitt import icm


def test_ev_sums_to_the_prize_pool():
    ev = icm.icm_ev([5000, 3000, 2000], [50, 30, 20])
    assert abs(sum(ev) - 100.0) < 1e-9


def test_equal_stacks_get_equal_share():
    ev = icm.icm_ev([1000, 1000, 1000], [50, 30, 20])
    assert all(abs(x - 100 / 3) < 1e-9 for x in ev)


def test_chip_leader_has_the_largest_ev():
    ev = icm.icm_ev([7000, 2000, 1000], [50, 30, 20])
    assert ev[0] > ev[1] > ev[2]


def test_ev_is_concave_in_stack():
    """Dobrar o stack nunca dobra o EV$ — é essa curvatura que gera o ICM."""
    base = icm.icm_ev([1000, 1000, 1000], [50, 30, 20])[0]
    doubled = icm.icm_ev([2000, 1000, 1000], [50, 30, 20])[0]
    assert doubled < 2 * base


def test_winner_take_all_is_proportional_to_stack():
    ev = icm.icm_ev([5000, 3000, 2000], icm.WTA)
    assert abs(ev[0] - 0.5) < 1e-9
    assert abs(ev[1] - 0.3) < 1e-9
    assert abs(ev[2] - 0.2) < 1e-9


def test_busted_player_takes_the_last_prize():
    ev = icm.icm_ev([6000, 4000, 0], [50, 30, 20])
    assert abs(ev[2] - 20.0) < 1e-9
    assert abs(sum(ev) - 100.0) < 1e-9


def test_bubble_factor_is_one_under_winner_take_all():
    """Sob WTA não há prêmio de sobrevivência: EV$ é linear em fichas."""
    bf = icm.bubble_factor([5000, 3000, 2000], icm.WTA, hero=0, villain=1)
    assert abs(bf - 1.0) < 1e-9


def test_bubble_factor_exceeds_one_with_ladder_payouts():
    bf = icm.bubble_factor([3000, 3000, 3000], [50, 30, 20], hero=0, villain=1)
    assert bf > 1.0


def test_bubble_factor_is_higher_for_the_bigger_stack():
    """Quem tem mais a perder no ladder paga mais caro por arriscar."""
    stacks = [8000, 8000, 500]
    big = icm.bubble_factor(stacks, [50, 30, 20], hero=0, villain=1)
    short = icm.bubble_factor([500, 8000, 8000], [50, 30, 20], hero=0, villain=1)
    assert big > short


def test_rejects_invalid_input():
    with pytest.raises(ValueError):
        icm.icm_ev([], [50, 30, 20])
    with pytest.raises(ValueError):
        icm.icm_ev([0, 0, 0], [50, 30, 20])
    with pytest.raises(ValueError):
        icm.icm_ev([-100, 1000], [50, 30])
