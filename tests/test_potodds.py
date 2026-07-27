import pytest
from gambitt import potodds


def test_required_equity_is_the_share_of_the_final_pot():
    assert abs(potodds.required_equity(6, 18) - 6 / 24) < 1e-12
    assert abs(potodds.required_equity(10, 10) - 0.5) < 1e-12
    assert abs(potodds.required_equity(1, 99) - 0.01) < 1e-12


def test_call_ev_is_zero_exactly_at_the_required_equity():
    """A fronteira amarra as duas fórmulas. Se `required_equity` e `call_ev`
    divergirem na convenção de pote — o erro clássico é usar o pote FINAL no
    EV — o zero deixa de cair no lugar e este teste acusa."""
    for to_call, pot in ((6, 18), (10, 10), (1, 99), (33, 67), (2.5, 7.5)):
        req = potodds.required_equity(to_call, pot)
        assert abs(potodds.call_ev(req, to_call, pot)) < 1e-9, (to_call, pot)


def test_call_ev_matches_a_hand_computed_case():
    """O esperado é recalculado na asserção, não lembrado. Um rascunho deste
    projeto anunciou +4.6bb para este caso; o valor é +9.31bb."""
    got = potodds.call_ev(0.638119, 6, 18)
    assert abs(got - (0.638119 * 18 - 0.361881 * 6)) < 1e-9
    assert got > 9.0


def test_verdict_flips_on_both_sides_of_the_boundary():
    req = potodds.required_equity(6, 18)
    assert potodds.verdict(req + 0.05, 6, 18).action == "CALL"
    assert potodds.verdict(req - 0.05, 6, 18).action == "FOLD"


def test_verdict_flags_the_indifference_zone():
    req = potodds.required_equity(6, 18)
    assert potodds.verdict(req + 0.001, 6, 18).marginal is True
    assert potodds.verdict(req + 0.4, 6, 18).marginal is False


def test_bigger_bets_demand_more_equity():
    """Monotonicidade: quanto maior a aposta relativa ao pote, mais equity o
    call exige. Passa igual com a fórmula certa e com o pote final trocado, e
    é por isso que não substitui o teste de fronteira."""
    pote = 20
    reqs = [potodds.required_equity(b, pote + b) for b in (2, 5, 10, 20, 40)]
    assert reqs == sorted(reqs)
    assert reqs[0] < 0.1 and reqs[-1] > 0.3


def test_rejects_invalid_amounts():
    for bad in ((0, 18), (-1, 18), (6, -1), (6, 0),
                (float("nan"), 18), (6, float("inf")), (True, 18)):
        with pytest.raises(ValueError):
            potodds.required_equity(*bad)


def test_rejects_invalid_equity():
    for eq in (1.5, -0.1, float("nan"), float("inf"), True, "0.5"):
        with pytest.raises(ValueError):
            potodds.call_ev(eq, 6, 18)
