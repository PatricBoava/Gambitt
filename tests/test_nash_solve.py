import numpy as np
import pytest
from gambitt import cards, icm, nash


def solve(sb, bb, payouts=None, iters=3000):
    s = nash.HuSpot(sb_stack=sb, bb_stack=bb, payouts=payouts or icm.WTA)
    return s, nash.solve_pushfold_hu(s, iterations=iters)


def test_solution_is_a_valid_strategy_pair():
    _, sol = solve(10, 10)
    assert sol.shove.shape == (169,)
    assert sol.call.shape == (169,)
    assert (sol.shove >= 0).all() and (sol.shove <= 1).all()
    assert (sol.call >= 0).all() and (sol.call <= 1).all()
    assert sol.converged


def test_one_big_blind_shoves_everything():
    _, sol = solve(1.0, 20.0)
    assert nash.range_percent(sol.shove) > 0.99


def test_shove_range_shrinks_as_stacks_get_deeper():
    pcts = [nash.range_percent(solve(d, d)[1].shove) for d in (5, 10, 15, 20)]
    assert pcts == sorted(pcts, reverse=True)


def test_aces_always_shove_and_always_call():
    _, sol = solve(10, 10)
    aa = cards.hand_class_index("AA")
    assert sol.shove[aa] > 0.95
    assert sol.call[aa] > 0.95


def test_worst_hand_never_calls_at_ten_blinds():
    _, sol = solve(10, 10)
    assert sol.call[cards.hand_class_index("32o")] < 0.05


def test_ten_blind_equilibrium_matches_published_tables():
    """Âncora externa: tabelas Nash push/fold heads-up a 10bb efetivos, chip-EV.

    As tabelas publicadas colocam o shove do SB perto de 60% dos combos e o
    call do BB perto de 40%. A faixa é larga de propósito — convenções de
    arredondamento variam entre publicações. O que este teste apanha é erro
    estrutural, que produziria 15% ou 95%, não 57% ou 62%.
    """
    _, sol = solve(10, 10, iters=6000)
    assert 0.52 <= nash.range_percent(sol.shove) <= 0.68
    assert 0.33 <= nash.range_percent(sol.call) <= 0.48


def test_payout_structure_does_not_change_the_heads_up_equilibrium():
    """Prova viva: ICM heads-up (2 jogadores) é idêntico a chip-EV.

    Com só 2 jogadores restantes, só existem 2 colocações possíveis, então
    P(1º lugar) é linear na fração de fichas do herói: `frac0 = s0/(s0+s1)`.
    Daí o EV$ de qualquer stack final é

        EV_0 = pay[1] + frac0 * (pay[0] - pay[1])

    — uma transformação AFIM POSITIVA de frac0, qualquer que seja o par de
    prêmios com pay[0] > pay[1]. Best-response é invariante sob
    transformação afim positiva: comparar dois EV$ computados sob o MESMO
    payout equivale a comparar as frações de stack resultantes, com o mesmo
    sinal não importa a inclinação/intercepto do payout. Logo o equilíbrio
    (o range que cada jogador joga) não pode mudar com o formato do prêmio —
    só muda a MAGNITUDE em EV$ (ver
    test_shove_decision_survives_a_payout_ladder_only_ev_magnitude_shrinks
    em test_nash_ev.py, que isola exatamente essa mudança de escala).

    Pressão de ICM real (que aperta ranges) exige 3+ jogadores, onde
    finalizar em cada posição deixa de ser linear em fichas — chega só com
    o trabalho 3-handed de um plano futuro.

    tol=1e-9 aqui não é "convergência apertada": é grande o bastante para
    que NENHUM dos dois runs bata o critério de parada antecipada dentro do
    teto de iterações. O critério de parada é medido em EV$, e a escala de
    EV$ do ladder é (pay[0]-pay[1])=0.3x a do chip-EV — comparar dois runs
    que pararam cedo em iterações DIFERENTES compararia dois pontos
    diferentes da MESMA trajetória (que é idêntica passo a passo), não a
    trajetória em si; isso já foi confirmado gerar divergências de até 0.33
    por classe, um artefato do ponto de parada, não do equilíbrio. Forçar as
    duas rodadas a consumir o mesmo orçamento de iterações elimina esse
    artefato. `atol=1e-6` cobre ruído de ponto flutuante residual (a
    diferença medida é 0.0 bit a bit) sem depender de igualdade exata — não
    fica frágil se o cronograma de iterações for reajustado depois.
    """
    chip_spot = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=icm.WTA)
    ladder_spot = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[0.65, 0.35])
    chip = nash.solve_pushfold_hu(chip_spot, iterations=3000, tol=1e-9)
    ladder = nash.solve_pushfold_hu(ladder_spot, iterations=3000, tol=1e-9)
    assert np.allclose(chip.shove, ladder.shove, atol=1e-6)
    assert np.allclose(chip.call, ladder.call, atol=1e-6)


def test_exploitability_is_small_at_equilibrium():
    _, sol = solve(10, 10, iters=6000)
    assert sol.exploitability < 0.005


def test_reports_non_convergence_instead_of_hiding_it():
    s = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=icm.WTA)
    sol = nash.solve_pushfold_hu(s, iterations=2, tol=1e-12)
    assert sol.converged is False
    assert sol.iterations == 2
