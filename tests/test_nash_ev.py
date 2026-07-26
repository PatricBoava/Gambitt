import numpy as np
import pytest
from gambitt import cards, equity, icm, nash, ranges


def spot(sb=10.0, bb=10.0, payouts=None):
    return nash.HuSpot(sb_stack=sb, bb_stack=bb, payouts=payouts or icm.WTA)


def test_shove_ev_beats_fold_with_aces():
    s = spot()
    call = ranges.parse_range("22+, A2s+, K9s+, A5o+, KTo+")
    ev = nash.shove_ev(s, call)
    assert ev[cards.hand_class_index("AA")] > nash.fold_ev(s)


def test_shove_ev_is_worst_with_the_worst_hand():
    s = spot()
    call = np.ones(169)     # vilão paga com tudo
    ev = nash.shove_ev(s, call)
    assert ev.argmin() == cards.hand_class_index("32o")
    assert ev.argmax() == cards.hand_class_index("AA")


def test_shove_against_a_folding_villain_is_free_money():
    s = spot()
    ev = nash.shove_ev(s, np.zeros(169))
    assert np.allclose(ev, ev[0])                 # a mão não importa se nunca pagam
    assert ev[0] > nash.fold_ev(s)


def test_call_ev_beats_folding_with_aces():
    s = spot()
    shove = np.ones(169)
    ev = nash.call_ev(s, shove)
    assert ev[cards.hand_class_index("AA")] > nash.bb_fold_ev(s)
    assert ev[cards.hand_class_index("32o")] < nash.bb_fold_ev(s)


def test_short_stack_shoves_wider_than_deep_stack():
    """Com 1bb o shove é quase gratuito; com 25bb custa caro."""
    call = ranges.parse_range("22+, A2s+, A2o+, K2s+, K5o+, Q8s+, JTs")
    short = nash.shove_ev(spot(1.5, 25.0), call) - nash.fold_ev(spot(1.5, 25.0))
    deep = nash.shove_ev(spot(25.0, 25.0), call) - nash.fold_ev(spot(25.0, 25.0))
    marginal = cards.hand_class_index("K5o")
    assert short[marginal] > deep[marginal]


def test_shove_decision_survives_a_payout_ladder_only_ev_magnitude_shrinks():
    """ICM heads-up (2 jogadores) não muda a decisão, só a escala do EV$.

    Com 2 jogadores só há 2 colocações, então o EV$ de qualquer stack final
    é `pay[1] + frac0*(pay[0]-pay[1])` — transformação afim POSITIVA da
    fração de fichas do herói. Comparar shove_ev com fold_ev sob o MESMO
    payout é, portanto, invariante ao formato do prêmio: o sinal da margem
    (shove bate fold, ou não) é sempre o mesmo entre chip-EV e qualquer
    ladder de 2 prêmios com pay[0] > pay[1]. O que muda é só a magnitude em
    dólar, escalada exatamente por (pay[0]-pay[1]) — aqui 0.30 (=0.65-0.35)
    contra 1.0 do winner-take-all. Ler essa magnitude menor como "pressão de
    ICM" seria um erro: é reescala, não mudança de decisão (heads-up não tem
    pressão de ICM real — ela exige 3+ jogadores, ver
    test_payout_structure_does_not_change_the_heads_up_equilibrium em
    test_nash_solve.py).
    """
    call = ranges.parse_range("22+, A2s+, ATo+")
    chip_spot = spot(10, 10, icm.WTA)
    ladder_spot = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[0.65, 0.35])
    marginal = cards.hand_class_index("K9o")

    edge_chip = nash.shove_ev(chip_spot, call)[marginal] - nash.fold_ev(chip_spot)
    edge_lad = nash.shove_ev(ladder_spot, call)[marginal] - nash.fold_ev(ladder_spot)

    assert edge_chip > 0 and edge_lad > 0          # a decisão (shove) não muda
    assert edge_lad == pytest.approx(0.30 * edge_chip, rel=1e-6)  # só a escala


def test_rejects_empty_call_range_when_needed():
    s = spot()
    ev = nash.shove_ev(s, np.zeros(169))
    assert np.isfinite(ev).all()      # range vazio significa fold sempre, não erro


def test_call_ev_rejects_empty_shove_range():
    """Diferente de shove_ev com call_range vazio: aqui não há multiplicador
    p_call=0 blindando eq/tie. Um range de shove vazio significa que a
    decisão de pagar nunca surge — deve levantar erro, não devolver um
    "pagar é sempre desastre" plausível porém falso."""
    s = spot()
    with pytest.raises(ValueError):
        nash.call_ev(s, np.zeros(169))


def test_showdown_weights_pins_villain_broadcast_orientation():
    """Teste-pino: existe especificamente para pegar uma transposição de eixo
    em _showdown_weights (peso aplicado ao eixo do vilão, não ao do herói).
    Ranges amplos não distinguem as duas orientações porque toda linha e toda
    coluna têm peso; um range concentrado numa única classe (22) as separa."""
    call = ranges.parse_range("22")
    p_call, eq, tie = nash._showdown_weights(call)
    aa = cards.hand_class_index("AA")
    o32 = cards.hand_class_index("32o")
    pp22 = cards.hand_class_index("22")

    # AA esmaga 22 — sob a transposição, avail[AA, :] seria escalado por
    # weights[AA] == 0, zerando n_called[AA] e derrubando eq[AA] para 0.
    assert eq[aa] == pytest.approx(equity.hand_vs_hand("AA", "22"), abs=0.02)
    assert eq[o32] < 0.5             # 32o está atrás de um par

    # Bloqueador: com 22 na mão do herói sobra só 1 combo de 22 pro vilão
    # (em vez de 6), então p_call[22] < p_call[AA]. Isso pina a correção de
    # bloqueador junto com a orientação.
    assert p_call[pp22] < p_call[aa]


def test_other_stacks_defaults_to_empty_and_preserves_behaviour():
    """Sem terceiros vivos, o resultado é idêntico ao de antes da refatoração."""
    a = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[0.65, 0.35])
    b = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[0.65, 0.35], other_stacks=[])
    assert nash.fold_ev(a) == nash.fold_ev(b)
    assert np.allclose(nash.shove_ev(a, np.ones(169)), nash.shove_ev(b, np.ones(169)))


def test_a_third_live_player_changes_the_dollar_ev():
    """Com um terceiro vivo o ICM deixa de ser afim em fichas, então o EV muda.

    Os dois spots usam a MESMA estrutura de prêmios de dois lugares. Isso é
    deliberado: `icm_ev` trunca `payouts` ao número de jogadores, então um
    ladder de três lugares faria o caso de dois disputar um pool menor, e a
    diferença viria do dinheiro em jogo, não do ICM. Com [0.65, 0.35] o pool é
    1.0 nos dois lados e só a estrutura muda.
    """
    two = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[0.65, 0.35])
    three = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[0.65, 0.35], other_stacks=[10.0])
    assert abs(nash.fold_ev(two) - nash.fold_ev(three)) > 1e-6


def test_icm_bites_again_when_a_third_player_is_alive():
    """O resultado central do spec anterior vale para torneio de dois, não para
    dois numa mão de um torneio de três. Com um terceiro vivo e ladder, o range
    de shove APERTA frente ao chip EV.

    O teste compara o SINAL de (shove_ev - fold_ev), não a magnitude. Comparar
    magnitudes seria artefato de escala: sob WTA o spread do prêmio é 1.0 e sob
    [0.5, 0.3, 0.2] a faixa de EV do herói é 0.3, então qualquer edge encolhe
    por construção. O sinal é invariante a transformação afim positiva — é
    exatamente o que distingue pressão de ICM de mudança de unidade.

    Os parâmetros importam: com stacks curtos e um call range estreito o roubo
    é tão lucrativo que as 169 classes dão shove nas duas estruturas e o teste
    não mede nada. A 15bb contra um call de 19,5% sobra margem de verdade.
    """
    chip = nash.HuSpot(sb_stack=15, bb_stack=15, payouts=icm.WTA, other_stacks=[15.0])
    ladder = nash.HuSpot(sb_stack=15, bb_stack=15, payouts=[0.5, 0.3, 0.2], other_stacks=[15.0])
    call = ranges.parse_range("22+, A2s+, K9s+, QTs+, A7o+, KJo+")

    shove_chip = nash.shove_ev(chip, call) > nash.fold_ev(chip)
    shove_ladder = nash.shove_ev(ladder, call) > nash.fold_ev(ladder)

    # 163 classes contra 65: o efeito é grande demais para ser ruído de fronteira.
    assert shove_ladder.sum() < shove_chip.sum()          # aperta
    assert np.all(shove_chip[shove_ladder])               # e é subconjunto próprio


def test_rejects_invalid_other_stacks():
    for bad in ([0.0], [-5.0], [float("nan")], [float("inf")], ["10"]):
        with pytest.raises(ValueError):
            nash.HuSpot(sb_stack=10, bb_stack=10, payouts=icm.WTA, other_stacks=bad)
