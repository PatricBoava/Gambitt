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


def test_icm_ladder_lowers_shove_ev_versus_chip_ev():
    """Mesmo spot, payouts com ladder: arriscar passa a custar mais."""
    call = ranges.parse_range("22+, A2s+, ATo+")
    chip = nash.shove_ev(spot(10, 10, icm.WTA), call)
    ladder = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[0.65, 0.35])
    lad = nash.shove_ev(ladder, call)
    marginal = cards.hand_class_index("K9o")
    edge_chip = chip[marginal] - nash.fold_ev(spot(10, 10, icm.WTA))
    edge_lad = lad[marginal] - nash.fold_ev(ladder)
    assert edge_lad < edge_chip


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
