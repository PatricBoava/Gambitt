"""Valor do sub-jogo SB x BB que segue o fold do BTN.

Foldar não é um nó terminal. O BTN sai da mão, mas SB e BB continuam, e o
desfecho desloca os stacks dos dois — o que muda o EV$ do BTN, porque o ICM
dele depende dos stacks alheios. Tratar o fold como terminal produz um valor de
fold errado e, por consequência, um range de shove errado.

São só três desfechos e nenhum exige Monte Carlo novo: o SB folda; o SB dá shove
e o BB folda; o SB dá shove e o BB paga. Só o último tem showdown, e as
probabilidades por classe saem de nash._showdown_weights, já validada contra
enumeração exata.
"""

import numbers

import numpy as np

from . import cards, icm, nash, ranges

_COMBOS = np.array([len(cards.expand_class(i)) for i in range(169)], dtype=float)


def showdown_split(range_a, range_b):
    """P(A vence), P(empate), P(B vence) agregado sobre os dois ranges.

    Serve quem não está na mão: um espectador não precisa do resultado por
    classe, só da distribuição de desfechos entre os dois que foram ao
    showdown. O peso conjunto usa `p_call` POR CLASSE de A, que já vem
    corrigido por bloqueador — a frequência incondicional do range de B
    superestimaria os confrontos em que os dois querem as mesmas cartas.

    Devolve (0, 0, 0) quando o showdown não pode acontecer.
    """
    p_call, eq, tie = nash._showdown_weights(np.asarray(range_b, dtype=float))
    w = np.asarray(range_a, dtype=float) * _COMBOS / ranges.TOTAL_COMBOS
    joint = w * p_call
    z = float(joint.sum())
    if z <= 0.0:
        return 0.0, 0.0, 0.0
    vence = float((joint * (eq - tie / 2.0)).sum() / z)
    empata = float((joint * tie).sum() / z)
    return vence, empata, 1.0 - vence - empata


def subgame_values(spot, sb_shove, bb_call, hero_seat):
    """EV$ de `hero_seat` no sub-jogo que segue o fold do BTN."""
    if isinstance(hero_seat, bool) or not isinstance(hero_seat, numbers.Integral):
        raise ValueError(f"hero_seat inválido (esperado int): {hero_seat!r}")
    hero_seat = int(hero_seat)
    if not 0 <= hero_seat < 3:
        raise ValueError(f"hero_seat fora de faixa: {hero_seat} (esperado 0, 1 ou 2)")

    btn, sb, bb = spot.stacks
    sb_b, bb_b = spot.sb_blind, spot.bb_blind
    eff = min(sb, bb)

    def ev(sb_after, bb_after):
        # tiebreak = stacks pré-mão: se SB e BB zerarem juntos (blind exato),
        # quem tinha mais fichas fica na frente, em vez de dividir igualmente.
        return icm.icm_ev([btn, max(0.0, sb_after), max(0.0, bb_after)],
                          spot.payouts, tiebreak=[btn, sb, bb])[hero_seat]

    v_sb_folda = ev(sb - sb_b, bb + sb_b)          # SB desiste: perde o small blind
    v_uncalled = ev(sb + bb_b, bb - bb_b)          # BB desiste: SB leva o big blind
    v_sb_vence = ev(sb + eff, bb - eff)
    v_sb_perde = ev(sb - eff, bb + eff)
    v_empate = ev(sb, bb)

    # p_call é POR CLASSE do SB e já vem corrigido por bloqueador: com o SB
    # segurando AA sobra 1 combo de AA para o BB em 1225, não os 6 em 1326 que a
    # frequência incondicional do range daria — 5,5x de diferença.
    p_call, eq, tie = nash._showdown_weights(np.asarray(bb_call, dtype=float))
    win = eq - tie / 2.0
    lose = 1.0 - eq - tie / 2.0

    # A decomposição win/tie/lose NÃO pode colapsar em eq/(1-eq) aqui. Em
    # heads-up ela é um no-op porque o ICM é afim em fichas e o pote dividido cai
    # no ponto médio; com o BTN vivo o ICM é côncavo e o empate vale bem menos
    # que esse ponto médio. Com SB e BB ambos em AA (empate ~95%) o colapso erra
    # o valor de fold do BTN em cerca de 10%. Ver o comentário em nash.shove_ev.
    showdown = win * v_sb_vence + tie * v_empate + lose * v_sb_perde
    por_classe = (1.0 - p_call) * v_uncalled + p_call * showdown

    w = np.asarray(sb_shove, dtype=float) * _COMBOS / ranges.TOTAL_COMBOS
    f_shove = float(w.sum())
    return (1.0 - f_shove) * v_sb_folda + float((w * por_classe).sum())
