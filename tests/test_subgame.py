import numpy as np
import pytest
from gambitt import cards, icm, nash, ranges, spot3, subgame


def spot(btn=10.0, sb=10.0, bb=10.0, payouts=None):
    return spot3.ThreeSpot(btn_stack=btn, sb_stack=sb, bb_stack=bb,
                           payouts=payouts or [0.5, 0.3, 0.2])


def only(name):
    r = np.zeros(169)
    r[cards.hand_class_index(name)] = 1.0
    return r


def test_the_three_seats_split_the_whole_prize_pool():
    s = spot()
    shove = ranges.parse_range("22+, A2s+, ATo+")
    call = ranges.parse_range("55+, ATs+, AQo+")
    total = sum(subgame.subgame_values(s, shove, call, seat) for seat in (0, 1, 2))
    assert abs(total - sum(s.payouts)) < 1e-9


def test_button_is_not_indifferent_to_the_subgame():
    """O ponto do módulo: o BTN não joga, mas o resultado muda o EV$ dele."""
    s = spot(btn=10.0, sb=10.0, bb=10.0)
    tight = ranges.parse_range("QQ+")
    loose = np.ones(169)
    call = ranges.parse_range("77+")
    assert abs(subgame.subgame_values(s, tight, call, spot3.BTN)
               - subgame.subgame_values(s, loose, call, spot3.BTN)) > 1e-6


def test_button_prefers_the_others_to_clash():
    """Com um ladder, o BTN ganha valor quando os outros dois se eliminam."""
    s = spot(btn=10.0, sb=10.0, bb=10.0, payouts=[0.5, 0.3, 0.2])
    never = np.zeros(169)
    always = np.ones(169)
    calmo = subgame.subgame_values(s, never, always, spot3.BTN)
    guerra = subgame.subgame_values(s, always, always, spot3.BTN)
    assert guerra > calmo


def test_a_folding_small_blind_just_loses_the_blind():
    s = spot(payouts=icm.WTA)
    never = np.zeros(169)
    call = ranges.parse_range("22+")
    got = subgame.subgame_values(s, never, call, spot3.SB)
    esperado = icm.icm_ev([10.0, 10.0 - s.sb_blind, 10.0 + s.sb_blind],
                          s.payouts)[spot3.SB]
    assert abs(got - esperado) < 1e-9


def test_tie_is_not_the_midpoint_of_win_and_lose():
    """Com três vivos o ICM é côncavo, então um pote dividido vale ESTRITAMENTE
    menos para o BTN que a média de vencer e perder.

    É a razão de a decomposição win/tie/lose existir. Em heads-up ela é um no-op
    — o comentário em nash.shove_ev avisa disso e manda não simplificar. Este é
    o teste que torna o aviso verificável.
    """
    s = spot(payouts=[0.5, 0.3, 0.2])
    btn, sb, bb = s.stacks
    eff = min(sb, bb)
    p = s.payouts
    v_empate = icm.icm_ev([btn, sb, bb], p)[spot3.BTN]
    v_vence = icm.icm_ev([btn, sb + eff, bb - eff], p)[spot3.BTN]
    v_perde = icm.icm_ev([btn, sb - eff, bb + eff], p)[spot3.BTN]
    assert v_empate < (v_vence + v_perde) / 2.0 - 0.02


def test_all_in_aces_versus_aces_is_dominated_by_the_tie():
    """Âncora calculada à mão sobre o caso extremo: SB e BB ambos só com AA.

    Empatam quase sempre, então o valor de fold do BTN tem de ficar perto do
    EV\\$ de mesa parada — não perto do ponto médio de vencer e perder, que é
    onde a versão colapsada (eq / 1-eq, sem termo de empate) cairia. A diferença
    entre os dois é de cerca de 10%, larga demais para ser tolerância.

    O mesmo caso apanha o segundo defeito: a frequência de call tem de vir
    corrigida por bloqueador. Com o SB em AA sobra 1 combo de AA para o BB em
    1225, e não os 6 em 1326 do range — 5,5x de diferença.
    """
    s = spot(payouts=[0.5, 0.3, 0.2])
    aa = only("AA")
    got = subgame.subgame_values(s, aa, aa, spot3.BTN)

    p_call, eq, tie = nash._showdown_weights(aa)
    i = cards.hand_class_index("AA")
    assert tie[i] > 0.9, "AA x AA tem de empatar quase sempre"
    # p_call por classe usa os combos que sobram, não a frequência do range
    assert abs(p_call[i] - 1.0 / 1225.0) < 1e-9
    assert abs(6.0 / 1326.0 - p_call[i]) > 3e-3        # a versão errada erraria aqui

    btn, sb, bb = s.stacks
    eff = min(sb, bb)
    p = s.payouts
    ev_uncalled = icm.icm_ev([btn, sb + s.bb_blind, bb - s.bb_blind], p)[spot3.BTN]
    ev_empate = icm.icm_ev([btn, sb, bb], p)[spot3.BTN]
    ev_vence = icm.icm_ev([btn, sb + eff, bb - eff], p)[spot3.BTN]
    ev_perde = icm.icm_ev([btn, sb - eff, bb + eff], p)[spot3.BTN]
    ev_sb_folda = icm.icm_ev([btn, sb - s.sb_blind, bb + s.sb_blind], p)[spot3.BTN]

    f_shove = 6.0 / 1326.0
    showdown = (eq[i] - tie[i] / 2) * ev_vence + tie[i] * ev_empate \
        + (1 - eq[i] - tie[i] / 2) * ev_perde
    esperado = (1 - f_shove) * ev_sb_folda + f_shove * (
        (1 - p_call[i]) * ev_uncalled + p_call[i] * showdown)
    assert abs(got - esperado) < 1e-12


@pytest.mark.parametrize("stacks", [(10, 10, 10), (10, 15, 8), (20, 8, 15), (5, 20, 12)])
def test_winner_take_all_conserves_chips_in_every_branch(stacks):
    """Sob WTA o EV$ é exatamente a fração de fichas, então o valor do BTN tem
    de ser btn/total em QUALQUER combinação de estratégias — o sub-jogo move
    fichas entre SB e BB mas não cria nem destrói nenhuma.

    É o teste que apanha um stack efetivo errado. Com stacks iguais `min(sb,bb)`
    e `sb` coincidem e o defeito passa despercebido; com o SB cobrindo o BB, um
    efetivo grande demais faz o SB ganhar mais do que o BB podia pagar, o
    clamp a zero absorve o negativo e o total sobe.
    """
    btn, sb, bb = stacks
    s = spot(btn=btn, sb=sb, bb=bb, payouts=icm.WTA)
    always, never = np.ones(169), np.zeros(169)
    r = ranges.parse_range("22+, A2s+")
    esperado = btn / float(btn + sb + bb)
    for shove, call in [(always, always), (r, always), (always, r), (never, always)]:
        got = subgame.subgame_values(s, shove, call, spot3.BTN)
        assert abs(got - esperado) < 1e-12, (stacks, got, esperado)


def test_showdown_split_is_a_distribution_and_tracks_strength():
    """`showdown_split` não tinha teste direto: remover a ponderação por
    `p_call` por classe passava por toda a suíte.

    Ela agrega os desfechos de um showdown para quem NÃO está na mão, então o
    contrato é: soma 1, e a probabilidade de vitória segue a força relativa
    dos dois ranges.
    """
    aa, lixo = only("AA"), only("72o")
    for a, b in ((aa, lixo), (lixo, aa), (aa, aa)):
        v, e, p = subgame.showdown_split(a, b)
        assert abs(v + e + p - 1.0) < 1e-12
        assert min(v, e, p) >= 0.0
    assert subgame.showdown_split(aa, lixo)[0] > 0.8
    assert subgame.showdown_split(lixo, aa)[0] < 0.2
    # AA x AA empata quase sempre — o termo do meio é quem carrega a massa
    assert subgame.showdown_split(aa, aa)[1] > 0.9
    # showdown impossível não vira derrota silenciosa
    assert subgame.showdown_split(aa, np.zeros(169)) == (0.0, 0.0, 0.0)


def test_showdown_split_weights_by_blocker_corrected_frequency():
    """O peso conjunto usa `p_call` POR CLASSE, não a frequência do range.

    Com A tendo só AA e B um range que contém AA, a frequência incondicional
    superestima os confrontos em que os dois querem os mesmos ases.
    """
    aa = only("AA")
    largo = ranges.parse_range("22+, A2s+, ATo+")
    p_call, _, _ = nash._showdown_weights(largo)
    i = cards.hand_class_index("AA")
    combos = np.array([len(cards.expand_class(j)) for j in range(169)], dtype=float)
    f_incondicional = float((largo * combos).sum() / 1326)
    assert abs(p_call[i] - f_incondicional) > 1e-3, "os dois números têm de diferir"
    # o split usa o primeiro; com range de A degenerado o resultado é o de AA
    v, e, p = subgame.showdown_split(aa, largo)
    _, eq, tie = nash._showdown_weights(largo)
    assert abs(v - (eq[i] - tie[i] / 2)) < 1e-12


def test_rejects_invalid_seat():
    s = spot()
    r = ranges.parse_range("22+")
    with pytest.raises(ValueError):
        subgame.subgame_values(s, r, r, 5)
    with pytest.raises(ValueError):
        subgame.subgame_values(s, r, r, -1)
    with pytest.raises(ValueError):
        subgame.subgame_values(s, r, r, 1.0)
