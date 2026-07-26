import numpy as np
import pytest
from gambitt import cards, equity3, icm, ranges, sidepot, spot3


def spot(btn=10.0, sb=10.0, bb=10.0, payouts=None):
    return spot3.ThreeSpot(btn_stack=btn, sb_stack=sb, bb_stack=bb,
                           payouts=payouts or [0.5, 0.3, 0.2])


def test_seats_are_btn_sb_bb():
    assert (spot3.BTN, spot3.SB, spot3.BB) == (0, 1, 2)


def test_commits_when_everyone_folds_to_the_button():
    s = spot(20.0, 8.0, 15.0)
    c = spot3.commits_for(s, shovers=[spot3.BTN], callers=[])
    # o BTN vai all-in, mas SB e BB só perdem o blind postado
    assert c[spot3.SB] == s.sb_blind
    assert c[spot3.BB] == s.bb_blind
    # e o excedente não coberto volta pelas camadas, não por um cap nos commits
    payoffs = sidepot.distribute(c, [0, None, None])
    assert spot3.stacks_after(s, c, payoffs) == [21.5, 7.5, 14.0]


def test_commits_in_a_three_way_all_in_are_the_full_stacks():
    """Sem cap. Capar pelo menor stack daria [8, 8, 8] e um pote de 24, sumindo
    com as 14 fichas que BTN e BB disputam acima do curto. O pote real é 43,
    e as 5 que ninguém cobriu voltam ao BTN pela camada de topo.
    """
    s = spot(20.0, 8.0, 15.0)
    c = spot3.commits_for(s, shovers=[spot3.BTN], callers=[spot3.SB, spot3.BB])
    assert c == [20.0, 8.0, 15.0]
    assert sum(pot for pot, _ in sidepot.layers(c)) == 43.0


def test_stacks_after_conserve_chips():
    s = spot(20.0, 8.0, 15.0)
    c = spot3.commits_for(s, shovers=[spot3.BTN], callers=[spot3.SB, spot3.BB])
    after = spot3.stacks_after(s, commits=c, payoffs=[5.0, 24.0, 14.0])
    assert abs(sum(after) - sum(s.stacks)) < 1e-9


def test_a_busted_player_reaches_zero_not_negative():
    s = spot(20.0, 8.0, 15.0)
    c = spot3.commits_for(s, shovers=[spot3.BTN], callers=[spot3.SB, spot3.BB])
    after = spot3.stacks_after(s, commits=c, payoffs=[43.0, 0.0, 0.0])
    assert after[spot3.SB] == 0.0
    assert all(x >= 0.0 for x in after)


def test_dollar_value_matches_a_hand_computed_pattern():
    """Âncora calculada à mão, ponta a ponta.

    Com 20/8/15 all-in a três e o SB ganhando, o BB em segundo e o BTN por
    último: o SB leva o pote principal de 24, o BB leva o lateral de 14 e as 5
    que ninguém cobriu voltam ao BTN. Stacks finais 5/24/14.

    Este é o teste que fixa o mapeamento assento -> posição no padrão. Os testes
    de conservação não o fixam: trocar herói por vilão mantém a soma dos três
    EV$ igual ao prize pool e passa despercebido.
    """
    s = spot(20.0, 8.0, 15.0)
    commits = spot3.commits_for(s, shovers=[spot3.BTN], callers=[spot3.SB, spot3.BB])
    seats = (spot3.BTN, spot3.SB, spot3.BB)
    # order[j] = quantos são melhores que j. SB melhor, BB segundo, BTN pior.
    order = (2, 0, 1)
    code = sidepot.order_code(order, 3)
    esperado = icm.icm_ev([5.0, 24.0, 14.0], s.payouts)
    for seat in seats:
        vals = spot3.dollar_values_by_code(s, seat, commits, seats)
        assert abs(vals[code] - esperado[seat]) < 1e-12, seat


def test_simultaneous_bust_ranks_by_the_starting_stack():
    """Num all-in 3-way o vencedor leva tudo e DOIS jogadores zeram na mesma
    mão. A regra de torneio dá a colocação melhor a quem começou com mais
    fichas; dividir 2º e 3º igualmente é correto só quando eles empataram.

    Todo teste de solver deste projeto usava stacks iguais, e stacks iguais
    anulam exatamente esta grandeza — foi por isso que o defeito sobreviveu a
    206 testes verdes.
    """
    s = spot(20.0, 8.0, 15.0)
    commits = spot3.commits_for(s, [spot3.BTN], [spot3.SB, spot3.BB])
    seats = (spot3.BTN, spot3.SB, spot3.BB)
    vals = {seat: spot3.dollar_values_by_code(s, seat, commits, seats) for seat in seats}
    code = sidepot.order_code((0, 2, 1), 3)      # BTN vence, BB 2º, SB 3º
    assert abs(vals[spot3.BTN][code] - 0.5) < 1e-12
    assert abs(vals[spot3.BB][code] - 0.3) < 1e-12, "BB começou com 15: 2º lugar"
    assert abs(vals[spot3.SB][code] - 0.2) < 1e-12, "SB começou com 8: 3º lugar"
    # a divisão igual (0.25/0.25) que o comportamento anterior produzia
    assert abs(vals[spot3.SB][code] - 0.25) > 0.04


def test_dollar_values_conserve_the_prize_pool_in_every_pattern():
    """Cada padrão de ranking vira um vetor de stacks finais; a soma dos EV$ dos
    três jogadores tem de fechar o prize pool em todos eles."""
    s = spot(20.0, 8.0, 15.0)
    commits = spot3.commits_for(s, shovers=[spot3.BTN], callers=[spot3.SB, spot3.BB])
    seats = (spot3.BTN, spot3.SB, spot3.BB)
    tabelas = [spot3.dollar_values_by_code(s, seat, commits, seats) for seat in seats]
    for code in range(27):
        total = sum(t[code] for t in tabelas)
        # códigos inválidos ficam zerados nas três tabelas
        if total > 0:
            assert abs(total - sum(s.payouts)) < 1e-9, f"código {code}: {total}"


def test_dollar_values_reward_winning_over_losing():
    s = spot()
    commits = spot3.commits_for(s, shovers=[spot3.BTN], callers=[spot3.SB, spot3.BB])
    seats = (spot3.BTN, spot3.SB, spot3.BB)
    vals = spot3.dollar_values_by_code(s, spot3.BTN, commits, seats)
    ganha = sidepot.order_code((0, 1, 1), 3)     # BTN sozinho na frente
    perde = sidepot.order_code((2, 0, 0), 3)     # BTN atrás dos dois
    assert vals[ganha] > vals[perde]


def test_folded_seat_contributes_chips_without_a_rank():
    """Com o BB fora, o showdown é 2-way mas o big blind dele já está no pote."""
    s = spot(20.0, 8.0, 15.0)
    commits = spot3.commits_for(s, shovers=[spot3.BTN], callers=[spot3.SB])
    assert commits == [20.0, 8.0, s.bb_blind]
    vals = spot3.dollar_values_by_code(s, spot3.SB, commits, (spot3.BTN, spot3.SB))
    # SB ganha o showdown: leva o principal (8x2 + o blind do BB) e o BTN
    # recupera o que ninguém cobriu
    payoffs = sidepot.distribute(commits, [0, 1, None])
    esperado = icm.icm_ev(spot3.stacks_after(s, commits, payoffs), s.payouts)[spot3.SB]
    assert abs(vals[sidepot.order_code((1, 0), 2)] - esperado) < 1e-12


def test_rejects_commits_larger_than_the_stack():
    """O clamp a zero seria código morto: `commits_for` nunca compromete mais que
    o stack, então nenhum teste conseguiria exercê-lo, e um clamp que ninguém
    exercita esconde exatamente o chamador inconsistente que deveria acusar."""
    s = spot(20.0, 8.0, 15.0)
    with pytest.raises(ValueError, match="negativo"):
        spot3.stacks_after(s, commits=[20.0, 30.0, 15.0], payoffs=[0.0, 0.0, 0.0])


@pytest.mark.parametrize("hero", [spot3.BTN, spot3.SB, spot3.BB])
def test_node_ev_is_higher_for_stronger_hands(hero):
    """Roda dos três assentos: se o herói não ocupar a posição 0 do padrão, o
    valor lido é o de outro jogador e a monotonicidade quebra."""
    s = spot(20.0, 8.0, 15.0)
    r = ranges.parse_range("22+, A2s+, ATo+")
    villains = {seat: r for seat in (spot3.BTN, spot3.SB, spot3.BB) if seat != hero}
    commits = spot3.commits_for(s, shovers=[spot3.BTN], callers=[spot3.SB, spot3.BB])
    ev, _ = spot3.node_ev(s, hero_seat=hero, villain_ranges=villains,
                          commits=commits, samples=8000,
                          rng=np.random.default_rng(3))
    assert ev[cards.hand_class_index("AA")] > ev[cards.hand_class_index("72o")]


def test_node_ev_stays_inside_the_prize_pool():
    s = spot()
    r = ranges.parse_range("22+")
    ev, _ = spot3.node_ev(s, hero_seat=spot3.BTN, villain_ranges={spot3.SB: r, spot3.BB: r},
                          commits=[10.0, 10.0, 10.0], samples=8000,
                          rng=np.random.default_rng(3))
    assert ev.min() >= min(s.payouts)
    assert ev.max() <= max(s.payouts) + 1e-9


def test_node_ev_is_not_the_icm_of_the_average_stack():
    """Guarda contra a regressão que este módulo existe para evitar: converter a
    média das fichas em vez de mediar os valores.

    A versão errada é construída aqui de verdade — média das fichas pelo mesmo
    Monte Carlo, convertida UMA vez no fim. O ICM é côncavo nas fichas do herói,
    então por Jensen a versão errada superestima, e o EV$ correto fica
    estritamente abaixo. A versão anterior deste teste comparava com
    `icm_ev([10,10,10])`, que é o EV$ de não jogar — outro número, e a
    desigualdade valeria ou não por motivo alheio ao que o nome promete.
    """
    s = spot(10.0, 10.0, 10.0, payouts=[0.5, 0.3, 0.2])
    r = ranges.parse_range("22+, A2s+, ATo+")
    commits = [10.0, 10.0, 10.0]
    seats = (spot3.BTN, spot3.SB, spot3.BB)
    villains = {spot3.SB: r, spot3.BB: r}

    ev_dolar, _ = spot3.node_ev(s, hero_seat=spot3.BTN, villain_ranges=villains,
                                commits=commits, samples=20000,
                                rng=np.random.default_rng(3))

    # mesma amostragem, mas com valor em FICHAS por padrão
    fichas = np.zeros(27)
    from itertools import product
    for strengths in product(range(3), repeat=3):
        order = tuple(sum(1 for o in strengths if o > x) for x in strengths)
        ranks = [2 - order[pos] for pos in range(3)]
        payoffs = sidepot.distribute(commits, ranks)
        fichas[sidepot.order_code(order, 3)] = spot3.stacks_after(s, commits, payoffs)[spot3.BTN]
    ev_fichas, _ = equity3.expected_value_all_classes(
        hero_seat=spot3.BTN, villain_ranges=villains, commits=commits,
        values_by_code=fichas, samples=20000, rng=np.random.default_rng(3))

    i = cards.hand_class_index("QQ")
    resto = (sum(s.stacks) - ev_fichas[i]) / 2.0
    errado = icm.icm_ev([ev_fichas[i], resto, resto], s.payouts)[spot3.BTN]
    assert ev_dolar[i] < errado
    # e a diferença é material, não ruído de amostragem
    assert errado - ev_dolar[i] > 0.005, (ev_dolar[i], errado)


def test_rejects_invalid_spots():
    with pytest.raises(ValueError):
        spot3.ThreeSpot(btn_stack=0.0, sb_stack=10, bb_stack=10, payouts=[0.5, 0.3, 0.2])
    with pytest.raises(ValueError):
        spot3.ThreeSpot(btn_stack=10, sb_stack=0.2, bb_stack=10, payouts=[0.5, 0.3, 0.2])
    with pytest.raises(ValueError):
        spot3.ThreeSpot(btn_stack=10, sb_stack=10, bb_stack=10, payouts=[0.3, 0.5, 0.2])
    with pytest.raises(ValueError):
        spot3.ThreeSpot(btn_stack=float("nan"), sb_stack=10, bb_stack=10)
    with pytest.raises(ValueError):
        spot3.ThreeSpot(btn_stack=float("inf"), sb_stack=10, bb_stack=10)


def test_rejects_stacks_below_the_big_blind():
    """Um stack entre o small e o big blind deixa uma camada de pote sem dono
    elegível e derruba `sidepot.distribute`. Falhar na construção é mais honesto
    que devolver o número de uma árvore mal definida."""
    with pytest.raises(ValueError, match="big blind"):
        spot3.ThreeSpot(btn_stack=10, sb_stack=0.6, bb_stack=10, payouts=[0.5, 0.3, 0.2])
