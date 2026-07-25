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


def test_bubble_factor_is_higher_when_more_is_at_risk():
    """O que eleva o bubble factor é o tamanho do confronto (min(hero,
    villain)), não o stack do herói isoladamente. Aqui herói e vilão têm
    8000 cada -> o confronto arrisca a mão toda (amount=8000, um double-up
    completo). No segundo caso o herói só tem 500 -> o confronto arrisca
    apenas 500, uma fração pequena do total em jogo. Isolando o valor
    arriscado (segurando amount=500 fixo e variando só o stack do herói) o
    efeito se inverte — ver task-7-report.md, Finding 5 do fix round 1: não
    é "quem tem o stack maior", é "quanto está em jogo no confronto"."""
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


def test_multiple_busted_players_split_remaining_prizes_equally():
    """Dois jogadores eliminados dividem igualmente a cauda dos prêmios."""
    ev = icm.icm_ev([5000, 3000, 0, 0], [50, 30, 15, 5])
    assert abs(sum(ev) - 100.0) < 1e-9
    assert abs(ev[2] - ev[3]) < 1e-9
    assert abs(ev[2] - 10.0) < 1e-9  # (15 + 5) / 2


def test_three_busted_players_split_the_remaining_prize_equally():
    """Três jogadores eliminados de quatro: só resta o líder de fichas vivo."""
    ev = icm.icm_ev([9000, 0, 0, 0], [50, 30, 15, 5])
    assert abs(sum(ev) - 100.0) < 1e-9
    assert abs(ev[1] - ev[2]) < 1e-9
    assert abs(ev[2] - ev[3]) < 1e-9
    assert abs(ev[1] - 50 / 3) < 1e-9  # (30 + 15 + 5) / 3


def test_bubble_factor_rejects_hero_equal_to_villain():
    with pytest.raises(ValueError):
        icm.bubble_factor([1000, 1000, 1000], [50, 30, 20], hero=0, villain=0)


def test_bubble_factor_rejects_player_with_no_chips():
    with pytest.raises(ValueError):
        icm.bubble_factor([1000, 1000, 0], [50, 30, 20], hero=0, villain=2)
    with pytest.raises(ValueError):
        icm.bubble_factor([0, 1000, 1000], [50, 30, 20], hero=0, villain=1)


def test_bubble_factor_rejects_out_of_range_index():
    """Índice além do fim da lista de stacks — sem silenciosamente estourar
    IndexError, tem que virar ValueError de domínio."""
    with pytest.raises(ValueError):
        icm.bubble_factor([1000, 1000, 1000], [50, 30, 20], hero=5, villain=1)


def test_bubble_factor_rejects_negative_index():
    """Índice negativo tem que ser rejeitado explicitamente: a indexação
    negativa do Python devolveria o último jogador da lista (aliasing -1 ao
    índice válido n-1) e produziria um número plausível, mas errado."""
    with pytest.raises(ValueError):
        icm.bubble_factor([1000, 1000, 1000], [50, 30, 20], hero=0, villain=-1)


def test_bubble_factor_is_undefined_under_flat_payouts():
    """Quando as posições pagas remanescentes pagam o mesmo valor, o EV$ do
    herói não muda com o tamanho do stack: gain == 0 e o bubble factor não
    é calculável (0/0). Entrada válida, resultado indefinido — a mensagem
    não pode acusar a entrada de incoerente."""
    with pytest.raises(ValueError, match="independente"):
        icm.bubble_factor(
            [5000, 3000, 1000, 1000], [25, 25, 25, 25], hero=0, villain=1
        )
