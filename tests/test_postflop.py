import numpy as np
import pytest
from gambitt import cards, equity, postflop, ranges
from gambitt.evaluator import eval7

P = cards.parse_card


def mao(*txt):
    return [P(t) for t in txt]


def test_river_matches_a_direct_showdown():
    """Board completo não tem enumeração: é comparação direta de mãos. É a
    âncora mais forte porque não depende de nada deste módulo — o esperado é
    recalculado aqui com `eval7`, mão a mão."""
    heroi = mao("Ah", "Kh")
    board = mao("Qh", "7h", "2c", "5d", "Js")
    r = ranges.parse_range("22+, A2s+, KTs+, ATo+, KQo")
    got = postflop.equity_vs_range(heroi, board, r)

    usadas = set(heroi) | set(board)
    h = eval7(heroi + board)
    num = den = 0.0
    for combo, w in ranges.to_combos(r):
        if combo[0] in usadas or combo[1] in usadas:
            continue
        v = eval7(list(combo) + board)
        num += w * (1.0 if h > v else 0.5 if h == v else 0.0)
        den += w
    assert abs(got.equity - num / den) < 1e-12
    assert got.by_next_card == {}          # não há próxima carta


def test_next_card_distribution_reconciles_with_the_street_equity():
    """A média das cartas seguintes, PONDERADA pelo peso condicional, reproduz
    a equity da street exatamente.

    A média uniforme não reproduz: combos que contêm a carta seguinte não podem
    coexistir com ela, então cada carta carrega peso diferente.
    """
    heroi = mao("Ah", "Kh")
    board = mao("Qh", "7h", "2c")
    r = ranges.parse_range("22+, A2s+, KTs+, ATo+, KQo")
    got = postflop.equity_vs_range(heroi, board, r)

    peso = sum(got.weight_by_next_card.values())
    ponderada = sum(got.by_next_card[c] * got.weight_by_next_card[c]
                    for c in got.by_next_card) / peso
    assert abs(ponderada - got.equity) < 1e-9

    # e a média INGÊNUA erra o bastante para o teste discriminar
    ingenua = sum(got.by_next_card.values()) / len(got.by_next_card)
    assert abs(ingenua - got.equity) > 1e-4


def test_next_card_weights_differ_between_cards():
    """Se os pesos fossem todos iguais, o teste acima passaria com a versão
    ingênua. Este fixa a razão de eles existirem."""
    got = postflop.equity_vs_range(
        mao("Ah", "Kh"), mao("Qh", "7h", "2c"),
        ranges.parse_range("22+, A2s+, KTs+, ATo+, KQo"))
    pesos = list(got.weight_by_next_card.values())
    assert max(pesos) / min(pesos) > 1.1


def test_a_card_the_villain_often_holds_carries_less_weight():
    """Orientação do peso: uma carta que o vilão frequentemente segura aparece
    MENOS como runout, porque nas mãos em que ele a tem ela não pode vir.

    O sinal desta desigualdade é o que separa o peso condicional correto de um
    peso invertido — a média ponderada reconcilia nos dois casos.
    """
    r = np.zeros(169)
    r[cards.hand_class_index("AA")] = 1.0
    r[cards.hand_class_index("55")] = 1.0
    got = postflop.equity_vs_range(mao("7c", "2d"), mao("Kh", "8s", "3c"), r)

    def medio(ranks):
        sel = [c for c in got.weight_by_next_card if cards.card_rank(c) in ranks]
        return sum(got.weight_by_next_card[c] for c in sel) / len(sel)

    ases, cincos = medio({12}), medio({3})
    outros = medio(set(range(13)) - {12, 3})
    assert ases < outros
    assert cincos < outros


def test_board_cards_block_the_villain_range():
    """Dois ases no board deixam o vilão com 1 combo de AA, não 6."""
    aa = np.zeros(169)
    aa[cards.hand_class_index("AA")] = 1.0
    got = postflop.equity_vs_range(mao("Kc", "Kd"), mao("Ah", "As", "7c"), aa)
    assert got.combos == 1


def test_empty_range_after_blockers_fails_loudly():
    """Três ases no board e range só de AA: nenhum combo sobra. Equity zero
    seria número plausível e errado — o vilão não pode estar ali."""
    aa = np.zeros(169)
    aa[cards.hand_class_index("AA")] = 1.0
    with pytest.raises(ValueError, match="nenhum combo"):
        postflop.equity_vs_range(mao("Kc", "Kd"), mao("Ah", "As", "Ad"), aa)


def test_rejects_malformed_input():
    r = ranges.parse_range("22+")
    with pytest.raises(ValueError, match="repetida"):
        postflop.equity_vs_range(mao("Ah", "Kh"), mao("Ah", "7c", "2d"), r)
    with pytest.raises(ValueError, match="repetida"):
        postflop.equity_vs_range(mao("Ah", "Ah"), mao("Qs", "7c", "2d"), r)
    with pytest.raises(ValueError):                    # board de 2 cartas
        postflop.equity_vs_range(mao("Ah", "Kh"), mao("Qs", "7c"), r)
    with pytest.raises(ValueError):                    # board de 6
        postflop.equity_vs_range(mao("Ah", "Kh"),
                                 mao("Qs", "7c", "2d", "5h", "9s", "Tc"), r)
    with pytest.raises(ValueError):                    # mão de 1 carta
        postflop.equity_vs_range([P("Ah")], mao("Qs", "7c", "2d"), r)
    with pytest.raises(ValueError):                    # range todo zerado
        postflop.equity_vs_range(mao("Ah", "Kh"), mao("Qs", "7c", "2d"),
                                 np.zeros(169))


def test_turn_leaves_only_the_river_to_enumerate():
    heroi = mao("Ah", "Kh")
    board = mao("Qh", "7h", "2c", "5d")
    got = postflop.equity_vs_range(heroi, board, ranges.parse_range("22+, A2s+"))
    assert len(got.by_next_card) == 52 - 6           # 46 rivers possíveis
    assert 0.0 < got.equity < 1.0


def test_a_made_flush_beats_the_whole_range_on_the_river():
    """Caso de borda com resposta conhecida sem cálculo: flush feito contra um
    range que não pode ter flush nem melhor."""
    heroi = mao("Ah", "Kh")
    board = mao("Qh", "7h", "2h", "5d", "Js")     # flush de ás do herói
    r = np.zeros(169)
    r[cards.hand_class_index("55")] = 1.0          # trinca de cincos, perde
    got = postflop.equity_vs_range(heroi, board, r)
    assert got.equity == 1.0


@pytest.mark.slow
def test_empty_board_reproduces_the_verified_preflop_engine():
    """Degeneração: sem board, a enumeração completa reproduz a equity preflop
    do motor já verificado contra enumeração combinatória exata.

    Compara com `hand_vs_range` (não `hand_vs_hand`): o range QQ tem seis
    combos e a comparação combo-a-combo mediria outra coisa.
    """
    heroi = mao("Ah", "Kh")
    peso = np.zeros(169)
    peso[cards.hand_class_index("QQ")] = 1.0
    got = postflop.equity_vs_range(heroi, [], peso)
    assert abs(got.equity - equity.hand_vs_range(heroi, peso)) < 0.002


def test_duplicate_card_error_names_the_card_readably():
    """"carta repetida: 50" não diz nada a quem digitou "Ah"."""
    with pytest.raises(ValueError, match="Ah"):
        postflop.equity_vs_range(mao("Ah", "Kh"), mao("Ah", "7c", "2d"),
                                 ranges.parse_range("22+"))
