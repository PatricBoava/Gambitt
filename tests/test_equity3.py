from itertools import product

import numpy as np
import pytest
from gambitt import cards, equity3, nash, ranges, sidepot


def rng(seed=7):
    return np.random.default_rng(seed)


def chip_values(commits, hero_seat):
    """values_by_code em fichas: quanto o herói leva em cada padrão de ranking.

    Serve os testes deste módulo. O solver passará valores em dólares no lugar.
    """
    k = len(commits)
    vals = np.zeros(k ** k)
    for strengths in product(range(k), repeat=k):
        order = tuple(sum(1 for o in strengths if o > s) for s in strengths)
        ranks = [k - 1 - o for o in order]          # order 0 (melhor) -> rank alto
        vals[sidepot.order_code(order, k)] = sidepot.distribute(commits, ranks)[hero_seat]
    return vals


def class_weights():
    """Peso de cada classe numa mão aleatória: combos da classe sobre 1326."""
    w = np.array([len(cards.expand_class(i)) for i in range(169)], dtype=float)
    return w / w.sum()


def test_vectorised_pattern_code_matches_sidepot():
    """A codificação vetorizada é uma segunda cópia de sidepot.order_code, e
    duas cópias divergem em silêncio. Este teste as amarra em todo padrão.
    """
    for k in (2, 3):
        strengths = np.array(list(product(range(k), repeat=k)), dtype=np.int64)
        got = equity3._pattern_codes(strengths, k)
        for row, code in zip(strengths, got):
            order = tuple(int(sum(1 for o in row if o > s)) for s in row)
            assert int(code) == sidepot.order_code(order, k)


@pytest.mark.slow
def test_degenerates_to_the_validated_two_way_engine():
    """O teste mais forte disponível: com um vilão só e commits iguais, o valor
    tem de bater com o motor heads-up, verificado contra enumeração exata.
    Se este falhar, o defeito está no motor novo."""
    villain = ranges.parse_range("22+, A2s+, ATo+")
    commits = [10.0, 10.0]
    ev, _ = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: villain}, commits=commits,
        values_by_code=chip_values(commits, 0), samples=40000, rng=rng(),
    )
    _, eq_2way, _ = nash._showdown_weights(villain)
    esperado = eq_2way * 20.0          # pote total de 20 fichas
    for name in ["AA", "AKs", "QQ", "T9s", "72o"]:
        i = cards.hand_class_index(name)
        assert abs(ev[i] - esperado[i]) < 0.25, f"{name}: {ev[i]:.3f} vs {esperado[i]:.3f}"


@pytest.mark.slow
def test_win_only_values_pin_the_tie_encoding():
    """Com valor 1 só no padrão 'herói ganha sozinho', o resultado é a
    probabilidade de vitória limpa — que o motor 2-way dá como eq - tie/2.

    É o par do teste de degeneração e apanha o que ele não apanha: uma
    codificação que trate empate como vitória devolve eq + tie/2 e passa
    igualmente no teste de equity, porque lá empate e vitória se compensam.
    """
    k = 2
    commits = [10.0, 10.0]
    vals = np.zeros(k ** k)
    for strengths in product(range(k), repeat=k):
        order = tuple(sum(1 for o in strengths if o > s) for s in strengths)
        if order[0] == 0 and order[1] > 0:
            vals[sidepot.order_code(order, k)] = 1.0
    villain = ranges.parse_range("22+, A2s+, ATo+")
    ev, _ = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: villain}, commits=commits,
        values_by_code=vals, samples=40000, rng=rng(5),
    )
    _, eq, tie = nash._showdown_weights(villain)
    win = eq - tie / 2.0
    for name in ["AA", "77", "T9s", "72o"]:
        i = cards.hand_class_index(name)
        assert abs(ev[i] - win[i]) < 0.02, f"{name}: {ev[i]:.4f} vs win {win[i]:.4f}"
        # e o par errado (empate contado como vitória) fica fora da tolerância
        assert abs(ev[i] - (eq[i] + tie[i] / 2.0)) > 1e-6 or tie[i] < 1e-9


def test_equal_commits_conserve_the_pot():
    """Herói e vilões saem do MESMO range — todas as mãos — com commits iguais.
    Por simetria, um assento leva exatamente um terço do pote.

    A média sobre as classes do herói é ponderada por combos, o que é exato
    aqui: com range cheio, condicionar os vilões não distorce a distribuição
    da mão do herói. Com range parcial haveria viés de bloqueador e o teste
    mediria a tolerância em vez do módulo.
    """
    full = np.ones(169)
    commits = [10.0, 10.0, 10.0]
    ev, _ = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: full, 2: full}, commits=commits,
        values_by_code=chip_values(commits, 0), samples=8000, rng=rng(3),
    )
    assert abs(float((ev * class_weights()).sum()) - 10.0) < 0.1


def test_uneven_commits_conserve_the_pot():
    """O caso que define o módulo: com [20, 5, 20] o pote se parte em camadas,
    e a soma do que os três assentos levam ainda tem de fechar 45 fichas.

    Aqui o all-in curto não pode levar mais que o pote principal, e o segundo
    colocado leva o lateral. Um erro de camada quebra a soma — o que a versão
    anterior deste teste (ev[AA] <= 15) não podia apanhar, porque 15 já é o
    máximo do próprio values_by_code e a asserção valia por construção.
    """
    full = np.ones(169)
    commits = [20.0, 5.0, 20.0]
    w = class_weights()
    total = 0.0
    por_assento = {}
    for seat in (0, 1, 2):
        villains = {s: full for s in (0, 1, 2) if s != seat}
        ev, _ = equity3.expected_value_all_classes(
            hero_seat=seat, villain_ranges=villains, commits=commits,
            values_by_code=chip_values(commits, seat), samples=8000, rng=rng(seat + 11),
        )
        por_assento[seat] = float((ev * w).sum())
        total += por_assento[seat]
    assert abs(total - 45.0) < 0.2, por_assento
    # o curto disputa só o pote principal de 15; os cobertos jogam por mais
    assert por_assento[1] < 15.0
    assert por_assento[0] > por_assento[1]
    assert abs(por_assento[0] - por_assento[2]) < 0.2      # simétricos


def test_stronger_hands_earn_more():
    r = ranges.parse_range("22+, A2s+, ATo+")
    commits = [10.0, 10.0, 10.0]
    ev, _ = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: r, 2: r}, commits=commits,
        values_by_code=chip_values(commits, 0), samples=8000, rng=rng(),
    )
    assert ev[cards.hand_class_index("AA")] > ev[cards.hand_class_index("QQ")]
    assert ev[cards.hand_class_index("QQ")] > ev[cards.hand_class_index("72o")]


def test_is_deterministic_under_a_fixed_seed():
    r = ranges.parse_range("77+, ATs+")
    commits = [10.0, 10.0, 10.0]
    args = dict(hero_seat=0, villain_ranges={1: r, 2: r}, commits=commits,
                values_by_code=chip_values(commits, 0), samples=3000)
    a, sa = equity3.expected_value_all_classes(rng=rng(99), **args)
    b, sb = equity3.expected_value_all_classes(rng=rng(99), **args)
    assert np.array_equal(a, b)
    assert np.array_equal(sa, sb)


def test_reported_error_shrinks_with_more_samples():
    r = ranges.parse_range("22+, A2s+")
    commits = [10.0, 10.0, 10.0]
    vals = chip_values(commits, 0)
    _, s_small = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: r, 2: r}, commits=commits,
        values_by_code=vals, samples=2000, rng=rng(1))
    _, s_large = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: r, 2: r}, commits=commits,
        values_by_code=vals, samples=20000, rng=rng(1))
    i = cards.hand_class_index("KK")
    assert s_large[i] < s_small[i]
    # e cai na ordem de 1/sqrt(n): 10x mais amostras, erro ~3.2x menor
    assert 2.0 < s_small[i] / s_large[i] < 5.0


def test_blockers_are_respected():
    """O herói com AA reduz os combos de AA do vilão, então ganha mais contra
    um range de só ases do que a conta ingênua sem bloqueador daria.

    Sem correção, AA x AA seria empate certo e o valor cairia em 10 fichas;
    com correção o herói às vezes enfrenta uma mão que não é AA — só que aqui
    o range é AA puro, então o efeito aparece como impossibilidade: restam
    apenas 3 combos de AA e o showdown continua sendo empate. O caso que
    discrimina é KK contra AA, onde o bloqueador do herói não existe.
    """
    aa = np.zeros(169)
    aa[cards.hand_class_index("AA")] = 1.0
    commits = [10.0, 10.0]
    ev, _ = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: aa}, commits=commits,
        values_by_code=chip_values(commits, 0), samples=20000, rng=rng(4),
    )
    # AA x AA: sempre empate (o board decide só em runners raros) -> ~10 fichas
    assert abs(ev[cards.hand_class_index("AA")] - 10.0) < 0.4
    # KK x AA: perde quase sempre -> bem abaixo de 10
    assert ev[cards.hand_class_index("KK")] < 5.0


def test_dead_cards_change_the_deck_they_are_removed_from():
    """Retirando um naipe inteiro, a vantagem do suited DOBRA.

    Sobram 39 cartas em três naipes, então a densidade do naipe do herói sobe
    de 11/50 para 11/37 e os flushes completam bem mais. É o efeito mais
    limpo disponível para provar que `dead` de fato sai do baralho: um teste
    que só olhasse a faixa do resultado passaria com `dead` ignorado.

    Nenhuma classe morre com um naipe fora — cada mão suited ainda tem três
    naipes disponíveis.
    """
    commits = [10.0, 10.0]
    vals = chip_values(commits, 0)
    vilao = ranges.parse_range("22+")
    paus = [r * 4 + 0 for r in range(13)]
    s, o = cards.hand_class_index("T9s"), cards.hand_class_index("T9o")

    cheio, _ = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: vilao}, commits=commits,
        values_by_code=vals, samples=25000, rng=rng(5))
    sem_paus, _ = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: vilao}, commits=commits,
        values_by_code=vals, samples=25000, rng=rng(5), dead=paus)

    assert (sem_paus[s] - sem_paus[o]) > 1.7 * (cheio[s] - cheio[o])


def test_impossible_classes_fail_loudly_instead_of_hanging():
    """Três ases mortos deixam a classe AA sem combo viável. A rejeição
    descartaria 100% das tentativas daquela classe e o laço giraria para
    sempre — sem exceção, sem nan, só um processo pendurado.

    Falhar alto é deliberado: nan escaparia de toda comparação e uma melhor
    resposta viraria em silêncio "sempre foldar".
    """
    commits = [10.0, 10.0]
    vals = chip_values(commits, 0)
    tres_ases = [12 * 4 + 3, 12 * 4 + 2, 12 * 4 + 1]
    with pytest.raises(ValueError, match="sem combo viável"):
        equity3.expected_value_all_classes(
            hero_seat=0, villain_ranges={1: ranges.parse_range("22+")},
            commits=commits, values_by_code=vals, samples=100,
            rng=rng(1), dead=tres_ases)


def test_jointly_infeasible_ranges_fail_loudly():
    """Inviabilidade CONJUNTA: dois vilões travados em AA mais o herói em AA
    precisaria de seis ases. Cada peça é viável isolada, então só a rejeição
    revela — e sem guarda de progresso o laço não terminaria."""
    commits = [10.0, 10.0, 10.0]
    vals = chip_values(commits, 0)
    aa = np.zeros(169)
    aa[cards.hand_class_index("AA")] = 1.0
    with pytest.raises(ValueError, match="sem progresso"):
        equity3.expected_value_all_classes(
            hero_seat=0, villain_ranges={1: aa, 2: aa}, commits=commits,
            values_by_code=vals, samples=200, rng=rng(1))


def test_rejects_invalid_input():
    r = ranges.parse_range("22+")
    v2 = chip_values([10.0, 10.0], 0)
    common = dict(commits=[10.0, 10.0], values_by_code=v2, samples=100)
    with pytest.raises(ValueError):
        equity3.expected_value_all_classes(hero_seat=-1, villain_ranges={1: r},
                                           rng=rng(), **common)
    with pytest.raises(ValueError):
        equity3.expected_value_all_classes(hero_seat=5, villain_ranges={1: r},
                                           rng=rng(), **common)
    with pytest.raises(ValueError):
        equity3.expected_value_all_classes(hero_seat=0, villain_ranges={0: r},
                                           rng=rng(), **common)   # vilão == herói
    with pytest.raises(ValueError):
        equity3.expected_value_all_classes(hero_seat=0, villain_ranges={},
                                           rng=rng(), **common)
    with pytest.raises(ValueError):
        equity3.expected_value_all_classes(hero_seat=0, villain_ranges={1: np.zeros(169)},
                                           rng=rng(), **common)
    with pytest.raises(ValueError):
        equity3.expected_value_all_classes(hero_seat=0, villain_ranges={1: r},
                                           commits=[10.0, 10.0], values_by_code=np.zeros(9),
                                           samples=100, rng=rng())
    with pytest.raises(ValueError):
        equity3.expected_value_all_classes(hero_seat=0, villain_ranges={1: r},
                                           commits=[10.0, 10.0], values_by_code=v2,
                                           samples=0, rng=rng())
