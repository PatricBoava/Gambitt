import numpy as np
import pytest
from gambitt import cards, equity, ranges


def test_matrix_loads_and_is_zero_sum():
    m = equity.matrix()
    assert m.shape == (169, 169)
    assert np.allclose(m + m.T, 1.0, atol=1e-9)


def test_hand_vs_hand_accepts_notation():
    assert equity.hand_vs_hand("AA", "KK") > 0.75
    assert equity.hand_vs_hand("KK", "AA") < 0.25
    assert abs(equity.hand_vs_hand("AA", "AA") - 0.5) < 1e-9


def test_hand_vs_range_against_single_class():
    hand = (cards.parse_card("Ah"), cards.parse_card("Ad"))
    w = ranges.parse_range("KK")
    assert abs(equity.hand_vs_range(hand, w) - equity.hand_vs_hand("AA", "KK")) < 1e-9


def test_hand_vs_range_removes_blockers():
    """Segurando AsKs, o range AA do vilão perde os combos com o ás de espadas."""
    hand = (cards.parse_card("As"), cards.parse_card("Ks"))
    w = ranges.parse_range("AA")
    assert ranges.combo_count(w, dead=hand) == 3.0
    val = equity.hand_vs_range(hand, w)
    assert 0.0 < val < 0.2


def test_hand_vs_range_uses_combo_weighted_average_not_class_dot_product():
    """Discrimina a média por combo de uma dot-product ingênua sobre os 169 pesos.

    KK/AA sozinhos (pocket pairs) não discriminam: todo combo sobrevivente de
    um pocket pair mapeia para a MESMA classe, então uma implementação ingênua
    (`weights @ matrix()[hi] / weights.sum()`, sem laço por combo) bateria com
    a média correta nos testes acima — o defeito que este teste existe para
    prevenir passaria despercebido. Aqui o range mistura AA (o bloqueador
    AsAh do herói mata 5 dos 6 combos, só sobra AdAc) com 72o (nenhum combo
    tem ás, sobram os 12 intactos). A média correta pondera por COMBO
    sobrevivente, não por classe, e o gap entre as duas contas é grande o
    bastante (~16 pontos percentuais) para não ser confundido com ruído de
    ponto flutuante.
    """
    hand = (cards.parse_card("As"), cards.parse_card("Ah"))
    w = ranges.parse_range("AA, 72o")
    blocked = set(hand)

    aa_idx = cards.hand_class_index("AA")
    o72_idx = cards.hand_class_index("72o")

    w_aa_only = np.zeros(169)
    w_aa_only[aa_idx] = 1.0
    w_72o_only = np.zeros(169)
    w_72o_only[o72_idx] = 1.0

    n_aa = ranges.combo_count(w_aa_only, dead=blocked)
    n_72o = ranges.combo_count(w_72o_only, dead=blocked)
    assert n_aa == 1.0
    assert n_72o == 12.0

    m = equity.matrix()
    m_aa_aa = m[aa_idx, aa_idx]
    m_aa_72o = m[aa_idx, o72_idx]

    # Valor correto: média ponderada pelos combos que sobrevivem ao bloqueador.
    expected = (n_aa * m_aa_aa + n_72o * m_aa_72o) / (n_aa + n_72o)
    # Valor ingênuo: dot-product direto sobre os pesos por CLASSE (169,), sem
    # laço por combo e sem correção de bloqueador nenhuma — o bug que este
    # teste existe para pegar.
    naive = (w[aa_idx] * m_aa_aa + w[o72_idx] * m_aa_72o) / (w[aa_idx] + w[o72_idx])

    actual = equity.hand_vs_range(hand, w)

    assert abs(actual - expected) < 1e-9
    # NÃO REMOVER: é esta asserção que prova que o teste discrimina a
    # implementação certa (por combo) da ingênua (dot-product por classe).
    # Sem ela, um refactor que trocasse o laço de hand_vs_range por
    # `weights @ matrix()[hi] / weights.sum()` passaria verde silenciosamente.
    assert abs(actual - naive) > 0.1


def test_hand_vs_range_rejects_empty_range():
    hand = (cards.parse_card("As"), cards.parse_card("Ah"))
    with pytest.raises(ValueError):
        equity.hand_vs_range(hand, ranges.parse_range(""))


def test_hand_vs_range_rejects_range_emptied_by_blockers():
    """AA contra AA: as quatro cartas do herói matam todos os combos restantes."""
    hand = (cards.parse_card("As"), cards.parse_card("Ah"))
    w = np.zeros(169)
    w[cards.hand_class_index("AA")] = 1.0
    dead = [cards.parse_card("Ad"), cards.parse_card("Ac")]
    with pytest.raises(ValueError):
        equity.hand_vs_range(hand, w, dead=dead)


def test_class_ordering_is_a_permutation_led_by_aces():
    order = equity.class_ordering()
    assert sorted(order) == list(range(169))
    assert order[0] == cards.hand_class_index("AA")
    assert order[-1] in (cards.hand_class_index("32o"), cards.hand_class_index("72o"))


def test_availability_matrix_matches_brute_force_on_a_sample():
    A = equity.availability_matrix()
    i = cards.hand_class_index("AKs")
    j = cards.hand_class_index("AA")
    combos_i = cards.expand_class(i)
    total = 0
    for a in combos_i:
        total += sum(1 for b in cards.expand_class(j) if b[0] not in a and b[1] not in a)
    assert abs(A[i, j] - total / len(combos_i)) < 1e-9


def test_availability_of_full_range_is_1225():
    """Fixadas as duas cartas do herói, sobram C(50,2) = 1225 combos."""
    A = equity.availability_matrix()
    assert np.allclose(A.sum(axis=1), 1225.0)


def _reset_equity_cache(monkeypatch, path):
    """Aponta _MATRIX_PATH para `path` e zera o cache de módulo.

    Necessário porque `_load()` cacheia `_eq`/`_tie` em globals de módulo: sem
    zerar o cache, um teste que troca `_MATRIX_PATH` para um arquivo temporário
    correria o risco de herdar a matriz real já carregada por um teste anterior,
    mascarando a falha esperada. `monkeypatch` restaura os três atributos ao
    valor original automaticamente ao fim do teste, mesmo que ele falhe.
    """
    monkeypatch.setattr(equity, "_MATRIX_PATH", path)
    monkeypatch.setattr(equity, "_eq", None)
    monkeypatch.setattr(equity, "_tie", None)


def test_missing_equity_matrix_when_file_absent(tmp_path, monkeypatch):
    """_load() falha alto quando o arquivo .npz simplesmente não existe."""
    _reset_equity_cache(monkeypatch, tmp_path / "nao_existe.npz")
    with pytest.raises(equity.MissingEquityMatrix, match="tools.build_equity_matrix"):
        equity.matrix()


def test_missing_equity_matrix_when_file_is_corrupt(tmp_path, monkeypatch):
    """_load() falha alto quando o caminho existe mas não é um .npz válido."""
    bad = tmp_path / "corrompido.npz"
    bad.write_bytes(b"isto nao e um arquivo npz valido")
    _reset_equity_cache(monkeypatch, bad)
    with pytest.raises(equity.MissingEquityMatrix, match="tools.build_equity_matrix"):
        equity.matrix()


def test_missing_equity_matrix_when_shape_is_wrong(tmp_path, monkeypatch):
    """_load() falha alto quando o .npz é válido mas o shape não é (169, 169)."""
    bad = tmp_path / "shape_errado.npz"
    np.savez(bad, equity=np.zeros((5, 5)), tie=np.zeros((169, 169)))
    _reset_equity_cache(monkeypatch, bad)
    with pytest.raises(equity.MissingEquityMatrix, match="tools.build_equity_matrix"):
        equity.matrix()
