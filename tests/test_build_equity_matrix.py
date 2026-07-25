import numpy as np
import pytest
from gambitt import cards
from tools.build_equity_matrix import build_matrix, cell_equity


@pytest.fixture(scope="module")
def small():
    # amostragem pequena: verifica estrutura e simetria, não precisão
    return build_matrix(samples_per_cell=600, seed=7)


def test_shapes_and_bounds(small):
    eq, tie = small
    assert eq.shape == (169, 169)
    assert tie.shape == (169, 169)
    assert (eq >= 0).all() and (eq <= 1).all()
    assert (tie >= 0).all() and (tie <= 1).all()


def test_equity_is_zero_sum(small):
    """equity(A,B) + equity(B,A) tem que fechar em 1 para todo par."""
    eq, _ = small
    assert np.allclose(eq + eq.T, 1.0, atol=1e-9)


def test_tie_matrix_is_symmetric(small):
    _, tie = small
    assert np.allclose(tie, tie.T, atol=1e-9)


def test_mirror_matchup_is_a_coin_flip(small):
    """Classe contra ela mesma: 50% por simetria."""
    eq, _ = small
    assert np.allclose(np.diag(eq), 0.5, atol=1e-9)


@pytest.mark.slow
def test_known_matchups_match_published_values():
    """Âncora externa. Tolerância de ±1pp: erro estrutural seria de 5pp ou mais.

    Mede só as cinco células checadas (via `cell_equity`, não `build_matrix`
    inteiro) a alta contagem de amostras — o resto da matriz já é coberto
    estruturalmente pelos testes rápidos acima.
    """
    i = cards.hand_class_index
    checks = [
        ("AA", "KK", 0.824),
        ("AA", "AKs", 0.872),
        ("AA", "72o", 0.877),
        ("QQ", "AKo", 0.570),
        ("22", "AKs", 0.500),
    ]
    for a, b, expected in checks:
        got, _ = cell_equity(i(a), i(b), samples=200000, rng=np.random.default_rng(11))
        assert abs(got - expected) < 0.01, f"{a} vs {b}: {got:.4f}, esperado ~{expected}"
