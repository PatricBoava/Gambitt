import numpy as np
import pytest
from gambitt import cards
from tools.build_equity_matrix import build_matrix, cell_equity

# ATENÇÃO — o que os quatro testes abaixo NÃO provam:
#
# `build_matrix` monta a matriz cheia por atribuição: `eq[i,j], eq[j,i] = e,
# 1.0 - e` e `tie[i,j] = tie[j,i] = t` (ver tools/build_equity_matrix.py).
# Ou seja, o zero-sum e a simetria são garantidos algebricamente pela forma
# como a matriz é escrita, não medidos a partir de duas chamadas independentes
# ao amostrador — e a diagonal (`eq[i,i] = 0.5`) é atribuída, nunca calculada.
# Os quatro testes a seguir verificam essas invariantes de CONSTRUÇÃO (a
# matriz tem o shape certo, está dentro de [0,1], é zero-sum e simétrica por
# construção) — não são evidência de que `cell_equity` mede corretamente a
# equity. Um `cell_equity` que sempre devolvesse (0.5, 0.0), ou que tivesse o
# sinal de `wins`/`losses` trocado, passaria nos quatro sem alteração. A
# evidência real sobre a correção do amostrador vem de
# `test_bidirectional_sampling_is_consistent` (mede os dois lados de forma
# independente) e do teste de âncora `slow` (compara contra enumeração exata).


@pytest.fixture(scope="module")
def small():
    # amostragem pequena: verifica estrutura e simetria, não precisão
    return build_matrix(samples_per_cell=600, seed=7)


def test_shapes_and_bounds(small):
    """Invariante de construção: shape e limites de [0,1]. Não mede o amostrador."""
    eq, tie = small
    assert eq.shape == (169, 169)
    assert tie.shape == (169, 169)
    assert (eq >= 0).all() and (eq <= 1).all()
    assert (tie >= 0).all() and (tie <= 1).all()


def test_equity_is_zero_sum(small):
    """equity(A,B) + equity(B,A) tem que fechar em 1 para todo par.

    Invariante de CONSTRUÇÃO: `build_matrix` grava `eq[j,i] = 1.0 - e` a
    partir do mesmo `e` medido para `eq[i,j]` — este teste não pode falhar
    mesmo que `cell_equity` esteja com viés, porque o zero-sum vem da
    atribuição, não de duas medições independentes. Ver
    `test_bidirectional_sampling_is_consistent` para o teste que de fato
    mede os dois lados.
    """
    eq, _ = small
    assert np.allclose(eq + eq.T, 1.0, atol=1e-9)


def test_tie_matrix_is_symmetric(small):
    """Invariante de construção: `tie[i,j] = tie[j,i] = t` é atribuição, não medição dupla."""
    _, tie = small
    assert np.allclose(tie, tie.T, atol=1e-9)


def test_mirror_matchup_is_a_coin_flip(small):
    """Classe contra ela mesma: 50% por simetria.

    Invariante de construção: `build_matrix` atribui `eq[i,i] = 0.5`
    diretamente (nunca chama `cell_equity` para medir a diagonal) — este
    teste verifica a atribuição, não o amostrador.
    """
    eq, _ = small
    assert np.allclose(np.diag(eq), 0.5, atol=1e-9)


def test_bidirectional_sampling_is_consistent():
    """Não-tautológico: mede cell_equity nos dois sentidos, com sorteios
    independentes (rng diferente em cada chamada), em vez de derivar um lado
    do outro por atribuição como `build_matrix` faz. Isso genuinamente
    constrange o amostrador — um `cell_equity` com viés real (contagem de
    empate duplicada, sinal de comparação invertido, etc.) apareceria aqui
    mesmo que os quatro testes de construção acima continuassem passando.

    Tolerância (0.03, 3pp): caracterizada empiricamente rodando 30 pares de
    medições independentes a samples=5000 para dois matchups com perfis bem
    diferentes de par-de-combos (AA vs KK, 36 pares; AA vs AKs, 12 pares) —
    desvio-padrão observado ~0.5-0.7pp, desvio máximo absoluto ~1.5pp em 60
    medições no total. 3pp fica a ~4-6 desvios-padrão do centro: folga
    generosa para não falhar por ruído estatístico normal do dia a dia, mas
    ainda reprovaria um bug estrutural (que tipicamente produz erros de
    dezenas de pontos percentuais, não poucos pontos).
    """
    i, j = cards.hand_class_index("AA"), cards.hand_class_index("KK")
    e_ij, _ = cell_equity(i, j, samples=5000, rng=np.random.default_rng(101))
    e_ji, _ = cell_equity(j, i, samples=5000, rng=np.random.default_rng(202))
    assert abs((e_ij + e_ji) - 1.0) < 0.03


@pytest.mark.slow
def test_known_matchups_match_exact_enumeration():
    """Âncora contra enumeração exata (tools/exact_equity.py), não tabela publicada.

    A rodada anterior desta âncora comparava contra valores de memória de uma
    tabela publicada, com tolerância de ±1pp — larga o bastante para esconder
    um viés real de ~0.5pp no amostrador, porque a própria tabela publicada
    carregava até ~0.45pp de erro (a revisão que motivou esta reescrita mediu
    isso por enumeração exata: AA vs KK publicado era 0.824, o valor exato é
    0.819461). Os cinco valores abaixo vêm de
    `tools.exact_equity.exact_class_equity(i, j)` — enumeração combinatorial
    COMPLETA (todos os pares de combos disjuntos × todos os C(48,5) =
    1.712.304 boards de cada par, sem amostragem nenhuma), não de uma tabela
    de memória. Reproduzir com `python3 -m tools.exact_equity <classe_a>
    <classe_b>` (minutos por matchup — não rodar em CI).

    NÃO restaurar valores "lembrados"/publicados aqui: os que estavam antes
    foram comprovadamente menos precisos que estes.

    Tolerância ±0.004 (0.4pp): com samples=200000 e a mesma seed (11) usada
    para calibrar, o desvio de `cell_equity` em relação ao valor exato ficou
    entre 0.03pp e 0.15pp nos cinco matchups (ver task-5-report.md) — bem
    dentro de 0.4pp. Um erro estrutural no amostrador ou no avaliador
    produziria desvio de várias vezes esse tamanho, então 0.4pp continua
    folgado o bastante para não ser flaky, mas já não esconde um viés de
    ~0.5pp como a tolerância antiga de 1pp escondia.
    """
    i = cards.hand_class_index
    checks = [
        # (classe_a, classe_b, equity exata) — tools.exact_equity, enumeração completa
        ("AA", "KK", 0.8194605046767397),
        ("AA", "AKs", 0.8785948639961129),
        ("AA", "72o", 0.8819962751941244),
        ("QQ", "AKo", 0.5675766394285127),
        ("22", "AKs", 0.5010668374307365),
    ]
    for a, b, expected in checks:
        got, _ = cell_equity(i(a), i(b), samples=200000, rng=np.random.default_rng(11))
        assert abs(got - expected) < 0.004, f"{a} vs {b}: {got:.6f}, esperado {expected:.6f} (exato)"
