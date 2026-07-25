"""Gera data/preflop_equity.npz — a matriz de equity 169x169 do all-in preflop.

Roda uma vez; o artefato é versionado. Tudo no motor consome esta tabela, então
um erro aqui se propaga em silêncio — os testes de âncora são obrigatórios.

Nota de performance: a amostragem é estratificada por par de combos disjuntos
(ver `cell_equity`), mas cada par acumula suas linhas de hero/vilão em listas e
o avaliador é chamado só duas vezes por célula (uma para hero, uma para vilão),
em vez de uma vez por par. Com ~100 pares por célula e 14365 células, chamar
`eval7_batch` por par faz o overhead de chamada pequena em numpy dominar o
tempo total; concatenar tudo e avaliar em lote elimina isso sem alterar a
matemática — a estratificação (fatia igual de amostras por par, sorteada do
deck de 48 cartas daquele par) e a contagem de vitórias/empates continuam
exatamente as mesmas, só a forma como os arrays chegam ao avaliador muda.
"""

import argparse
from pathlib import Path

import numpy as np

from gambitt import cards
from gambitt.evaluator import eval7_batch

DATA = Path(__file__).resolve().parent.parent / "data"


def _disjoint_combo_pairs(i, j):
    """Pares (combo_i, combo_j) sem carta em comum."""
    out = []
    for a in cards.expand_class(i):
        for b in cards.expand_class(j):
            if a[0] not in b and a[1] not in b:
                out.append((a, b))
    return out


def _sample_boards(deck, n, rng):
    """n boards de 5 cartas distintas, sorteadas do deck dado.

    A rejeição de duplicatas é vetorizada: cada linha sorteada é ordenada e
    mantida só se as diferenças sucessivas forem todas positivas — equivalente
    a exigir 5 valores distintos, mas sem laço Python por linha (o laço por
    linha, com centenas de milhões de linhas somadas em todas as células,
    dominava o tempo de build).
    """
    size = len(deck)
    out = np.empty((0, 5), dtype=np.int64)
    while out.shape[0] < n:
        draw = rng.integers(0, size, size=(int((n - out.shape[0]) * 1.4) + 16, 5))
        s = np.sort(draw, axis=1)
        ok = (np.diff(s, axis=1) > 0).all(axis=1)
        out = np.concatenate([out, deck[draw[ok]]])
    return out[:n]


def cell_equity(i, j, samples, rng):
    """(equity da classe i, probabilidade de empate) na célula (i,j).

    Estratificado por par de combos disjuntos: cada par recebe uma fatia igual
    do orçamento de amostras, sorteada do próprio deck de 48 cartas (as 4
    cartas do par ficam de fora). Isso elimina a variância entre combinações
    de naipes, que é a maior fonte de ruído na amostragem.

    Cada par contribui suas linhas de hero e de vilão para duas listas; o
    avaliador roda uma única vez sobre a concatenação de todos os pares da
    célula (duas chamadas a `eval7_batch` no total, não uma por par). As
    contagens de vitória/empate são as mesmas que somar por par — só a forma
    da chamada ao avaliador muda.
    """
    pairs = _disjoint_combo_pairs(i, j)
    if not pairs:
        # só ocorre entre uma classe e ela mesma quando não sobra combo disjunto
        return 0.5, 1.0
    per_pair = max(1, samples // len(pairs))
    hero_chunks = []
    villain_chunks = []
    total = 0
    for (a, b) in pairs:
        used = {a[0], a[1], b[0], b[1]}
        deck = np.array([c for c in range(52) if c not in used], dtype=np.int64)
        boards = _sample_boards(deck, per_pair, rng)
        m = boards.shape[0]
        ha = np.empty((m, 7), dtype=np.int64)
        ha[:, 0], ha[:, 1] = a[0], a[1]
        ha[:, 2:] = boards
        hb = np.empty((m, 7), dtype=np.int64)
        hb[:, 0], hb[:, 1] = b[0], b[1]
        hb[:, 2:] = boards
        hero_chunks.append(ha)
        villain_chunks.append(hb)
        total += m
    hero = np.concatenate(hero_chunks, axis=0)
    villain = np.concatenate(villain_chunks, axis=0)
    va = eval7_batch(hero)
    vb = eval7_batch(villain)
    wins = int((va > vb).sum())
    ties = int((va == vb).sum())
    return (wins + 0.5 * ties) / total, ties / total


def build_matrix(samples_per_cell=40000, seed=20260724, progress=None):
    rng = np.random.default_rng(seed)
    eq = np.zeros((169, 169))
    tie = np.zeros((169, 169))
    for i in range(169):
        for j in range(i, 169):
            if i == j:
                # por simetria; o empate é medido, a equity é exatamente 0.5
                _, t = cell_equity(i, j, samples_per_cell, rng)
                eq[i, j] = 0.5
                tie[i, j] = t
                continue
            e, t = cell_equity(i, j, samples_per_cell, rng)
            eq[i, j], eq[j, i] = e, 1.0 - e
            tie[i, j] = tie[j, i] = t
        if progress:
            progress(i + 1, 169)
    return eq, tie


def main():
    ap = argparse.ArgumentParser(description="gera a matriz de equity preflop")
    ap.add_argument("--samples", type=int, default=40000,
                    help=(
                        "amostras-alvo por célula (default 40000). O erro real "
                        "depende de quantos pares de combos disjuntos o matchup "
                        "tem — matchups com poucos pares (ex.: par contra par, "
                        "36 pares) recebem mais amostras por par mas se "
                        "beneficiam menos da estratificação entre naipes. No "
                        "artefato gerado com este default, o desvio contra "
                        "enumeração exata (tools/exact_equity.py) ficou entre "
                        "~0.01pp e ~0.48pp nos cinco matchups de âncora "
                        "conhecidos, com o pior caso em AA vs KK (36 pares); "
                        "matchups com muitos pares (suited/offsuit) tendem a "
                        "ficar bem abaixo disso. Ver o teste de âncora "
                        "(tests/test_build_equity_matrix.py, marca slow, "
                        "tolerância 0.4pp a samples=200000) e task-5-report.md "
                        "para a tabela completa de desvios medidos."
                    ))
    ap.add_argument("--seed", type=int, default=20260724)
    ap.add_argument("--out", type=Path, default=DATA / "preflop_equity.npz")
    a = ap.parse_args()

    def show(done, total):
        print(f"\r{done}/{total} classes", end="", flush=True)

    eq, tie = build_matrix(a.samples, a.seed, progress=show)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # A chave `samples` do .npz grava o valor SOLICITADO (a.samples), não o
    # total realizado por célula. Dentro de cell_equity, per_pair = max(1,
    # samples // len(pairs)) arredonda por par de combos e depois soma
    # per_pair * len(pairs); esse total realizado varia célula a célula (mais
    # pares "perdem" menos amostras ao arredondamento; poucos pares podem
    # perder proporcionalmente mais) e não é o mesmo número em toda a matriz.
    # Quem for calcular intervalo de confiança a partir deste escalar deve
    # tratá-lo como uma meta por célula, não como a contagem exata.
    np.savez_compressed(a.out, equity=eq, tie=tie,
                        samples=a.samples, seed=a.seed)
    print(f"\ngravado em {a.out}")


if __name__ == "__main__":
    main()
