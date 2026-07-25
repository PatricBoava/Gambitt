"""Equity exata classe-vs-classe por enumeração combinatorial completa.

`tools/build_equity_matrix.py` estima a matriz 169x169 via amostragem
estratificada por par de combos (`cell_equity`) — rápido o bastante para gerar
a matriz inteira, mas sujeito a ruído estatístico por célula. Esta ferramenta
não amostra nada: para um par de classes, enumera TODOS os pares de combos
disjuntos e, para cada par, todos os C(48,5) = 1.712.304 boards possíveis do
deck de 48 cartas restante, avaliados em blocos com `eval7_batch`. O resultado
é o valor de verdade contra o qual `cell_equity` é calibrada.

É lenta por design — um matchup com muitos pares de combos disjuntos (uma
classe offsuit contra outra, até 144 pares) pode levar minutos. Por isso NÃO é
importada pela suíte de testes rápida (`-m "not slow"`); serve para calibrar o
teste de âncora (`tests/test_build_equity_matrix.py`, marca `slow`) e para
verificação pontual via CLI, não para rodar em CI.
"""

import argparse
import itertools
import math

import numpy as np

from gambitt import cards
from gambitt.evaluator import eval7_batch
from tools.build_equity_matrix import _disjoint_combo_pairs

# C(48,5): boards possíveis do deck de 48 cartas que sobra após reservar as 4
# cartas de um par de combos (2 do hero, 2 do vilão). Documentado aqui só como
# referência de escala — o valor real usado no código vem de math.comb(len(deck), 5).
TOTAL_BOARDS_PER_PAIR = math.comb(48, 5)


def _all_boards(deck):
    """Todos os C(len(deck),5) boards de 5 cartas distintas do deck dado, como (N,5)."""
    n = math.comb(len(deck), 5)
    flat = np.fromiter(
        itertools.chain.from_iterable(itertools.combinations(deck, 5)),
        dtype=np.int64,
        count=n * 5,
    )
    return flat.reshape(n, 5)


def _pair_exact(a, b, chunk):
    """(wins, ties, total) exatos para um par de combos (a, b), sem amostragem.

    Enumera todo o deck de 48 cartas restante via `_all_boards` e avalia em
    blocos de até `chunk` boards por vez (evita materializar arrays (n,7)
    gigantes de uma vez para pares com C(48,5) = 1.712.304 boards).
    """
    used = {a[0], a[1], b[0], b[1]}
    deck = [c for c in range(52) if c not in used]
    boards = _all_boards(deck)
    total = boards.shape[0]
    wins = ties = 0
    for start in range(0, total, chunk):
        block = boards[start:start + chunk]
        m = block.shape[0]
        ha = np.empty((m, 7), dtype=np.int64)
        ha[:, 0], ha[:, 1] = a[0], a[1]
        ha[:, 2:] = block
        hb = np.empty((m, 7), dtype=np.int64)
        hb[:, 0], hb[:, 1] = b[0], b[1]
        hb[:, 2:] = block
        va, vb = eval7_batch(ha), eval7_batch(hb)
        wins += int((va > vb).sum())
        ties += int((va == vb).sum())
    return wins, ties, total


def exact_class_equity(i, j, chunk=200_000):
    """Equity exata de i contra j, sem amostragem.

    Enumera todos os pares de combos disjuntos entre as classes i e j (mesma
    enumeração usada por `cell_equity`, via `_disjoint_combo_pairs` — a
    incerteza que esta ferramenta elimina é a do sorteio de *boards*, não a da
    enumeração de combos, que já é exaustiva e determinística nos dois casos).
    Para cada par, enumera exaustivamente os C(48,5) boards do deck restante
    e soma vitórias/empates/total. O resultado é a média ponderada pela
    contagem de boards sobre todos os pares — como cada par contribui o mesmo
    número de boards (C(48,5), fixo), isso equivale à média simples entre
    pares, mas a soma ponderada generaliza sem exigir essa igualdade.

    Devolve (equity, tie). Lento por design: cada par de combos avalia
    1.712.304 boards; classes com muitos pares disjoints (offsuit contra
    offsuit, até 144 pares) podem levar minutos.
    """
    pairs = _disjoint_combo_pairs(i, j)
    if not pairs:
        # mesmo caso especial de cell_equity: só ocorre entre uma classe e ela
        # mesma quando não sobra combo disjunto.
        return 0.5, 1.0
    wins = ties = total = 0
    for (a, b) in pairs:
        w, t, n = _pair_exact(a, b, chunk)
        wins += w
        ties += t
        total += n
    return (wins + 0.5 * ties) / total, ties / total


def main():
    ap = argparse.ArgumentParser(
        description="equity exata classe-vs-classe por enumeração combinatorial completa (sem amostragem)"
    )
    ap.add_argument("class_a", help="notação da classe do hero, ex.: AA, AKs, 72o")
    ap.add_argument("class_b", help="notação da classe do vilão")
    ap.add_argument("--chunk", type=int, default=200_000,
                    help="tamanho do bloco de boards avaliado por chamada a eval7_batch (default 200000)")
    a = ap.parse_args()
    i = cards.hand_class_index(a.class_a)
    j = cards.hand_class_index(a.class_b)
    equity, tie = exact_class_equity(i, j, chunk=a.chunk)
    print(f"{a.class_a} vs {a.class_b}: equity={equity!r} tie={tie!r}")


if __name__ == "__main__":
    main()
