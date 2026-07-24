"""Avaliador de referência: lento, óbvio, escrito para ser lido e conferido."""

from collections import Counter
from itertools import combinations


def naive_eval5(cs):
    """Devolve (categoria, [desempates]). Comparável por tupla."""
    ranks = sorted((c >> 2 for c in cs), reverse=True)
    suits = [c & 3 for c in cs]
    counts = Counter(ranks)
    order = sorted(counts.items(), key=lambda kv: (-kv[1], -kv[0]))
    pattern = [n for _, n in order]
    tie = [r for r, _ in order]

    flush = len(set(suits)) == 1
    uniq = sorted(set(ranks), reverse=True)
    sh = -1
    if len(uniq) == 5:
        if uniq[0] - uniq[4] == 4:
            sh = uniq[0]
        elif uniq == [12, 3, 2, 1, 0]:
            sh = 3

    if flush and sh >= 0:
        return (8, [sh])
    if pattern[0] == 4:
        return (7, tie)
    if pattern[:2] == [3, 2]:
        return (6, tie)
    if flush:
        return (5, ranks)
    if sh >= 0:
        return (4, [sh])
    if pattern[0] == 3:
        return (3, tie)
    if pattern[:2] == [2, 2]:
        return (2, tie)
    if pattern[0] == 2:
        return (1, tie)
    return (0, ranks)


def naive_eval7(cs):
    return max(naive_eval5(list(five)) for five in combinations(cs, 5))
