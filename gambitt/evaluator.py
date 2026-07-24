"""Avaliação de força de mão, vetorizada em numpy.

O valor devolvido por eval7_batch é um inteiro comparável: maior é melhor.
Codificação: cat * 13**5 + t1 * 13**4 + ... + t5, com t1..t5 sendo ranks
de desempate em ordem de importância.
"""

import numpy as np

HIGH_CARD, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)

# (bitmask, rank alto) de cada sequência, da mais forte para a mais fraca.
_STRAIGHTS = [(0b11111 << (hi - 4), hi) for hi in range(12, 3, -1)]
_STRAIGHTS.append(((1 << 12) | 0b1111, 3))          # A2345, o 5 é o rank alto


def highest_bit(m):
    """Rank do bit mais alto ligado em cada máscara; -1 se a máscara é zero."""
    m = np.asarray(m, dtype=np.int64)
    out = np.full(m.shape, -1, dtype=np.int64)
    for r in range(13):
        out = np.where((m >> r) & 1 == 1, r, out)
    return out


def top_k_from_mask(mask, k):
    """Os k maiores ranks presentes na máscara, desc. Preenche com 0 se faltar."""
    mask = np.asarray(mask, dtype=np.int64).copy()
    n = mask.shape[0]
    out = np.zeros((n, k), dtype=np.int64)
    for i in range(k):
        hi = highest_bit(mask)
        out[:, i] = np.maximum(hi, 0)
        clear = np.where(hi >= 0, np.left_shift(1, np.maximum(hi, 0)), 0)
        mask &= ~clear
    return out


def straight_high(mask):
    """Rank alto da melhor sequência contida na máscara; -1 se não houver."""
    mask = np.asarray(mask, dtype=np.int64)
    out = np.full(mask.shape, -1, dtype=np.int64)
    for m, hi in _STRAIGHTS:
        hit = (mask & m) == m
        out = np.where((out < 0) & hit, hi, out)
    return out


def highest_with_count(rank_counts, c, exclude=None):
    """Maior rank cuja contagem é >= c, opcionalmente ignorando um rank por linha."""
    rank_counts = np.asarray(rank_counts, dtype=np.int64)
    out = np.full(rank_counts.shape[0], -1, dtype=np.int64)
    for r in range(13):
        ok = rank_counts[:, r] >= c
        if exclude is not None:
            ok = ok & (np.asarray(exclude, dtype=np.int64) != r)
        out = np.where(ok, r, out)
    return out
