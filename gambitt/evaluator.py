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


_B = 13  # base da codificação de desempate


def _encode(cat, t):
    """cat: (n,); t: (n,5) de ranks. Empacota num int64 comparável."""
    v = cat.astype(np.int64) * (_B ** 5)
    for i in range(5):
        v += t[:, i].astype(np.int64) * (_B ** (4 - i))
    return v


def eval7_batch(hands):
    """Força de N mãos de 7 cartas. Entrada (n,7) de cartas 0..51."""
    hands = np.asarray(hands, dtype=np.int64)
    if hands.ndim != 2 or hands.shape[1] != 7:
        raise ValueError(f"esperado shape (n,7), recebido {hands.shape}")
    n = hands.shape[0]
    rows = np.arange(n)
    ranks = hands >> 2
    suits = hands & 3

    rank_counts = np.bincount(
        (rows[:, None] * 13 + ranks).ravel(), minlength=n * 13
    ).reshape(n, 13)
    suit_counts = np.bincount(
        (rows[:, None] * 4 + suits).ravel(), minlength=n * 4
    ).reshape(n, 4)

    rank_mask = ((rank_counts > 0) * (1 << np.arange(13))).sum(axis=1).astype(np.int64)

    has_flush = (suit_counts >= 5).any(axis=1)
    flush_suit = np.argmax(suit_counts >= 5, axis=1)
    in_flush = suits == flush_suit[:, None]
    flush_mask = np.zeros(n, dtype=np.int64)
    for k in range(7):
        bit = np.left_shift(1, ranks[:, k])
        flush_mask |= np.where(in_flush[:, k], bit, 0)

    st_high = straight_high(rank_mask)
    sf_high = np.where(has_flush, straight_high(flush_mask), -1)

    quad = highest_with_count(rank_counts, 4)
    trip = highest_with_count(rank_counts, 3)
    pair1 = highest_with_count(rank_counts, 2)
    pair2 = highest_with_count(rank_counts, 2, exclude=pair1)
    trip2 = highest_with_count(rank_counts, 3, exclude=trip)

    def _without(*rs):
        m = rank_mask.copy()
        for r in rs:
            m &= ~np.where(r >= 0, np.left_shift(1, np.maximum(r, 0)), 0)
        return m

    cat = np.full(n, HIGH_CARD, dtype=np.int64)
    t = np.zeros((n, 5), dtype=np.int64)

    # Da categoria mais fraca para a mais forte: a última atribuição vence.
    hc = top_k_from_mask(rank_mask, 5)
    cat[:] = HIGH_CARD
    t[:] = hc

    is_pair = (pair1 >= 0) & (pair2 < 0) & (trip < 0)
    kick = top_k_from_mask(_without(pair1), 3)
    cat = np.where(is_pair, PAIR, cat)
    t = np.where(is_pair[:, None], np.column_stack([pair1, kick, np.zeros(n, np.int64)]), t)

    is_two_pair = (pair2 >= 0) & (trip < 0)
    kick1 = top_k_from_mask(_without(pair1, pair2), 1)
    cat = np.where(is_two_pair, TWO_PAIR, cat)
    t = np.where(
        is_two_pair[:, None],
        np.column_stack([pair1, pair2, kick1, np.zeros((n, 2), np.int64)]),
        t,
    )

    is_trips = (trip >= 0) & (trip2 < 0) & (highest_with_count(rank_counts, 2, exclude=trip) < 0)
    kick2 = top_k_from_mask(_without(trip), 2)
    cat = np.where(is_trips, TRIPS, cat)
    t = np.where(
        is_trips[:, None],
        np.column_stack([trip, kick2, np.zeros((n, 2), np.int64)]),
        t,
    )

    is_straight = st_high >= 0
    cat = np.where(is_straight, STRAIGHT, cat)
    t = np.where(is_straight[:, None], np.column_stack([st_high, np.zeros((n, 4), np.int64)]), t)

    cat = np.where(has_flush, FLUSH, cat)
    t = np.where(has_flush[:, None], top_k_from_mask(flush_mask, 5), t)

    # Full house: trinca mais alta + melhor par entre (segunda trinca, par).
    boat_pair = np.maximum(trip2, highest_with_count(rank_counts, 2, exclude=trip))
    is_boat = (trip >= 0) & (boat_pair >= 0)
    cat = np.where(is_boat, FULL_HOUSE, cat)
    t = np.where(
        is_boat[:, None],
        np.column_stack([trip, boat_pair, np.zeros((n, 3), np.int64)]),
        t,
    )

    is_quads = quad >= 0
    qk = top_k_from_mask(_without(quad), 1)
    cat = np.where(is_quads, QUADS, cat)
    t = np.where(is_quads[:, None], np.column_stack([quad, qk, np.zeros((n, 3), np.int64)]), t)

    is_sf = sf_high >= 0
    cat = np.where(is_sf, STRAIGHT_FLUSH, cat)
    t = np.where(is_sf[:, None], np.column_stack([sf_high, np.zeros((n, 4), np.int64)]), t)

    return _encode(cat, t)


def eval7(cards_seq):
    """Conveniência para uma única mão de 7 cartas."""
    return int(eval7_batch(np.asarray(cards_seq, dtype=np.int64).reshape(1, 7))[0])
