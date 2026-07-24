"""Representação de cartas e das 169 classes canônicas de mão inicial."""

import numbers

RANKS = "23456789TJQKA"      # índice 0..12, 0 == '2'
SUITS = "cdhs"               # índice 0..3


def _check_class_index(idx):
    """Valida um índice de classe de mão, aceitando int e inteiros numpy.

    Retorna o índice como int puro, rejeitando floats e tipos não-integrais
    com ValueError. Garante que operações downstream sempre produzem int,
    nunca float ou escalares numpy.
    """
    if not isinstance(idx, numbers.Integral):
        raise ValueError(f"índice de classe inválido: {idx!r}")
    idx_int = int(idx)
    if not 0 <= idx_int < 169:
        raise ValueError(f"índice de classe inválido: {idx!r}")
    return idx_int


def parse_card(s):
    """'As' -> 51. Carta é rank * 4 + suit."""
    if not isinstance(s, str) or len(s) != 2:
        raise ValueError(f"carta inválida: {s!r}")
    r = RANKS.find(s[0].upper())
    su = SUITS.find(s[1].lower())
    if r < 0 or su < 0:
        raise ValueError(f"carta inválida: {s!r}")
    return r * 4 + su


def card_str(c):
    if not isinstance(c, int) or not 0 <= c < 52:
        raise ValueError(f"índice de carta inválido: {c!r}")
    return RANKS[c >> 2] + SUITS[c & 3]


def card_rank(c):
    return c >> 2


def card_suit(c):
    return c & 3


def _rank_of(ch):
    r = RANKS.find(ch.upper())
    if r < 0:
        raise ValueError(f"rank inválido: {ch!r}")
    return r


def hand_class_index(notation):
    """'AKs' -> 1. Índice i*13+j com i,j descendentes (0 == A)."""
    if not isinstance(notation, str):
        raise ValueError(f"notação inválida: {notation!r}")
    n = notation.strip()
    if len(n) < 2:
        raise ValueError(f"notação inválida: {notation!r}")
    r1, r2 = _rank_of(n[0]), _rank_of(n[1])
    suffix = n[2:].lower()
    hi, lo = max(r1, r2), min(r1, r2)
    if hi == lo:
        if suffix:
            raise ValueError(f"par não aceita sufixo: {notation!r}")
        d = 12 - hi
        return d * 13 + d
    if suffix == "s":
        return (12 - hi) * 13 + (12 - lo)
    if suffix == "o":
        return (12 - lo) * 13 + (12 - hi)
    raise ValueError(f"sufixo deve ser 's' ou 'o': {notation!r}")


def hand_class_str(idx):
    idx = _check_class_index(idx)
    i, j = divmod(idx, 13)
    hi_r, lo_r = 12 - min(i, j), 12 - max(i, j)
    base = RANKS[hi_r] + RANKS[lo_r]
    if i == j:
        return base
    return base + ("s" if i < j else "o")


def expand_class(idx):
    """Combos concretos da classe: 6 (par), 4 (suited) ou 12 (offsuit)."""
    idx = _check_class_index(idx)
    i, j = divmod(idx, 13)
    hi_r, lo_r = 12 - min(i, j), 12 - max(i, j)
    out = []
    if i == j:
        for s1 in range(4):
            for s2 in range(s1 + 1, 4):
                out.append((hi_r * 4 + s1, hi_r * 4 + s2))
    elif i < j:
        for s in range(4):
            out.append((hi_r * 4 + s, lo_r * 4 + s))
    else:
        for s1 in range(4):
            for s2 in range(4):
                if s1 != s2:
                    out.append((hi_r * 4 + s1, lo_r * 4 + s2))
    return out


def combo_class_index(c1, c2):
    """Inverso de expand_class: duas cartas concretas -> índice de classe."""
    if c1 == c2:
        raise ValueError("combo com carta repetida")
    r1, r2 = card_rank(c1), card_rank(c2)
    hi, lo = max(r1, r2), min(r1, r2)
    if r1 == r2:
        d = 12 - hi
        return d * 13 + d
    if card_suit(c1) == card_suit(c2):
        return (12 - hi) * 13 + (12 - lo)
    return (12 - lo) * 13 + (12 - hi)
