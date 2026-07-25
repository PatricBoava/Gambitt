"""Leitura da matriz de equity preflop e cálculo contra ranges."""

from pathlib import Path

import numpy as np

from . import cards, ranges

DATA = Path(__file__).resolve().parent.parent / "data"
_MATRIX_PATH = DATA / "preflop_equity.npz"

_eq = None
_tie = None
_avail = None


class MissingEquityMatrix(Exception):
    """A matriz de equity não existe ou está corrompida."""


def _load():
    global _eq, _tie
    if _eq is not None:
        return
    if not _MATRIX_PATH.exists():
        raise MissingEquityMatrix(
            f"matriz de equity ausente em {_MATRIX_PATH}. "
            "Rode: python3 -m tools.build_equity_matrix"
        )
    try:
        z = np.load(_MATRIX_PATH)
        eq, tie = z["equity"], z["tie"]
    except Exception as exc:
        raise MissingEquityMatrix(
            f"matriz de equity ilegível em {_MATRIX_PATH}: {exc}. "
            "Rode: python3 -m tools.build_equity_matrix"
        ) from exc
    if eq.shape != (169, 169) or tie.shape != (169, 169):
        raise MissingEquityMatrix(
            f"matriz com shape inesperado: {eq.shape}. "
            "Rode: python3 -m tools.build_equity_matrix"
        )
    _eq, _tie = eq, tie


def matrix():
    _load()
    return _eq


def tie_matrix():
    _load()
    return _tie


def _as_index(x):
    return x if isinstance(x, (int, np.integer)) else cards.hand_class_index(x)


def hand_vs_hand(a, b):
    """Equity da classe a contra a classe b, ignorando bloqueadores."""
    return float(matrix()[_as_index(a), _as_index(b)])


def hand_vs_range(hand, weights, dead=()):
    """Equity de um combo concreto contra um range, com bloqueadores removidos."""
    c1, c2 = hand
    hi = cards.combo_class_index(c1, c2)
    blocked = set(dead) | {c1, c2}
    m = matrix()
    num = den = 0.0
    for combo, w in ranges.to_combos(weights, blocked):
        num += w * m[hi, cards.combo_class_index(*combo)]
        den += w
    if den <= 0:
        raise ValueError("range vazio após remoção de bloqueadores")
    return num / den


def class_ordering():
    """As 169 classes em ordem decrescente de equity contra mão aleatória."""
    m = matrix()
    counts = np.array([len(cards.expand_class(i)) for i in range(169)], dtype=float)
    avg = (m * counts).sum(axis=1) / counts.sum()
    return [int(i) for i in np.argsort(-avg, kind="stable")]


def availability_matrix():
    """A[i,j]: combos da classe j disponíveis, em média, dado um combo da classe i."""
    global _avail
    if _avail is not None:
        return _avail
    expanded = [cards.expand_class(i) for i in range(169)]
    A = np.zeros((169, 169))
    for i in range(169):
        ci = expanded[i]
        for j in range(169):
            total = 0
            for a in ci:
                for b in expanded[j]:
                    if b[0] not in a and b[1] not in a:
                        total += 1
            A[i, j] = total / len(ci)
    _avail = A
    return A
