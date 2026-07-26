"""Ranges como vetor de 169 pesos, notação padrão e expansão para combos."""

import numpy as np

from . import cards

TOTAL_COMBOS = 1326


def _rank_of(ch):
    r = cards.RANKS.find(ch.upper())
    if r < 0:
        raise ValueError(f"rank inválido: {ch!r}")
    return r


def _expand_plus(base):
    r1, r2 = _rank_of(base[0]), _rank_of(base[1])
    suffix = base[2:].lower()
    hi, lo = max(r1, r2), min(r1, r2)
    if hi == lo:
        if suffix:
            raise ValueError(f"par não aceita sufixo: {base!r}+")
        return [cards.hand_class_index(cards.RANKS[r] * 2) for r in range(hi, 13)]
    return [
        cards.hand_class_index(cards.RANKS[hi] + cards.RANKS[l] + suffix)
        for l in range(lo, hi)
    ]


def _expand_dash(a, b):
    ra1, ra2 = _rank_of(a[0]), _rank_of(a[1])
    rb1, rb2 = _rank_of(b[0]), _rank_of(b[1])
    if ra1 == ra2 and rb1 == rb2:
        lo, hi = min(ra1, rb1), max(ra1, rb1)
        return [cards.hand_class_index(cards.RANKS[r] * 2) for r in range(lo, hi + 1)]
    if ra1 == ra2 or rb1 == rb2:
        raise ValueError(f"faixa mistura par e não-par: {a}-{b}")
    sa, sb = a[2:].lower(), b[2:].lower()
    if sa != sb or sa not in ("s", "o"):
        raise ValueError(f"faixa exige o mesmo sufixo 's' ou 'o': {a}-{b}")
    hia, loa = max(ra1, ra2), min(ra1, ra2)
    hib, lob = max(rb1, rb2), min(rb1, rb2)
    if hia != hib:
        raise ValueError(f"faixa exige a mesma carta alta: {a}-{b}")
    lo, hi = min(loa, lob), max(loa, lob)
    return [
        cards.hand_class_index(cards.RANKS[hia] + cards.RANKS[l] + sa)
        for l in range(lo, hi + 1)
    ]


def _expand_token(tok):
    if "-" in tok:
        lo_s, _, hi_s = tok.partition("-")
        lo_s = lo_s.strip()
        hi_s = hi_s.strip()
        if len(lo_s) < 2 or len(hi_s) < 2:
            raise ValueError(f"token malformado em faixa: {tok!r}")
        return _expand_dash(lo_s, hi_s)
    if tok.endswith("+"):
        base = tok[:-1].strip()
        if len(base) < 2:
            raise ValueError(f"token malformado com '+': {tok!r}")
        return _expand_plus(base)
    if len(tok) < 2:
        raise ValueError(f"token malformado: {tok!r}")
    return [cards.hand_class_index(tok)]


def parse_range(text):
    """'22+, ATs+, KQo:0.5' -> vetor de 169 pesos."""
    w = np.zeros(169, dtype=float)
    if not text or not text.strip():
        return w
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        weight = 1.0
        if ":" in tok:
            tok, _, ws = tok.partition(":")
            tok = tok.strip()
            try:
                weight = float(ws)
            except ValueError:
                raise ValueError(f"peso inválido em {tok!r}: {ws!r}")
            if not 0.0 <= weight <= 1.0:
                raise ValueError(f"peso fora de [0,1]: {weight}")
        for idx in _expand_token(tok):
            w[idx] = weight
    return w


def range_str(w):
    """Serializa de volta para notação. Uma classe por token, peso explícito."""
    parts = []
    for idx in range(169):
        weight = float(w[idx])
        if weight <= 0:
            continue
        name = cards.hand_class_str(idx)
        parts.append(name if weight == 1.0 else f"{name}:{weight:g}")
    return ", ".join(parts)


def to_combos(w, dead=()):
    """Combos concretos com peso, já removidos os bloqueadores."""
    dead = set(dead)
    out = []
    for idx in range(169):
        weight = float(w[idx])
        if weight <= 0:
            continue
        for c1, c2 in cards.expand_class(idx):
            if c1 in dead or c2 in dead:
                continue
            out.append(((c1, c2), weight))
    return out


def combo_count(w, dead=()):
    """Soma dos pesos dos combos do range, já descontados os bloqueadores."""
    return float(sum(weight for _, weight in to_combos(w, dead)))


def top_percent(pct, ordering):
    """Os pct% melhores combos, seguindo a ordem de força injetada."""
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"percentual fora de [0,100]: {pct}")
    if len(ordering) != 169 or len(set(ordering)) != 169:
        raise ValueError("ordering deve ser uma permutação das 169 classes")
    target = (pct / 100.0) * TOTAL_COMBOS
    w = np.zeros(169, dtype=float)
    acc = 0.0
    for idx in ordering:
        n = len(cards.expand_class(idx))
        if acc + n <= target:
            w[idx] = 1.0
            acc += n
        elif acc < target:
            w[idx] = (target - acc) / n
            break
        else:
            break
    return w
