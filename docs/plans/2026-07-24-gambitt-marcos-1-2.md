# Gambitt — Marcos 1 e 2: Fundação e Motor de Decisão

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Entregar o cálculo verificado de push/fold heads-up ajustado por ICM, acessível por CLI, com cada camada numérica ancorada em valores conhecidos externamente.

**Architecture:** Camadas puras empilhadas sem dependência circular — `cards` (representação) → `ranges` (notação e combos) → `evaluator` (força de mão, vetorizado) → matriz de equity (artefato de build) → `equity` / `icm` (leitura) → `nash` (equilíbrio) → `cli`. Nenhum módulo faz I/O de rede. A matriz de equity 169×169 é gerada uma vez por script de build e versionada.

**Tech Stack:** Python 3.11+, numpy (única dependência de runtime), pytest (dev).

## Global Constraints

- **Nunca** adicionar captura de tela, hook de janela, OCR de mesa ou leitura do processo do cliente de poker. Restrição de arquitetura, não lacuna de escopo — ver §2 do spec.
- Dependência de runtime: apenas `numpy`. Qualquer outra exige revisão do spec.
- **Identificadores em inglês; docstrings, comentários e mensagens de erro em PT-BR**, com acentuação correta. Termos técnicos (nomes de conceito, siglas) permanecem em inglês dentro do texto PT-BR.
- Rank interno: `0 = '2'` … `12 = 'A'`. Carta: `rank * 4 + suit`, suits `0=c 1=d 2=h 3=s`.
- Índice de classe de mão: `i * 13 + j` com `i, j` em ordem **descendente** (`0 = A`, `12 = 2`); `i == j` par, `i < j` suited, `i > j` offsuit. 169 índices, 0..168.
- Toda função que recebe range vazio levanta `ValueError`, nunca divide por zero.
- Escopo destes marcos: **heads-up apenas**. Push/fold 3-handed exige equity de pote 3-way e tem plano próprio.

---

### Task 1: Scaffolding do projeto e `cards.py`

**Files:**
- Create: `pyproject.toml`, `gambitt/__init__.py`, `gambitt/cards.py`
- Test: `tests/test_cards.py`

**Interfaces:**
- Consumes: nada.
- Produces: `RANKS: str`, `SUITS: str`, `parse_card(s: str) -> int`, `card_str(c: int) -> str`, `card_rank(c: int) -> int`, `card_suit(c: int) -> int`, `hand_class_index(notation: str) -> int`, `hand_class_str(idx: int) -> str`, `expand_class(idx: int) -> list[tuple[int, int]]`, `combo_class_index(c1: int, c2: int) -> int`.

- [ ] **Step 1: Criar o scaffolding**

`pyproject.toml`:

```toml
[project]
name = "gambitt"
version = "0.1.0"
description = "Treinador e solver de decisão para Sit & Go"
requires-python = ">=3.11"
dependencies = ["numpy>=1.24"]

[project.optional-dependencies]
dev = ["pytest>=7.4"]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.pytest.ini_options]
testpaths = ["tests"]
```

`gambitt/__init__.py`: arquivo vazio.

- [ ] **Step 2: Escrever os testes que falham**

`tests/test_cards.py`:

```python
import pytest
from gambitt import cards


def test_parse_card_roundtrip_all_52():
    for c in range(52):
        assert cards.parse_card(cards.card_str(c)) == c


def test_parse_card_known_values():
    assert cards.parse_card("2c") == 0
    assert cards.parse_card("As") == 51
    assert cards.card_rank(cards.parse_card("As")) == 12
    assert cards.card_suit(cards.parse_card("As")) == 3


def test_parse_card_rejects_garbage():
    for bad in ["", "A", "Xs", "Ax", "Ass"]:
        with pytest.raises(ValueError):
            cards.parse_card(bad)


def test_hand_class_known_indices():
    assert cards.hand_class_index("AA") == 0
    assert cards.hand_class_index("AKs") == 1
    assert cards.hand_class_index("AKo") == 13
    assert cards.hand_class_index("77") == 98


def test_hand_class_order_insensitive():
    assert cards.hand_class_index("AKs") == cards.hand_class_index("KAs")
    assert cards.hand_class_index("t9O") == cards.hand_class_index("9To")


def test_hand_class_str_roundtrip_all_169():
    for idx in range(169):
        assert cards.hand_class_index(cards.hand_class_str(idx)) == idx


def test_hand_class_rejects_bad_suffix():
    with pytest.raises(ValueError):
        cards.hand_class_index("AAs")      # par não aceita sufixo
    with pytest.raises(ValueError):
        cards.hand_class_index("AK")       # não-par exige sufixo
    with pytest.raises(ValueError):
        cards.hand_class_index("AKx")


def test_expand_class_sizes():
    assert len(cards.expand_class(cards.hand_class_index("AA"))) == 6
    assert len(cards.expand_class(cards.hand_class_index("AKs"))) == 4
    assert len(cards.expand_class(cards.hand_class_index("AKo"))) == 12


def test_expand_class_covers_exactly_1326_combos():
    seen = set()
    for idx in range(169):
        for c1, c2 in cards.expand_class(idx):
            assert c1 != c2
            seen.add(frozenset((c1, c2)))
    assert len(seen) == 1326


def test_combo_class_index_inverts_expand():
    for idx in range(169):
        for c1, c2 in cards.expand_class(idx):
            assert cards.combo_class_index(c1, c2) == idx
```

- [ ] **Step 3: Rodar os testes e confirmar que falham**

Run: `python3 -m pytest tests/test_cards.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'gambitt.cards'`

- [ ] **Step 4: Implementar `gambitt/cards.py`**

```python
"""Representação de cartas e das 169 classes canônicas de mão inicial."""

RANKS = "23456789TJQKA"      # índice 0..12, 0 == '2'
SUITS = "cdhs"               # índice 0..3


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
    if not isinstance(idx, (int,)) or not 0 <= idx < 169:
        raise ValueError(f"índice de classe inválido: {idx!r}")
    i, j = divmod(idx, 13)
    hi_r, lo_r = 12 - min(i, j), 12 - max(i, j)
    base = RANKS[hi_r] + RANKS[lo_r]
    if i == j:
        return base
    return base + ("s" if i < j else "o")


def expand_class(idx):
    """Combos concretos da classe: 6 (par), 4 (suited) ou 12 (offsuit)."""
    i, j = divmod(idx, 13)
    if not 0 <= idx < 169:
        raise ValueError(f"índice de classe inválido: {idx!r}")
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
```

- [ ] **Step 5: Rodar os testes e confirmar que passam**

Run: `python3 -m pytest tests/test_cards.py -v`
Expected: PASS, 10 testes.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml gambitt/ tests/test_cards.py
git commit -m "feat(cards): representação de cartas e as 169 classes de mão"
```

---

### Task 2: `ranges.py` — notação, combos e bloqueadores

**Files:**
- Create: `gambitt/ranges.py`
- Test: `tests/test_ranges.py`

**Interfaces:**
- Consumes: `cards.hand_class_index`, `cards.hand_class_str`, `cards.expand_class`, `cards.RANKS`.
- Produces: `parse_range(text: str) -> np.ndarray` (shape 169, float, pesos em [0,1]); `range_str(w: np.ndarray) -> str`; `to_combos(w: np.ndarray, dead=()) -> list[tuple[tuple[int,int], float]]`; `combo_count(w: np.ndarray, dead=()) -> float`; `top_percent(pct: float, ordering: list[int]) -> np.ndarray`.

`ordering` é uma lista de 169 índices de classe em ordem decrescente de força, fornecida pelo chamador. `ranges.py` **não** importa `equity.py` — a ordenação por força é injetada para manter as camadas acíclicas.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_ranges.py`:

```python
import numpy as np
import pytest
from gambitt import cards, ranges


def test_parse_single_classes():
    w = ranges.parse_range("AA, AKs")
    assert w[cards.hand_class_index("AA")] == 1.0
    assert w[cards.hand_class_index("AKs")] == 1.0
    assert w.sum() == 2.0


def test_parse_pair_plus():
    w = ranges.parse_range("TT+")
    for c in ["TT", "JJ", "QQ", "KK", "AA"]:
        assert w[cards.hand_class_index(c)] == 1.0
    assert w[cards.hand_class_index("99")] == 0.0
    assert w.sum() == 5.0


def test_parse_suited_plus():
    w = ranges.parse_range("ATs+")
    for c in ["ATs", "AJs", "AQs", "AKs"]:
        assert w[cards.hand_class_index(c)] == 1.0
    assert w[cards.hand_class_index("A9s")] == 0.0
    assert w.sum() == 4.0


def test_parse_dash_range():
    w = ranges.parse_range("JJ-88")
    for c in ["88", "99", "TT", "JJ"]:
        assert w[cards.hand_class_index(c)] == 1.0
    assert w.sum() == 4.0
    w2 = ranges.parse_range("AJs-A8s")
    assert w2.sum() == 4.0
    assert w2[cards.hand_class_index("A9s")] == 1.0


def test_parse_weight():
    w = ranges.parse_range("AKo:0.5")
    assert w[cards.hand_class_index("AKo")] == 0.5


def test_parse_empty_is_all_zeros():
    assert ranges.parse_range("").sum() == 0.0
    assert ranges.parse_range("   ").sum() == 0.0


def test_parse_rejects_bad_input():
    for bad in ["AKs:2.0", "AJs-A8o", "AJs-KTs", "ZZ"]:
        with pytest.raises(ValueError):
            ranges.parse_range(bad)


def test_full_range_has_1326_combos():
    w = np.ones(169)
    assert ranges.combo_count(w) == 1326.0


def test_blockers_remove_combos():
    w = ranges.parse_range("AA")
    assert ranges.combo_count(w) == 6.0
    # segurando um ás, sobram 3 combos de AA
    ace = cards.parse_card("As")
    assert ranges.combo_count(w, dead=[ace]) == 3.0


def test_to_combos_respects_weight():
    w = ranges.parse_range("AKs:0.25")
    combos = ranges.to_combos(w)
    assert len(combos) == 4
    assert all(weight == 0.25 for _, weight in combos)


def test_range_str_roundtrip():
    text = "AA, KK, AKs, AKo:0.5"
    w = ranges.parse_range(text)
    assert np.allclose(ranges.parse_range(ranges.range_str(w)), w)


def test_top_percent_bounds():
    ordering = list(range(169))
    assert ranges.combo_count(ranges.top_percent(100.0, ordering)) == 1326.0
    assert ranges.combo_count(ranges.top_percent(0.0, ordering)) == 0.0


def test_top_percent_is_monotonic():
    ordering = list(range(169))
    prev = -1.0
    for pct in [5.0, 10.0, 25.0, 50.0, 80.0]:
        n = ranges.combo_count(ranges.top_percent(pct, ordering))
        assert n > prev
        prev = n
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_ranges.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'gambitt.ranges'`

- [ ] **Step 3: Implementar `gambitt/ranges.py`**

```python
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
        return _expand_dash(lo_s.strip(), hi_s.strip())
    if tok.endswith("+"):
        return _expand_plus(tok[:-1].strip())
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
```

- [ ] **Step 4: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_ranges.py -v`
Expected: PASS, 13 testes.

- [ ] **Step 5: Commit**

```bash
git add gambitt/ranges.py tests/test_ranges.py
git commit -m "feat(ranges): notação de range, expansão para combos e bloqueadores"
```

---

### Task 3: `evaluator.py` — helpers vetorizados de bitmask

**Files:**
- Create: `gambitt/evaluator.py`
- Test: `tests/test_evaluator_helpers.py`

**Interfaces:**
- Consumes: numpy.
- Produces: `highest_bit(m: np.ndarray) -> np.ndarray`; `top_k_from_mask(mask: np.ndarray, k: int) -> np.ndarray` (shape `(n, k)`, ranks desc, 0 onde faltar); `straight_high(mask: np.ndarray) -> np.ndarray` (rank alto da melhor sequência, -1 se não houver); `highest_with_count(rank_counts: np.ndarray, c: int, exclude: np.ndarray | None) -> np.ndarray`.

Todos operam sobre arrays de bitmask de 13 bits (bit `r` ligado significa rank `r` presente). São a base para extrair desempates sem cair na armadilha de ordenar por contagem — com 7 cartas, o kicker de um four-of-a-kind ou de um two pair **não** é o próximo item da ordenação por contagem.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_evaluator_helpers.py`:

```python
import numpy as np
from gambitt import evaluator as ev


def mask_of(*ranks):
    m = 0
    for r in ranks:
        m |= 1 << r
    return m


def test_highest_bit():
    m = np.array([mask_of(0), mask_of(0, 5, 12), 0], dtype=np.int64)
    assert list(ev.highest_bit(m)) == [0, 12, -1]


def test_top_k_from_mask():
    m = np.array([mask_of(12, 9, 4, 1, 0)], dtype=np.int64)
    assert list(ev.top_k_from_mask(m, 3)[0]) == [12, 9, 4]


def test_top_k_pads_with_zero_when_short():
    m = np.array([mask_of(7)], dtype=np.int64)
    assert list(ev.top_k_from_mask(m, 3)[0]) == [7, 0, 0]


def test_straight_high_detects_broadway():
    m = np.array([mask_of(8, 9, 10, 11, 12)], dtype=np.int64)
    assert ev.straight_high(m)[0] == 12


def test_straight_high_detects_wheel():
    # A2345 -> rank alto é o 5 (índice 3)
    m = np.array([mask_of(12, 0, 1, 2, 3)], dtype=np.int64)
    assert ev.straight_high(m)[0] == 3


def test_straight_high_prefers_the_highest():
    # 456789 contém 45678 e 56789; vence o 9 (índice 7)
    m = np.array([mask_of(2, 3, 4, 5, 6, 7)], dtype=np.int64)
    assert ev.straight_high(m)[0] == 7


def test_straight_high_absent():
    m = np.array([mask_of(12, 10, 8, 6, 4)], dtype=np.int64)
    assert ev.straight_high(m)[0] == -1


def test_highest_with_count():
    counts = np.zeros((1, 13), dtype=np.int64)
    counts[0, 3] = 2
    counts[0, 9] = 2
    counts[0, 11] = 1
    assert ev.highest_with_count(counts, 2)[0] == 9
    excl = np.array([9], dtype=np.int64)
    assert ev.highest_with_count(counts, 2, exclude=excl)[0] == 3
    assert ev.highest_with_count(counts, 4)[0] == -1
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_evaluator_helpers.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'gambitt.evaluator'`

- [ ] **Step 3: Implementar os helpers**

```python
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
```

- [ ] **Step 4: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_evaluator_helpers.py -v`
Expected: PASS, 8 testes.

- [ ] **Step 5: Commit**

```bash
git add gambitt/evaluator.py tests/test_evaluator_helpers.py
git commit -m "feat(evaluator): helpers vetorizados de bitmask e detecção de straight"
```

---

### Task 4: `evaluator.py` — `eval7_batch` e verificação diferencial

**Files:**
- Modify: `gambitt/evaluator.py` (acrescenta `eval7_batch` e `eval7`)
- Create: `tests/naive_eval.py`, `tests/test_evaluator.py`

**Interfaces:**
- Consumes: os helpers da Task 3.
- Produces: `eval7_batch(hands: np.ndarray) -> np.ndarray` (entrada shape `(n, 7)` de cartas 0..51, saída `(n,)` de int64 comparáveis); `eval7(cards_seq) -> int` (conveniência para uma mão).

A âncora aqui não é uma tabela externa e sim um **segundo avaliador independente**, escrito de forma ingênua e óbvia em Python puro, comparado por fuzz. Se os dois discordam na ordem relativa de duas mãos, um deles está errado — e o ingênuo é simples o suficiente para ser lido e conferido à mão.

- [ ] **Step 1: Escrever o avaliador ingênuo de referência**

`tests/naive_eval.py`:

```python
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
```

- [ ] **Step 2: Escrever os testes que falham**

`tests/test_evaluator.py`:

```python
import numpy as np
from gambitt import cards
from gambitt import evaluator as ev
from tests.naive_eval import naive_eval7


def hand(*names):
    return [cards.parse_card(n) for n in names]


def val(*names):
    return ev.eval7(hand(*names))


def test_category_ordering_is_respected():
    straight_flush = val("As", "Ks", "Qs", "Js", "Ts", "2c", "3d")
    quads = val("9s", "9h", "9d", "9c", "As", "Kd", "2c")
    boat = val("9s", "9h", "9d", "Ac", "As", "Kd", "2c")
    flush = val("As", "Js", "9s", "5s", "3s", "Kd", "2c")
    straight = val("9s", "8h", "7d", "6c", "5s", "Kd", "2c")
    trips = val("9s", "9h", "9d", "Ac", "Ks", "Qd", "2c")
    two_pair = val("9s", "9h", "Ad", "Ac", "Ks", "Qd", "2c")
    pair = val("9s", "9h", "Ad", "Kc", "Qs", "Jd", "2c")
    high = val("9s", "7h", "Ad", "Kc", "Qs", "Jd", "2c")
    ordered = [high, pair, two_pair, trips, straight, flush, boat, quads, straight_flush]
    assert ordered == sorted(ordered)
    assert len(set(ordered)) == 9


def test_wheel_is_the_weakest_straight():
    wheel = val("As", "2h", "3d", "4c", "5s", "Kd", "9c")
    six_high = val("2h", "3d", "4c", "5s", "6d", "Kd", "9c")
    assert wheel < six_high


def test_quads_kicker_is_the_highest_remaining_card():
    """Com 7 cartas o kicker não é o próximo item da ordem por contagem."""
    strong = val("9s", "9h", "9d", "9c", "As", "2d", "2h")
    weak = val("9s", "9h", "9d", "9c", "Ks", "2d", "2h")
    assert strong > weak


def test_two_pair_kicker_ignores_the_third_pair():
    """Três pares em 7 cartas: o kicker é a carta solta alta, não o par baixo."""
    strong = val("Ks", "Kh", "Qs", "Qh", "3s", "3h", "Ad")
    weak = val("Ks", "Kh", "Qs", "Qh", "3s", "3h", "4d")
    assert strong > weak


def test_flush_uses_only_the_suited_cards():
    a = val("As", "Qs", "9s", "5s", "3s", "Kd", "Jc")
    b = val("As", "Qs", "9s", "5s", "2s", "Kd", "Jc")
    assert a > b


def test_identical_hands_tie():
    assert val("As", "Ks", "Qd", "Jc", "9h", "3s", "2d") == val(
        "Ah", "Kh", "Qs", "Jd", "9c", "3h", "2c"
    )


def test_matches_naive_evaluator_on_random_hands():
    rng = np.random.default_rng(20260724)
    deck = np.arange(52)
    hands = np.array([rng.choice(deck, size=7, replace=False) for _ in range(1500)])
    fast = ev.eval7_batch(hands)
    for i in range(0, len(hands), 2):
        a, b = hands[i], hands[i + 1]
        na, nb = naive_eval7(list(a)), naive_eval7(list(b))
        expected = (na > nb) - (na < nb)
        got = (fast[i] > fast[i + 1]) - (fast[i] < fast[i + 1])
        assert got == expected, f"divergência em {list(a)} vs {list(b)}"
```

- [ ] **Step 3: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_evaluator.py -v`
Expected: FAIL — `AttributeError: module 'gambitt.evaluator' has no attribute 'eval7'`

- [ ] **Step 4: Implementar `eval7_batch`**

Acrescentar ao fim de `gambitt/evaluator.py`:

```python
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
```

- [ ] **Step 5: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_evaluator.py -v`
Expected: PASS, 7 testes. O teste diferencial compara 750 pares contra o avaliador ingênuo.

Se o teste diferencial falhar, ele imprime as duas mãos divergentes — reproduza com `naive_eval7` e `eval7` isoladamente antes de mexer em qualquer outra coisa.

- [ ] **Step 6: Commit**

```bash
git add gambitt/evaluator.py tests/naive_eval.py tests/test_evaluator.py
git commit -m "feat(evaluator): eval7_batch vetorizado, verificado contra avaliador de referência"
```

---

### Task 5: Build da matriz de equity preflop

**Files:**
- Create: `tools/build_equity_matrix.py`
- Test: `tests/test_build_equity_matrix.py`
- Produz: `data/preflop_equity.npz` (versionado)

**Interfaces:**
- Consumes: `cards.expand_class`, `evaluator.eval7_batch`.
- Produces: `build_matrix(samples_per_cell: int, seed: int, progress=None) -> tuple[np.ndarray, np.ndarray]` devolvendo `(equity, tie)`, ambos shape `(169,169)` float64. `equity[i,j]` é a fração de pote que a classe `i` leva contra a classe `j` no all-in preflop (vitórias + metade dos empates); `tie[i,j]` é a probabilidade de empate. O arquivo `.npz` guarda as chaves `equity`, `tie`, `samples`, `seed`.

Guardar `tie` separadamente evita uma aproximação em `nash.py`: com ICM, o valor de um empate não é exatamente a média entre ganhar e perder, e conhecer a frequência de empate permite calcular o EV corretamente em vez de estimá-lo.

A amostragem é **estratificada por par de combos**: para a célula `(i,j)`, todos os pares de combos disjuntos são enumerados e cada um recebe uma fatia igual das amostras de board. Isso elimina a variância entre combinações de naipes, que é a maior fonte de ruído.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_build_equity_matrix.py`:

```python
import numpy as np
import pytest
from gambitt import cards
from tools.build_equity_matrix import build_matrix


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
    """Âncora externa. Tolerância de ±1pp: erro estrutural seria de 5pp ou mais."""
    eq, _ = build_matrix(samples_per_cell=60000, seed=11)
    i = cards.hand_class_index
    checks = [
        ("AA", "KK", 0.824),
        ("AA", "AKs", 0.872),
        ("AA", "72o", 0.877),
        ("QQ", "AKo", 0.570),
        ("22", "AKs", 0.500),
    ]
    for a, b, expected in checks:
        got = eq[i(a), i(b)]
        assert abs(got - expected) < 0.01, f"{a} vs {b}: {got:.4f}, esperado ~{expected}"
```

Registrar a marca em `pyproject.toml`, na seção `[tool.pytest.ini_options]`:

```toml
markers = ["slow: testes de âncora que rodam amostragem pesada"]
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_build_equity_matrix.py -v -m "not slow"`
Expected: FAIL — `ModuleNotFoundError: No module named 'tools.build_equity_matrix'`

- [ ] **Step 3: Implementar o build**

Criar `tools/__init__.py` vazio e `tools/build_equity_matrix.py`:

```python
"""Gera data/preflop_equity.npz — a matriz de equity 169x169 do all-in preflop.

Roda uma vez; o artefato é versionado. Tudo no motor consome esta tabela, então
um erro aqui se propaga em silêncio — os testes de âncora são obrigatórios.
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
    """n boards de 5 cartas distintas, sorteadas do deck dado."""
    size = len(deck)
    out = np.empty((0, 5), dtype=np.int64)
    while out.shape[0] < n:
        draw = rng.integers(0, size, size=(int((n - out.shape[0]) * 1.4) + 16, 5))
        ok = np.array([len(set(row)) == 5 for row in draw])
        out = np.concatenate([out, deck[draw[ok]]])
    return out[:n]


def _cell(i, j, samples, rng):
    """(equity de i, prob de empate) na célula (i,j)."""
    pairs = _disjoint_combo_pairs(i, j)
    if not pairs:
        # só ocorre entre uma classe e ela mesma quando não sobra combo disjunto
        return 0.5, 1.0
    per_pair = max(1, samples // len(pairs))
    wins = ties = total = 0
    for (a, b) in pairs:
        used = {a[0], a[1], b[0], b[1]}
        deck = np.array([c for c in range(52) if c not in used], dtype=np.int64)
        boards = _sample_boards(deck, per_pair, rng)
        m = boards.shape[0]
        ha = np.concatenate([np.full((m, 2), 0, np.int64), boards], axis=1)
        ha[:, 0], ha[:, 1] = a[0], a[1]
        hb = np.concatenate([np.full((m, 2), 0, np.int64), boards], axis=1)
        hb[:, 0], hb[:, 1] = b[0], b[1]
        va, vb = eval7_batch(ha), eval7_batch(hb)
        wins += int((va > vb).sum())
        ties += int((va == vb).sum())
        total += m
    return (wins + 0.5 * ties) / total, ties / total


def build_matrix(samples_per_cell=40000, seed=20260724, progress=None):
    rng = np.random.default_rng(seed)
    eq = np.zeros((169, 169))
    tie = np.zeros((169, 169))
    for i in range(169):
        for j in range(i, 169):
            if i == j:
                # por simetria; o empate é medido, a equity é exatamente 0.5
                _, t = _cell(i, j, samples_per_cell, rng)
                eq[i, j] = 0.5
                tie[i, j] = t
                continue
            e, t = _cell(i, j, samples_per_cell, rng)
            eq[i, j], eq[j, i] = e, 1.0 - e
            tie[i, j] = tie[j, i] = t
        if progress:
            progress(i + 1, 169)
    return eq, tie


def main():
    ap = argparse.ArgumentParser(description="gera a matriz de equity preflop")
    ap.add_argument("--samples", type=int, default=40000,
                    help="amostras por célula (default 40000, erro ~0.2pp)")
    ap.add_argument("--seed", type=int, default=20260724)
    ap.add_argument("--out", type=Path, default=DATA / "preflop_equity.npz")
    a = ap.parse_args()

    def show(done, total):
        print(f"\r{done}/{total} classes", end="", flush=True)

    eq, tie = build_matrix(a.samples, a.seed, progress=show)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, equity=eq, tie=tie,
                        samples=a.samples, seed=a.seed)
    print(f"\ngravado em {a.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Rodar os testes rápidos**

Run: `python3 -m pytest tests/test_build_equity_matrix.py -v -m "not slow"`
Expected: PASS, 4 testes.

- [ ] **Step 5: Rodar o teste de âncora**

Run: `python3 -m pytest tests/test_build_equity_matrix.py -v -m slow`
Expected: PASS. Demora vários minutos — é o preço de conferir contra valores publicados.

Se algum matchup divergir por mais de 1pp, **pare**. Não ajuste a tolerância. Divergência aqui significa erro no avaliador ou na amostragem, e todo o resto do projeto herda esse erro.

- [ ] **Step 6: Gerar o artefato definitivo e commitar**

```bash
python3 -m tools.build_equity_matrix --samples 40000
git add tools/ tests/test_build_equity_matrix.py data/preflop_equity.npz pyproject.toml
git commit -m "feat(equity): build da matriz de equity preflop 169x169"
```

---

### Task 6: `equity.py` — leitura da matriz e equity contra range

**Files:**
- Create: `gambitt/equity.py`
- Test: `tests/test_equity.py`

**Interfaces:**
- Consumes: `data/preflop_equity.npz`, `cards.combo_class_index`, `ranges.to_combos`.
- Produces: `MissingEquityMatrix(Exception)`; `matrix() -> np.ndarray`; `tie_matrix() -> np.ndarray`; `hand_vs_hand(a, b) -> float` (aceita notação ou índice de classe); `hand_vs_range(hand: tuple[int,int], weights: np.ndarray, dead=()) -> float`; `class_ordering() -> list[int]`; `availability_matrix() -> np.ndarray` (shape `(169,169)`: número médio de combos da classe `j` disponíveis dado um combo da classe `i`).

`availability_matrix` é o que permite a `nash.py` tratar bloqueadores como multiplicação de matriz em vez de laço sobre combos. É cara de computar (alguns segundos) e fica em cache no módulo.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_equity.py`:

```python
import numpy as np
import pytest
from gambitt import cards, equity, ranges


def test_matrix_loads_and_is_zero_sum():
    m = equity.matrix()
    assert m.shape == (169, 169)
    assert np.allclose(m + m.T, 1.0, atol=1e-9)


def test_hand_vs_hand_accepts_notation():
    assert equity.hand_vs_hand("AA", "KK") > 0.75
    assert equity.hand_vs_hand("KK", "AA") < 0.25
    assert abs(equity.hand_vs_hand("AA", "AA") - 0.5) < 1e-9


def test_hand_vs_range_against_single_class():
    hand = (cards.parse_card("Ah"), cards.parse_card("Ad"))
    w = ranges.parse_range("KK")
    assert abs(equity.hand_vs_range(hand, w) - equity.hand_vs_hand("AA", "KK")) < 1e-9


def test_hand_vs_range_removes_blockers():
    """Segurando AsKs, o range AA do vilão perde os combos com o ás de espadas."""
    hand = (cards.parse_card("As"), cards.parse_card("Ks"))
    w = ranges.parse_range("AA")
    assert ranges.combo_count(w, dead=hand) == 3.0
    val = equity.hand_vs_range(hand, w)
    assert 0.0 < val < 0.2


def test_hand_vs_range_rejects_empty_range():
    hand = (cards.parse_card("As"), cards.parse_card("Ah"))
    with pytest.raises(ValueError):
        equity.hand_vs_range(hand, ranges.parse_range(""))


def test_hand_vs_range_rejects_range_emptied_by_blockers():
    """AA contra AA: as quatro cartas do herói matam todos os combos restantes."""
    hand = (cards.parse_card("As"), cards.parse_card("Ah"))
    w = np.zeros(169)
    w[cards.hand_class_index("AA")] = 1.0
    dead = [cards.parse_card("Ad"), cards.parse_card("Ac")]
    with pytest.raises(ValueError):
        equity.hand_vs_range(hand, w, dead=dead)


def test_class_ordering_is_a_permutation_led_by_aces():
    order = equity.class_ordering()
    assert sorted(order) == list(range(169))
    assert order[0] == cards.hand_class_index("AA")
    assert order[-1] in (cards.hand_class_index("32o"), cards.hand_class_index("72o"))


def test_availability_matrix_matches_brute_force_on_a_sample():
    A = equity.availability_matrix()
    i = cards.hand_class_index("AKs")
    j = cards.hand_class_index("AA")
    combos_i = cards.expand_class(i)
    total = 0
    for a in combos_i:
        total += sum(1 for b in cards.expand_class(j) if b[0] not in a and b[1] not in a)
    assert abs(A[i, j] - total / len(combos_i)) < 1e-9


def test_availability_of_full_range_is_1225():
    """Fixadas as duas cartas do herói, sobram C(50,2) = 1225 combos."""
    A = equity.availability_matrix()
    assert np.allclose(A.sum(axis=1), 1225.0)
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_equity.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'gambitt.equity'`

- [ ] **Step 3: Implementar `gambitt/equity.py`**

```python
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
        raise MissingEquityMatrix(f"matriz com shape inesperado: {eq.shape}")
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
```

- [ ] **Step 4: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_equity.py -v`
Expected: PASS, 9 testes.

- [ ] **Step 5: Commit**

```bash
git add gambitt/equity.py tests/test_equity.py
git commit -m "feat(equity): leitura da matriz, equity contra range e matriz de disponibilidade"
```

---

### Task 7: `icm.py` — Malmuth-Harville e bubble factor

**Files:**
- Create: `gambitt/icm.py`
- Test: `tests/test_icm.py`

**Interfaces:**
- Consumes: nada além da stdlib.
- Produces: `icm_ev(stacks: Sequence[float], payouts: Sequence[float]) -> list[float]`; `bubble_factor(stacks, payouts, hero: int, villain: int) -> float`; `WTA = [1.0]` (constante de conveniência para winner-take-all).

`icm_ev` trata stacks zerados como jogadores já eliminados, que ocupam as últimas posições e dividem os prêmios correspondentes. Isso é o que permite `bubble_factor` avaliar o cenário "herói quebra" sem tratamento especial no chamador.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_icm.py`:

```python
import pytest
from gambitt import icm


def test_ev_sums_to_the_prize_pool():
    ev = icm.icm_ev([5000, 3000, 2000], [50, 30, 20])
    assert abs(sum(ev) - 100.0) < 1e-9


def test_equal_stacks_get_equal_share():
    ev = icm.icm_ev([1000, 1000, 1000], [50, 30, 20])
    assert all(abs(x - 100 / 3) < 1e-9 for x in ev)


def test_chip_leader_has_the_largest_ev():
    ev = icm.icm_ev([7000, 2000, 1000], [50, 30, 20])
    assert ev[0] > ev[1] > ev[2]


def test_ev_is_concave_in_stack():
    """Dobrar o stack nunca dobra o EV$ — é essa curvatura que gera o ICM."""
    base = icm.icm_ev([1000, 1000, 1000], [50, 30, 20])[0]
    doubled = icm.icm_ev([2000, 1000, 1000], [50, 30, 20])[0]
    assert doubled < 2 * base


def test_winner_take_all_is_proportional_to_stack():
    ev = icm.icm_ev([5000, 3000, 2000], icm.WTA)
    assert abs(ev[0] - 0.5) < 1e-9
    assert abs(ev[1] - 0.3) < 1e-9
    assert abs(ev[2] - 0.2) < 1e-9


def test_busted_player_takes_the_last_prize():
    ev = icm.icm_ev([6000, 4000, 0], [50, 30, 20])
    assert abs(ev[2] - 20.0) < 1e-9
    assert abs(sum(ev) - 100.0) < 1e-9


def test_bubble_factor_is_one_under_winner_take_all():
    """Sob WTA não há prêmio de sobrevivência: EV$ é linear em fichas."""
    bf = icm.bubble_factor([5000, 3000, 2000], icm.WTA, hero=0, villain=1)
    assert abs(bf - 1.0) < 1e-9


def test_bubble_factor_exceeds_one_with_ladder_payouts():
    bf = icm.bubble_factor([3000, 3000, 3000], [50, 30, 20], hero=0, villain=1)
    assert bf > 1.0


def test_bubble_factor_is_higher_for_the_bigger_stack():
    """Quem tem mais a perder no ladder paga mais caro por arriscar."""
    stacks = [8000, 8000, 500]
    big = icm.bubble_factor(stacks, [50, 30, 20], hero=0, villain=1)
    short = icm.bubble_factor([500, 8000, 8000], [50, 30, 20], hero=0, villain=1)
    assert big > short


def test_rejects_invalid_input():
    with pytest.raises(ValueError):
        icm.icm_ev([], [50, 30, 20])
    with pytest.raises(ValueError):
        icm.icm_ev([0, 0, 0], [50, 30, 20])
    with pytest.raises(ValueError):
        icm.icm_ev([-100, 1000], [50, 30])
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_icm.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'gambitt.icm'`

- [ ] **Step 3: Implementar `gambitt/icm.py`**

```python
"""ICM (Malmuth-Harville) e bubble factor.

A probabilidade de um jogador terminar em cada posição é calculada por
programação dinâmica sobre subconjuntos: prob[mask] é a chance de que
exatamente os jogadores de mask ocupem as |mask| primeiras colocações.
Custo O(2^n * n), imediato para até 9 jogadores.
"""

WTA = [1.0]     # winner-take-all


def icm_ev(stacks, payouts):
    """EV em dinheiro de cada jogador. Stacks zerados já estão eliminados."""
    stacks = [float(s) for s in stacks]
    n = len(stacks)
    if n == 0:
        raise ValueError("lista de stacks vazia")
    if any(s < 0 for s in stacks):
        raise ValueError("stack negativo")
    if not any(s > 0 for s in stacks):
        raise ValueError("nenhum jogador com fichas")

    pay = (list(float(p) for p in payouts) + [0.0] * n)[:n]
    alive = [i for i in range(n) if stacks[i] > 0]
    dead = [i for i in range(n) if stacks[i] <= 0]

    ev = [0.0] * n
    if dead:
        tail = pay[len(alive):]
        share = sum(tail) / len(dead)
        for i in dead:
            ev[i] = share
        pay = pay[: len(alive)]

    a = len(alive)
    alive_stacks = [stacks[i] for i in alive]
    total = sum(alive_stacks)

    prob = [0.0] * (1 << a)
    prob[0] = 1.0
    for mask in range(1 << a):
        p = prob[mask]
        if p <= 0.0:
            continue
        k = bin(mask).count("1")
        if k >= a:
            continue
        placed = sum(alive_stacks[i] for i in range(a) if mask >> i & 1)
        rem = total - placed
        if rem <= 0.0:
            continue
        for i in range(a):
            if mask >> i & 1:
                continue
            q = p * alive_stacks[i] / rem
            ev[alive[i]] += q * pay[k]
            prob[mask | (1 << i)] += q
    return ev


def bubble_factor(stacks, payouts, hero, villain):
    """Razão entre o EV$ arriscado e o EV$ ganho num confronto herói x vilão.

    Igual a 1 quando o EV$ é linear em fichas (winner-take-all); acima de 1
    quando o ladder de prêmios cobra um prêmio por sobreviver.
    """
    stacks = [float(s) for s in stacks]
    if hero == villain:
        raise ValueError("herói e vilão precisam ser jogadores distintos")
    amount = min(stacks[hero], stacks[villain])
    if amount <= 0:
        raise ValueError("confronto exige que ambos tenham fichas")

    now = icm_ev(stacks, payouts)[hero]

    win = list(stacks)
    win[hero] += amount
    win[villain] -= amount
    gain = icm_ev(win, payouts)[hero] - now

    lose = list(stacks)
    lose[hero] -= amount
    lose[villain] += amount
    risk = now - icm_ev(lose, payouts)[hero]

    if gain <= 0:
        raise ValueError("ganho não-positivo no confronto: entrada incoerente")
    return risk / gain
```

- [ ] **Step 4: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_icm.py -v`
Expected: PASS, 10 testes.

- [ ] **Step 5: Commit**

```bash
git add gambitt/icm.py tests/test_icm.py
git commit -m "feat(icm): Malmuth-Harville por DP e bubble factor"
```

---

### Task 8: `nash.py` — EV de push/fold heads-up

**Files:**
- Create: `gambitt/nash.py`
- Test: `tests/test_nash_ev.py`

**Interfaces:**
- Consumes: `equity.matrix`, `equity.tie_matrix`, `equity.availability_matrix`, `icm.icm_ev`.
- Produces: `HuSpot` (dataclass: `sb_stack: float`, `bb_stack: float`, `payouts: list[float]`, `sb_blind: float = 0.5`, `bb_blind: float = 1.0`); `shove_ev(spot: HuSpot, call_range: np.ndarray) -> np.ndarray` (shape 169: EV\$ de dar shove com cada classe); `fold_ev(spot: HuSpot) -> float`; `call_ev(spot: HuSpot, shove_range: np.ndarray) -> np.ndarray` (shape 169: EV\$ de pagar com cada classe); `bb_fold_ev(spot: HuSpot) -> float`.

Todos os stacks estão em big blinds e **incluem os blinds já postados**. Convenção: `sb_stack` é o stack do jogador no small blind, que age primeiro no heads-up preflop.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_nash_ev.py`:

```python
import numpy as np
import pytest
from gambitt import cards, equity, icm, nash, ranges


def spot(sb=10.0, bb=10.0, payouts=None):
    return nash.HuSpot(sb_stack=sb, bb_stack=bb, payouts=payouts or icm.WTA)


def test_shove_ev_beats_fold_with_aces():
    s = spot()
    call = ranges.parse_range("22+, A2s+, K9s+, A5o+, KTo+")
    ev = nash.shove_ev(s, call)
    assert ev[cards.hand_class_index("AA")] > nash.fold_ev(s)


def test_shove_ev_is_worst_with_the_worst_hand():
    s = spot()
    call = np.ones(169)     # vilão paga com tudo
    ev = nash.shove_ev(s, call)
    assert ev.argmin() == cards.hand_class_index("32o")
    assert ev.argmax() == cards.hand_class_index("AA")


def test_shove_against_a_folding_villain_is_free_money():
    s = spot()
    ev = nash.shove_ev(s, np.zeros(169))
    assert np.allclose(ev, ev[0])                 # a mão não importa se nunca pagam
    assert ev[0] > nash.fold_ev(s)


def test_call_ev_beats_folding_with_aces():
    s = spot()
    shove = np.ones(169)
    ev = nash.call_ev(s, shove)
    assert ev[cards.hand_class_index("AA")] > nash.bb_fold_ev(s)
    assert ev[cards.hand_class_index("32o")] < nash.bb_fold_ev(s)


def test_short_stack_shoves_wider_than_deep_stack():
    """Com 1bb o shove é quase gratuito; com 25bb custa caro."""
    call = ranges.parse_range("22+, A2s+, A2o+, K2s+, K5o+, Q8s+, JTs")
    short = nash.shove_ev(spot(1.5, 25.0), call) - nash.fold_ev(spot(1.5, 25.0))
    deep = nash.shove_ev(spot(25.0, 25.0), call) - nash.fold_ev(spot(25.0, 25.0))
    marginal = cards.hand_class_index("K5o")
    assert short[marginal] > deep[marginal]


def test_icm_ladder_lowers_shove_ev_versus_chip_ev():
    """Mesmo spot, payouts com ladder: arriscar passa a custar mais."""
    call = ranges.parse_range("22+, A2s+, ATo+")
    chip = nash.shove_ev(spot(10, 10, icm.WTA), call)
    ladder = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[0.65, 0.35])
    lad = nash.shove_ev(ladder, call)
    marginal = cards.hand_class_index("K9o")
    edge_chip = chip[marginal] - nash.fold_ev(spot(10, 10, icm.WTA))
    edge_lad = lad[marginal] - nash.fold_ev(ladder)
    assert edge_lad < edge_chip


def test_rejects_empty_call_range_when_needed():
    s = spot()
    ev = nash.shove_ev(s, np.zeros(169))
    assert np.isfinite(ev).all()      # range vazio significa fold sempre, não erro
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_nash_ev.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'gambitt.nash'`

- [ ] **Step 3: Implementar o EV de push/fold**

```python
"""Push/fold heads-up: EV em dinheiro de cada ação e equilíbrio por fictitious play.

Stacks em big blinds, com os blinds já postados. O SB age primeiro.
Bloqueadores entram via equity.availability_matrix(), o que transforma
"quantos combos do vilão sobram" em multiplicação de matriz.
"""

from dataclasses import dataclass, field

import numpy as np

from . import equity, icm


@dataclass
class HuSpot:
    sb_stack: float
    bb_stack: float
    payouts: list = field(default_factory=lambda: list(icm.WTA))
    sb_blind: float = 0.5
    bb_blind: float = 1.0

    def __post_init__(self):
        if self.sb_stack <= 0 or self.bb_stack <= 0:
            raise ValueError("ambos os jogadores precisam de fichas")
        if self.sb_stack < self.sb_blind or self.bb_stack < self.bb_blind:
            raise ValueError("stack menor que o blind postado")

    @property
    def effective(self):
        return min(self.sb_stack, self.bb_stack)


def _sb_ev(spot, sb_stack, bb_stack):
    return icm.icm_ev([sb_stack, bb_stack], spot.payouts)[0]


def _bb_ev(spot, sb_stack, bb_stack):
    return icm.icm_ev([sb_stack, bb_stack], spot.payouts)[1]


def fold_ev(spot):
    """EV$ do SB ao desistir: perde o small blind."""
    return _sb_ev(spot, spot.sb_stack - spot.sb_blind, spot.bb_stack + spot.sb_blind)


def bb_fold_ev(spot):
    """EV$ do BB ao desistir contra o shove: perde o big blind."""
    return _bb_ev(spot, spot.sb_stack + spot.bb_blind, spot.bb_stack - spot.bb_blind)


def _showdown_weights(weights):
    """Combos disponíveis e equity/tie por classe do herói contra o range dado."""
    A = equity.availability_matrix()          # (169,169)
    avail = A * weights[None, :]              # combos do vilão pesados
    n_called = avail.sum(axis=1)              # (169,) combos que pagam
    n_total = A.sum(axis=1)                   # 1225 para toda classe
    eq = (avail * equity.matrix()).sum(axis=1)
    tie = (avail * equity.tie_matrix()).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        eq = np.where(n_called > 0, eq / np.maximum(n_called, 1e-12), 0.0)
        tie = np.where(n_called > 0, tie / np.maximum(n_called, 1e-12), 0.0)
    return n_called / n_total, eq, tie


def shove_ev(spot, call_range):
    """EV$ do SB ao dar shove com cada uma das 169 classes."""
    p_call, eq, tie = _showdown_weights(np.asarray(call_range, dtype=float))
    eff = spot.effective

    ev_uncalled = _sb_ev(spot, spot.sb_stack + spot.bb_blind, spot.bb_stack - spot.bb_blind)
    ev_win = _sb_ev(spot, spot.sb_stack + eff, spot.bb_stack - eff)
    ev_lose = _sb_ev(spot, spot.sb_stack - eff, spot.bb_stack + eff)
    ev_tie = _sb_ev(spot, spot.sb_stack, spot.bb_stack)

    win = eq - tie / 2.0
    lose = 1.0 - eq - tie / 2.0
    showdown = win * ev_win + tie * ev_tie + lose * ev_lose
    return (1.0 - p_call) * ev_uncalled + p_call * showdown


def call_ev(spot, shove_range):
    """EV$ do BB ao pagar o shove, com cada uma das 169 classes."""
    # _showdown_weights devolve, para cada classe do herói, a equity contra o
    # range recebido — aqui o herói é o BB e o range é o que deu shove.
    _, eq, tie = _showdown_weights(np.asarray(shove_range, dtype=float))
    eff = spot.effective

    ev_win = _bb_ev(spot, spot.sb_stack - eff, spot.bb_stack + eff)
    ev_lose = _bb_ev(spot, spot.sb_stack + eff, spot.bb_stack - eff)
    ev_tie = _bb_ev(spot, spot.sb_stack, spot.bb_stack)

    win = eq - tie / 2.0
    lose = 1.0 - eq - tie / 2.0
    return win * ev_win + tie * ev_tie + lose * ev_lose
```

- [ ] **Step 4: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_nash_ev.py -v`
Expected: PASS, 7 testes.

- [ ] **Step 5: Commit**

```bash
git add gambitt/nash.py tests/test_nash_ev.py
git commit -m "feat(nash): EV em dinheiro de shove, call e fold no heads-up"
```

---

### Task 9: `nash.py` — fictitious play e validação do equilíbrio

**Files:**
- Modify: `gambitt/nash.py` (acrescenta `solve_pushfold_hu`)
- Test: `tests/test_nash_solve.py`

**Interfaces:**
- Consumes: `shove_ev`, `call_ev`, `fold_ev`, `bb_fold_ev` da Task 8.
- Produces: `Solution` (dataclass: `shove: np.ndarray` shape 169, `call: np.ndarray` shape 169, `iterations: int`, `converged: bool`, `exploitability: float`); `solve_pushfold_hu(spot: HuSpot, iterations: int = 3000, tol: float = 1e-4, check_every: int = 100) -> Solution`; `range_percent(weights: np.ndarray) -> float` (fração de todos os 1326 combos coberta pelo range).

`converged` é reportado, nunca silenciado — fictitious play tem garantia de convergência em jogos de soma zero de dois jogadores, que é exatamente o caso do heads-up, mas o teto de iterações ainda pode ser atingido.

**O critério de parada é exploitability, não a variação da estratégia.** A estratégia média se move em passos de `1/(t+1)`, então medir o quanto ela mudou entre duas iterações confunde "convergiu" com "o passo ficou pequeno" — a `t = 3000` o passo já é da ordem de `3e-4` mesmo que a estratégia esteja longe do equilíbrio. Exploitability mede a coisa certa: quanto um oponente ganharia desviando para a melhor resposta.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_nash_solve.py`:

```python
import numpy as np
import pytest
from gambitt import cards, icm, nash


def solve(sb, bb, payouts=None, iters=3000):
    s = nash.HuSpot(sb_stack=sb, bb_stack=bb, payouts=payouts or icm.WTA)
    return s, nash.solve_pushfold_hu(s, iterations=iters)


def test_solution_is_a_valid_strategy_pair():
    _, sol = solve(10, 10)
    assert sol.shove.shape == (169,)
    assert sol.call.shape == (169,)
    assert (sol.shove >= 0).all() and (sol.shove <= 1).all()
    assert (sol.call >= 0).all() and (sol.call <= 1).all()
    assert sol.converged


def test_one_big_blind_shoves_everything():
    _, sol = solve(1.0, 20.0)
    assert nash.range_percent(sol.shove) > 0.99


def test_shove_range_shrinks_as_stacks_get_deeper():
    pcts = [nash.range_percent(solve(d, d)[1].shove) for d in (5, 10, 15, 20)]
    assert pcts == sorted(pcts, reverse=True)


def test_aces_always_shove_and_always_call():
    _, sol = solve(10, 10)
    aa = cards.hand_class_index("AA")
    assert sol.shove[aa] > 0.95
    assert sol.call[aa] > 0.95


def test_worst_hand_never_calls_at_ten_blinds():
    _, sol = solve(10, 10)
    assert sol.call[cards.hand_class_index("32o")] < 0.05


def test_ten_blind_equilibrium_matches_published_tables():
    """Âncora externa: tabelas Nash push/fold heads-up a 10bb efetivos, chip-EV.

    As tabelas publicadas colocam o shove do SB perto de 60% dos combos e o
    call do BB perto de 40%. A faixa é larga de propósito — convenções de
    arredondamento variam entre publicações. O que este teste apanha é erro
    estrutural, que produziria 15% ou 95%, não 57% ou 62%.
    """
    _, sol = solve(10, 10, iters=6000)
    assert 0.52 <= nash.range_percent(sol.shove) <= 0.68
    assert 0.33 <= nash.range_percent(sol.call) <= 0.48


def test_icm_ladder_tightens_both_ranges():
    """Com prêmio para o segundo, ambos passam a evitar o confronto."""
    _, chip = solve(10, 10, icm.WTA)
    _, ladder = solve(10, 10, [0.65, 0.35])
    assert nash.range_percent(ladder.call) < nash.range_percent(chip.call)


def test_exploitability_is_small_at_equilibrium():
    _, sol = solve(10, 10, iters=6000)
    assert sol.exploitability < 0.005


def test_reports_non_convergence_instead_of_hiding_it():
    s = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=icm.WTA)
    sol = nash.solve_pushfold_hu(s, iterations=2, tol=1e-12)
    assert sol.converged is False
    assert sol.iterations == 2
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_nash_solve.py -v`
Expected: FAIL — `AttributeError: module 'gambitt.nash' has no attribute 'solve_pushfold_hu'`

- [ ] **Step 3: Implementar o solver**

Primeiro, editar a linha de import no **topo** de `gambitt/nash.py` — não acrescentar um import no meio do arquivo:

```python
from . import cards, equity, icm, ranges
```

Depois acrescentar ao fim do arquivo:

```python
_COMBO_COUNTS = np.array([len(cards.expand_class(i)) for i in range(169)], dtype=float)


def range_percent(weights):
    """Fração dos 1326 combos coberta pelo range."""
    w = np.asarray(weights, dtype=float)
    return float((w * _COMBO_COUNTS).sum() / ranges.TOTAL_COMBOS)


@dataclass
class Solution:
    shove: np.ndarray
    call: np.ndarray
    iterations: int
    converged: bool
    exploitability: float


def _best_response_shove(spot, call_range):
    return (shove_ev(spot, call_range) > fold_ev(spot)).astype(float)


def _best_response_call(spot, shove_range):
    return (call_ev(spot, shove_range) > bb_fold_ev(spot)).astype(float)


def _exploitability(spot, shove, call):
    """Ganho médio, em EV$ por combo, de desviar para a melhor resposta."""
    w = _COMBO_COUNTS / ranges.TOTAL_COMBOS

    s_ev, f_ev = shove_ev(spot, call), fold_ev(spot)
    cur_sb = shove * s_ev + (1.0 - shove) * f_ev
    best_sb = np.maximum(s_ev, f_ev)

    c_ev, bf_ev = call_ev(spot, shove), bb_fold_ev(spot)
    cur_bb = call * c_ev + (1.0 - call) * bf_ev
    best_bb = np.maximum(c_ev, bf_ev)

    return float(((best_sb - cur_sb) * w).sum() + ((best_bb - cur_bb) * w).sum())


def solve_pushfold_hu(spot, iterations=3000, tol=1e-4, check_every=100):
    """Equilíbrio push/fold heads-up por fictitious play.

    Para quando a exploitability cai abaixo de tol. Medir a variação da
    estratégia não serviria: o passo é 1/(t+1) e encolhe sozinho, esteja a
    estratégia perto do equilíbrio ou não.
    """
    shove = np.full(169, 0.5)
    call = np.full(169, 0.5)
    converged = False
    used = iterations
    for t in range(1, iterations + 1):
        br_s = _best_response_shove(spot, call)
        br_c = _best_response_call(spot, shove)
        step = 1.0 / (t + 1.0)
        shove += (br_s - shove) * step
        call += (br_c - call) * step
        if t % check_every == 0 and _exploitability(spot, shove, call) < tol:
            converged = True
            used = t
            break
    return Solution(
        shove=shove,
        call=call,
        iterations=used,
        converged=converged,
        exploitability=_exploitability(spot, shove, call),
    )
```

- [ ] **Step 4: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_nash_solve.py -v`
Expected: PASS, 9 testes.

Se `test_ten_blind_equilibrium_matches_published_tables` falhar, o problema está no motor, não na tolerância — confira `shove_ev`/`call_ev` contra um cálculo feito à mão para uma única classe antes de tocar nos limites.

- [ ] **Step 5: Commit**

```bash
git add gambitt/nash.py tests/test_nash_solve.py
git commit -m "feat(nash): fictitious play e equilíbrio push/fold heads-up"
```

---

### Task 10: `cli.py` — a entrega verificável do marco 2

**Files:**
- Create: `gambitt/cli.py`
- Test: `tests/test_cli.py`
- Modify: `pyproject.toml` (adiciona o entry point)

**Interfaces:**
- Consumes: tudo o que veio antes.
- Produces: `render_spot(spot: HuSpot, hero: str | None, sol: Solution) -> str`; `main(argv=None) -> int`. Comando: `python3 -m gambitt.cli spot --sb 10 --bb 10 --hand AJo [--payouts 0.65,0.35]`.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_cli.py`:

```python
import pytest
from gambitt import cli


def run(args):
    return cli.main(args)


def test_spot_command_succeeds(capsys):
    assert run(["spot", "--sb", "10", "--bb", "10", "--hand", "AA"]) == 0
    out = capsys.readouterr().out
    assert "SHOVE" in out
    assert "bubble factor" in out.lower()


def test_marginal_hand_is_reported_with_its_ev(capsys):
    run(["spot", "--sb", "10", "--bb", "10", "--hand", "K5o"])
    out = capsys.readouterr().out
    assert "EV" in out


def test_worst_hand_folds_deep(capsys):
    run(["spot", "--sb", "25", "--bb", "25", "--hand", "32o"])
    assert "FOLD" in capsys.readouterr().out


def test_winner_take_all_regime_is_announced(capsys):
    run(["spot", "--sb", "10", "--bb", "10", "--hand", "AA"])
    out = capsys.readouterr().out.lower()
    assert "winner-take-all" in out or "chip ev" in out


def test_ladder_regime_is_announced(capsys):
    run(["spot", "--sb", "10", "--bb", "10", "--hand", "AA", "--payouts", "0.65,0.35"])
    assert "icm" in capsys.readouterr().out.lower()


def test_invalid_hand_reports_the_field(capsys):
    assert run(["spot", "--sb", "10", "--bb", "10", "--hand", "ZZ"]) == 2
    assert "hand" in capsys.readouterr().err.lower()


def test_invalid_stack_reports_the_field(capsys):
    assert run(["spot", "--sb", "0", "--bb", "10", "--hand", "AA"]) == 2
    assert "stack" in capsys.readouterr().err.lower()
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'gambitt.cli'`

- [ ] **Step 3: Implementar a CLI**

```python
"""CLI de verificação: resolve um spot de push/fold heads-up e explica a decisão."""

import argparse
import sys

from . import cards, icm, nash


def _parse_payouts(text):
    if not text:
        return list(icm.WTA)
    try:
        vals = [float(x) for x in text.split(",")]
    except ValueError:
        raise ValueError(f"payouts inválidos: {text!r}")
    if not vals or any(v < 0 for v in vals):
        raise ValueError(f"payouts inválidos: {text!r}")
    return vals


def render_spot(spot, hero, sol):
    lines = []
    wta = len(spot.payouts) == 1 or all(p == 0 for p in spot.payouts[1:])
    bf = icm.bubble_factor([spot.sb_stack, spot.bb_stack], spot.payouts, 0, 1)

    regime = "winner-take-all — chip EV" if wta else "ladder de prêmios — ICM ativo"
    lines.append(f"HEADS-UP  SB {spot.sb_stack:g}bb  x  BB {spot.bb_stack:g}bb")
    lines.append(f"Regime: {regime}   ·   bubble factor {bf:.3f}")
    lines.append(f"Equilíbrio: SB shove {nash.range_percent(sol.shove) * 100:.1f}%  ·  "
                 f"BB call {nash.range_percent(sol.call) * 100:.1f}%")
    if not sol.converged:
        lines.append("AVISO: o solver atingiu o teto de iterações sem convergir.")

    if hero is not None:
        idx = cards.hand_class_index(hero)
        ev_shove = float(nash.shove_ev(spot, sol.call)[idx])
        ev_fold = nash.fold_ev(spot)
        action = "SHOVE" if ev_shove > ev_fold else "FOLD"
        edge = ev_shove - ev_fold
        freq = sol.shove[idx]
        lines.append("")
        lines.append(f"Mão: {cards.hand_class_str(idx)}   ▸  {action}")
        lines.append(f"  EV shove {ev_shove:+.4f}   EV fold {ev_fold:+.4f}   "
                     f"diferença {edge:+.4f}")
        lines.append(f"  Frequência de shove no equilíbrio: {freq * 100:.0f}%")
        if abs(edge) < 0.002:
            lines.append("  Spot de indiferença: o erro aqui custa quase nada.")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gambitt", description="solver de Sit & Go")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("spot", help="resolve um spot de push/fold heads-up")
    sp.add_argument("--sb", type=float, required=True, help="stack do small blind, em bb")
    sp.add_argument("--bb", type=float, required=True, help="stack do big blind, em bb")
    sp.add_argument("--hand", help="mão do herói em notação (ex.: AJo)")
    sp.add_argument("--payouts", help="prêmios separados por vírgula (default: winner-take-all)")
    sp.add_argument("--iterations", type=int, default=3000)
    a = ap.parse_args(argv)

    try:
        payouts = _parse_payouts(a.payouts)
    except ValueError as exc:
        print(f"erro em --payouts: {exc}", file=sys.stderr)
        return 2

    try:
        spot = nash.HuSpot(sb_stack=a.sb, bb_stack=a.bb, payouts=payouts)
    except ValueError as exc:
        print(f"erro de stack: {exc}", file=sys.stderr)
        return 2

    if a.hand is not None:
        try:
            cards.hand_class_index(a.hand)
        except ValueError as exc:
            print(f"erro em --hand: {exc}", file=sys.stderr)
            return 2

    sol = nash.solve_pushfold_hu(spot, iterations=a.iterations)
    print(render_spot(spot, a.hand, sol))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Acrescentar em `pyproject.toml`:

```toml
[project.scripts]
gambitt = "gambitt.cli:main"
```

- [ ] **Step 4: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_cli.py -v`
Expected: PASS, 7 testes.

- [ ] **Step 5: Rodar a suíte inteira**

Run: `python3 -m pytest tests/ -v -m "not slow"`
Expected: PASS em todos os módulos.

- [ ] **Step 6: Verificar o comportamento real**

```bash
python3 -m gambitt.cli spot --sb 10 --bb 10 --hand AJo
python3 -m gambitt.cli spot --sb 25 --bb 25 --hand 72o
python3 -m gambitt.cli spot --sb 8 --bb 12 --hand K9s --payouts 0.65,0.35
```

Confira que a decisão de cada um faz sentido: AJo dá shove a 10bb e 72o folda a 25bb.

**Correção estabelecida durante a Task 9** — este passo dizia originalmente que o terceiro comando anunciaria "ICM ativo com bubble factor acima de 1". Isso é falso: em heads-up o bubble factor é **sempre exatamente 1**, para qualquer estrutura de prêmios, porque com dois jogadores `EV_0 = pay_1 + (s_0/S)·(pay_0 − pay_1)` é transformação afim positiva da fração de fichas e best responses são invariantes a afins positivas. O terceiro comando deve mostrar bubble factor 1.000 e explicar por que o ladder não altera a decisão. Pressão de ICM exige três ou mais jogadores.

- [ ] **Step 7: Commit**

```bash
git add gambitt/cli.py tests/test_cli.py pyproject.toml
git commit -m "feat(cli): resolve e explica spots de push/fold heads-up"
```

---

## O que estes marcos entregam

Ao fim da Task 10, `python3 -m gambitt.cli spot` responde a decisão correta de push/fold heads-up ajustada por ICM, com cada camada numérica verificada: o avaliador contra um segundo avaliador independente, a matriz de equity contra valores publicados, o ICM contra a propriedade de soma dos prêmios, e o equilíbrio contra as tabelas Nash publicadas.

## O que fica para os planos seguintes

- **Push/fold 3-handed** — exige equity de pote 3-way, que a matriz 169×169 não fornece. Problema próprio, com decisão de arquitetura própria.
- **Árvore preflop de stack médio** — open/3bet/4bet sobre sizings discretizados (`preflop.py`).
- **Leitura postflop assistida** — `postflop.py` e a equity com board por enumeração exata.
- **Servidor, frontend e drill** — marcos 4 e 5 do spec.
- **`data/nash_grid/`** — o spec (§4.3) prevê uma grade de ranges de equilíbrio pré-computada. Ela é **otimização de latência**, não correção: aqui o solver resolve cada spot em runtime e o resultado é o mesmo. A grade só faz sentido quando o frontend estiver pedindo spots interativamente, então entra junto com o servidor. Nada nestes marcos depende dela.
