"""Equity de showdown por Monte Carlo sobre ranges.

A tabela 169x169x169 seria o objeto errado: são 818.805 células mesmo com
simetria, ~30h de CPU, e o solver nunca precisa de uma célula isolada — precisa
da equity do herói contra o PAR de ranges dos vilões. Aqui isso é estimado
direto, amostrando (combo do herói, combos dos vilões, board) e avaliando.

Serve 2-way e 3-way pela mesma porta: um `villain_ranges` de um elemento
reproduz o showdown heads-up, e é assim que o motor novo se amarra ao antigo.

Bloqueadores saem de graça: a amostra é rejeitada quando duas cartas coincidem,
o que dá exatamente a distribuição conjunta condicionada a cartas distintas —
a mesma correção que o motor 2-way faz caminhando combo a combo.
"""

import numbers

import numpy as np

from . import cards, ranges as ranges_mod, sidepot
from .evaluator import eval7_batch


def _check_seat(seat, n, label):
    """Valida um assento. Rejeita negativos: -1 indexaria o último elemento e
    devolveria um número plausível em vez de sinalizar o erro.
    """
    if isinstance(seat, bool) or not isinstance(seat, numbers.Integral):
        raise ValueError(f"{label} inválido (esperado int): {seat!r}")
    if not 0 <= int(seat) < n:
        raise ValueError(f"{label} fora de faixa: {seat} (esperado 0 <= assento < {n})")
    return int(seat)


def _combo_pool(weights):
    """Combos com peso positivo e a distribuição de amostragem sobre eles."""
    combos = ranges_mod.to_combos(np.asarray(weights, dtype=float))
    if not combos:
        raise ValueError("range de vilão vazio")
    arr = np.array([c for c, _ in combos], dtype=np.int64)      # (m, 2)
    w = np.array([w for _, w in combos], dtype=float)
    return arr, w / w.sum()


def _class_combo_pool():
    """Para cada uma das 169 classes, seus combos concretos."""
    return [np.array(cards.expand_class(i), dtype=np.int64) for i in range(169)]


def expected_value_all_classes(hero_seat, villain_ranges, commits, values_by_code,
                               samples, rng, dead=()):
    """Valor esperado do herói por classe, e o desvio-padrão estimado da média.

    `values_by_code[c]` é quanto vale para o herói o padrão de ranking `c`, na
    codificação de `sidepot.order_code`. Quem chama escolhe a unidade — fichas
    ou dólares. Este módulo nunca faz média de fichas para converter depois,
    porque o ICM não é linear e a conversão da média não é a média da conversão.

    O padrão é indexado pelos jogadores do SHOWDOWN, não por todos os assentos:
    `k = 1 + len(villain_ranges)`, na ordem [herói, vilões por assento crescente].
    Quem foldou contribuiu fichas mas não aparece no padrão — cabe a quem monta
    `values_by_code` refletir isso ao chamar `sidepot.distribute`.
    """
    commits = [float(c) for c in commits]
    n = len(commits)
    if n == 0:
        raise ValueError("lista de commits vazia")
    hero_seat = _check_seat(hero_seat, n, "hero_seat")
    if not villain_ranges:
        raise ValueError("nenhum vilão informado")
    for seat in villain_ranges:
        s = _check_seat(seat, n, "assento de vilão")
        if s == hero_seat:
            raise ValueError(f"assento de vilão igual ao do herói: {s}")
    if not isinstance(samples, numbers.Integral) or samples <= 0:
        raise ValueError(f"samples precisa ser inteiro positivo: {samples!r}")

    seats = [hero_seat] + sorted(villain_ranges)
    k = len(seats)
    values_by_code = np.asarray(values_by_code, dtype=float)
    if values_by_code.shape != (k ** k,):
        raise ValueError(
            f"values_by_code tem shape {values_by_code.shape}, esperado ({k ** k},) "
            f"para {k} jogadores no showdown")

    pools = [_combo_pool(villain_ranges[s]) for s in seats[1:]]
    per_class = _class_combo_pool()
    dead = np.array(sorted(set(dead)), dtype=np.int64)

    ev = np.zeros(169)
    err = np.zeros(169)
    for i in range(169):
        vals = _sample_values(per_class[i], pools, values_by_code, k, int(samples), rng, dead)
        ev[i] = vals.mean()
        err[i] = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return ev, err


def _pattern_codes(evals, k):
    """Código do padrão de ranking de cada linha de `evals`.

    `order[j]` = quantos jogadores são estritamente melhores que j. O elemento
    [s, a, b] compara evals[s, b] > evals[s, a], então a soma corre sobre b
    (axis=2) para dar a contagem de cada a.

    Forma vetorizada de `sidepot.order_code`; a equivalência com o original é
    fixada por teste, porque duas cópias de uma codificação divergem em silêncio.
    """
    order = (evals[:, None, :] > evals[:, :, None]).sum(axis=2)
    return (order * (k ** np.arange(k))).sum(axis=1)


def _sample_values(hero_combos, villain_pools, values_by_code, k, samples, rng, dead):
    """Valor do herói em `samples` showdowns amostrados.

    O herói ocupa sempre a coluna 0 do array de avaliações, e os vilões seguem
    na ordem de assento — é essa ordem que `values_by_code` assume.
    """
    need = samples
    out = []
    while need > 0:
        draw = int(need * 2.2) + 64
        hands = [hero_combos[rng.integers(0, len(hero_combos), size=draw)]]
        for arr, p in villain_pools:
            hands.append(arr[rng.choice(len(arr), size=draw, p=p)])
        board = rng.integers(0, 52, size=(draw, 5))
        allc = np.concatenate(hands + [board], axis=1)          # (draw, 2k+5)
        bad = np.isin(allc, dead).any(axis=1) if dead.size else np.zeros(draw, dtype=bool)
        srt = np.sort(allc, axis=1)
        bad |= (np.diff(srt, axis=1) == 0).any(axis=1)
        keep = allc[~bad]
        if len(keep):
            out.append(keep)
        need = samples - sum(len(a) for a in out)
    allc = np.concatenate(out, axis=0)[:samples]

    board = allc[:, 2 * k:]
    evals = np.empty((allc.shape[0], k), dtype=np.int64)
    for j in range(k):
        evals[:, j] = eval7_batch(np.concatenate([allc[:, 2 * j:2 * j + 2], board], axis=1))

    return values_by_code[_pattern_codes(evals, k)]
