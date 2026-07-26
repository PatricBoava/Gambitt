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


_CLASS_COMBOS = None


def _class_combo_pool():
    """Para cada uma das 169 classes, seus combos concretos.

    Cacheado: o solver chama isto nove vezes por refresh e o conteúdo é
    constante — 169 chamadas a `expand_class` por nó era desperdício puro.
    """
    global _CLASS_COMBOS
    if _CLASS_COMBOS is None:
        _CLASS_COMBOS = [np.array(cards.expand_class(i), dtype=np.int64) for i in range(169)]
    return _CLASS_COMBOS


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
    dead = np.array(sorted(set(dead)), dtype=np.int64)
    _check_feasible(pools, dead)
    return _sample_all_classes(pools, values_by_code, k, int(samples), rng, dead)


def _check_feasible(villain_pools, dead):
    """Recusa cedo o que a amostragem por rejeição nunca conseguiria preencher.

    Com cartas mortas, uma classe pode ficar sem nenhum combo viável — três
    ases no board deixam a classe AA impossível. A rejeição então descarta
    100% das tentativas daquela classe e o laço gira para sempre: nem exceção,
    nem nan, só um processo pendurado.

    Falha alto em vez de devolver nan para as classes impossíveis. nan
    escaparia de toda comparação (`nan > x` é False), então uma melhor
    resposta viraria em silêncio "sempre foldar" — o número plausível e errado
    que este projeto existe para não produzir. Quem quiser resultado parcial
    filtra as classes antes de chamar.
    """
    if not dead.size:
        return
    mortas = set(int(c) for c in dead)
    impossiveis = [i for i, combos in enumerate(_class_combo_pool())
                   if not any(int(a) not in mortas and int(b) not in mortas
                              for a, b in combos)]
    if impossiveis:
        nomes = ", ".join(cards.hand_class_str(i) for i in impossiveis[:6])
        raise ValueError(
            f"{len(impossiveis)} classes ficam sem combo viável com as cartas "
            f"mortas informadas ({nomes}{'...' if len(impossiveis) > 6 else ''}): "
            "a amostragem por rejeição nunca as preencheria")
    for j, (arr, _) in enumerate(villain_pools):
        if not np.any(~np.isin(arr, dead).any(axis=1)):
            raise ValueError(
                f"o range do vilão {j} fica sem combo viável com as cartas mortas")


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


_PADDED = None
_ROWS_POR_LOTE = 400_000


def _padded_class_combos():
    """Combos das 169 classes num array retangular (169, 12, 2) + contagens.

    Permite escolher o combo do herói de QUALQUER classe com uma indexação só,
    que é o que torna possível amostrar as 169 classes num único lote.
    """
    global _PADDED
    if _PADDED is None:
        per = _class_combo_pool()
        largura = max(len(a) for a in per)
        pad = np.zeros((169, largura, 2), dtype=np.int64)
        cnt = np.empty(169, dtype=np.int64)
        for i, a in enumerate(per):
            pad[i, :len(a)] = a
            cnt[i] = len(a)
        _PADDED = (pad, cnt)
    return _PADDED


def _sample_all_classes(villain_pools, values_by_code, k, samples, rng, dead):
    """Média e erro por classe, amostrando todas as 169 num lote só.

    Um laço de 169 iterações fazia dezenas de chamadas numpy sobre arrays de
    poucos milhares de linhas, onde o overhead por chamada domina o trabalho
    real. Aqui as classes viajam juntas e cada operação vê centenas de milhares
    de linhas de uma vez; o herói de cada linha sai da classe indicada por
    `rows`. O resultado é estatisticamente idêntico — mesma distribuição, mesma
    rejeição por carta repetida.

    O número de amostras aceitas por classe pode passar de `samples` (a rejeição
    não é uniforme entre classes), o que só melhora a estimativa: a média sobre
    quantas amostras aceitas houver é não-enviesada de qualquer forma.
    """
    pad, cnt = _padded_class_combos()
    soma = np.zeros(169)
    soma_q = np.zeros(169)
    tidos = np.zeros(169, dtype=np.int64)
    falta = np.full(169, samples, dtype=np.int64)
    # Aceitação da rejeição: ~0.50 com dois jogadores (9 cartas), ~0.34 com três
    # (11). Começa no analítico e se auto-ajusta ao medido.
    fator = 2.1 if k <= 2 else 3.1

    vazias = 0
    while falta.any():
        antes = int(tidos.sum())
        pendentes = np.nonzero(falta)[0]
        por_classe = (falta[pendentes] * fator).astype(np.int64) + 32
        # fatia em lotes para o pico de memória não crescer com `samples`
        corte = np.searchsorted(np.cumsum(por_classe), _ROWS_POR_LOTE) + 1
        for ini in range(0, len(pendentes), max(1, corte)):
            bloco = pendentes[ini:ini + max(1, corte)]
            rows = np.repeat(bloco, por_classe[ini:ini + max(1, corte)])
            n = len(rows)

            escolha = (rng.random(n) * cnt[rows]).astype(np.int64)
            maos = [pad[rows, escolha]]
            for arr, p in villain_pools:
                maos.append(arr[rng.choice(len(arr), size=n, p=p)])
            board = rng.integers(0, 52, size=(n, 5))
            allc = np.concatenate(maos + [board], axis=1)       # (n, 2k+5)

            ruim = np.isin(allc, dead).any(axis=1) if dead.size else np.zeros(n, dtype=bool)
            ruim |= (np.diff(np.sort(allc, axis=1), axis=1) == 0).any(axis=1)
            bons = allc[~ruim]
            classes = rows[~ruim]
            if not len(bons):
                continue

            tabuleiro = bons[:, 2 * k:]
            evals = np.empty((len(bons), k), dtype=np.int64)
            for j in range(k):
                evals[:, j] = eval7_batch(
                    np.concatenate([bons[:, 2 * j:2 * j + 2], tabuleiro], axis=1))
            vals = values_by_code[_pattern_codes(evals, k)]

            soma += np.bincount(classes, weights=vals, minlength=169)
            soma_q += np.bincount(classes, weights=vals * vals, minlength=169)
            tidos += np.bincount(classes, minlength=169)

        fator = min(8.0, max(1.5, float(por_classe.sum()) / max(1, int(tidos.sum())) * 1.1)) \
            if tidos.sum() else fator
        falta = np.maximum(0, samples - tidos)
        # Rede final: `_check_feasible` pega a inviabilidade por classe, mas a
        # inviabilidade CONJUNTA (dois vilões travados em AA mais um herói em
        # AA precisaria de seis ases) só aparece na rejeição. Sem esta guarda o
        # laço giraria para sempre em vez de acusar.
        vazias = vazias + 1 if int(tidos.sum()) == antes else 0
        if vazias >= 3:
            raise ValueError(
                "amostragem sem progresso: as classes pendentes "
                f"({int((falta > 0).sum())} delas) não têm combinação viável "
                "com os ranges e cartas mortas informados")

    media = soma / tidos
    var = np.maximum(0.0, (soma_q - soma * media) / np.maximum(1, tidos - 1))
    return media, np.sqrt(var / tidos)
