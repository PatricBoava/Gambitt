"""Equity exata com board conhecido, por enumeração completa.

Sem amostragem: com o board na mesa, o que falta enumerar é pequeno o bastante
para ser percorrido inteiro — C(45,2) runouts no flop, 44 no turn, nenhum no
river. Custo medido contra um range de ~20%: 0,46s no flop, 0,23s no turn.

Este módulo NÃO recomenda ação. Dizer "pague, as odds fecham" é aritmética e
vive em `potodds`; dizer "aposte 65% do pote" exige uma árvore de apostas
resolvida por CFR, que é outro motor e não existe aqui.

A DISTRIBUIÇÃO POR CARTA SEGUINTE substitui a contagem de outs, e é melhor por
dois motivos. Primeiro, "9 flush + 3 A + 3 K = 15" dupla-conta e ignora outs
envenenados. Segundo, a moldura pressupõe que o herói está atrás: no caso
medido (AhKh em Qh7h2c contra 20%) ele está em 63,8% e 43 das 47 cartas de turn
o deixam acima de 50% — contar outs ali ensina o oposto do que os números
dizem.

O peso de cada carta seguinte NÃO é uniforme. Um combo do vilão que contém a
carta X nunca coexiste com X no board, então o range é condicionado ao runout.
Medido: os pesos variam 18,5% entre a menor e a maior carta, e a média ingênua
das 47 cartas erra a equity do flop em 0,0015 enquanto a ponderada reconcilia a
3e-14. `weight_by_next_card` é exposto para tornar isso verificável.
"""

from dataclasses import dataclass, field
from itertools import combinations
from math import comb

import numpy as np

from . import cards, ranges as ranges_mod
from .evaluator import eval7_batch

_BOARDS_VALIDOS = (0, 3, 4, 5)


@dataclass
class PostflopEquity:
    """Equity do herói e a distribuição condicional da próxima carta."""

    equity: float
    combos: int
    #: carta -> equity exata do herói condicionada a ela vir em seguida.
    #: Vazio quando não há "próxima carta" única (preflop e river).
    by_next_card: dict = field(default_factory=dict)
    #: carta -> peso condicional dela. Proporcional a P(essa carta vir), e é o
    #: que faz a média das cartas reproduzir a equity da street.
    weight_by_next_card: dict = field(default_factory=dict)


def _validate(hero, board):
    hero, board = list(hero), list(board)
    if len(hero) != 2:
        raise ValueError(f"a mão do herói precisa de 2 cartas, recebeu {len(hero)}")
    if len(board) not in _BOARDS_VALIDOS:
        raise ValueError(
            f"board de {len(board)} cartas não é uma street válida "
            f"(esperado 0, 3, 4 ou 5)")
    todas = hero + board
    for c in todas:
        if not 0 <= int(c) < 52:
            raise ValueError(f"carta fora de faixa: {c!r}")
    vistas = set()
    for c in todas:
        if int(c) in vistas:
            # Nomear pela notação, não pelo índice: "carta repetida: 50" não
            # diz nada a quem digitou "Ah".
            raise ValueError(f"carta repetida entre mão e board: {cards.card_str(int(c))}")
        vistas.add(int(c))
    return hero, board, vistas


def _available_combos(villain_weights, usadas):
    combos = [(c, w) for c, w in ranges_mod.to_combos(np.asarray(villain_weights, float))
              if c[0] not in usadas and c[1] not in usadas]
    if not combos:
        raise ValueError(
            "nenhum combo do vilão sobrevive aos bloqueadores da mão e do board: "
            "equity zero seria número plausível e errado — o vilão não pode "
            "estar nesta situação")
    return combos


def equity_vs_range(hero, board, villain_weights, chunk=200_000):
    """Equity exata do herói contra `villain_weights`, dado o board.

    Enumera todos os runouts que faltam; não há amostragem e não há erro
    estatístico a reportar. A distribuição por carta seguinte sai da MESMA
    passada — agrupá-la depois, carta a carta, custaria 20x (medido: 10,5s
    contra 0,46s) para o mesmo resultado.
    """
    hero, board, usadas = _validate(hero, board)
    combos = _available_combos(villain_weights, usadas)
    restantes = [c for c in range(52) if c not in usadas]
    faltam = 5 - len(board)

    heroi_arr = np.array(hero, dtype=np.int64)
    board_arr = np.array(board, dtype=np.int64)

    # Distribuição por carta seguinte só faz sentido quando há uma "próxima
    # carta" identificável: flop (vem o turn) e turn (vem o river). No preflop
    # a próxima carta é uma das cinco do board, sem ordem; no river não há.
    rastreia = faltam in (1, 2)
    num_carta = np.zeros(52)
    peso_carta = np.zeros(52)

    total_num = total_peso = 0.0
    for combo, w in combos:
        livres = np.array([c for c in restantes if c not in combo], dtype=np.int64)
        vilao_arr = np.array(combo, dtype=np.int64)

        if faltam == 0:
            pts = _pontos(heroi_arr, vilao_arr, board_arr[None, :])
            total_num += w * float(pts[0])
            total_peso += w
            continue

        # Card x aparece em C(n-1, faltam-1) dos C(n, faltam) runouts; dividir
        # por essa contagem transforma a soma acumulada na média condicional.
        por_carta = comb(len(livres) - 1, faltam - 1)
        soma = 0.0
        n = 0
        acumulado = np.zeros(52) if rastreia else None

        for bloco in _runouts(livres, faltam, chunk):
            boards = np.concatenate(
                [np.tile(board_arr, (len(bloco), 1)), bloco], axis=1)
            pts = _pontos(heroi_arr, vilao_arr, boards)
            soma += float(pts.sum())
            n += len(bloco)
            if rastreia:
                for j in range(faltam):
                    acumulado += np.bincount(bloco[:, j], weights=pts, minlength=52)

        total_num += w * soma / n
        total_peso += w
        if rastreia:
            num_carta += w * acumulado / por_carta
            # A carta x recebe peso w de TODO combo que não a contém; combos
            # que a contêm nunca a geram como runout e caem fora sozinhos.
            peso_carta[livres] += w

    by_next, peso_next = {}, {}
    if rastreia:
        for c in range(52):
            if peso_carta[c] > 0:
                by_next[c] = float(num_carta[c] / peso_carta[c])
                peso_next[c] = float(peso_carta[c])

    return PostflopEquity(
        equity=total_num / total_peso,
        combos=len(combos),
        by_next_card=by_next,
        weight_by_next_card=peso_next,
    )


def _runouts(livres, faltam, chunk):
    """Runouts em blocos, para o pico de memória não crescer com o range."""
    buf = []
    for r in combinations(livres.tolist(), faltam):
        buf.append(r)
        if len(buf) >= chunk:
            yield np.array(buf, dtype=np.int64)
            buf = []
    if buf:
        yield np.array(buf, dtype=np.int64)


def _pontos(heroi, vilao, boards):
    """1 para vitória do herói, 0,5 para empate, 0 para derrota."""
    m = len(boards)
    h = eval7_batch(np.concatenate([np.tile(heroi, (m, 1)), boards], axis=1))
    v = eval7_batch(np.concatenate([np.tile(vilao, (m, 1)), boards], axis=1))
    return (h > v).astype(float) + 0.5 * (h == v)
