"""Ranges de abertura convencionais, rotulados como convenção.

POR QUE ESTE MÓDULO EXISTE, e por que ele não é um solver disfarçado: a árvore
de push/fold não tem flop. Todo terminal dela é "alguém leva os blinds" ou um
showdown de all-in, onde não sobra decisão nenhuma. Se a mão chegou ao flop,
ela não foi jogada em push/fold — logo os ranges de equilíbrio que `nash3`
calcula **não se aplicam** e não podem semear o range do vilão postflop.

Sem uma tabela declaradamente convencional, o operador partiria de um range do
solver que não vale para a situação: número exato apoiado em premissa
inaplicável, que é o pior resultado possível aqui.

Então: estes ranges são **convenção de mercado**, não equilíbrio. Cada consulta
devolve essa origem por escrito, e a interface é obrigada a exibi-la junto do
range. Não há solver de open/3bet neste projeto, e fingir que há seria o erro
que o spec inteiro existe para evitar.

Os ranges seguem a lógica de sempre em jogo de 3 mesas curtas: mais curto abre
mais largo (menos manobra postflop, mais valor em levar os blinds), e a posição
tardia abre mais que a adiantada.
"""

import math

import numpy as np

from . import ranges as ranges_mod

ORIGEM = "convenção de mercado, não equilíbrio"

#: posição -> lista de (stack máximo em bb, notação do range).
#: A primeira faixa cujo teto cobre o stack é a que vale.
_TABELA = {
    "btn": [
        (12.0, "22+, A2s+, K2s+, Q4s+, J6s+, T6s+, 96s+, 85s+, 75s+, 64s+, 54s, "
               "A2o+, K5o+, Q8o+, J8o+, T8o+, 98o"),
        (20.0, "22+, A2s+, K4s+, Q7s+, J8s+, T8s+, 98s, 87s, "
               "A4o+, K9o+, QTo+, JTo"),
        (float("inf"), "22+, A2s+, K7s+, Q9s+, JTs, T9s, A7o+, KTo+, QJo"),
    ],
    "sb": [
        (12.0, "22+, A2s+, K2s+, Q5s+, J7s+, T7s+, 97s+, 86s+, 75s+, 65s, "
               "A2o+, K7o+, Q9o+, J9o+, T9o"),
        (20.0, "22+, A2s+, K5s+, Q8s+, J9s+, T9s, 98s, A5o+, K9o+, QTo+, JTo"),
        (float("inf"), "22+, A2s+, K8s+, QTs+, JTs, A8o+, KTo+, QJo"),
    ],
    "bb": [   # defesa do BB é mais larga por causa do desconto do blind postado
        (12.0, "22+, A2s+, K2s+, Q2s+, J4s+, T5s+, 95s+, 84s+, 74s+, 63s+, 53s+, "
               "A2o+, K4o+, Q7o+, J7o+, T7o+, 97o+, 87o"),
        (20.0, "22+, A2s+, K2s+, Q4s+, J6s+, T7s+, 97s+, 86s+, 76s, "
               "A2o+, K7o+, Q9o+, J9o+, T9o"),
        (float("inf"), "22+, A2s+, K4s+, Q7s+, J8s+, T8s+, 98s, A5o+, K9o+, QTo+, JTo"),
    ],
}

POSICOES = tuple(_TABELA)


def opening_range(position, stack_bb):
    """Range convencional de abertura, com a origem por escrito.

    Devolve `(pesos, origem)`. A origem NUNCA diz "equilíbrio" — este módulo
    não resolve nada, e quem exibe o número precisa poder dizer de onde veio.
    """
    pos = str(position).lower()
    if pos not in _TABELA:
        raise ValueError(
            f"posição inválida: {position!r} (esperado {', '.join(POSICOES)})")
    try:
        stack = float(stack_bb)
    except (TypeError, ValueError):
        raise ValueError(f"stack inválido: {stack_bb!r}")
    if not np.isfinite(stack) or stack <= 0:
        raise ValueError(f"stack precisa ser positivo e finito: {stack_bb!r}")

    anterior = 0.0
    for teto, notacao in _TABELA[pos]:
        if stack <= teto:
            pesos = ranges_mod.parse_range(notacao)
            faixa = (f"até {teto:g}bb" if math.isfinite(teto)
                     else f"acima de {anterior:g}bb")
            return pesos, f"{ORIGEM} — abertura de {pos.upper()}, {faixa}"
        anterior = teto
    raise AssertionError("tabela sem faixa aberta no topo")   # pragma: no cover
