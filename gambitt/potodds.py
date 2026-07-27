"""Pot odds: a aritmética que transforma equity em decisão de pagar.

CONVENÇÃO, fixada aqui porque é onde se erra: `pot_before_call` é o pote JÁ
incluindo a aposta do vilão, e `to_call` é o que o herói precisa pôr. Vencendo,
ele leva `pot_before_call` de lucro (recupera o próprio call); perdendo, perde
`to_call`.

    required_equity = to_call / (pot_before_call + to_call)
    call_ev         = equity * pot_before_call - (1 - equity) * to_call

Conferido à mão: pote 12, vilão aposta 6 -> `pot_before_call = 18`,
`to_call = 6`. Required = 6/24 = 25%. Com equity 0,6381 o EV do call é
0.6381*18 - 0.3619*6 = +9,31bb.

O erro clássico é usar o pote FINAL (24) no lugar do pote antes do call na
fórmula do EV, o que infla o resultado; um rascunho deste projeto anunciou
+4,6bb para o caso acima, errado por um fator de dois. As duas fórmulas se
amarram na fronteira — `call_ev(required_equity(...)) == 0` — e é esse par que
os testes fixam.

Este módulo não decide sizing de aposta. Isso exige uma árvore resolvida por
CFR e não existe neste projeto.
"""

import math
import numbers
from dataclasses import dataclass


@dataclass
class Decision:
    """Veredito de pagar, com a margem que o sustenta."""

    action: str          # "CALL" ou "FOLD"
    required: float      # equity mínima para o call empatar
    equity: float
    edge: float          # EV$ do call em fichas; negativo significa foldar
    #: True quando a margem é fina o bastante para o erro não custar quase nada
    marginal: bool = False


#: Abaixo desta fração da equity necessária, a decisão é indiferente na prática.
_MARGEM_INDIFERENCA = 0.01


def _check_amount(v, label):
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise ValueError(f"{label} inválido (esperado número): {v!r}")
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"{label} precisa ser finito: {v}")
    if v <= 0:
        raise ValueError(f"{label} precisa ser positivo: {v}")
    return v


def _check_equity(eq):
    if isinstance(eq, bool) or not isinstance(eq, numbers.Real):
        raise ValueError(f"equity inválida (esperado número): {eq!r}")
    eq = float(eq)
    if not math.isfinite(eq) or not 0.0 <= eq <= 1.0:
        raise ValueError(f"equity precisa estar em [0, 1]: {eq}")
    return eq


def required_equity(to_call, pot_before_call):
    """Equity mínima para o call empatar: a fatia que o call representa do pote final."""
    to_call = _check_amount(to_call, "to_call")
    pot_before_call = _check_amount(pot_before_call, "pot_before_call")
    return to_call / (pot_before_call + to_call)


def call_ev(equity, to_call, pot_before_call):
    """EV$ do call, em fichas. Zero exatamente na equity necessária."""
    equity = _check_equity(equity)
    to_call = _check_amount(to_call, "to_call")
    pot_before_call = _check_amount(pot_before_call, "pot_before_call")
    return equity * pot_before_call - (1.0 - equity) * to_call


def verdict(equity, to_call, pot_before_call):
    """Pagar ou desistir, com a margem."""
    req = required_equity(to_call, pot_before_call)
    edge = call_ev(equity, to_call, pot_before_call)
    equity = _check_equity(equity)
    return Decision(
        action="CALL" if edge > 0 else "FOLD",
        required=req,
        equity=equity,
        edge=edge,
        marginal=abs(equity - req) < _MARGEM_INDIFERENCA,
    )
