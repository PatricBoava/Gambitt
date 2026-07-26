"""O spot de push/fold 3-handed e o EV em dólares de cada nó da árvore.

Assentos são fixos: BTN age primeiro, depois SB, depois BB. Stacks são o total
de cada jogador ANTES de postar os blinds, mesma convenção do motor heads-up.
"""

import math
import numbers
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from . import equity3, icm, sidepot

BTN, SB, BB = 0, 1, 2


@dataclass
class ThreeSpot:
    btn_stack: float
    sb_stack: float
    bb_stack: float
    payouts: list = field(default_factory=lambda: [1.0])
    sb_blind: float = 0.5
    bb_blind: float = 1.0

    def __post_init__(self):
        for name, v in (("btn", self.btn_stack), ("sb", self.sb_stack), ("bb", self.bb_stack)):
            if isinstance(v, bool) or not isinstance(v, numbers.Real):
                raise ValueError(f"stack do {name} inválido: {v!r}")
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f"stack do {name} precisa ser positivo e finito: {v}")
            # Um stack entre o small e o big blind quebra a árvore: o shove do
            # curto fica abaixo do que o BB já postou, e a camada de pote acima
            # dele não tem dono elegível. Push/fold com menos de um big blind é
            # decisão degenerada de qualquer forma — rejeitar é mais honesto que
            # devolver um número de uma árvore mal definida.
            if v < self.bb_blind:
                raise ValueError(
                    f"stack do {name} menor que o big blind ({v} < {self.bb_blind}): "
                    "a árvore de push/fold não é bem definida abaixo de 1bb"
                )
        pays = [float(p) for p in self.payouts]
        if not pays:
            raise ValueError("payouts vazio")
        if any(not math.isfinite(p) or p < 0 for p in pays):
            raise ValueError(f"payouts precisa ser finito e não-negativo: {pays}")
        if any(b > a for a, b in zip(pays, pays[1:])):
            raise ValueError(f"payouts precisa ser não-crescente: {pays}")

    @property
    def stacks(self):
        return [self.btn_stack, self.sb_stack, self.bb_stack]


def commits_for(spot, shovers, callers):
    """Fichas comprometidas por assento, dado quem deu shove e quem pagou.

    Quem entra na mão vai all-in e compromete o stack INTEIRO; quem não entra
    contribui só com o blind que postou. Não há cap aqui de propósito: o
    excedente que ninguém cobriu volta pelas camadas de `sidepot.layers`, que é
    a única representação correta quando os stacks são desiguais.

    Capar pelo menor stack dos envolvidos perderia dinheiro real: com 20/8/15
    all-in a três o pote é 43 (24 principal + 14 lateral + 5 devolvidos), não
    24 — as 7bb que BTN e BB disputam acima do curto são pote de verdade.
    """
    blinds = [0.0, spot.sb_blind, spot.bb_blind]
    involved = set(shovers) | set(callers)
    for s in involved:
        if s not in (BTN, SB, BB):
            raise ValueError(f"assento inválido: {s!r}")
    return [spot.stacks[s] if s in involved else blinds[s] for s in range(3)]


def stacks_after(spot, commits, payoffs):
    """Stacks resultantes: cada jogador perde o que comprometeu e ganha o que levou.

    Stack negativo é sempre erro do chamador — `commits_for` nunca compromete
    mais que o stack. Levantar em vez de clampar a zero é deliberado: um clamp
    silencioso absorveria commits inconsistentes e devolveria um EV$ plausível
    e errado, que é o modo de falha mais caro deste projeto.
    """
    out = []
    for s in range(3):
        v = spot.stacks[s] - commits[s] + payoffs[s]
        if v < -1e-9:
            raise ValueError(
                f"stack final negativo no assento {s}: {v} "
                f"(stack {spot.stacks[s]}, commit {commits[s]}, payoff {payoffs[s]})"
            )
        out.append(max(0.0, v))          # só absorve resíduo de ponto flutuante
    return out


def dollar_values_by_code(spot, hero_seat, commits, seats):
    """EV$ do herói para cada padrão de ranking possível entre `seats`.

    Aqui mora a correção que dá nome ao módulo: o ICM NÃO é linear em fichas,
    então mediar payoffs em fichas e converter no fim dá resposta errada. Cada
    padrão vira um vetor de stacks finais e passa por icm_ev individualmente —
    no máximo 27 chamadas com três jogadores, uma vez por nó.

    `seats` são os jogadores do showdown, na mesma ordem que `equity3` assume:
    [herói, vilões por assento crescente]. Quem não está em `seats` foldou —
    contribuiu fichas mas não disputa nenhuma camada.

    Códigos que não correspondem a um ranking possível ficam zerados; o Monte
    Carlo nunca os produz.
    """
    k = len(seats)
    vals = np.zeros(k ** k)

    for strengths in product(range(k), repeat=k):
        order = tuple(sum(1 for o in strengths if o > s) for s in strengths)
        ranks = [None] * 3
        for pos, seat in enumerate(seats):
            ranks[seat] = k - 1 - order[pos]      # order 0 (melhor) -> rank alto
        payoffs = sidepot.distribute(commits, ranks)
        stacks = stacks_after(spot, commits, payoffs)
        # `tiebreak` = stacks pré-mão. Num all-in 3-way o vencedor leva tudo e
        # DOIS jogadores zeram na mesma mão; a regra de torneio dá a colocação
        # melhor a quem começou com mais fichas. Sem isso as duas colocações
        # seriam divididas igualmente, o que só é correto quando os eliminados
        # tinham stacks iguais — e é justamente o caso que não interessa aqui,
        # já que este módulo existe para stacks desiguais.
        vals[sidepot.order_code(order, k)] = icm.icm_ev(
            stacks, spot.payouts, tiebreak=spot.stacks)[hero_seat]
    return vals


def node_ev(spot, hero_seat, villain_ranges, commits, samples, rng):
    """EV$ do herói por classe neste nó, e o desvio-padrão estimado da média.

    O valor de cada padrão de ranking já vem em dólares, então o Monte Carlo
    devolve diretamente a média em dólares e o erro sai na mesma unidade — sem
    nenhuma conversão posterior que a não-linearidade do ICM invalidaria.
    """
    seats = tuple([hero_seat] + sorted(villain_ranges))
    vals = dollar_values_by_code(spot, hero_seat, commits, seats)
    return equity3.expected_value_all_classes(
        hero_seat=hero_seat, villain_ranges=villain_ranges, commits=commits,
        values_by_code=vals, samples=samples, rng=rng,
    )
