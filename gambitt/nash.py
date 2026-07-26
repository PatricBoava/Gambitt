"""Push/fold heads-up: EV em dinheiro de cada ação e equilíbrio por fictitious play.

Stacks em big blinds, com os blinds já postados. O SB age primeiro.
Bloqueadores entram via equity.availability_matrix(), o que transforma
"quantos combos do vilão sobram" em multiplicação de matriz.
"""

import math
import numbers
from dataclasses import dataclass, field

import numpy as np

from . import cards, equity, icm, ranges


@dataclass
class HuSpot:
    sb_stack: float
    bb_stack: float
    payouts: list = field(default_factory=lambda: list(icm.WTA))
    sb_blind: float = 0.5
    bb_blind: float = 1.0
    # Stacks dos jogadores vivos no torneio que NÃO estão nesta mão. Vazio
    # reproduz o comportamento anterior à árvore 3-handed, onde os dois da mão
    # eram todo o torneio.
    other_stacks: list = field(default_factory=list)

    def __post_init__(self):
        if self.sb_stack <= 0 or self.bb_stack <= 0:
            raise ValueError("ambos os jogadores precisam de fichas")
        if self.sb_stack < self.sb_blind or self.bb_stack < self.bb_blind:
            raise ValueError("stack menor que o blind postado")
        for s in self.other_stacks:
            if isinstance(s, bool) or not isinstance(s, numbers.Real):
                raise ValueError(f"stack de terceiro vivo inválido: {s!r}")
            if not math.isfinite(s) or s <= 0:
                raise ValueError(
                    f"stack de terceiro vivo precisa ser positivo e finito: {s!r}"
                )

    @property
    def effective(self):
        return min(self.sb_stack, self.bb_stack)


def _sb_ev(spot, sb_stack, bb_stack):
    # Os vivos fora da mão entram no ICM: com três no torneio a chegada deixa
    # de ser linear em fichas, e o payout volta a mudar decisão.
    return icm.icm_ev([sb_stack, bb_stack] + list(spot.other_stacks), spot.payouts)[0]


def _bb_ev(spot, sb_stack, bb_stack):
    return icm.icm_ev([sb_stack, bb_stack] + list(spot.other_stacks), spot.payouts)[1]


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
    # Mantém a decomposição win/tie/lose em vez de colapsar para
    # `eq * ev_win + (1 - eq) * ev_lose`: hoje as duas formas são
    # equivalentes porque o ICM heads-up é afim em fichas, e nesse regime
    # um pote empatado cai exatamente no ponto médio entre ev_win e
    # ev_lose (por isso os 111 testes não distinguem uma forma da outra).
    # Isso deixa de valer com 3+ jogadores, onde um pote dividido a três
    # não é o ponto médio de ganhar/perder — a razão de manter esta forma
    # só se paga no trabalho 3-handed futuro. NÃO simplificar.
    showdown = win * ev_win + tie * ev_tie + lose * ev_lose
    return (1.0 - p_call) * ev_uncalled + p_call * showdown


def call_ev(spot, shove_range):
    """EV$ do BB ao pagar o shove, com cada uma das 169 classes."""
    shove_range = np.asarray(shove_range, dtype=float)
    if not np.any(shove_range):
        # Vilão nunca dá shove: a decisão de pagar não existe (não é "sempre
        # perde tudo"). Diferente de shove_ev com call_range vazio — lá o
        # fallback eq=0/tie=0 é inofensivo porque é multiplicado por
        # p_call=0; aqui eq/tie alimentam win/lose direto, sem esse freio,
        # e devolveriam silenciosamente "pagar é sempre desastre".
        raise ValueError(
            "range de shove vazio: a decisão de pagar não existe quando o "
            "vilão nunca dá shove"
        )
    # _showdown_weights devolve, para cada classe do herói, a equity contra o
    # range recebido — aqui o herói é o BB e o range é o que deu shove.
    _, eq, tie = _showdown_weights(shove_range)
    eff = spot.effective

    ev_win = _bb_ev(spot, spot.sb_stack - eff, spot.bb_stack + eff)
    ev_lose = _bb_ev(spot, spot.sb_stack + eff, spot.bb_stack - eff)
    ev_tie = _bb_ev(spot, spot.sb_stack, spot.bb_stack)

    win = eq - tie / 2.0
    lose = 1.0 - eq - tie / 2.0
    # Mesma decomposição win/tie/lose de shove_ev, pelo mesmo motivo:
    # equivalente à forma colapsada só porque o ICM heads-up é afim (pote
    # empatado == ponto médio de ev_win/ev_lose); deixa de valer com 3+
    # jogadores. NÃO simplificar — ver comentário em shove_ev.
    return win * ev_win + tie * ev_tie + lose * ev_lose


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
