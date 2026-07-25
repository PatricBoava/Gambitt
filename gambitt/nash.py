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
    return win * ev_win + tie * ev_tie + lose * ev_lose
