"""CLI de verificação: resolve um spot de push/fold heads-up e explica a decisão."""

import argparse
import math
import sys

from . import cards, icm, nash

# Este CLI só resolve spots heads-up: no máximo 2 posições pagas fazem
# sentido aqui. Mais que isso não é "um payout maior", é um modelo
# diferente (3+ jogadores) que este solver não representa — aceitar em
# silêncio mostraria ao operador um resultado de um spot que não é o que
# ele pediu (as posições extras seriam truncadas sem aviso).
_MAX_PLAYERS = 2

# Abaixo deste limiar, em bb, o custo real de errar a decisão é
# desprezível na prática. Precisa estar em bb (não em fração de prize
# pool) porque o EV$ é uma transformação afim do stack com inclinação
# (pay[0]-pay[1])/S — a MESMA diferença em fichas produz uma diferença em
# EV$ menor sob um ladder do que sob winner-take-all, então um limiar em
# unidades de EV$ reescala com o prêmio e classifica o mesmo erro real
# como "indiferente" ou não dependendo só da estrutura de pagamento.
_INDIFFERENCE_BB = 0.05


def _parse_payouts(text):
    if not text:
        return list(icm.WTA)
    try:
        vals = [float(x) for x in text.split(",")]
    except ValueError:
        raise ValueError(f"payouts inválidos: {text!r}")
    if not vals:
        raise ValueError(f"payouts inválidos: {text!r}")
    # nan escapa de `v < 0` (toda comparação com nan é False), então a
    # checagem de finitude precisa ser um termo próprio, não uma
    # consequência do teste de sinal.
    if any(not math.isfinite(v) for v in vals):
        raise ValueError(f"payouts contém valor não finito (nan/inf): {text!r}")
    if any(v < 0 for v in vals):
        raise ValueError(f"payouts contém valor negativo: {text!r}")
    if not any(v > 0 for v in vals):
        raise ValueError(f"payouts precisa de ao menos um prêmio positivo "
                          f"(pool zerado não é um spot representável): {text!r}")
    if any(vals[i] < vals[i + 1] for i in range(len(vals) - 1)):
        raise ValueError(f"payouts precisa ser não-crescente "
                          f"(1º lugar ≥ 2º lugar ≥ ...): {text!r}")
    if len(vals) > _MAX_PLAYERS:
        raise ValueError(f"payouts tem {len(vals)} posições, mas este CLI só "
                          f"resolve heads-up ({_MAX_PLAYERS} jogadores) — "
                          f"posições extras seriam truncadas em silêncio: {text!r}")
    return vals


def _is_flat_payout(payouts):
    """Verdadeiro quando as duas posições pagas de um spot heads-up valem o
    mesmo (ex.: chop 50/50). Sob prêmio empatado o EV$ não depende de quem
    fica com as fichas — é exatamente o caso em que `icm.bubble_factor`
    levanta ValueError (gain == 0, razão indefinida)."""
    return len(payouts) >= 2 and payouts[0] == payouts[1]


def _bubble_factor_lines(spot):
    """Linha do bubble factor, mais uma nota em linha própria quando o
    valor é indefinido (prêmios empatados) — nunca deixa o ValueError de
    `icm.bubble_factor` virar traceback."""
    try:
        bf = icm.bubble_factor([spot.sb_stack, spot.bb_stack], spot.payouts, 0, 1)
        return [f"Regime: chip EV (heads-up)   ·   bubble factor {bf:.3f}"]
    except ValueError:
        return [
            "Regime: chip EV (heads-up)   ·   bubble factor indefinido",
            "  (prêmios empatados — EV$ não varia com o stack)",
        ]


def _ev_to_bb(ev_pool, spot):
    """Converte um EV$ (fração do prize pool) para o stack esperado
    equivalente em bb — a inversa da transformação afim heads-up
    (EV_0 = pay[1] + frac·(pay[0]-pay[1]), frac = s0/S). É essa leitura em
    fichas, não a fração de EV$ crua, que se conserva entre winner-take-all
    e um ladder (a prova viva de que a decisão heads-up não muda com o
    prêmio — ver tests/test_nash_solve.py)."""
    pay0 = spot.payouts[0]
    pay1 = spot.payouts[1] if len(spot.payouts) > 1 else 0.0
    slope = pay0 - pay1
    # `_parse_payouts` já rejeita ladder invertido (não-crescente) e
    # `_is_flat_payout` já curto-circuita antes de chegar aqui quando
    # slope == 0 — este ponto só é alcançado com slope > 0. Guarda mesmo
    # assim, em vez de confiar cegamente nos dois pontos de entrada.
    assert slope > 0, "slope do payout <= 0: deveria ter sido barrado antes"
    total = spot.sb_stack + spot.bb_stack
    return (ev_pool - pay1) * total / slope


def _render_flat_payout(spot, hero):
    """Prêmios empatados (ex.: chop 50/50): o EV$ não depende de quem fica
    com as fichas, então toda estratégia é igualmente ótima — não existe um
    equilíbrio determinado para resolver. Curto-circuita antes do solver: os
    3000 passos de fictitious play só produziriam o resíduo da semente 0.5
    decaindo (1/(t+1)) até a parada por exploitability zero, uma
    "estratégia" sem conteúdo real, renderizada como se fosse um resultado
    (é exatamente o que este atalho evita)."""
    lines = [f"HEADS-UP  SB {spot.sb_stack:g}bb  x  BB {spot.bb_stack:g}bb"]
    lines.extend(_bubble_factor_lines(spot))
    lines.append(
        "Prêmios empatados: o EV$ não depende do resultado da mão, então "
        "toda estratégia é igualmente ótima — não há equilíbrio determinado "
        "para reportar, nenhuma ação vale mais que outra."
    )
    if hero is not None:
        idx = cards.hand_class_index(hero)
        lines.append("")
        lines.append(f"Mão: {cards.hand_class_str(idx)}   ▸  indiferente "
                      f"(shove e fold valem o mesmo em EV$)")
    return "\n".join(lines)


def render_spot(spot, hero, sol):
    lines = []
    wta = len(spot.payouts) == 1 or all(p == 0 for p in spot.payouts[1:])

    # Heads-up (2 jogadores) só tem duas colocações possíveis, então o EV$ é
    # função afim da fração de fichas do herói para QUALQUER par de prêmios —
    # best-response é invariante sob transformação afim positiva, logo o
    # equilíbrio nunca muda com o formato do prêmio (bubble factor == 1
    # sempre; ver gambitt/icm.py e tests/test_nash_solve.py). A decisão aqui
    # é sempre chip EV; ICM de verdade (que aperta ranges) só existe com 3+
    # jogadores restantes.
    lines.append(f"HEADS-UP  SB {spot.sb_stack:g}bb  x  BB {spot.bb_stack:g}bb")
    lines.extend(_bubble_factor_lines(spot))
    if wta:
        lines.append("Prêmios winner-take-all: sem prêmio de sobrevivência a considerar.")
    else:
        lines.append(
            "Prêmios em ladder, mas heads-up só tem duas colocações possíveis: "
            "o EV$ é função afim da fração de fichas, então o ladder não muda "
            "nenhuma decisão aqui — pressão de ICM de verdade só entra com 3+ "
            "jogadores na mesa."
        )
    lines.append(f"Equilíbrio: SB shove {nash.range_percent(sol.shove) * 100:.1f}%  ·  "
                 f"BB call {nash.range_percent(sol.call) * 100:.1f}%")
    if not sol.converged:
        lines.append("AVISO: o solver atingiu o teto de iterações sem convergir.")

    if hero is not None:
        idx = cards.hand_class_index(hero)
        ev_shove = float(nash.shove_ev(spot, sol.call)[idx])
        ev_fold = nash.fold_ev(spot)
        action = "SHOVE" if ev_shove > ev_fold else "FOLD"
        freq = sol.shove[idx]

        # EV$ está em fração de prize pool, não em fichas — dEV$/dstack =
        # (pay[0]-pay[1])/S. O operador pensa em bb (e é o que o módulo de
        # drill vai mostrar depois), então bb é a figura principal; a fração
        # crua do prize pool fica como referência secundária.
        ev_shove_bb = _ev_to_bb(ev_shove, spot)
        ev_fold_bb = _ev_to_bb(ev_fold, spot)
        edge_bb = ev_shove_bb - ev_fold_bb

        lines.append("")
        lines.append(f"Mão: {cards.hand_class_str(idx)}   ▸  {action}")
        lines.append(f"  EV shove {ev_shove_bb:+.3f}bb   EV fold {ev_fold_bb:+.3f}bb   "
                     f"diferença {edge_bb:+.3f}bb")
        lines.append(f"  (prize pool: shove {ev_shove:+.4f}   fold {ev_fold:+.4f})")
        lines.append(f"  Frequência de shove no equilíbrio: {freq * 100:.0f}%")
        if abs(edge_bb) < _INDIFFERENCE_BB:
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

    # `argparse` com `type=float` aceita "nan"/"inf" silenciosamente, e
    # `HuSpot.__post_init__` não rejeita não-finitos (nan falha toda
    # comparação, então `sb_stack <= 0` dá False) — sem esta checagem, nan
    # vaza como traceback vindo de dentro do solver, e inf vaza como um
    # resultado "válido" recheado de nan (EV/bubble factor), o que é pior:
    # um número de aparência confiável construído sobre lixo.
    if not math.isfinite(a.sb):
        print(f"erro em --sb: valor não finito: {a.sb!r}", file=sys.stderr)
        return 2
    if not math.isfinite(a.bb):
        print(f"erro em --bb: valor não finito: {a.bb!r}", file=sys.stderr)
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

    if _is_flat_payout(spot.payouts):
        # Prêmios empatados: nenhuma estratégia é melhor que outra (EV$
        # constante), então rodar o solver não produziria um equilíbrio de
        # verdade — só o resíduo da semente inicial. Não resolve, não
        # imprime "equilíbrio". Estrutura válida (é o chop mínimo que os
        # testes de ICM modelam), exit 0.
        print(_render_flat_payout(spot, a.hand))
        return 0

    # Cinto e suspensório: a validação acima já barra nan/inf antes de
    # chegar aqui, mas qualquer outro ValueError inesperado vindo de dentro
    # do solver não pode virar traceback para o operador.
    try:
        sol = nash.solve_pushfold_hu(spot, iterations=a.iterations)
    except ValueError as exc:
        print(f"erro ao resolver o spot: {exc}", file=sys.stderr)
        return 2

    print(render_spot(spot, a.hand, sol))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
