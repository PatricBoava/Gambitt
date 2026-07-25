"""CLI de verificação: resolve um spot de push/fold heads-up e explica a decisão."""

import argparse
import math
import sys

from . import cards, icm, nash


def _parse_payouts(text):
    if not text:
        return list(icm.WTA)
    try:
        vals = [float(x) for x in text.split(",")]
    except ValueError:
        raise ValueError(f"payouts inválidos: {text!r}")
    # `not math.isfinite(v)` cobre tanto nan quanto ±inf — nenhum dos dois é
    # um prêmio válido, e nan em particular escapa de `v < 0` (toda
    # comparação com nan é False), então essa checagem precisa ser explícita.
    if not vals or any(v < 0 or not math.isfinite(v) for v in vals):
        raise ValueError(f"payouts inválidos: {text!r}")
    return vals


def render_spot(spot, hero, sol):
    lines = []
    wta = len(spot.payouts) == 1 or all(p == 0 for p in spot.payouts[1:])
    bf_note = None
    try:
        bf = icm.bubble_factor([spot.sb_stack, spot.bb_stack], spot.payouts, 0, 1)
        bf_str = f"{bf:.3f}"
    except ValueError:
        # Prêmios empatados (ex.: 0.5/0.5): o EV$ do herói não varia com o
        # stack neste confronto, então o bubble factor é indefinido — não um
        # erro de entrada. Renderiza uma nota em linha própria (em vez de um
        # parêntese longo colado na linha do regime) e nunca deixa o
        # ValueError subir como traceback.
        bf_str = "indefinido"
        bf_note = "  (prêmios empatados — EV$ não varia com o stack)"

    # Heads-up (2 jogadores) só tem duas colocações possíveis, então o EV$ é
    # função afim da fração de fichas do herói para QUALQUER par de prêmios —
    # best-response é invariante sob transformação afim positiva, logo o
    # equilíbrio nunca muda com o formato do prêmio (bubble factor == 1
    # sempre; ver gambitt/icm.py e tests/test_nash_solve.py). A decisão aqui
    # é sempre chip EV; ICM de verdade (que aperta ranges) só existe com 3+
    # jogadores restantes.
    lines.append(f"HEADS-UP  SB {spot.sb_stack:g}bb  x  BB {spot.bb_stack:g}bb")
    lines.append(f"Regime: chip EV (heads-up)   ·   bubble factor {bf_str}")
    if bf_note is not None:
        lines.append(bf_note)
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
