"""CLI de verificação: resolve um spot de push/fold heads-up e explica a decisão."""

import argparse
import math
import sys

from . import cards, icm, nash, nash3, spot3

# O subcomando `spot` só resolve spots heads-up: no máximo 2 posições pagas
# fazem sentido ali. Mais que isso não é "um payout maior", é um modelo
# diferente (3+ jogadores) que aquele solver não representa — aceitar em
# silêncio mostraria ao operador um resultado de um spot que não é o que
# ele pediu (as posições extras seriam truncadas sem aviso). O `spot3`
# passa 3.
_MAX_PLAYERS = 2

# Abaixo deste limiar, em bb, o custo real de errar a decisão é
# desprezível na prática. Precisa estar em bb (não em fração de prize
# pool) porque o EV$ é uma transformação afim do stack com inclinação
# (pay[0]-pay[1])/S — a MESMA diferença em fichas produz uma diferença em
# EV$ menor sob um ladder do que sob winner-take-all, então um limiar em
# unidades de EV$ reescala com o prêmio e classifica o mesmo erro real
# como "indiferente" ou não dependendo só da estrutura de pagamento.
_INDIFFERENCE_BB = 0.05


def _parse_payouts(text, players=_MAX_PLAYERS):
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
    if len(vals) > players:
        raise ValueError(f"payouts tem {len(vals)} posições, mas este spot tem "
                          f"{players} jogadores — posições extras seriam "
                          f"truncadas em silêncio: {text!r}")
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


_SEATS = {"btn": spot3.BTN, "sb": spot3.SB, "bb": spot3.BB}
_SEAT_NAME = {spot3.BTN: "BTN", spot3.SB: "SB", spot3.BB: "BB"}

# Cada assento tem tantas decisões quanto situações distintas enfrenta, e é
# exatamente por isso que o solver resolve SEIS estratégias e não três. Mostrar
# uma só por assento esconderia metade da resposta — para o SB, inclusive a
# situação mais comum, já que o BTN age antes dele.
_DECISOES = {
    spot3.BTN: [("BTN age primeiro", "btn_shove", "SHOVE")],
    spot3.SB: [("BTN deu shove", "sb_call", "CALL"),
               ("BTN foldou", "sb_shove", "SHOVE")],
    spot3.BB: [("BTN deu shove, SB foldou", "bb_call_vs_one", "CALL"),
               ("BTN e SB all-in", "bb_call_vs_two", "CALL"),
               ("BTN foldou, SB deu shove", "bb_call_vs_sb", "CALL")],
}

_RESUMO = [("BTN shove", "btn_shove"),
           ("SB call vs BTN", "sb_call"),
           ("SB shove (BTN foldou)", "sb_shove"),
           ("BB call vs 1 all-in", "bb_call_vs_one"),
           ("BB call vs 2 all-ins", "bb_call_vs_two"),
           ("BB call vs shove do SB", "bb_call_vs_sb")]


def _bubble_lines3(spot, seat):
    """Bubble factor do herói contra CADA adversário.

    Um número só exigiria escolher um vilão arbitrário, e com stacks desiguais
    os dois valores diferem — é justamente contra quem cobre o herói que
    arriscar custa mais.
    """
    partes = []
    for outro in (0, 1, 2):
        if outro == seat:
            continue
        try:
            bf = icm.bubble_factor(spot.stacks, spot.payouts, seat, outro)
            partes.append(f"vs {_SEAT_NAME[outro]} {bf:.3f}")
        except ValueError:
            partes.append(f"vs {_SEAT_NAME[outro]} indefinido")
    return "   ·   ".join(partes)


def _is_chip_ev3(payouts):
    """Verdadeiro quando o EV\\$ de um spot 3-handed é afim em fichas.

    Acontece sempre que os prêmios APÓS o primeiro são iguais: aí
    EV = p1 + P(1º)·(p0 − p1) e, sob Malmuth-Harville, P(1º) é a fração de
    fichas. Best response é invariante a afim positiva, então o ladder não muda
    decisão — bubble factor exatamente 1. Winner-take-all é só o caso
    particular em que esses prêmios valem zero; tratar apenas ele deixava
    `0.5,0.25,0.25` rotulado como "ICM ativo" ao lado de um bubble factor 1.000
    impresso na mesma linha.
    """
    resto = payouts[1:]
    return not resto or all(p == resto[0] for p in resto)


def _is_degenerate3(payouts):
    """Prêmios todos iguais: o EV\\$ não depende do resultado da mão, então toda
    estratégia é igualmente ótima e não existe equilíbrio determinado."""
    return len(payouts) > 1 and all(p == payouts[0] for p in payouts)


def _render_degenerate3(spot, seat, hand):
    """Curto-circuita antes do solver, como o caminho heads-up faz.

    Com EV\\$ constante as melhores respostas passam a ser decididas por ruído
    de ponto flutuante, e o solver produziria uma tabela de "Equilíbrio"
    completa, plausível e sem conteúdo — chegando a recomendar foldar AA.
    """
    idx = cards.hand_class_index(hand)
    return "\n".join([
        f"3-HANDED  BTN {spot.btn_stack:g}bb  ·  SB {spot.sb_stack:g}bb  "
        f"·  BB {spot.bb_stack:g}bb",
        "Regime: prêmios empatados — o EV$ não depende do resultado da mão.",
        "  Toda estratégia é igualmente ótima: não há equilíbrio determinado "
        "para reportar, e nenhuma ação vale mais que outra.",
        "",
        f"Assento: {_SEAT_NAME[seat]}   ·   Mão: {cards.hand_class_str(idx)}   "
        f"▸  indiferente",
    ])


def render_spot3(spot, seat, hand, sol):
    """Bloco de saída do spot 3-handed."""
    chip_ev = _is_chip_ev3(spot.payouts)
    wta = len(spot.payouts) == 1 or all(p == 0 for p in spot.payouts[1:])
    lines = [f"3-HANDED  BTN {spot.btn_stack:g}bb  ·  SB {spot.sb_stack:g}bb  "
             f"·  BB {spot.bb_stack:g}bb"]

    if chip_ev:
        motivo = ("winner-take-all — só o 1º lugar paga" if wta
                  else "2º e 3º pagam igual — só chegar em 1º muda o EV$")
        lines.append(f"Regime: chip EV ({motivo})")
        lines.append("  Sem diferença entre as colocações abaixo da primeira, o EV$ é "
                     "afim em fichas e o bubble factor é 1 mesmo com três jogadores.")
    else:
        lines.append(f"Regime: ICM ativo   ·   bubble factor {_bubble_lines3(spot, seat)}")
        lines.append("  Com três jogadores a chegada deixa de ser linear em fichas: "
                     "arriscar custa mais do que dobrar rende.")

    lines.append("")
    lines.append("Equilíbrio:")
    for rotulo, attr in _RESUMO:
        pct = nash.range_percent(getattr(sol.strategy, attr))
        lines.append(f"  {rotulo:<24s} {pct * 100:5.1f}%")

    if not sol.converged:
        lines.append("")
        lines.append("AVISO: o solver atingiu o teto de iterações sem convergir. "
                     "Fictitious play não tem garantia de convergência com três "
                     "jogadores — o resultado abaixo NÃO é um equilíbrio.")

    idx = cards.hand_class_index(hand)
    lines.append("")
    lines.append(f"Assento: {_SEAT_NAME[seat]}   ·   Mão: {cards.hand_class_str(idx)}")
    for situacao, attr, acao in _DECISOES[seat]:
        freq = float(getattr(sol.strategy, attr)[idx])
        escolha = acao if freq > 0.5 else "FOLD"
        lines.append(f"  {situacao:<26s} ▸  {escolha:<5s}  (freq. {freq * 100:.0f}%)")

    lines.append("")
    lines.append(f"  Erro de amostragem estimado: ±{sol.sample_error:.4f} "
                 f"(aumente --samples para reduzir)")
    nota = ""
    if sol.limited_by_sampling:
        nota = " — abaixo do erro de amostragem, indistinguível de zero"
    lines.append(f"  Exploitability: {sol.exploitability:.5f} "
                 f"em {sol.iterations} iterações{nota}")
    return "\n".join(lines)


def _run_spot3(a):
    """Despacho do subcomando spot3. Nenhum caminho vaza traceback: entrada
    inválida sai com código 2 nomeando o campo."""
    try:
        payouts = _parse_payouts(a.payouts, players=3)
    except ValueError as exc:
        print(f"erro em --payouts: {exc}", file=sys.stderr)
        return 2

    # `argparse` com `type=float` aceita "nan"/"inf" em silêncio, e nan escapa
    # de toda comparação de sinal — sem esta checagem viraria um resultado de
    # aparência confiável recheado de nan.
    for rotulo, v in (("--btn", a.btn), ("--sb", a.sb), ("--bb", a.bb)):
        if not math.isfinite(v):
            print(f"erro em {rotulo}: valor não finito: {v!r}", file=sys.stderr)
            return 2

    try:
        spot = spot3.ThreeSpot(btn_stack=a.btn, sb_stack=a.sb, bb_stack=a.bb,
                               payouts=payouts)
    except ValueError as exc:
        print(f"erro de stack: {exc}", file=sys.stderr)
        return 2

    try:
        cards.hand_class_index(a.hand)
    except ValueError as exc:
        print(f"erro em --hand: {exc}", file=sys.stderr)
        return 2

    if _is_degenerate3(spot.payouts):
        # Estrutura válida, mas sem equilíbrio para resolver. Não roda o
        # solver: ele devolveria ruído de ponto flutuante formatado como
        # resultado. Mesma política do caminho heads-up.
        print(_render_degenerate3(spot, _SEATS[a.seat], a.hand))
        return 0

    try:
        sol = nash3.solve_pushfold_3(spot, iterations=a.iterations, samples=a.samples)
    except ValueError as exc:
        print(f"erro ao resolver o spot: {exc}", file=sys.stderr)
        return 2

    print(render_spot3(spot, _SEATS[a.seat], a.hand, sol))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gambitt", description="solver de Sit & Go")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("spot", help="resolve um spot de push/fold heads-up")
    sp.add_argument("--sb", type=float, required=True, help="stack do small blind, em bb")
    sp.add_argument("--bb", type=float, required=True, help="stack do big blind, em bb")
    sp.add_argument("--hand", help="mão do herói em notação (ex.: AJo)")
    sp.add_argument("--payouts", help="prêmios separados por vírgula (default: winner-take-all)")
    sp.add_argument("--iterations", type=int, default=3000)

    sp3 = sub.add_parser("spot3", help="resolve um spot de push/fold 3-handed")
    sp3.add_argument("--btn", type=float, required=True, help="stack do button, em bb")
    sp3.add_argument("--sb", type=float, required=True, help="stack do small blind, em bb")
    sp3.add_argument("--bb", type=float, required=True, help="stack do big blind, em bb")
    sp3.add_argument("--hand", required=True, help="mão do herói em notação (ex.: AJo)")
    sp3.add_argument("--seat", required=True, choices=sorted(_SEATS),
                     help="assento do herói")
    sp3.add_argument("--payouts", help="prêmios separados por vírgula (default: winner-take-all)")
    sp3.add_argument("--samples", type=int, default=5000)
    sp3.add_argument("--iterations", type=int, default=1000)

    a = ap.parse_args(argv)

    if a.cmd == "spot3":
        return _run_spot3(a)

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
