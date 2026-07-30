"""Painel local: servidor stdlib e handlers de consulta.

O painel é ferramenta de **revisão e drill** — carregar uma mão, andar pelas
streets, ver o número e o porquê. Entrada 100% manual: não lê tela, não faz
hook de janela, não integra com cliente de poker. Não é desenhado para consulta
durante uma mão em andamento, e latência-de-mesa não é requisito aqui.

Os handlers são funções puras sobre dicionários. O servidor é uma casca fina em
cima deles, para que a lógica seja testável sem abrir socket.

REGRA DE APRESENTAÇÃO QUE É REGRA DE CORREÇÃO: toda resposta carrega a
PROCEDÊNCIA do número — `equilíbrio resolvido`, `enumeração exata` ou
`convenção`. As três têm confiabilidades diferentes, e um painel que as mistura
num só tipo de letra transforma um chute calibrado em resultado. Toda equity
postflop sai acompanhada do range que a produziu e da contagem de combos: número
sem premissa ao lado é afirmação sem premissa.
"""

import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from . import (cards, nash, postflop, potodds, ranges, ranges_seed, spot3,
               spotcache)

FONTE_EQUILIBRIO = "equilíbrio resolvido"
FONTE_EXATA = "enumeração exata"
FONTE_CONVENCAO = "convenção"

_ASSENTOS = {"btn": spot3.BTN, "sb": spot3.SB, "bb": spot3.BB}

_DECISOES = {
    spot3.BTN: [("BTN age primeiro", "btn_shove", "SHOVE")],
    spot3.SB: [("BTN deu shove", "sb_call", "CALL"),
               ("BTN foldou", "sb_shove", "SHOVE")],
    spot3.BB: [("BTN deu shove, SB foldou", "bb_call_vs_one", "CALL"),
               ("BTN e SB all-in", "bb_call_vs_two", "CALL"),
               ("BTN foldou, SB deu shove", "bb_call_vs_sb", "CALL")],
}

_DECISOES_HU = {
    "sb": [("SB age primeiro", "shove", "SHOVE")],
    "bb": [("SB deu shove", "call", "CALL")],
}


class PanelError(ValueError):
    """Entrada inválida, com o campo nomeado. Vira HTTP 400."""


def _campo(body, nome, tipo=str):
    if nome not in body:
        raise PanelError(f"campo obrigatório ausente: {nome}")
    try:
        v = tipo(body[nome])
    except (TypeError, ValueError):
        raise PanelError(f"campo inválido: {nome}={body[nome]!r}")
    if tipo is float and not math.isfinite(v):
        raise PanelError(f"campo precisa ser finito: {nome}={body[nome]!r}")
    return v


def _parse_cards(texto, campo):
    """'Ah Kh' ou 'AhKh' -> lista de índices."""
    txt = str(texto).replace(",", " ").strip()
    if not txt:
        return []
    partes = txt.split() if " " in txt else [txt[i:i + 2] for i in range(0, len(txt), 2)]
    out = []
    for p in partes:
        try:
            out.append(cards.parse_card(p))
        except ValueError:
            raise PanelError(f"carta inválida em {campo}: {p!r}")
    return out


def _parse_range(body):
    """Range vindo como notação ou como vetor de 169 pesos."""
    if "range_weights" in body:
        w = np.asarray(body["range_weights"], dtype=float)
        if w.shape != (169,):
            raise PanelError(f"range_weights precisa ter 169 entradas, tem {w.shape}")
        if not np.all(np.isfinite(w)) or w.min() < 0 or w.max() > 1:
            raise PanelError("range_weights precisa estar em [0, 1] e ser finito")
        return w, "range editado no painel"
    if "range" in body:
        try:
            return ranges.parse_range(str(body["range"])), f"notação: {body['range']}"
        except ValueError as exc:
            raise PanelError(f"range inválido: {exc}")
    raise PanelError("informe `range` (notação) ou `range_weights` (169 pesos)")


def handle_seed(body):
    """Range convencional de abertura, com a origem."""
    pos = str(body.get("position", "")).lower()
    stack = _campo(body, "stack", float)
    try:
        pesos, origem = ranges_seed.opening_range(pos, stack)
    except ValueError as exc:
        raise PanelError(str(exc))
    return {
        "weights": [float(x) for x in pesos],
        "percent": nash.range_percent(pesos),
        "combos": int(round(nash.range_percent(pesos) * ranges.TOTAL_COMBOS)),
        "source": FONTE_CONVENCAO,
        "origin": origem,
    }


def handle_drill_spots(body):
    """Lista os spots presentes no cache — o universo de onde o drill sorteia."""
    return {"spots": spotcache.list_all()}


def handle_preflop(body):
    """Consulta o equilíbrio já resolvido. Miss não resolve em silêncio."""
    stacks = [_campo(body, k, float) for k in ("btn", "sb", "bb")]
    seat_txt = str(body.get("seat", "")).lower()
    if seat_txt not in _ASSENTOS:
        raise PanelError(f"seat inválido: {body.get('seat')!r} "
                         f"(esperado {', '.join(_ASSENTOS)})")
    payouts = [float(p) for p in body.get("payouts", [0.5, 0.3, 0.2])]
    blinds = [float(b) for b in body.get("blinds", [0.5, 1.0])]
    mao = str(body.get("hand", "")).strip()
    try:
        idx = cards.hand_class_index(mao)
    except ValueError:
        raise PanelError(f"mão inválida: {mao!r}")

    hit = spotcache.lookup(stacks, payouts, blinds)
    if hit is None:
        return {
            "cached": False,
            "source": FONTE_EQUILIBRIO,
            "message": (
                "spot não está no cache. Rode "
                "`python3 -m gambitt.spotcache --stacks ...` para pré-computar; "
                "resolver agora custa cerca de 2 minutos."),
        }

    sol = spotcache.decode_solution3(hit.payload)
    seat = _ASSENTOS[seat_txt]
    decisoes = []
    for situacao, attr, acao in _DECISOES[seat]:
        freq = float(getattr(sol.strategy, attr)[idx])
        decisoes.append({
            "situation": situacao,
            "key": attr,
            "action": acao if freq > 0.5 else "FOLD",
            "frequency": freq,
        })
    return {
        "cached": True,
        "source": FONTE_EQUILIBRIO,
        "provenance": hit.note(),
        "hand": cards.hand_class_str(idx),
        "seat": seat_txt.upper(),
        "payouts": payouts,
        "decisions": decisoes,
        "equilibrium": {attr: nash.range_percent(getattr(sol.strategy, attr))
                        for _, attr, _ in sum(_DECISOES.values(), [])},
        "converged": sol.converged,
        "sample_error": sol.sample_error,
        "exploitability": sol.exploitability,
        "limited_by_sampling": sol.limited_by_sampling,
    }


def handle_preflop_hu(body):
    """Consulta o equilíbrio heads-up já resolvido. Espelha `handle_preflop`,
    mas para dois jogadores — `nash.Solution` não tem `sample_error`/
    `limited_by_sampling` porque heads-up não usa Monte Carlo (showdowns
    2-way saem da matriz exata)."""
    stacks = [_campo(body, k, float) for k in ("sb", "bb")]
    seat_txt = str(body.get("seat", "")).lower()
    if seat_txt not in _DECISOES_HU:
        raise PanelError(f"seat inválido: {body.get('seat')!r} "
                         f"(esperado {', '.join(_DECISOES_HU)})")
    payouts = [float(p) for p in body.get("payouts", [1.0])]
    blinds = [float(b) for b in body.get("blinds", [0.5, 1.0])]
    mao = str(body.get("hand", "")).strip()
    try:
        idx = cards.hand_class_index(mao)
    except ValueError:
        raise PanelError(f"mão inválida: {mao!r}")

    hit = spotcache.lookup(stacks, payouts, blinds)
    if hit is None:
        return {
            "cached": False,
            "source": FONTE_EQUILIBRIO,
            "message": (
                "spot não está no cache. Rode "
                "`python3 -m gambitt.spotcache --hu --stacks ...` para "
                "pré-computar."),
        }

    sol = spotcache.decode_solution_hu(hit.payload)
    decisoes = []
    for situacao, attr, acao in _DECISOES_HU[seat_txt]:
        freq = float(getattr(sol, attr)[idx])
        decisoes.append({
            "situation": situacao, "key": attr,
            "action": acao if freq > 0.5 else "FOLD",
            "frequency": freq,
        })
    return {
        "cached": True,
        "source": FONTE_EQUILIBRIO,
        "provenance": hit.note(),
        "hand": cards.hand_class_str(idx),
        "seat": seat_txt.upper(),
        "payouts": payouts,
        "decisions": decisoes,
        "equilibrium": {"shove": nash.range_percent(sol.shove),
                        "call": nash.range_percent(sol.call)},
        "converged": sol.converged,
        "exploitability": sol.exploitability,
    }


def handle_postflop(body):
    """Equity exata com board conhecido, mais o veredito de pot odds."""
    heroi = _parse_cards(body.get("hand", ""), "hand")
    board = _parse_cards(body.get("board", ""), "board")
    pesos, origem_range = _parse_range(body)

    try:
        eq = postflop.equity_vs_range(heroi, board, pesos)
    except ValueError as exc:
        raise PanelError(str(exc))

    saida = {
        "source": FONTE_EXATA,
        "equity": eq.equity,
        # O range acompanha o número. Sem ele a equity é afirmação sem premissa.
        "range": {
            "origin": origem_range,
            "combos": eq.combos,
            "percent": nash.range_percent(pesos),
            "weights": [float(x) for x in pesos],
        },
        "next_card": _distribuicao(eq),
    }

    if "to_call" in body:
        to_call = _campo(body, "to_call", float)
        pote = _campo(body, "pot_before_call", float)
        try:
            d = potodds.verdict(eq.equity, to_call, pote)
        except ValueError as exc:
            raise PanelError(str(exc))
        saida["decision"] = {
            "action": d.action, "required": d.required,
            "edge": d.edge, "marginal": d.marginal,
        }
    return saida


def _distribuicao(eq):
    """Distribuição por carta seguinte — NÃO uma contagem de outs.

    Contar outs dupla-conta, ignora outs envenenados e pressupõe que o herói
    está atrás. Aqui vai a equity exata por carta, com o peso condicional que
    faz a média reproduzir a equity da street.
    """
    if not eq.by_next_card:
        return None
    itens = sorted(eq.by_next_card.items(), key=lambda kv: -kv[1])
    return {
        "cards": [{"card": cards.card_str(c), "equity": v,
                   "weight": eq.weight_by_next_card[c]} for c, v in itens],
        "above_current": sum(1 for _, v in itens if v > eq.equity),
        "total": len(itens),
    }


_ROTAS = {"/api/preflop": handle_preflop,
          "/api/preflop_hu": handle_preflop_hu,
          "/api/postflop": handle_postflop,
          "/api/seed": handle_seed,
          "/api/drill/spots": handle_drill_spots}


class _Handler(BaseHTTPRequestHandler):
    def _json(self, code, payload):
        corpo = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(corpo)))
        self.end_headers()
        self.wfile.write(corpo)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = (Path(__file__).parent / "static" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        self._json(404, {"error": "não encontrado"})

    def do_POST(self):
        rota = _ROTAS.get(self.path)
        if rota is None:
            self._json(404, {"error": "não encontrado"})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._json(400, {"error": "corpo não é JSON válido"})
            return
        try:
            self._json(200, rota(body))
        except PanelError as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:                    # nunca vaza traceback
            self._json(500, {"error": f"erro interno: {exc}"})

    def log_message(self, *_):
        pass                                        # servidor local, sem ruído


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="gambitt.panel",
                                 description="painel local de estudo")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1",
                    help="padrão 127.0.0.1: o painel não se expõe à rede")
    a = ap.parse_args(argv)
    srv = HTTPServer((a.host, a.port), _Handler)
    print(f"painel em http://{a.host}:{a.port}  (Ctrl-C para parar)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nencerrado")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
