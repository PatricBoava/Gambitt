"""Cache em disco de spots preflop já resolvidos.

Um solve 3-handed custa 143s. Consulta interativa exige que ele já esteja
pronto — este módulo é a diferença entre um painel usável e um que trava dois
minutos por pergunta.

Três coisas que o cache tem de acertar, e que os testes fixam:

1. **A chave carrega a impressão digital do motor.** Mudança no solver invalida
   o que está gravado, e servir número velho é pior que recomputar. A impressão
   é o hash do fonte dos módulos que afetam o resultado — automático, em vez de
   uma constante que alguém esquece de incrementar. Editar um comentário
   invalida o cache sem necessidade; é o lado seguro do erro.

2. **Arredondamento é visível.** Quem pede 12,3bb e recebe o spot de 12bb
   precisa saber. Aproximação silenciosa é o modo de falha deste módulo.

3. **Miss não resolve em silêncio.** Devolve `None`; quem chama decide pagar os
   143s sabendo o preço.

O store vive em `~/.gambitt/cache/` (ou `GAMBITT_CACHE_DIR`), **nunca dentro do
repo**: dado de execução não se versiona.
"""

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Módulos cujo fonte muda o resultado de um solve.
_MODULOS_DO_MOTOR = ("icm.py", "nash.py", "sidepot.py", "equity3.py",
                     "spot3.py", "subgame.py", "nash3.py")

_ESTRATEGIAS = ("btn_shove", "sb_call", "bb_call_vs_one",
                "bb_call_vs_two", "sb_shove", "bb_call_vs_sb")

_fingerprint = None


@dataclass
class CacheHit:
    """Resultado de uma consulta, com a procedência junto."""

    payload: dict
    requested_stacks: list
    served_stacks: list
    #: True quando o spot servido não é exatamente o pedido.
    rounded: bool

    def note(self):
        if not self.rounded:
            return "cache (spot exato)"
        pedido = "/".join(f"{s:g}" for s in self.requested_stacks)
        servido = "/".join(f"{s:g}" for s in self.served_stacks)
        return f"cache (pedido {pedido}bb, servido {servido}bb)"


def engine_fingerprint():
    """Hash do fonte dos módulos que afetam o resultado de um solve."""
    global _fingerprint
    if _fingerprint is None:
        h = hashlib.sha256()
        base = Path(__file__).parent
        for nome in _MODULOS_DO_MOTOR:
            h.update((base / nome).read_bytes())
        _fingerprint = h.hexdigest()[:16]
    return _fingerprint


def cache_dir():
    d = Path(os.environ.get("GAMBITT_CACHE_DIR", Path.home() / ".gambitt" / "cache"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def round_stacks(stacks, step=1.0):
    """Arredonda para a grade do cache. `step` é a granularidade em bb."""
    if not step > 0 or not math.isfinite(step):
        raise ValueError(f"step precisa ser positivo e finito: {step}")
    return [round(round(float(s) / step) * step, 6) for s in stacks]


def cache_key(stacks, payouts, blinds):
    """Chave determinística do spot.

    Sensível à ORDEM dos stacks: [20, 8, 15] e [8, 20, 15] são spots diferentes,
    porque a posição é BTN/SB/BB. Uma chave invariante a permutação serviria o
    spot errado com aparência de acerto.
    """
    corpo = json.dumps(
        {
            "stacks": [float(s) for s in stacks],
            "payouts": [float(p) for p in payouts],
            "blinds": [float(b) for b in blinds],
            "engine": engine_fingerprint(),
        },
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(corpo.encode()).hexdigest()[:32]


def _path(key):
    return cache_dir() / f"{key}.json"


def load(key):
    p = _path(key)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        # Arquivo corrompido não é motivo para derrubar o painel, mas também
        # não pode virar resultado: trata como ausência.
        return None


def save(key, payload):
    tmp = _path(key).with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")))
    tmp.replace(_path(key))          # atômico: leitor nunca vê arquivo parcial


def encode_solution3(sol, *, stacks, payouts, blinds):
    """`Solution3` -> dicionário serializável.

    `stacks`/`payouts`/`blinds` vão em claro no payload: a chave do cache é
    um hash sem volta, e sem o spot em claro nenhuma listagem consegue dizer
    o que cada arquivo representa (é o que `list_all` precisa).
    """
    return {
        "kind": "solution3",
        "spot": {"stacks": [float(s) for s in stacks],
                 "payouts": [float(p) for p in payouts],
                 "blinds": [float(b) for b in blinds]},
        "strategy": {n: [float(x) for x in getattr(sol.strategy, n)]
                     for n in _ESTRATEGIAS},
        "iterations": int(sol.iterations),
        "converged": bool(sol.converged),
        "exploitability": float(sol.exploitability),
        "sample_error": float(sol.sample_error),
        "limited_by_sampling": bool(sol.limited_by_sampling),
    }


def decode_solution3(payload):
    """Inverso de `encode_solution3`, devolvendo arrays numpy."""
    from .nash3 import Solution3, Strategy3
    st = Strategy3(**{n: np.array(payload["strategy"][n], dtype=float)
                      for n in _ESTRATEGIAS})
    return Solution3(
        strategy=st,
        iterations=payload["iterations"],
        converged=payload["converged"],
        exploitability=payload["exploitability"],
        sample_error=payload["sample_error"],
        limited_by_sampling=payload["limited_by_sampling"],
    )


def encode_solution_hu(sol, *, stacks, payouts, blinds):
    """`nash.Solution` -> dicionário serializável.

    Espelha `encode_solution3`, mas heads-up não usa Monte Carlo — showdowns
    2-way saem da matriz exata — então não há `sample_error`/
    `limited_by_sampling` para gravar.
    """
    return {
        "kind": "solution_hu",
        "spot": {"stacks": [float(s) for s in stacks],
                 "payouts": [float(p) for p in payouts],
                 "blinds": [float(b) for b in blinds]},
        "shove": [float(x) for x in sol.shove],
        "call": [float(x) for x in sol.call],
        "iterations": int(sol.iterations),
        "converged": bool(sol.converged),
        "exploitability": float(sol.exploitability),
    }


def decode_solution_hu(payload):
    """Inverso de `encode_solution_hu`, devolvendo arrays numpy."""
    from .nash import Solution
    return Solution(
        shove=np.array(payload["shove"], dtype=float),
        call=np.array(payload["call"], dtype=float),
        iterations=payload["iterations"],
        converged=payload["converged"],
        exploitability=payload["exploitability"],
    )


def lookup(stacks, payouts, blinds, step=1.0):
    """Consulta o cache. Devolve `CacheHit` ou `None` — nunca resolve sozinho."""
    pedido = [float(s) for s in stacks]
    grade = round_stacks(pedido, step)
    payload = load(cache_key(grade, payouts, blinds))
    if payload is None:
        return None
    return CacheHit(
        payload=payload,
        requested_stacks=pedido,
        served_stacks=grade,
        rounded=any(abs(a - b) > 1e-9 for a, b in zip(pedido, grade)),
    )


def list_all():
    """Lista os spots presentes no cache, em claro.

    Não decodifica a estratégia — só o suficiente pro drill saber o que existe
    pra sortear. Arquivo corrompido é pulado, mesma tolerância de `load()`;
    payload sem `spot` (formato antigo ou fixture crua de teste) também.

    Recomputa a chave a partir do próprio `spot` e a compara ao nome do
    arquivo: mudança no motor muda `engine_fingerprint()`, que já invalida
    `lookup()` (a chave nova não bate mais com o arquivo velho) — sem esse
    filtro, `list_all()` continuaria oferecendo a entrada da geração anterior,
    e o drill sortearia um spot que o próprio painel não consegue responder.
    """
    out = []
    for p in cache_dir().glob("*.json"):
        try:
            payload = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        spot = payload.get("spot")
        if spot is None:
            continue
        # O drill indexa spot.stacks[0..2] e as chaves 3-handed (btn_shove/
        # sb_call/...) — um spot heads-up (2 stacks) cacheado no mesmo store
        # quebraria o sorteio em silêncio se aparecesse aqui.
        if len(spot.get("stacks", [])) != 3:
            continue
        try:
            if cache_key(spot["stacks"], spot["payouts"], spot["blinds"]) != p.stem:
                continue          # geração anterior do motor: lookup não serviria
        except (KeyError, TypeError, ValueError):
            continue
        out.append(spot)
    return out


def precompute(stack_grid, payouts, blinds, *, step=1.0, iterations=1000,
               samples=5000, progress=None):
    """Resolve e grava toda combinação de `stack_grid`, pulando o que já existe.

    Devolve (gravados, pulados). O custo é ~2min por spot que falta, então o
    progresso é reportado em vez de a função sumir por horas.
    """
    from itertools import product

    from .nash3 import solve_pushfold_3
    from .spot3 import ThreeSpot

    gravados = pulados = 0
    combos = list(product(stack_grid, repeat=3))
    for i, stacks in enumerate(combos, 1):
        grade = round_stacks(stacks, step)
        key = cache_key(grade, payouts, blinds)
        if load(key) is not None:
            pulados += 1
            continue
        if progress:
            progress(i, len(combos), grade)
        spot = ThreeSpot(btn_stack=grade[0], sb_stack=grade[1], bb_stack=grade[2],
                         payouts=list(payouts), sb_blind=blinds[0], bb_blind=blinds[1])
        sol = solve_pushfold_3(spot, iterations=iterations, samples=samples)
        save(key, encode_solution3(sol, stacks=grade, payouts=payouts, blinds=blinds))
        gravados += 1
    return gravados, pulados


def precompute_hu(stack_grid, payouts, blinds, *, step=1.0, iterations=3000,
                  progress=None):
    """Resolve e grava toda combinação (sb, bb) de `stack_grid`, pulando o que
    já existe.

    Heads-up não usa Monte Carlo — showdowns 2-way saem da matriz exata —
    então o custo por spot é ordens de grandeza menor que o do 3-handed
    (`precompute`), que precisa de amostragem nos três nós 3-way.
    """
    from itertools import product

    from .nash import HuSpot, solve_pushfold_hu

    gravados = pulados = 0
    combos = list(product(stack_grid, repeat=2))
    for i, stacks in enumerate(combos, 1):
        grade = round_stacks(stacks, step)
        key = cache_key(grade, payouts, blinds)
        if load(key) is not None:
            pulados += 1
            continue
        if progress:
            progress(i, len(combos), grade)
        spot = HuSpot(sb_stack=grade[0], bb_stack=grade[1], payouts=list(payouts),
                      sb_blind=blinds[0], bb_blind=blinds[1])
        sol = solve_pushfold_hu(spot, iterations=iterations)
        save(key, encode_solution_hu(sol, stacks=grade, payouts=payouts, blinds=blinds))
        gravados += 1
    return gravados, pulados


def _main(argv=None):
    import argparse
    import sys
    import time

    ap = argparse.ArgumentParser(
        prog="gambitt.spotcache",
        description="pré-computa spots preflop (3-handed ou heads-up) para o painel consultar")
    ap.add_argument("--stacks", default="5,8,10,12,15,20",
                    help="grade de stacks em bb, separados por vírgula")
    ap.add_argument("--hu", action="store_true",
                    help="pré-computa heads-up (2 jogadores) em vez de 3-handed")
    ap.add_argument("--payouts", default=None,
                    help="default: 0.5,0.3,0.2 (3-handed) ou 1.0/WTA (--hu)")
    ap.add_argument("--blinds", default="0.5,1.0")
    ap.add_argument("--samples", type=int, default=5000,
                    help="ignorado com --hu: heads-up não usa Monte Carlo")
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--dry-run", action="store_true",
                    help="só diz quantos spots faltam e quanto vai custar")
    a = ap.parse_args(argv)

    if a.payouts is None:
        a.payouts = "1.0" if a.hu else "0.5,0.3,0.2"

    try:
        grade = [float(x) for x in a.stacks.split(",")]
        payouts = [float(x) for x in a.payouts.split(",")]
        blinds = [float(x) for x in a.blinds.split(",")]
    except ValueError as exc:
        print(f"erro de entrada: {exc}", file=sys.stderr)
        return 2
    if len(blinds) != 2:
        print("erro em --blinds: esperado 'sb,bb'", file=sys.stderr)
        return 2

    from itertools import product
    repeticoes = 2 if a.hu else 3
    faltam = [s for s in product(grade, repeat=repeticoes)
              if load(cache_key(round_stacks(s), payouts, blinds)) is None]
    print(f"grade de {len(grade)} stacks -> {len(grade) ** repeticoes} spots; "
          f"{len(faltam)} faltando no cache em {cache_dir()}")
    if a.dry_run:
        if a.hu:
            print("custo estimado: heads-up não usa Monte Carlo e converge em "
                  "segundos por spot — meça um antes de rodar a grade toda.")
        else:
            print(f"custo estimado: ~{len(faltam) * 2} min "
                  f"(cerca de 2 min por spot com os defaults)")
        return 0

    inicio = time.time()

    def progresso(i, total, stacks):
        print(f"  [{i}/{total}] {'/'.join(f'{s:g}' for s in stacks)}bb", flush=True)

    if a.hu:
        gravados, pulados = precompute_hu(grade, payouts, blinds,
                                          iterations=a.iterations, progress=progresso)
    else:
        gravados, pulados = precompute(grade, payouts, blinds, samples=a.samples,
                                       iterations=a.iterations, progress=progresso)
    print(f"gravados {gravados}, já existentes {pulados}, "
          f"em {(time.time() - inicio) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
