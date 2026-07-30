# Painel unificado — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Um formulário único no painel (mão + board opcional + posição + stacks +
pote/aposta se houver board) que devolve odds e uma recomendação direta de ir ou não —
compondo, quase inteiramente, motores já testados. A única peça de motor genuinamente
nova é heads-up exposto pelo painel (hoje só existe na CLI).

**Architecture:** Backend aditivo (`spotcache.encode_solution_hu`/`decode_solution_hu`/
`precompute_hu`, `panel.handle_preflop_hu` + rota `/api/preflop_hu`); frontend orquestra
rotas já existentes (`/api/preflop`, `/api/seed`, `/api/postflop`) mais a rota nova.
Nenhum handler/motor existente muda de comportamento.

**Tech Stack:** Python 3 stdlib + numpy (backend); HTML/CSS/JS puro sem framework
(frontend, arquivo único `gambitt/static/index.html`, já é o padrão do projeto).

## Global Constraints

- **RTA continua proibido.** Nenhuma mudança nesta entrega lê tela, faz hook de janela
  ou integra com cliente de poker — entrada 100% manual, igual a hoje (spec §2).
- **Aditivo, não destrutivo.** `handle_preflop`, `handle_postflop`, `handle_seed`,
  `postflop`, `potodds`, `ranges_seed`, `nash3` não mudam de comportamento. O modo drill
  não muda (spec §3).
- **Cache nunca no repo.** `spotcache` grava em `~/.gambitt/cache/` ou
  `GAMBITT_CACHE_DIR` — nunca dentro do repositório (regra já vigente em `spotcache.py`).
- **Testes isolam o cache real.** Toda suíte que toca `spotcache` usa a fixture
  `cache_isolado` (`monkeypatch.setenv("GAMBITT_CACHE_DIR", str(tmp_path))`), já definida
  em `tests/test_spotcache.py` e `tests/test_panel.py`.
- **Código e docstrings em PT-BR** (convenção já vigente em 100% do projeto).
- **Sem NaN em resposta do painel** — toda resposta de handler passa pelo helper
  `sem_nan` nos testes (já definido em `tests/test_panel.py`).

---

## File Structure

Nenhum arquivo novo. Tudo é modificação aditiva em três arquivos existentes, mais
extensão dos dois arquivos de teste que já cobrem essas peças:

- **Modify:** `gambitt/spotcache.py` — `encode_solution_hu`/`decode_solution_hu`
  (Task 1), `precompute_hu` + guarda em `list_all()` + flag `--hu` na CLI (Task 2).
- **Modify:** `gambitt/panel.py` — `handle_preflop_hu` + registro da rota (Task 3).
- **Modify:** `gambitt/static/index.html` — aba "Decisão" nova, com CSS/JS reaproveitando
  o que já existe (Task 4).
- **Test:** `tests/test_spotcache.py` (Tasks 1-2), `tests/test_panel.py` (Tasks 3-4).

---

### Task 1: `spotcache` — codec heads-up (`encode_solution_hu`/`decode_solution_hu`)

**Files:**
- Modify: `gambitt/spotcache.py` (adicionar após `decode_solution3`, por volta da
  linha 163)
- Test: `tests/test_spotcache.py`

**Interfaces:**
- Consumes: `nash.Solution` (`gambitt/nash.py:145-150` — campos `shove: np.ndarray`,
  `call: np.ndarray`, `iterations: int`, `converged: bool`, `exploitability: float`;
  **sem** `sample_error`/`limited_by_sampling`, porque heads-up não usa Monte Carlo —
  showdowns 2-way saem da matriz exata). `cache_key`/`load`/`save` (já existentes em
  `spotcache.py`, genéricos — não mudam).
- Produces: `encode_solution_hu(sol, *, stacks, payouts, blinds) -> dict` (payload
  `{"kind": "solution_hu", "spot": {...}, "shove": [...], "call": [...],
  "iterations": int, "converged": bool, "exploitability": float}`) e
  `decode_solution_hu(payload) -> nash.Solution`. Consumidos por `panel.handle_preflop_hu`
  (Task 3) e `spotcache.precompute_hu` (Task 2).

- [ ] **Step 1: Escrever o teste de round-trip (falhando)**

Adicionar ao final de `tests/test_spotcache.py`:

```python
PAY_HU = [1.0]


def test_round_trip_preserves_the_solution_hu():
    from gambitt import nash
    sol = nash.solve_pushfold_hu(
        nash.HuSpot(sb_stack=10, bb_stack=10, payouts=PAY_HU), iterations=50)
    key = spotcache.cache_key([10, 10], PAY_HU, BL)
    spotcache.save(key, spotcache.encode_solution_hu(
        sol, stacks=[10, 10], payouts=PAY_HU, blinds=BL))
    voltou = spotcache.decode_solution_hu(spotcache.load(key))
    assert np.allclose(voltou.shove, sol.shove)
    assert np.allclose(voltou.call, sol.call)
    assert voltou.converged == sol.converged
    assert voltou.iterations == sol.iterations
    assert abs(voltou.exploitability - sol.exploitability) < 1e-12


def test_encode_solution_hu_embeds_the_spot_in_the_clear():
    """Mesma razão da versão 3-handed: a chave é hash sem volta, e sem o spot
    em claro no payload nada consegue dizer o que um arquivo do cache é."""
    from gambitt import nash
    sol = nash.solve_pushfold_hu(
        nash.HuSpot(sb_stack=10, bb_stack=10, payouts=PAY_HU), iterations=20)
    payload = spotcache.encode_solution_hu(
        sol, stacks=[10, 10], payouts=PAY_HU, blinds=BL)
    assert payload["spot"] == {"stacks": [10.0, 10.0],
                               "payouts": PAY_HU, "blinds": BL}
    assert payload["kind"] == "solution_hu"
```

- [ ] **Step 2: Rodar e confirmar que falha**

Run: `python3 -m pytest tests/test_spotcache.py -k solution_hu -v`
Expected: FAIL com `AttributeError: module 'gambitt.spotcache' has no attribute
'encode_solution_hu'`

- [ ] **Step 3: Implementar `encode_solution_hu`/`decode_solution_hu`**

Adicionar em `gambitt/spotcache.py`, logo depois de `decode_solution3`:

```python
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
```

- [ ] **Step 4: Rodar e confirmar que passa**

Run: `python3 -m pytest tests/test_spotcache.py -k solution_hu -v`
Expected: PASS (2 testes)

- [ ] **Step 5: Commit**

```bash
cd ~/gambitt
git add gambitt/spotcache.py tests/test_spotcache.py
git commit -m "feat(spotcache): codec de cache para solução heads-up"
```

---

### Task 2: `spotcache` — `precompute_hu`, guarda em `list_all()`, flag `--hu` na CLI

**Files:**
- Modify: `gambitt/spotcache.py` (adicionar `precompute_hu` após `precompute`; editar
  `list_all()`; editar `_main()`)
- Test: `tests/test_spotcache.py`

**Interfaces:**
- Consumes: `encode_solution_hu` (Task 1), `nash.HuSpot`/`nash.solve_pushfold_hu`
  (`gambitt/nash.py`), `round_stacks`/`cache_key`/`load`/`save` (já existentes,
  genéricos).
- Produces: `precompute_hu(stack_grid, payouts, blinds, *, step=1.0, iterations=3000,
  progress=None) -> (gravados, pulados)`. CLI `spotcache._main` ganha `--hu`.
  `list_all()` passa a ignorar entradas heads-up (2 stacks) — consumido pelo drill via
  `panel.handle_drill_spots`, que **não muda de comportamento** por causa disto.

- [ ] **Step 1: Escrever os testes (falhando)**

Adicionar ao final de `tests/test_spotcache.py`:

```python
def test_precompute_hu_skips_what_is_already_cached():
    grade = [10.0]
    a = spotcache.precompute_hu(grade, PAY_HU, BL, iterations=50)
    b = spotcache.precompute_hu(grade, PAY_HU, BL, iterations=50)
    assert a == (1, 0)
    assert b == (0, 1)


def test_precompute_hu_stores_a_decodable_solution():
    spotcache.precompute_hu([10.0], PAY_HU, BL, iterations=50)
    hit = spotcache.lookup([10.0, 10.0], PAY_HU, BL)
    assert hit is not None
    sol = spotcache.decode_solution_hu(hit.payload)
    assert sol.shove.shape == (169,)
    assert sol.call.shape == (169,)


def test_list_all_excludes_heads_up_entries():
    """O drill indexa spot.stacks[0..2] e as chaves de estratégia 3-handed —
    um spot heads-up (2 stacks) no mesmo store quebraria o sorteio em
    silêncio se `list_all()` o devolvesse."""
    spotcache.precompute_hu([10.0], PAY_HU, BL, iterations=50)
    sol3 = nash3.solve_pushfold_3(
        spot3.ThreeSpot(btn_stack=10, sb_stack=10, bb_stack=10, payouts=PAY),
        iterations=4, samples=200, rng=np.random.default_rng(1))
    spotcache.save(
        spotcache.cache_key([10, 10, 10], PAY, BL),
        spotcache.encode_solution3(sol3, stacks=[10, 10, 10], payouts=PAY, blinds=BL))
    assert spotcache.list_all() == [{"stacks": [10.0, 10.0, 10.0],
                                     "payouts": PAY, "blinds": BL}]


def test_cli_hu_dry_run_reports_without_solving(capsys):
    assert spotcache._main(["--stacks", "10,12", "--hu", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "4 spots" in out and "faltando" in out


def test_cli_hu_defaults_payouts_to_winner_take_all():
    """Sem --payouts, --hu não pode herdar por engano o default 3-handed
    (0.5,0.3,0.2) — o default certo é WTA, o mesmo de `nash.HuSpot`."""
    assert spotcache._main(["--stacks", "10", "--hu", "--iterations", "50"]) == 0
    assert spotcache.lookup([10.0, 10.0], [1.0], [0.5, 1.0]) is not None
```

- [ ] **Step 2: Rodar e confirmar que falha**

Run: `python3 -m pytest tests/test_spotcache.py -k "precompute_hu or excludes_heads_up or cli_hu" -v`
Expected: FAIL — `AttributeError: module 'gambitt.spotcache' has no attribute
'precompute_hu'` nos três primeiros; os dois testes de CLI falham porque `--hu` não é
uma flag reconhecida (`SystemExit` / `error: unrecognized arguments: --hu`).

- [ ] **Step 3: Implementar `precompute_hu`**

Adicionar em `gambitt/spotcache.py`, logo depois de `precompute`:

```python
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
```

- [ ] **Step 4: Adicionar a guarda em `list_all()`**

Em `gambitt/spotcache.py`, dentro de `list_all()`, o trecho atual:

```python
        spot = payload.get("spot")
        if spot is None:
            continue
        try:
            if cache_key(spot["stacks"], spot["payouts"], spot["blinds"]) != p.stem:
                continue          # geração anterior do motor: lookup não serviria
        except (KeyError, TypeError, ValueError):
            continue
        out.append(spot)
```

vira:

```python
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
```

- [ ] **Step 5: Adicionar `--hu` na CLI**

Em `gambitt/spotcache.py`, `_main()` inteira vira:

```python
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
```

- [ ] **Step 6: Rodar e confirmar que passa**

Run: `python3 -m pytest tests/test_spotcache.py -v`
Expected: PASS — suíte inteira do arquivo, incluindo os testes 3-handed pré-existentes
(`test_dry_run_reports_without_solving`, `test_cli_rejects_malformed_blinds`,
`test_precompute_*`, `test_list_all_*`), que não podem regredir.

- [ ] **Step 7: Commit**

```bash
cd ~/gambitt
git add gambitt/spotcache.py tests/test_spotcache.py
git commit -m "feat(spotcache): pré-cômputo heads-up (precompute_hu, CLI --hu, guarda em list_all)"
```

---

### Task 3: `panel` — `handle_preflop_hu` + rota `/api/preflop_hu`

**Files:**
- Modify: `gambitt/panel.py` (adicionar `_DECISOES_HU` perto de `_DECISOES`; adicionar
  `handle_preflop_hu` perto de `handle_preflop`; registrar em `_ROTAS`)
- Test: `tests/test_panel.py`

**Interfaces:**
- Consumes: `spotcache.lookup`/`spotcache.decode_solution_hu` (Task 1),
  `cards.hand_class_index`/`cards.hand_class_str`, `nash.range_percent`, `_campo`,
  `PanelError` (já existentes em `panel.py`).
- Produces: `handle_preflop_hu(body) -> dict` (mesmo formato de `handle_preflop`, sem
  `sample_error`/`limited_by_sampling`). Rota `/api/preflop_hu` em `panel._ROTAS`.
  Consumido pelo frontend (Task 4).

- [ ] **Step 1: Escrever os testes (falhando)**

Adicionar em `tests/test_panel.py`, na seção `# ------------------------------------------------------------------- preflop`,
depois dos testes 3-handed existentes:

```python
# --------------------------------------------------------------- preflop hu

def test_preflop_hu_miss_says_so_instead_of_solving_silently():
    r = panel.handle_preflop_hu({"sb": 10, "bb": 10, "seat": "bb", "hand": "55"})
    assert r["cached"] is False
    assert "cache" in r["message"]


def test_preflop_hu_serves_the_cached_solution_sb():
    from gambitt import nash
    sol = nash.solve_pushfold_hu(
        nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[1.0]), iterations=50)
    spotcache.save(spotcache.cache_key([10.0, 10.0], [1.0], [0.5, 1.0]),
                   spotcache.encode_solution_hu(sol, stacks=[10.0, 10.0],
                                                payouts=[1.0], blinds=[0.5, 1.0]))

    r = panel.handle_preflop_hu({"sb": 10, "bb": 10, "seat": "sb", "hand": "AA"})
    assert r["cached"] is True
    assert r["source"] == panel.FONTE_EQUILIBRIO
    assert "cache" in r["provenance"]
    assert len(r["decisions"]) == 1
    assert r["decisions"][0]["key"] == "shove"
    assert sem_nan(r)


def test_preflop_hu_serves_the_cached_solution_bb():
    from gambitt import nash
    sol = nash.solve_pushfold_hu(
        nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[1.0]), iterations=50)
    spotcache.save(spotcache.cache_key([10.0, 10.0], [1.0], [0.5, 1.0]),
                   spotcache.encode_solution_hu(sol, stacks=[10.0, 10.0],
                                                payouts=[1.0], blinds=[0.5, 1.0]))

    r = panel.handle_preflop_hu({"sb": 10, "bb": 10, "seat": "bb", "hand": "72o"})
    assert r["decisions"][0]["key"] == "call"
    assert r["decisions"][0]["action"] == "FOLD"    # 72o não paga all-in a 10bb


def test_preflop_hu_reports_rounding_in_the_provenance():
    from gambitt import nash
    sol = nash.solve_pushfold_hu(
        nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[1.0]), iterations=50)
    spotcache.save(spotcache.cache_key([10.0, 10.0], [1.0], [0.5, 1.0]),
                   spotcache.encode_solution_hu(sol, stacks=[10.0, 10.0],
                                                payouts=[1.0], blinds=[0.5, 1.0]))
    r = panel.handle_preflop_hu({"sb": 10.4, "bb": 9.6, "seat": "sb", "hand": "AA"})
    assert "10.4" in r["provenance"]


def test_preflop_hu_names_the_field_on_bad_input():
    ok = {"sb": 10, "bb": 10, "seat": "sb", "hand": "AA"}
    with pytest.raises(panel.PanelError, match="seat"):
        panel.handle_preflop_hu({**ok, "seat": "btn"})
    with pytest.raises(panel.PanelError, match="mão"):
        panel.handle_preflop_hu({**ok, "hand": "ZZ"})
    with pytest.raises(panel.PanelError, match="bb"):
        panel.handle_preflop_hu({k: v for k, v in ok.items() if k != "bb"})
    with pytest.raises(panel.PanelError, match="sb"):
        panel.handle_preflop_hu({**ok, "sb": float("nan")})


def test_preflop_hu_route_is_registered():
    assert panel._ROTAS["/api/preflop_hu"] is panel.handle_preflop_hu
```

- [ ] **Step 2: Rodar e confirmar que falha**

Run: `python3 -m pytest tests/test_panel.py -k preflop_hu -v`
Expected: FAIL — `AttributeError: module 'gambitt.panel' has no attribute
'handle_preflop_hu'`

- [ ] **Step 3: Implementar `handle_preflop_hu` e registrar a rota**

Em `gambitt/panel.py`, adicionar logo abaixo de `_DECISOES` (por volta da linha 40):

```python
_DECISOES_HU = {
    "sb": [("SB age primeiro", "shove", "SHOVE")],
    "bb": [("SB deu shove", "call", "CALL")],
}
```

Adicionar depois de `handle_preflop` (por volta da linha 167, antes de `handle_postflop`):

```python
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
        "decisions": decisoes,
        "equilibrium": {"shove": nash.range_percent(sol.shove),
                        "call": nash.range_percent(sol.call)},
        "converged": sol.converged,
        "exploitability": sol.exploitability,
    }
```

Em `gambitt/panel.py`, o dicionário `_ROTAS` (por volta da linha 213):

```python
_ROTAS = {"/api/preflop": handle_preflop,
          "/api/postflop": handle_postflop,
          "/api/seed": handle_seed,
          "/api/drill/spots": handle_drill_spots}
```

vira:

```python
_ROTAS = {"/api/preflop": handle_preflop,
          "/api/preflop_hu": handle_preflop_hu,
          "/api/postflop": handle_postflop,
          "/api/seed": handle_seed,
          "/api/drill/spots": handle_drill_spots}
```

- [ ] **Step 4: Rodar e confirmar que passa**

Run: `python3 -m pytest tests/test_panel.py -v`
Expected: PASS — suíte inteira do arquivo, incluindo os testes de preflop 3-handed,
postflop, seed e drill já existentes.

- [ ] **Step 5: Commit**

```bash
cd ~/gambitt
git add gambitt/panel.py tests/test_panel.py
git commit -m "feat(panel): rota /api/preflop_hu — heads-up exposto pelo painel"
```

---

### Task 4: `static/index.html` — aba "Decisão" (fluxo único)

**Files:**
- Modify: `gambitt/static/index.html`
- Test: `tests/test_panel.py`

**Interfaces:**
- Consumes: `/api/preflop_hu` (Task 3), `/api/preflop`, `/api/seed`, `/api/postflop`
  (já existentes e inalteradas). Reaproveita `post()`, `pc()`, `erro()`, `aba()`
  (adaptado) já definidos no `<script>` do arquivo.
- Produces: nova aba padrão do painel — sem interface consumida por outra task.

- [ ] **Step 1: Escrever o teste de regressão (falhando)**

Adicionar em `tests/test_panel.py`, no final, depois de
`test_drill_situations_match_between_panel_and_static_html`:

```python
def test_decision_tab_exists_and_calls_the_new_hu_route():
    """A aba nova precisa existir com os campos do formulário único, e o
    heads-up — única rota de fato nova nesta entrega — precisa estar ligado
    a ela. (`/api/preflop`, `/api/seed` e `/api/postflop` já apareciam no
    arquivo antes desta aba, então checá-los aqui não provaria nada novo.)"""
    html = (Path(__file__).resolve().parent.parent
            / "gambitt" / "static" / "index.html").read_text()
    assert 'id="f-dec"' in html
    assert 'id="d-hand"' in html
    assert 'function pedirDecisao' in html
    assert '/api/preflop_hu' in html
```

- [ ] **Step 2: Rodar e confirmar que falha**

Run: `python3 -m pytest tests/test_panel.py -k decision_tab -v`
Expected: FAIL — `assert 'id="f-dec"' in html` falha (string ainda não existe).

- [ ] **Step 3: Adicionar a aba "Decisão" — HTML**

Em `gambitt/static/index.html`, a linha dos botões de aba (linha 78-82):

```html
    <div class="abas">
      <button id="ab-pre" class="on" onclick="aba('pre')">Preflop</button>
      <button id="ab-pos" onclick="aba('pos')">Postflop</button>
      <button id="ab-drill" onclick="aba('drill')">Drill</button>
    </div>
```

vira (nova aba primeiro e como padrão; `ab-pre` deixa de ter `class="on"`):

```html
    <div class="abas">
      <button id="ab-dec" class="on" onclick="aba('dec')">Decisão</button>
      <button id="ab-pre" onclick="aba('pre')">Preflop</button>
      <button id="ab-pos" onclick="aba('pos')">Postflop</button>
      <button id="ab-drill" onclick="aba('drill')">Drill</button>
    </div>
```

Em `gambitt/static/index.html`, a div `id="f-pre"` (linha 84) ganha
`style="display:none"` (deixa de ser a aba padrão):

```html
    <div id="f-pre" style="display:none">
```

Logo antes de `<div id="f-pre" ...>`, inserir a nova div `id="f-dec"`:

```html
    <div id="f-dec">
      <h2>Decisão — mão, board (se houver), posição, blind</h2>
      <div class="par">
        <div><label>Sua mão</label><input id="d-hand" value="55"></div>
        <div><label>Jogadores</label>
          <select id="d-players" onchange="atualizarFormDecisao()">
            <option value="2">2 (heads-up)</option>
            <option value="3" selected>3</option>
          </select></div>
      </div>

      <div id="d-stacks-3">
        <div class="linha">
          <div><label>BTN</label><input id="d-btn" value="20"></div>
          <div><label>SB</label><input id="d-sb" value="8"></div>
          <div><label>BB</label><input id="d-bb" value="15"></div>
        </div>
        <label>Seu assento</label>
        <select id="d-seat">
          <option value="btn">BTN</option><option value="sb">SB</option>
          <option value="bb" selected>BB</option>
        </select>
      </div>

      <div id="d-stacks-2" style="display:none">
        <div class="par">
          <div><label>SB</label><input id="d-sb2" value="10"></div>
          <div><label>BB</label><input id="d-bb2" value="10"></div>
        </div>
        <label>Seu assento</label>
        <select id="d-seat2">
          <option value="sb">SB</option><option value="bb" selected>BB</option>
        </select>
      </div>

      <label>Prêmios (vazio = winner-take-all)</label>
      <input id="d-pay" value="">

      <label style="margin-top:14px">Board (vazio = decisão preflop)</label>
      <input id="d-board" value="" placeholder="ex.: Qh 7h 2c">

      <div id="d-postflop" style="display:none">
        <div class="par">
          <div><label>Posição do vilão</label>
            <select id="d-vseat"><option value="btn">BTN</option>
              <option value="sb">SB</option><option value="bb">BB</option></select></div>
          <div><label>Stack dele (bb)</label><input id="d-vstack" value="30"></div>
        </div>
        <div class="par">
          <div><label>Pote (já com a aposta)</label><input id="d-pote" value="18"></div>
          <div><label>Você paga</label><input id="d-call" value="6"></div>
        </div>
      </div>

      <button onclick="pedirDecisao()">Decidir</button>
    </div>

```

- [ ] **Step 4: Adicionar a aba "Decisão" — JS**

Em `gambitt/static/index.html`, a função `aba()` (linha 175-182):

```javascript
function aba(qual) {
  document.getElementById("f-pre").style.display = qual === "pre" ? "" : "none";
  document.getElementById("f-pos").style.display = qual === "pos" ? "" : "none";
  document.getElementById("f-drill").style.display = qual === "drill" ? "" : "none";
  document.getElementById("ab-pre").className = qual === "pre" ? "on" : "";
  document.getElementById("ab-pos").className = qual === "pos" ? "on" : "";
  document.getElementById("ab-drill").className = qual === "drill" ? "on" : "";
}
```

vira:

```javascript
function aba(qual) {
  document.getElementById("f-dec").style.display = qual === "dec" ? "" : "none";
  document.getElementById("f-pre").style.display = qual === "pre" ? "" : "none";
  document.getElementById("f-pos").style.display = qual === "pos" ? "" : "none";
  document.getElementById("f-drill").style.display = qual === "drill" ? "" : "none";
  document.getElementById("ab-dec").className = qual === "dec" ? "on" : "";
  document.getElementById("ab-pre").className = qual === "pre" ? "on" : "";
  document.getElementById("ab-pos").className = qual === "pos" ? "on" : "";
  document.getElementById("ab-drill").className = qual === "drill" ? "on" : "";
}
```

Antes da linha final `montarGrade(); infoRange(); atualizarDrillStats();` (linha 374),
inserir as funções novas:

```javascript
function atualizarFormDecisao() {
  const dois = document.getElementById("d-players").value === "2";
  document.getElementById("d-stacks-3").style.display = dois ? "none" : "";
  document.getElementById("d-stacks-2").style.display = dois ? "" : "none";
}

document.getElementById("d-board").addEventListener("input", () => {
  const tem = document.getElementById("d-board").value.trim().length > 0;
  document.getElementById("d-postflop").style.display = tem ? "" : "none";
});

async function pedirDecisao() {
  try {
    const hand = document.getElementById("d-hand").value;
    const dois = document.getElementById("d-players").value === "2";
    const payTxt = document.getElementById("d-pay").value.trim();
    const payouts = payTxt ? payTxt.split(",").map(parseFloat) : undefined;
    const board = document.getElementById("d-board").value.trim();

    let preflopCorpo, preflopRota;
    if (dois) {
      preflopCorpo = {sb: parseFloat(document.getElementById("d-sb2").value),
                      bb: parseFloat(document.getElementById("d-bb2").value),
                      seat: document.getElementById("d-seat2").value, hand};
      preflopRota = "/api/preflop_hu";
    } else {
      preflopCorpo = {btn: parseFloat(document.getElementById("d-btn").value),
                      sb: parseFloat(document.getElementById("d-sb").value),
                      bb: parseFloat(document.getElementById("d-bb").value),
                      seat: document.getElementById("d-seat").value, hand};
      preflopRota = "/api/preflop";
    }
    if (payouts) preflopCorpo.payouts = payouts;

    if (!board) {
      const j = await post(preflopRota, preflopCorpo);
      renderizarDecisaoPreflop(j);
      return;
    }

    const semeado = await post("/api/seed", {
      position: document.getElementById("d-vseat").value,
      stack: parseFloat(document.getElementById("d-vstack").value)});
    const corpoPos = {hand, board, range_weights: semeado.weights};
    const pote = parseFloat(document.getElementById("d-pote").value);
    const call = parseFloat(document.getElementById("d-call").value);
    if (pote > 0 && call > 0) { corpoPos.pot_before_call = pote; corpoPos.to_call = call; }
    const j = await post("/api/postflop", corpoPos);
    renderizarDecisaoPostflop(j, semeado);
  } catch (e) { erro(e.message); }
}

function renderizarDecisaoPreflop(j) {
  if (!j.cached) { erro(j.message); return; }
  const dec = j.decisions.map(d =>
    `<tr><td>${d.situation}</td>
         <td class="${d.action === "FOLD" ? "fold" : "call"}">${d.action}</td>
         <td class="n">${(d.frequency * 100).toFixed(0)}%</td></tr>`).join("");
  document.getElementById("saida").innerHTML = `
    <h2>Resultado</h2>
    <span class="fonte">${j.source}</span>
    <p style="margin:10px 0 0"><b>${j.seat}</b> com <b>${j.hand}</b></p>
    <table><tr><th>Situação</th><th>Ação</th><th class="n">Freq.</th></tr>${dec}</table>
    ${j.converged ? "" : '<div class="premissa">O solver não convergiu: isto NÃO é um equilíbrio.</div>'}
    <div class="premissa">${j.provenance}
      ${j.sample_error !== undefined ? ` · erro de amostragem ±${j.sample_error.toFixed(4)}` : ""}
      · exploitability ${j.exploitability.toFixed(5)}
      ${j.limited_by_sampling ? "— abaixo do erro de amostragem, indistinguível de zero" : ""}</div>`;
}

function renderizarDecisaoPostflop(j, semeado) {
  let dec = "";
  if (j.decision) {
    const d = j.decision;
    dec = `<table>
      <tr><td>Equity necessária</td><td class="n">${pc(d.required)}</td></tr>
      <tr><td>Você tem</td><td class="n">${pc(j.equity)}</td></tr>
      <tr><td>EV do call</td><td class="n">${d.edge >= 0 ? "+" : ""}${d.edge.toFixed(2)}bb</td></tr>
    </table>
    <p class="${d.action === "FOLD" ? "fold" : "call"}" style="font-size:18px">
      ▸ ${d.action}${d.marginal ? " (margem fina — errar custa quase nada)" : ""}</p>`;
  }
  document.getElementById("saida").innerHTML = `
    <h2>Resultado</h2>
    <span class="fonte exata">${j.source}</span>
    <div class="num">${pc(j.equity)}</div>
    ${dec}
    <div class="premissa"><b>Range do vilão (automático):</b> ${semeado.origin},
      ${semeado.combos} combos (${pc(semeado.percent)}).</div>`;
}
```

A última linha do `<script>` (linha 374):

```javascript
montarGrade(); infoRange(); atualizarDrillStats();
```

vira:

```javascript
montarGrade(); infoRange(); atualizarDrillStats(); atualizarFormDecisao();
```

- [ ] **Step 5: Rodar e confirmar que o teste de regressão passa**

Run: `python3 -m pytest tests/test_panel.py -k decision_tab -v`
Expected: PASS

- [ ] **Step 6: Rodar a suíte inteira (sem `slow`)**

Run: `python3 -m pytest tests/ -m "not slow" -v`
Expected: PASS — todos os testes, incluindo os das Tasks 1-3 e a suíte pré-existente
inteira (nenhuma regressão em `handle_preflop`, `handle_postflop`, drill, etc.)

- [ ] **Step 7: Verificação manual no navegador**

Pré-computar um spot mínimo de cada motor (heads-up é rápido; 3-handed leva minutos):

```bash
cd ~/gambitt
GAMBITT_CACHE_DIR=/tmp/gambitt-manual-check python3 -m gambitt.spotcache \
  --hu --stacks 10 --iterations 500
GAMBITT_CACHE_DIR=/tmp/gambitt-manual-check python3 -m gambitt.spotcache \
  --stacks 20,8,15 --payouts 0.5,0.3,0.2
```

(A segunda leva ~2 min — é o custo já conhecido do 3-handed, não uma regressão desta
task.)

Subir o painel apontando pro cache de teste e abrir no navegador:

```bash
GAMBITT_CACHE_DIR=/tmp/gambitt-manual-check python3 -m gambitt.panel
```

Em `http://127.0.0.1:8000`, confirmar os quatro caminhos do fluxo (spec §5):

1. **Aba "Decisão" é a que abre por padrão.** Jogadores=2, SB=10, BB=10, assento=SB,
   mão=AA, board vazio → clicar "Decidir" → aparece SHOVE (AA sempre dá shove a 10bb).
2. Trocar Jogadores para 3, preencher BTN=20/SB=8/BB=15, assento=BB, mão=55, board
   vazio → clicar "Decidir" → aparecem as três situações do BB (mesmo formato de hoje
   na aba Preflop antiga).
3. Jogadores=3 continua preenchido, mão=Ah Kh, Board=Qh 7h 2c, posição do vilão=BTN,
   stack dele=30, pote=18, você paga=6 → clicar "Decidir" → aparece a equity + CALL/FOLD
   com o range de convenção do BTN citado na premissa (sem precisar abrir a aba
   Postflop nem semear manualmente).
4. Aba "Preflop" (antiga) e aba "Postflop" (antiga) continuam funcionando exatamente
   como antes — clicar nelas e repetir uma consulta simples confirma que nada regrediu.

- [ ] **Step 8: Commit**

```bash
cd ~/gambitt
git add gambitt/static/index.html tests/test_panel.py
git commit -m "feat(panel): aba Decisão — fluxo único preflop+postflop"
rm -rf /tmp/gambitt-manual-check
```

---

## Self-Review

**Cobertura da spec:** §3 (heads-up novo + composição de rotas existentes) → Tasks
1-3; §3 (frontend, drill inalterado) → Task 4 + guarda em `list_all()` (Task 2); §4
(contrato de entrada, stacks de todos os assentos) → campos `d-stacks-3`/`d-stacks-2`
na Task 4; §5 (fluxo de dados) → `pedirDecisao()` na Task 4; §6 (erros: spot não
cacheado, cartas inválidas, decisão marginal) → reaproveitado dos handlers existentes,
exercitado nos testes das Tasks 1-3 e no roteiro manual da Task 4; §7 (testes) →
round-trip do codec (Task 1), `precompute_hu`/`list_all` (Task 2), handler (Task 3),
regressão leve + roteiro manual (Task 4).

**Placeholders:** nenhum "TBD"/"implementar depois" — todo step tem código completo.

**Consistência de tipos:** `handle_preflop_hu` devolve exatamente o formato que
`renderizarDecisaoPreflop` (Task 4) espera (`decisions[].situation/key/action/frequency`,
`cached`, `message`, `provenance`, `converged`, `exploitability`, sem `sample_error`)
— conferido campo a campo contra o handler da Task 3. `encode_solution_hu`/
`decode_solution_hu` (Task 1) usam os mesmos nomes de campo (`shove`, `call`) que
`nash.Solution` já define — sem tradução de nomes entre as duas pontas.
