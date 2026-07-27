# Modo Drill Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** O painel sorteia um spot preflop 3-handed já pré-computado, esconde a
resposta, deixa o operador decidir, e pontua a escolha pela frequência do equilíbrio.

**Architecture:** Servidor continua sem estado novo. `spotcache` passa a gravar o spot
(stacks/payouts/blinds) em claro em cada entrada, para que uma nova função de listagem
possa enumerar o que está disponível. `panel.py` expõe essa listagem como mais uma rota
pura. Sorteio, esconder/revelar e pontuação vivem inteiramente no JavaScript de
`static/index.html`, reaproveitando o `/api/preflop` que já existe.

**Tech Stack:** Python stdlib (`http.server`, `json`, `pathlib`), numpy (já dependência
do projeto), HTML/CSS/JS vanilla sem framework nem CDN.

## Global Constraints

- Drill é ferramenta de estudo fora da mesa: nenhuma captura de tela, hook de janela ou
  integração com cliente de poker. Nenhum código deste plano deve introduzir latência
  de mesa como requisito.
- Identificadores em inglês; docstrings, comentários, mensagens de erro e toda a cópia
  da interface em PT-BR, com acentuação correta (nunca substituir por ASCII).
- Dependência de runtime: só `numpy`. A página não carrega nada externo (sem CDN, sem
  rede).
- Cache de spots vive fora do repo (`~/.gambitt/cache/`, ou `GAMBITT_CACHE_DIR`) e
  **nunca** é dado versionado — o formato pode mudar sem exigir compatibilidade
  retroativa, porque o cache já se invalida sozinho pelo fingerprint do motor.
- Git: commit direto na `main`, sem PR.
- Todo teste novo precisa de uma âncora que o bug correspondente faria falhar — nenhum
  fixture pode ser simétrico a ponto de anular a grandeza medida.

---

### Task 1: `spotcache` grava o spot em claro e ganha `list_all()`

**Files:**
- Modify: `gambitt/spotcache.py:128-139` (`encode_solution3`), `gambitt/spotcache.py:184-198`
  (`precompute`)
- Modify: `tests/test_spotcache.py:1-4` (import), `tests/test_spotcache.py:52-65`
  (`test_round_trip_preserves_the_solution`)
- Modify: `tests/test_panel.py:129-135`, `tests/test_panel.py:147-153` (fixtures que
  chamam `encode_solution3`)
- Test: `tests/test_spotcache.py` (novos casos para `list_all`)

**Interfaces:**
- Consumes: `nash3.Solution3` (já existe), `spot3.ThreeSpot` (já existe)
- Produces: `encode_solution3(sol, *, stacks, payouts, blinds) -> dict` (assinatura
  nova — os três argumentos passam a ser obrigatórios e nomeados); `list_all() -> list[dict]`,
  cada item `{"stacks": [float,...], "payouts": [float,...], "blinds": [float,...]}`.
  Tarefas seguintes (Task 2) consomem `list_all()`.

- [ ] **Step 1: Escrever o teste que falha para `encode_solution3` gravar o spot em claro**

Em `tests/test_spotcache.py`, troque a primeira linha de import:

```python
from gambitt import nash3, spot3, spotcache
```

E adicione, logo após `test_round_trip_preserves_the_solution`:

```python
def test_encode_solution3_embeds_the_spot_in_the_clear():
    """A chave é um hash sem volta; sem o spot em claro no payload, nada
    consegue dizer qual spot um arquivo do cache representa."""
    sol = nash3.solve_pushfold_3(
        spot3.ThreeSpot(btn_stack=10, sb_stack=10, bb_stack=10, payouts=PAY),
        iterations=4, samples=200, rng=np.random.default_rng(1))
    payload = spotcache.encode_solution3(
        sol, stacks=[10, 10, 10], payouts=PAY, blinds=BL)
    assert payload["spot"] == {"stacks": [10.0, 10.0, 10.0],
                               "payouts": PAY, "blinds": BL}
```

- [ ] **Step 2: Rodar e confirmar a falha**

Run: `python3 -m pytest tests/test_spotcache.py::test_encode_solution3_embeds_the_spot_in_the_clear -v`
Expected: FAIL — `TypeError: encode_solution3() got an unexpected keyword argument 'stacks'`

- [ ] **Step 3: Implementar — `encode_solution3` grava `spot`**

Em `gambitt/spotcache.py`, substitua:

```python
def encode_solution3(sol):
    """`Solution3` -> dicionário serializável."""
    return {
        "kind": "solution3",
        "strategy": {n: [float(x) for x in getattr(sol.strategy, n)]
                     for n in _ESTRATEGIAS},
        "iterations": int(sol.iterations),
        "converged": bool(sol.converged),
        "exploitability": float(sol.exploitability),
        "sample_error": float(sol.sample_error),
        "limited_by_sampling": bool(sol.limited_by_sampling),
    }
```

por:

```python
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
```

- [ ] **Step 4: Rodar e confirmar que passa**

Run: `python3 -m pytest tests/test_spotcache.py::test_encode_solution3_embeds_the_spot_in_the_clear -v`
Expected: PASS

- [ ] **Step 5: Corrigir os call-sites quebrados pela assinatura nova**

A assinatura nova quebra três chamadas existentes que passavam só `sol`. São
mecânicas — nenhuma delas testa a mudança em si, só param de compilar.

Em `tests/test_spotcache.py`, dentro de `test_round_trip_preserves_the_solution`,
troque:

```python
    key = spotcache.cache_key([10, 10, 10], PAY, BL)
    spotcache.save(key, spotcache.encode_solution3(sol))
```

por:

```python
    key = spotcache.cache_key([10, 10, 10], PAY, BL)
    spotcache.save(key, spotcache.encode_solution3(
        sol, stacks=[10, 10, 10], payouts=PAY, blinds=BL))
```

Em `tests/test_panel.py`, o trecho abaixo aparece **duas vezes** (idêntico, em
`test_preflop_serves_the_cached_solution_with_provenance` e
`test_preflop_reports_rounding_in_the_provenance`) — troque as duas ocorrências:

```python
    spotcache.save(spotcache.cache_key([20.0, 8.0, 15.0], [0.5, 0.3, 0.2], [0.5, 1.0]),
                   spotcache.encode_solution3(sol))
```

por:

```python
    spotcache.save(spotcache.cache_key([20.0, 8.0, 15.0], [0.5, 0.3, 0.2], [0.5, 1.0]),
                   spotcache.encode_solution3(sol, stacks=[20.0, 8.0, 15.0],
                                              payouts=[0.5, 0.3, 0.2], blinds=[0.5, 1.0]))
```

E em `gambitt/spotcache.py`, dentro de `precompute`, troque:

```python
        sol = solve_pushfold_3(spot, iterations=iterations, samples=samples)
        save(key, encode_solution3(sol))
        gravados += 1
```

por:

```python
        sol = solve_pushfold_3(spot, iterations=iterations, samples=samples)
        save(key, encode_solution3(sol, stacks=grade, payouts=payouts, blinds=blinds))
        gravados += 1
```

- [ ] **Step 6: Rodar a suíte inteira do módulo e confirmar verde**

Run: `python3 -m pytest tests/test_spotcache.py tests/test_panel.py -v`
Expected: PASS (todos os casos, incluindo os que dependiam da assinatura antiga)

- [ ] **Step 7: Escrever os testes que falham para `list_all()`**

Adicione a `tests/test_spotcache.py`, depois de `test_precompute_stores_a_decodable_solution`:

```python
def test_list_all_is_empty_for_an_empty_cache():
    assert spotcache.list_all() == []


def test_list_all_returns_the_stacks_payouts_and_blinds_of_each_entry():
    sol = nash3.solve_pushfold_3(
        spot3.ThreeSpot(btn_stack=10, sb_stack=10, bb_stack=10, payouts=PAY),
        iterations=4, samples=200, rng=np.random.default_rng(1))
    spotcache.save(
        spotcache.cache_key([10, 10, 10], PAY, BL),
        spotcache.encode_solution3(sol, stacks=[10, 10, 10], payouts=PAY, blinds=BL))
    assert spotcache.list_all() == [{"stacks": [10.0, 10.0, 10.0],
                                     "payouts": PAY, "blinds": BL}]


def test_list_all_does_not_deduplicate_distinct_spots():
    """Duas entradas diferentes têm de aparecer as duas — a listagem não
    pode colapsar por engano em algo tipo um `set` de dicts."""
    sol = nash3.solve_pushfold_3(
        spot3.ThreeSpot(btn_stack=10, sb_stack=10, bb_stack=10, payouts=PAY),
        iterations=4, samples=200, rng=np.random.default_rng(1))
    for stacks in ([10, 10, 10], [20, 8, 15]):
        spotcache.save(
            spotcache.cache_key(stacks, PAY, BL),
            spotcache.encode_solution3(sol, stacks=stacks, payouts=PAY, blinds=BL))
    assert len(spotcache.list_all()) == 2


def test_list_all_skips_corrupt_files(cache_isolado):
    (cache_isolado / "lixo.json").write_text("{isto não é json")
    assert spotcache.list_all() == []


def test_list_all_ignores_entries_without_a_spot():
    """Payload sem `spot` (fixture crua de outro teste, ou formato antigo)
    não derruba a listagem — só fica de fora dela."""
    spotcache.save(spotcache.cache_key([9, 9, 9], PAY, BL), {"kind": "teste"})
    assert spotcache.list_all() == []
```

- [ ] **Step 8: Rodar e confirmar a falha**

Run: `python3 -m pytest tests/test_spotcache.py -k list_all -v`
Expected: FAIL — `AttributeError: module 'gambitt.spotcache' has no attribute 'list_all'`

- [ ] **Step 9: Implementar `list_all()`**

Em `gambitt/spotcache.py`, adicione a função logo abaixo de `lookup()` (antes de
`precompute`):

```python
def list_all():
    """Lista os spots presentes no cache, em claro.

    Não decodifica a estratégia — só o suficiente pro drill saber o que existe
    pra sortear. Arquivo corrompido é pulado, mesma tolerância de `load()`;
    payload sem `spot` (formato antigo ou fixture crua de teste) também.
    """
    out = []
    for p in cache_dir().glob("*.json"):
        try:
            payload = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        spot = payload.get("spot")
        if spot is not None:
            out.append(spot)
    return out
```

- [ ] **Step 10: Rodar e confirmar que passa**

Run: `python3 -m pytest tests/test_spotcache.py -k list_all -v`
Expected: PASS (todos os 5 casos)

- [ ] **Step 11: Rodar a suíte completa do projeto**

Run: `python3 -m pytest tests/ -m "not slow"`
Expected: PASS — nenhuma regressão em outros módulos

- [ ] **Step 12: Commit**

```bash
git add gambitt/spotcache.py tests/test_spotcache.py tests/test_panel.py
git commit -m "feat(spotcache): grava o spot em claro no payload + list_all() para o drill sortear"
```

---

### Task 2: `panel.py` expõe a listagem e um `key` estável por decisão

**Files:**
- Modify: `gambitt/panel.py` (`handle_preflop`, e nova `handle_drill_spots` + rota)
- Test: `tests/test_panel.py`

**Interfaces:**
- Consumes: `spotcache.list_all()` (Task 1)
- Produces: `handle_drill_spots(body) -> {"spots": [...]}`; cada item de
  `handle_preflop(...)["decisions"]` ganha a chave `"key"` (nome do atributo em
  `Strategy3`, ex. `"bb_call_vs_two"`). Task 3 consome os dois pela rota HTTP
  (`/api/drill/spots`, `/api/preflop`).

- [ ] **Step 1: Escrever o teste que falha para o `key` em cada decisão**

Adicione a `tests/test_panel.py`, na seção `-------------------------------------- preflop`
(depois de `test_preflop_reports_rounding_in_the_provenance`):

```python
def test_preflop_decisions_carry_a_stable_key():
    """O drill casa a situação sorteada com a entrada certa da resposta por
    este `key` — o texto em prosa de `situation` pode mudar de redação sem
    avisar ninguém que depende dele."""
    from gambitt import nash3, spot3
    s = spot3.ThreeSpot(btn_stack=20, sb_stack=8, bb_stack=15,
                        payouts=[0.5, 0.3, 0.2])
    sol = nash3.solve_pushfold_3(s, iterations=8, samples=300,
                                 rng=np.random.default_rng(1))
    spotcache.save(
        spotcache.cache_key([20.0, 8.0, 15.0], [0.5, 0.3, 0.2], [0.5, 1.0]),
        spotcache.encode_solution3(sol, stacks=[20.0, 8.0, 15.0],
                                   payouts=[0.5, 0.3, 0.2], blinds=[0.5, 1.0]))
    r = panel.handle_preflop({"btn": 20, "sb": 8, "bb": 15,
                              "seat": "bb", "hand": "55"})
    assert {d["key"] for d in r["decisions"]} == \
        {"bb_call_vs_one", "bb_call_vs_two", "bb_call_vs_sb"}
```

- [ ] **Step 2: Rodar e confirmar a falha**

Run: `python3 -m pytest tests/test_panel.py::test_preflop_decisions_carry_a_stable_key -v`
Expected: FAIL — `KeyError: 'key'`

- [ ] **Step 3: Implementar — adicionar `key` em `handle_preflop`**

Em `gambitt/panel.py`, dentro de `handle_preflop`, troque:

```python
    decisoes = []
    for situacao, attr, acao in _DECISOES[seat]:
        freq = float(getattr(sol.strategy, attr)[idx])
        decisoes.append({
            "situation": situacao,
            "action": acao if freq > 0.5 else "FOLD",
            "frequency": freq,
        })
```

por:

```python
    decisoes = []
    for situacao, attr, acao in _DECISOES[seat]:
        freq = float(getattr(sol.strategy, attr)[idx])
        decisoes.append({
            "situation": situacao,
            "key": attr,
            "action": acao if freq > 0.5 else "FOLD",
            "frequency": freq,
        })
```

- [ ] **Step 4: Rodar e confirmar que passa**

Run: `python3 -m pytest tests/test_panel.py::test_preflop_decisions_carry_a_stable_key -v`
Expected: PASS

- [ ] **Step 5: Escrever os testes que falham para `handle_drill_spots`**

Adicione a `tests/test_panel.py`, uma nova seção no fim do arquivo:

```python
# ---------------------------------------------------------------------- drill

def test_drill_spots_is_empty_when_cache_is_empty():
    assert panel.handle_drill_spots({}) == {"spots": []}


def test_drill_spots_lists_what_is_cached():
    from gambitt import nash3, spot3
    s = spot3.ThreeSpot(btn_stack=10, sb_stack=10, bb_stack=10,
                        payouts=[0.5, 0.3, 0.2])
    sol = nash3.solve_pushfold_3(s, iterations=4, samples=200,
                                 rng=np.random.default_rng(1))
    spotcache.save(
        spotcache.cache_key([10.0, 10.0, 10.0], [0.5, 0.3, 0.2], [0.5, 1.0]),
        spotcache.encode_solution3(sol, stacks=[10.0, 10.0, 10.0],
                                   payouts=[0.5, 0.3, 0.2], blinds=[0.5, 1.0]))
    r = panel.handle_drill_spots({})
    assert r["spots"] == [{"stacks": [10.0, 10.0, 10.0],
                           "payouts": [0.5, 0.3, 0.2], "blinds": [0.5, 1.0]}]
```

- [ ] **Step 6: Rodar e confirmar a falha**

Run: `python3 -m pytest tests/test_panel.py -k drill_spots -v`
Expected: FAIL — `AttributeError: module 'gambitt.panel' has no attribute 'handle_drill_spots'`

- [ ] **Step 7: Implementar `handle_drill_spots` e a rota**

Em `gambitt/panel.py`, adicione logo depois de `handle_seed`:

```python
def handle_drill_spots(body):
    """Lista os spots presentes no cache — o universo de onde o drill sorteia."""
    return {"spots": spotcache.list_all()}
```

E registre a rota, trocando:

```python
_ROTAS = {"/api/preflop": handle_preflop,
          "/api/postflop": handle_postflop,
          "/api/seed": handle_seed}
```

por:

```python
_ROTAS = {"/api/preflop": handle_preflop,
          "/api/postflop": handle_postflop,
          "/api/seed": handle_seed,
          "/api/drill/spots": handle_drill_spots}
```

- [ ] **Step 8: Rodar e confirmar que passa**

Run: `python3 -m pytest tests/test_panel.py -k drill_spots -v`
Expected: PASS

- [ ] **Step 9: Rodar a suíte completa**

Run: `python3 -m pytest tests/ -m "not slow"`
Expected: PASS

- [ ] **Step 10: Commit**

```bash
git add gambitt/panel.py tests/test_panel.py
git commit -m "feat(panel): rota /api/drill/spots + key estável em cada decisão do equilíbrio"
```

---

### Task 3: Aba Drill em `static/index.html`

**Files:**
- Modify: `gambitt/static/index.html`

**Interfaces:**
- Consumes: `POST /api/drill/spots -> {"spots": [{"stacks","payouts","blinds"}, ...]}`
  (Task 2); `POST /api/preflop -> {"cached", "decisions": [{"situation","key","action","frequency"}, ...], ...}`
  (já existente, com `key` da Task 2).
- Produces: nada consumido por outra tarefa — é a última do plano.

Não há suíte automatizada para a página (o projeto não tem harness de JS); a
verificação final é manual, no navegador, seguindo a política do projeto para mudanças
de interface.

- [ ] **Step 1: Adicionar o botão da aba**

Em `gambitt/static/index.html`, troque:

```html
    <div class="abas">
      <button id="ab-pre" class="on" onclick="aba('pre')">Preflop</button>
      <button id="ab-pos" onclick="aba('pos')">Postflop</button>
    </div>
```

por:

```html
    <div class="abas">
      <button id="ab-pre" class="on" onclick="aba('pre')">Preflop</button>
      <button id="ab-pos" onclick="aba('pos')">Postflop</button>
      <button id="ab-drill" onclick="aba('drill')">Drill</button>
    </div>
```

- [ ] **Step 2: Adicionar o painel `#f-drill`**

Troque:

```html
      <button onclick="pedirPostflop()">Calcular equity exata</button>
    </div>
  </section>
```

por:

```html
      <button onclick="pedirPostflop()">Calcular equity exata</button>
    </div>

    <div id="f-drill" style="display:none">
      <h2>Drill: sorteio e pontuação</h2>
      <p style="color:var(--fraco);font-size:12px;margin:0 0 10px">
        Sorteia um spot já pré-computado. Decida antes de revelar — a
        pontuação é a frequência do equilíbrio para a ação que você escolheu,
        não um certo/errado binário.</p>
      <button onclick="sortear()">Sortear</button>
      <button class="sec" onclick="reiniciarDrill()">Reiniciar sessão</button>
      <div id="f-drill-pergunta" style="margin-top:10px"></div>
      <div id="f-drill-stats" style="margin-top:14px"></div>
    </div>
  </section>
```

- [ ] **Step 3: Estender `aba()` para a terceira aba**

Troque:

```javascript
function aba(qual) {
  document.getElementById("f-pre").style.display = qual === "pre" ? "" : "none";
  document.getElementById("f-pos").style.display = qual === "pos" ? "" : "none";
  document.getElementById("ab-pre").className = qual === "pre" ? "on" : "";
  document.getElementById("ab-pos").className = qual === "pos" ? "on" : "";
}
```

por:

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

- [ ] **Step 4: Adicionar a lógica do drill**

Troque (final do arquivo):

```javascript
montarGrade(); infoRange();
</script>
```

por:

```javascript
let drillSpots = null;
let drillAtual = null;
let drillStats = {n: 0, soma: 0, historico: []};

const SITUACOES_DRILL = {
  btn: [["BTN age primeiro", "btn_shove", "SHOVE"]],
  sb: [["BTN deu shove", "sb_call", "CALL"],
       ["BTN foldou", "sb_shove", "SHOVE"]],
  bb: [["BTN deu shove, SB foldou", "bb_call_vs_one", "CALL"],
       ["BTN e SB all-in", "bb_call_vs_two", "CALL"],
       ["BTN foldou, SB deu shove", "bb_call_vs_sb", "CALL"]],
};
const ASSENTOS_DRILL = ["btn", "sb", "bb"];
const sorteia = arr => arr[Math.floor(Math.random() * arr.length)];

async function carregarDrillSpots() {
  const j = await post("/api/drill/spots", {});
  drillSpots = j.spots;
}

async function sortear() {
  try {
    if (drillSpots === null) await carregarDrillSpots();
    if (!drillSpots.length) {
      document.getElementById("f-drill-pergunta").innerHTML =
        '<div class="erro">Nenhum spot pré-computado ainda. Rode ' +
        '<code>python3 -m gambitt.spotcache --stacks ...</code> antes de treinar.</div>';
      return;
    }
    const spot = sorteia(drillSpots);
    const seat = sorteia(ASSENTOS_DRILL);
    const [situacao, key, acaoTexto] = sorteia(SITUACOES_DRILL[seat]);
    const mao = sorteia(CLASSES);
    drillAtual = {spot, seat, key, situacao, acaoTexto, mao};

    document.getElementById("f-drill-pergunta").innerHTML = `
      <p>BTN ${spot.stacks[0]}bb · SB ${spot.stacks[1]}bb · BB ${spot.stacks[2]}bb</p>
      <p>Você é <b>${seat.toUpperCase()}</b> com <b>${mao}</b>.<br>${situacao}. O que você faz?</p>
      <div class="par">
        <button onclick="responderDrill('${acaoTexto}')">${acaoTexto}</button>
        <button class="sec" onclick="responderDrill('FOLD')">FOLD</button>
      </div>`;
    document.getElementById("saida").innerHTML =
      '<h2>Resultado</h2><p style="color:var(--fraco)">Escolha uma ação.</p>';
  } catch (e) { erro(e.message); }
}

async function responderDrill(escolha) {
  try {
    const d = drillAtual;
    const j = await post("/api/preflop", {
      btn: d.spot.stacks[0], sb: d.spot.stacks[1], bb: d.spot.stacks[2],
      seat: d.seat, hand: d.mao,
      payouts: d.spot.payouts, blinds: d.spot.blinds});
    if (!j.cached) { erro(j.message); return; }
    const decisao = j.decisions.find(x => x.key === d.key);
    const freq = decisao.frequency;
    const score = escolha === d.acaoTexto ? freq : (1 - freq);

    drillStats.n++;
    drillStats.soma += score;
    drillStats.historico.unshift(
      `${d.seat.toUpperCase()} ${d.mao} — ${d.situacao} — escolheu ${escolha} — ${pc(score)}`);
    drillStats.historico = drillStats.historico.slice(0, 8);
    atualizarDrillStats();

    document.getElementById("saida").innerHTML = `
      <h2>Resultado</h2>
      <p>Equilíbrio: <b class="${decisao.action === "FOLD" ? "fold" : "call"}">${decisao.action}</b>
        (${d.acaoTexto} ${pc(freq)} · FOLD ${pc(1 - freq)})</p>
      <p>Você escolheu <b>${escolha}</b> — score <b>${pc(score)}</b></p>`;
  } catch (e) { erro(e.message); }
}

function atualizarDrillStats() {
  const media = drillStats.n ? drillStats.soma / drillStats.n : 0;
  document.getElementById("f-drill-stats").innerHTML = `
    <p>${drillStats.n} mãos · score médio ${pc(media)}</p>
    <ul style="margin:4px 0;padding-left:18px;font-size:12px;color:var(--fraco)">
      ${drillStats.historico.map(h => `<li>${h}</li>`).join("")}
    </ul>`;
}

function reiniciarDrill() {
  drillStats = {n: 0, soma: 0, historico: []};
  atualizarDrillStats();
}

montarGrade(); infoRange(); atualizarDrillStats();
</script>
```

- [ ] **Step 5: Pré-computar uma grade pequena para testar manualmente**

Run: `GAMBITT_CACHE_DIR=/tmp/gambitt-drill-manual python3 -m gambitt.spotcache --stacks 10,15 --iterations 30 --samples 200`

Expected: grava os 8 spots da grade (2×2×2) em poucos segundos — parâmetros baixos só
para a checagem manual, não para uso real (o defaults de produção continuam
1000 iterações / 5000 amostras).

- [ ] **Step 6: Subir o painel e verificar no navegador**

Run: `GAMBITT_CACHE_DIR=/tmp/gambitt-drill-manual python3 -m gambitt.panel`

Abrir `http://127.0.0.1:8000`, clicar na aba **Drill**, e confirmar:
- "Sortear" desenha um spot, assento, situação e mão, com os dois botões de ação.
- Escolher uma ação revela o equilíbrio (frequência dos dois lados) e o score.
- As estatísticas de sessão (contagem, score médio, histórico) atualizam a cada mão.
- "Reiniciar sessão" zera as estatísticas sem afetar o cache.
- Trocar para Preflop/Postflop e voltar para Drill preserva a sessão em andamento
  (estado vive no JS da página, não é perdido ao trocar de aba).

Encerrar o servidor com Ctrl-C e apagar o cache de teste:

Run: `rm -rf /tmp/gambitt-drill-manual`

- [ ] **Step 7: Commit**

```bash
git add gambitt/static/index.html
git commit -m "feat(panel): aba Drill — sorteio, esconder/revelar e pontuação por frequência"
```

---

### Task 4: Atualizar o README

**Files:**
- Modify: `README.md`

**Interfaces:** nenhuma — só documentação.

- [ ] **Step 1: Remover "modo drill" da lista de fora de escopo e descrever o que entrega**

Em `README.md`, troque:

```markdown
**Fora do escopo por enquanto:** recomendação de sizing postflop (exige CFR, é outro
motor), postflop multiway, árvore preflop de stack médio (open/3bet/4bet), modo drill.
Mesas de quatro ou mais jogadores.
```

por:

```markdown
**Modo drill:** o painel sorteia um spot preflop já pré-computado (spot, assento,
situação e mão, tudo uniforme), esconde a resposta até você decidir, e pontua a escolha
pela frequência do equilíbrio — errar uma decisão 56/44 custa pouco, errar uma 95/5
custa caro, e o score reflete essa diferença sem precisar de EV em dólar.

**Fora do escopo por enquanto:** recomendação de sizing postflop (exige CFR, é outro
motor), postflop multiway, árvore preflop de stack médio (open/3bet/4bet), drill
postflop (a árvore de push/fold não tem flop — não há equilíbrio postflop para pontuar
contra). Mesas de quatro ou mais jogadores.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: README cobre o modo drill"
```
