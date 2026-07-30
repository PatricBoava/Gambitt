# Seletor visual de cartas — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Um popup de seleção de carta (rank → naipe, dois cliques) acoplado aos quatro
campos que hoje só aceitam cartas por digitação (`d-hand`/`d-board` na aba Decisão,
`mao`/`board` na aba Postflop antiga), com exclusividade entre mão e board dentro de
cada aba.

**Architecture:** Um componente JS único (`abrirSeletorCartas`/`renderizarSeletorCartas`/
etc.) e um único elemento de popup no DOM, parametrizados por `inputId` no momento da
abertura. Escreve a notação de carta direto no campo de texto alvo a cada clique
(`campo.value = ...` + `dispatchEvent(new Event("input"))`), então o campo continua
sendo a fonte de verdade — nenhum estado paralelo escondido. Cem por cento frontend;
nenhum handler de `panel.py` muda.

**Tech Stack:** HTML/CSS/JS puro embutido em `gambitt/static/index.html`, sem
framework, sem build step (padrão já estabelecido no arquivo).

## Global Constraints

- **Nenhuma mudança de backend.** A notação escrita nos campos é exatamente a que
  `cards.parse_card` já consome (`RANKS = "23456789TJQKA"`, `SUITS = "cdhs"`,
  `gambitt/cards.py:5-6` — ex. `Ah`, `Td`, `2c`), espaço-separada entre cartas.
- **Digitação direta continua funcionando.** O seletor é um atalho a mais, não
  substitui o campo de texto — ninguém perde uma opção que já tinha.
- **Exclusividade é por par, não global.** `d-hand`↔`d-board` formam um par (aba
  Decisão); `mao`↔`board` formam outro par (aba Postflop antiga), independente do
  primeiro — uma carta digitada/escolhida na aba Decisão não bloqueia a mesma carta na
  aba Postflop antiga, porque são dois cenários potencialmente diferentes.
- **`d-hand` é dual-propósito** (classe de mão tipo `"55"` no ramo preflop, cartas
  específicas tipo `"Ah Kh"` no ramo postflop) — o botão do seletor nesse campo
  específico só pode aparecer quando `d-board` tem conteúdo (ramo postflop ativo),
  senão o seletor geraria uma notação que o endpoint de preflop rejeitaria. `d-board`,
  `mao` e `board` não têm essa ambiguidade — sempre cartas específicas, botão sempre
  visível.
- **Nenhuma suíte de teste de UI existe no projeto** (intencional) — testes
  automatizados desta feature seguem o padrão leve já usado (checagem de string/função
  contra `index.html` como texto, ex. `test_decision_tab_exists_and_calls_the_new_hu_route`
  em `tests/test_panel.py`). Verificação de comportamento real é manual, no navegador.
- **Código/comentários/rótulos em PT-BR**, convenção já vigente em 100% do arquivo.

---

## File Structure

Nenhum arquivo novo. Tudo em dois arquivos existentes:

- **Modify:** `gambitt/static/index.html` — bloco CSS novo (popup + botão de gatilho),
  markup do popup (um só, reaproveitado), funções JS do componente, e os quatro pontos
  de uso (botão de gatilho ao lado de cada campo).
- **Test:** `tests/test_panel.py` — checagem leve de presença de string/função,
  seguindo o padrão já estabelecido no arquivo.

---

### Task 1: Componente do seletor (CSS + JS) + par da aba Decisão (`d-hand`/`d-board`)

**Files:**
- Modify: `gambitt/static/index.html`
- Test: `tests/test_panel.py`

**Interfaces:**
- Consumes: nenhuma rota nova — só lê/escreve o `value` dos `<input>` já existentes
  (`d-hand`, `d-board`) via DOM.
- Produces: `abrirSeletorCartas(inputId, autoFechaEm)` — função global, `autoFechaEm` é
  um número (fecha sozinho ao atingir essa contagem de cartas no campo) ou `null`
  (nunca fecha sozinho, só por "Pronto"/clique fora). Também produz
  `fecharSeletorCartas()`, `limparSeletorCartas()`, `removerCartaSeletor(carta)`,
  `escolherRankSeletor(rank)`, `escolherNaipeSeletor(naipe)`,
  `renderizarSeletorCartas()`, e a constante `PARES_EXCLUSIVIDADE`. A Task 2 chama
  `abrirSeletorCartas` com `inputId` diferente (`mao`/`board`) — nenhuma mudança nessas
  funções é esperada lá.

- [ ] **Step 1: Escrever o teste de regressão (falhando)**

Adicionar em `tests/test_panel.py`, depois de
`test_decision_tab_exists_and_calls_the_new_hu_route`:

```python
def test_card_picker_component_exists_and_wires_the_decisao_pair():
    """O componente precisa existir e estar ligado aos dois campos da aba
    Decisão (par d-hand/d-board) — sem isso o botão apareceria e não faria
    nada."""
    html = (Path(__file__).resolve().parent.parent
            / "gambitt" / "static" / "index.html").read_text()
    assert "function abrirSeletorCartas" in html
    assert "function escolherRankSeletor" in html
    assert "function escolherNaipeSeletor" in html
    assert "PARES_EXCLUSIVIDADE" in html
    assert 'id="carta-popup-fundo"' in html
    assert "abrirSeletorCartas('d-hand', 2)" in html
    assert "abrirSeletorCartas('d-board', null)" in html
```

- [ ] **Step 2: Rodar e confirmar que falha**

Run: `python3 -m pytest tests/test_panel.py -k card_picker -v`
Expected: FAIL — nenhuma das strings existe ainda no arquivo.

- [ ] **Step 3: Adicionar o CSS do popup e do botão de gatilho**

Em `gambitt/static/index.html`, dentro do `<style>`, logo depois da regra `.rodape`
(por volta da linha 67), adicionar:

```css
  .btn-carta { width: auto; padding: 7px 10px; margin-top: 0; background: transparent;
               border-color: var(--linha); color: var(--fraco); font-weight: 400;
               flex-shrink: 0; }
  .carta-popup-fundo { display: none; position: fixed; inset: 0;
                        background: rgba(0,0,0,.55); z-index: 50;
                        align-items: center; justify-content: center; }
  .carta-popup-fundo.on { display: flex; }
  .carta-popup-caixa { background: var(--card); border: 1px solid var(--linha);
                        border-radius: 10px; padding: 14px; width: min(360px, 92vw); }
  .carta-popup-chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 4px 0 10px;
                        min-height: 24px; }
  .carta-popup-chips span { background: #2a2f3a; border-radius: 5px; padding: 3px 8px;
                             font-size: 12px; cursor: pointer; }
  .carta-popup-ranks, .carta-popup-naipes { display: grid; grid-template-columns: repeat(13, 1fr);
                                              gap: 3px; margin-top: 4px; }
  .carta-popup-naipes { grid-template-columns: repeat(4, 1fr); }
  .carta-popup-ranks div, .carta-popup-naipes div {
    aspect-ratio: 1; display: flex; align-items: center; justify-content: center;
    font-size: 12px; background: #0e1015; border-radius: 3px; cursor: pointer; }
  .carta-popup-ranks div.on { background: var(--sel); color: #fff; }
  .carta-popup-naipes div.off { opacity: .25; cursor: not-allowed; }
```

- [ ] **Step 4: Adicionar o markup do popup (um só, reaproveitado)**

Em `gambitt/static/index.html`, logo depois de `</main>` fechar (por volta da linha
200, antes do `<p class="rodape">`), adicionar:

```html
<div class="carta-popup-fundo" id="carta-popup-fundo" onclick="fecharSeletorCartas()">
  <div class="carta-popup-caixa" onclick="event.stopPropagation()">
    <label>Cartas escolhidas</label>
    <div class="carta-popup-chips" id="carta-popup-chips"></div>
    <label>Rank</label>
    <div class="carta-popup-ranks" id="carta-popup-ranks"></div>
    <label>Naipe</label>
    <div class="carta-popup-naipes" id="carta-popup-naipes"></div>
    <div class="par" style="margin-top:12px">
      <button class="sec" type="button" onclick="limparSeletorCartas()">Limpar</button>
      <button id="carta-popup-pronto" type="button" onclick="fecharSeletorCartas()">Pronto</button>
    </div>
  </div>
</div>
```

- [ ] **Step 5: Adicionar as funções JS do componente**

Em `gambitt/static/index.html`, dentro do `<script>`, logo antes da linha final
`montarGrade(); infoRange(); atualizarDrillStats(); atualizarFormDecisao();`, adicionar:

```javascript
const PARES_EXCLUSIVIDADE = {"d-hand": "d-board", "d-board": "d-hand",
                              "mao": "board", "board": "mao"};
const SUIT_COR = {h: "var(--nao)", d: "var(--nao)", s: "var(--fraco)", c: "var(--fraco)"};
const SUIT_SIMBOLO = {h: "♥", s: "♠", d: "♦", c: "♣"};
let seletorCartas = null;   // {inputId, autoFechaEm, rank} ou null quando fechado

function _cartasDoCampo(inputId) {
  // Espelha as duas notações que `_parse_cards` (panel.py) já aceita: espaço-
  // separada ("Ah Kh") ou colada em pares de 2 (ex. "AhKh") — sem isto, quem
  // digita colado à mão vê o popup tratar o campo como um chip só, ilegível,
  // e a exclusividade não reconhece nenhuma carta individual dentro dele.
  const txt = (document.getElementById(inputId).value || "").trim();
  if (!txt) return [];
  if (txt.includes(" ")) return txt.split(/\s+/).filter(Boolean);
  const out = [];
  for (let i = 0; i < txt.length; i += 2) out.push(txt.slice(i, i + 2));
  return out;
}
function _cartasEmUso(inputId) {
  const par = PARES_EXCLUSIVIDADE[inputId];
  return new Set([..._cartasDoCampo(inputId), ..._cartasDoCampo(par)]);
}

function abrirSeletorCartas(inputId, autoFechaEm) {
  seletorCartas = {inputId, autoFechaEm, rank: null};
  document.getElementById("carta-popup-fundo").className = "carta-popup-fundo on";
  renderizarSeletorCartas();
}

function fecharSeletorCartas() {
  seletorCartas = null;
  document.getElementById("carta-popup-fundo").className = "carta-popup-fundo";
}

function limparSeletorCartas() {
  if (!seletorCartas) return;
  const campo = document.getElementById(seletorCartas.inputId);
  campo.value = "";
  campo.dispatchEvent(new Event("input"));
  seletorCartas.rank = null;
  renderizarSeletorCartas();
}

function removerCartaSeletor(carta) {
  if (!seletorCartas) return;
  const campo = document.getElementById(seletorCartas.inputId);
  campo.value = _cartasDoCampo(seletorCartas.inputId).filter(c => c !== carta).join(" ");
  campo.dispatchEvent(new Event("input"));
  seletorCartas.rank = null;
  renderizarSeletorCartas();
}

function escolherRankSeletor(rank) {
  if (!seletorCartas) return;
  seletorCartas.rank = rank;
  renderizarSeletorCartas();
}

function escolherNaipeSeletor(naipe) {
  if (!seletorCartas || !seletorCartas.rank) return;
  const carta = seletorCartas.rank + naipe;
  if (_cartasEmUso(seletorCartas.inputId).has(carta)) return;   // segurança extra
  const campo = document.getElementById(seletorCartas.inputId);
  campo.value = [..._cartasDoCampo(seletorCartas.inputId), carta].join(" ");
  campo.dispatchEvent(new Event("input"));
  seletorCartas.rank = null;

  const auto = seletorCartas.autoFechaEm;
  if (typeof auto === "number" && _cartasDoCampo(seletorCartas.inputId).length >= auto) {
    fecharSeletorCartas();
    return;
  }
  renderizarSeletorCartas();
}

function renderizarSeletorCartas() {
  if (!seletorCartas) return;
  const {inputId, rank} = seletorCartas;
  const emUso = _cartasEmUso(inputId);
  const RANKS = "AKQJT98765432".split("");
  const NAIPES = ["h", "s", "d", "c"];

  const chips = _cartasDoCampo(inputId).map(c =>
    `<span onclick="removerCartaSeletor('${c}')">${c} ✕</span>`).join("")
    || `<span style="color:var(--fraco);cursor:default">nenhuma carta ainda</span>`;

  const ranks = RANKS.map(r =>
    `<div class="${r === rank ? 'on' : ''}" onclick="escolherRankSeletor('${r}')">${r}</div>`).join("");

  const naipes = NAIPES.map(n => {
    const desabilitado = !rank || emUso.has(rank + n);
    return `<div class="${desabilitado ? 'off' : ''}" style="color:${SUIT_COR[n]}"
                 ${desabilitado ? '' : `onclick="escolherNaipeSeletor('${n}')"`}
            >${SUIT_SIMBOLO[n]}</div>`;
  }).join("");

  document.getElementById("carta-popup-chips").innerHTML = chips;
  document.getElementById("carta-popup-ranks").innerHTML = ranks;
  document.getElementById("carta-popup-naipes").innerHTML = naipes;
  document.getElementById("carta-popup-pronto").style.display =
    typeof seletorCartas.autoFechaEm === "number" ? "none" : "";
}
```

Nota pro implementador: `campo.dispatchEvent(new Event("input"))` depois de cada
mudança de valor é deliberado — é o que faz o campo se comportar, pros ouvintes já
existentes (ex. o listener de `d-board` que mostra/esconde os campos de pote/aposta),
exatamente como se o operador tivesse digitado. Sem isso, escolher o board pelo
seletor não revelaria os campos de pote/aposta.

- [ ] **Step 6: Ligar o botão de gatilho em `d-hand` e `d-board`**

Em `gambitt/static/index.html`, o campo `d-hand` (por volta da linha 88):

```html
        <div><label>Sua mão</label><input id="d-hand" value="55"></div>
```

vira:

```html
        <div><label>Sua mão</label>
          <div style="display:flex;gap:6px">
            <input id="d-hand" value="55" style="flex:1">
            <button type="button" class="btn-carta" id="d-hand-carta-btn"
                    style="display:none" onclick="abrirSeletorCartas('d-hand', 2)"
                    title="Escolher cartas">♠</button>
          </div>
        </div>
```

(O botão nasce escondido — só faz sentido depois que há board, porque antes disso o
campo é classe de mão tipo `"55"`, não cartas específicas. A Step 7 liga a
visibilidade dele.)

O campo `d-board` (por volta da linha 123-124):

```html
      <label style="margin-top:14px">Board (vazio = decisão preflop)</label>
      <input id="d-board" value="" placeholder="ex.: Qh 7h 2c">
```

vira:

```html
      <label style="margin-top:14px">Board (vazio = decisão preflop)</label>
      <div style="display:flex;gap:6px">
        <input id="d-board" value="" placeholder="ex.: Qh 7h 2c" style="flex:1">
        <button type="button" class="btn-carta" onclick="abrirSeletorCartas('d-board', null)"
                title="Escolher cartas">♠</button>
      </div>
```

- [ ] **Step 7: Ligar a visibilidade do botão de `d-hand` à presença de board**

Em `gambitt/static/index.html`, o listener atual (por volta da linha 440-443):

```javascript
document.getElementById("d-board").addEventListener("input", () => {
  const tem = document.getElementById("d-board").value.trim().length > 0;
  document.getElementById("d-postflop").style.display = tem ? "" : "none";
});
```

vira uma função nomeada, chamada tanto no `input` quanto na inicialização (isso também
corrige, de graça, um bug já conhecido: o listener só disparava em `input`, então
restaurar o formulário via voltar/avançar do navegador com o board já preenchido
deixava os campos de pote/aposta escondidos mesmo com board presente):

```javascript
function atualizarVisibilidadeBoardDecisao() {
  const tem = document.getElementById("d-board").value.trim().length > 0;
  document.getElementById("d-postflop").style.display = tem ? "" : "none";
  document.getElementById("d-hand-carta-btn").style.display = tem ? "" : "none";
}
document.getElementById("d-board").addEventListener("input", atualizarVisibilidadeBoardDecisao);
```

E a linha final do `<script>` (por volta da linha 525):

```javascript
montarGrade(); infoRange(); atualizarDrillStats(); atualizarFormDecisao();
```

vira:

```javascript
montarGrade(); infoRange(); atualizarDrillStats(); atualizarFormDecisao();
atualizarVisibilidadeBoardDecisao();
```

- [ ] **Step 8: Rodar o teste de regressão e confirmar que passa**

Run: `python3 -m pytest tests/test_panel.py -k card_picker -v`
Expected: PASS

- [ ] **Step 9: Rodar a suíte inteira sem `slow`**

Run: `python3 -m pytest tests/ -m "not slow" -v`
Expected: PASS — sem regressão em nenhum teste pré-existente (a suíte não testa
comportamento de JS/DOM, só a presença das strings novas e o resto do arquivo Python
inalterado).

- [ ] **Step 10: Verificação manual no navegador (par da aba Decisão)**

Subir o painel (`python3 -m gambitt.panel`) e em `http://127.0.0.1:8000`, na aba
"Decisão":

1. Com o campo Board vazio, confirme que **não** aparece botão de carta ao lado de
   "Sua mão" (só faz sentido quando o ramo é postflop).
2. Digite `Qh 7h 2c` no campo Board (ou use o botão ♠ ao lado dele: clique, escolha
   rank Q → naipe h, depois rank 7 → naipe h, depois rank 2 → naipe c, clique
   "Pronto"). Confirme que o botão de carta ao lado de "Sua mão" aparece.
3. Clique o botão ♠ ao lado de "Sua mão": escolha rank A → naipe h. Confirme que o
   popup fecha sozinho só depois da 2ª carta — escolha rank K → naipe h e confirme que
   fecha automaticamente, e que o campo mostra `Ah Kh`.
4. Reabra o seletor da mão: confirme que os dois chips (`Ah`, `Kh`) já aparecem, e que
   as duas cartas do board (`Qh`, `7h`, `2c`) — se você tiver usado `h` em alguma —
   **não** aparecem desabilitadas aqui (mão e board só ficam mutuamente exclusivos
   entre si, o que já é o caso: `Qh`/`7h`/`2c` não colidem com `Ah`/`Kh`). Pra ver a
   exclusividade de verdade: tente escolher `Qh` na mão — o naipe `h` do rank `Q` deve
   aparecer desabilitado, porque `Qh` já está no board.
5. Clique num chip (ex. `Ah`) dentro do popup da mão — confirme que a carta some do
   campo.
6. Clique "Limpar" no popup do board — confirme que o campo Board zera, e que o botão
   de carta da mão volta a ficar escondido (voltamos ao ramo preflop).
7. Digite manualmente `QhJhTh` (colado, sem espaço) no campo Board e reabra o seletor —
   confirme que aparecem três chips distintos (`Qh`, `Jh`, `Th`), não um chip ilegível
   com o texto inteiro.

- [ ] **Step 11: Commit**

```bash
cd ~/gambitt
git add gambitt/static/index.html tests/test_panel.py
git commit -m "feat(panel): seletor visual de cartas (rank->naipe) — par da aba Decisão"
```

---

### Task 2: Reaproveitar o componente na aba Postflop antiga (`mao`/`board`)

**Files:**
- Modify: `gambitt/static/index.html`
- Test: `tests/test_panel.py`

**Interfaces:**
- Consumes: `abrirSeletorCartas`, `PARES_EXCLUSIVIDADE` e todo o resto do componente da
  Task 1 — **sem nenhuma mudança nelas**. Esta task só adiciona dois botões de gatilho
  novos, chamando a função já pronta com `inputId` diferente.
- Produces: nenhuma interface nova para outras tasks (é a última).

- [ ] **Step 1: Escrever o teste de regressão (falhando)**

Adicionar em `tests/test_panel.py`, depois de
`test_card_picker_component_exists_and_wires_the_decisao_pair`:

```python
def test_card_picker_reused_on_the_old_postflop_tab_not_duplicated():
    """Prova que mao/board reaproveitam o MESMO componente da Task 1, em vez
    de colar o popup inteiro de novo — só um `function abrirSeletorCartas`
    no arquivo, chamado nos quatro campos."""
    html = (Path(__file__).resolve().parent.parent
            / "gambitt" / "static" / "index.html").read_text()
    assert html.count("function abrirSeletorCartas") == 1
    assert html.count('id="carta-popup-fundo"') == 1
    assert "abrirSeletorCartas('mao', 2)" in html
    assert "abrirSeletorCartas('board', null)" in html
```

- [ ] **Step 2: Rodar e confirmar que falha**

Run: `python3 -m pytest tests/test_panel.py -k card_picker -v`
Expected: FAIL no novo teste — `abrirSeletorCartas('mao', 2)` ainda não existe no
arquivo (as duas primeiras asserções já passam, herdadas da Task 1).

- [ ] **Step 3: Ligar o botão de gatilho em `mao` e `board` (aba Postflop antiga)**

Em `gambitt/static/index.html`, dentro de `f-pos`, o campo `mao` (por volta da linha
162):

```html
        <div><label>Sua mão</label><input id="mao" value="Ah Kh"></div>
```

vira:

```html
        <div><label>Sua mão</label>
          <div style="display:flex;gap:6px">
            <input id="mao" value="Ah Kh" style="flex:1">
            <button type="button" class="btn-carta" onclick="abrirSeletorCartas('mao', 2)"
                    title="Escolher cartas">♠</button>
          </div>
        </div>
```

O campo `board` da mesma aba (por volta da linha 163):

```html
        <div><label>Board</label><input id="board" value="Qh 7h 2c"></div>
```

vira:

```html
        <div><label>Board</label>
          <div style="display:flex;gap:6px">
            <input id="board" value="Qh 7h 2c" style="flex:1">
            <button type="button" class="btn-carta" onclick="abrirSeletorCartas('board', null)"
                    title="Escolher cartas">♠</button>
          </div>
        </div>
```

Este campo `board`, ao contrário do `d-hand`, não tem ambiguidade de gramática — o
botão fica sempre visível, sem toggle nenhum.

- [ ] **Step 4: Rodar o teste de regressão e confirmar que passa**

Run: `python3 -m pytest tests/test_panel.py -k card_picker -v`
Expected: PASS (3 testes: o da Task 1 + os dois novos)

- [ ] **Step 5: Rodar a suíte inteira sem `slow`**

Run: `python3 -m pytest tests/ -m "not slow" -v`
Expected: PASS — sem regressão.

- [ ] **Step 6: Verificação manual no navegador (cobertura completa dos 4 pontos)**

Com o painel ainda no ar, na aba "Postflop" (a antiga):

1. Clique o botão ♠ ao lado de "Sua mão": escolha 2 cartas, confirme fechamento
   automático — igual ao comportamento já verificado na aba Decisão.
2. Clique o botão ♠ ao lado de "Board": escolha 3 cartas, clique "Pronto".
3. Tente escolher no seletor da mão uma carta já usada no board desta MESMA aba —
   confirme que aparece desabilitada.
4. Troque pra aba "Decisão" e confirme que uma carta usada na mão/board de lá **não**
   aparece desabilitada aqui na aba Postflop antiga (os dois pares são independentes —
   ver Global Constraints).
5. Digite manualmente no campo Board da aba Postflop antiga (sem usar o seletor) e
   confirme que a digitação direta continua funcionando normalmente, sem interferência
   do componente novo.
6. Clique "Calcular equity exata" com mão e board preenchidos pelo seletor, e confirme
   que a consulta funciona normalmente (a notação escrita pelo seletor é aceita pelo
   backend sem erro).

- [ ] **Step 7: Commit**

```bash
cd ~/gambitt
git add gambitt/static/index.html tests/test_panel.py
git commit -m "feat(panel): seletor de cartas reaproveitado na aba Postflop antiga"
```

---

## Self-Review

**Cobertura da spec:** §2 (quatro pontos de uso, botão de atalho, popup por cima sem
deslocar o formulário) → Tasks 1-2; §3 (abrir/fechar/editar/exclusividade) → funções
JS da Task 1 (`abrirSeletorCartas`/`escolherNaipeSeletor`/`_cartasEmUso`), exercitadas
manualmente nas duas tasks; §4 (reuso, uma função só) → provado explicitamente pelo
teste `test_card_picker_reused_on_the_old_postflop_tab_not_duplicated` (Task 2); §5
(testes automatizados + roteiro manual) → presente nas duas tasks; §6 (notação) →
`SUIT_SIMBOLO`/naipes `h,s,d,c` mapeiam pra exatamente os caracteres de
`cards.SUITS = "cdhs"`, sem tradução.

**Placeholders:** nenhum "TBD"/"implementar depois" — todo step tem código completo.

**Consistência de tipos:** `abrirSeletorCartas(inputId, autoFechaEm)` é chamada com os
mesmos dois parâmetros nos quatro pontos de uso (Task 1: `('d-hand', 2)`,
`('d-board', null)`; Task 2: `('mao', 2)`, `('board', null)`) — `2` sempre pra campos
de mão (fecha sozinho), `null` sempre pra campos de board (só fecha por ação
explícita). `PARES_EXCLUSIVIDADE` (definida na Task 1) já contém as quatro chaves
necessárias pras duas tasks desde o início — a Task 2 não precisa editá-la.
