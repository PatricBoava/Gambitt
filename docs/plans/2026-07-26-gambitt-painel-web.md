# Gambitt — Painel web: Plano de Implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Painel local no navegador que responde spots preflop de push/fold pelo equilíbrio já resolvido, e dá odds postflop exatas por street a partir de um range informado pelo operador.

**Architecture:** Cinco camadas sobre o motor existente — `postflop` (equity exata com board conhecido, enumeração completa) → `potodds` (aritmética de decisão) → `spotcache` (mata o custo de 143s por solve) → `ranges_seed` (cartas convencionais de abertura, rotuladas como convenção) → servidor stdlib + página única. Nenhuma dependência nova: numpy no runtime, stdlib no resto.

**Tech Stack:** Python 3.11+, numpy, pytest. Servidor via `http.server`. Sem framework, sem CDN, sem rede.

## Global Constraints

- Python 3.11+. Runtime: apenas `numpy`. Dev: `pytest`. A página não carrega nada externo.
- **Identificadores em inglês; docstrings, comentários e mensagens de erro em PT-BR**, com acentuação correta. Termos técnicos permanecem em inglês.
- **Nunca** adicionar captura de tela, hook de janela, OCR ou integração com cliente de poker. O painel é de revisão e drill (spec §2).
- Entrada inválida levanta `ValueError` nomeando o campo. Nenhum caminho devolve `nan`.
- Carta: `rank * 4 + suit`, rank `0='2'` … `12='A'`. Classe: `i * 13 + j` descendente, 169 índices.
- **Nenhum número em teste escrito de memória.** Ancorar em `eval7` direto, na matriz 169×169 já verificada, ou em conta feita no próprio teste.
- **Nenhum fixture simétrico** onde a simetria anule a grandeza medida. Lição do review do 3-handed: 206 testes verdes aceitavam inversão de sinal porque tudo usava stacks iguais.
- Todo teste que afirme uma propriedade é validado por **injeção do bug que ele existe para pegar**.

---

### Task 1: `postflop.py` — equity exata com board conhecido

**Files:**
- Create: `gambitt/postflop.py`
- Test: `tests/test_postflop.py`

**Interfaces:**
- Consumes: `cards.parse_card`, `ranges.to_combos`, `evaluator.eval7_batch`.
- Produces: `PostflopEquity` (dataclass: `equity: float`, `combos: int`, `by_next_card: dict[int, float]`, `weight_by_next_card: dict[int, float]`) e `equity_vs_range(hero, board, villain_weights, chunk=200_000) -> PostflopEquity`.

**A armadilha que define esta task.** A distribuição por carta seguinte NÃO é uma média
uniforme sobre as cartas restantes. Um combo do vilão que **contém** a carta X nunca
pode coexistir com X no board, então o range é condicionado ao runout e o peso de cada
carta difere. Medido no protótipo: os pesos variam 18,5% entre a menor e a maior carta,
e a média ingênua das 47 cartas de turn erra a equity do flop em 0,0015 (0,15pp),
enquanto a ponderada reconcilia a 3e-14.

`weight_by_next_card` existe para tornar essa reconciliação verificável. Não é detalhe
de implementação exposto por conveniência — é a única forma de o teste distinguir a
versão certa da ingênua.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_postflop.py`:

```python
from itertools import combinations

import numpy as np
import pytest
from gambitt import cards, equity, postflop, ranges
from gambitt.evaluator import eval7

P = cards.parse_card


def mao(*txt):
    return [P(t) for t in txt]


def test_river_matches_a_direct_showdown():
    """Board completo não tem enumeração: é comparação direta de mãos. É a
    âncora mais forte porque não depende de nada deste módulo."""
    heroi = mao("Ah", "Kh")
    board = mao("Qh", "7h", "2c", "5d", "Js")
    r = ranges.parse_range("22+, A2s+, KTs+, ATo+, KQo")
    got = postflop.equity_vs_range(heroi, board, r)

    usadas = set(heroi) | set(board)
    h = eval7(heroi + board)
    num = den = 0.0
    for combo, w in ranges.to_combos(r):
        if combo[0] in usadas or combo[1] in usadas:
            continue
        v = eval7(list(combo) + board)
        num += w * (1.0 if h > v else 0.5 if h == v else 0.0)
        den += w
    assert abs(got.equity - num / den) < 1e-12
    assert got.by_next_card == {}          # não há próxima carta


def test_next_card_distribution_reconciles_with_the_street_equity():
    """A média das cartas seguintes, PONDERADA pelo peso condicional, tem de
    reproduzir a equity da street exatamente.

    A média uniforme não reproduz: combos que contêm a carta seguinte não podem
    coexistir com ela, então cada carta carrega um peso diferente. Medido: erro
    de 0.0015 na versão ingênua contra 3e-14 na correta.
    """
    heroi = mao("Ah", "Kh")
    board = mao("Qh", "7h", "2c")
    r = ranges.parse_range("22+, A2s+, KTs+, ATo+, KQo")
    got = postflop.equity_vs_range(heroi, board, r)

    peso = sum(got.weight_by_next_card.values())
    ponderada = sum(got.by_next_card[c] * got.weight_by_next_card[c]
                    for c in got.by_next_card) / peso
    assert abs(ponderada - got.equity) < 1e-9

    # e a média INGÊNUA erra o bastante para o teste discriminar
    ingenua = sum(got.by_next_card.values()) / len(got.by_next_card)
    assert abs(ingenua - got.equity) > 1e-4


def test_next_card_weights_differ_between_cards():
    """Se os pesos fossem todos iguais, o teste acima passaria com a versão
    ingênua. Este fixa a razão de existirem."""
    got = postflop.equity_vs_range(
        mao("Ah", "Kh"), mao("Qh", "7h", "2c"),
        ranges.parse_range("22+, A2s+, KTs+, ATo+, KQo"))
    pesos = list(got.weight_by_next_card.values())
    assert max(pesos) / min(pesos) > 1.1


def test_a_card_in_the_villain_range_carries_less_weight():
    """Orientação do peso: uma carta que o vilão frequentemente segura aparece
    MENOS como runout, porque nas mãos em que ele a tem ela não pode vir."""
    heroi = mao("7c", "2d")
    board = mao("Kh", "8s", "3c")
    so_ases = np.zeros(169)
    so_ases[cards.hand_class_index("AA")] = 1.0
    r = so_ases + 0.0
    r[cards.hand_class_index("55")] = 1.0
    got = postflop.equity_vs_range(heroi, board, r)
    ases = [c for c in got.weight_by_next_card if cards.card_rank(c) == 12]
    cincos = [c for c in got.weight_by_next_card if cards.card_rank(c) == 3]
    outros = [c for c in got.weight_by_next_card
              if cards.card_rank(c) not in (12, 3)]
    assert (sum(got.weight_by_next_card[c] for c in ases) / len(ases)
            < sum(got.weight_by_next_card[c] for c in outros) / len(outros))
    assert (sum(got.weight_by_next_card[c] for c in cincos) / len(cincos)
            < sum(got.weight_by_next_card[c] for c in outros) / len(outros))


def test_board_cards_block_the_villain_range():
    """Dois ases no board deixam o vilão com 1 combo de AA, não 6."""
    heroi = mao("Kc", "Kd")
    board = mao("Ah", "As", "7c")
    aa = np.zeros(169)
    aa[cards.hand_class_index("AA")] = 1.0
    got = postflop.equity_vs_range(heroi, board, aa)
    assert got.combos == 1


def test_empty_range_after_blockers_fails_loudly():
    """Três ases no board e range só de AA: nenhum combo sobra. Equity zero
    seria um número plausível e errado — o vilão não pode estar ali."""
    aa = np.zeros(169)
    aa[cards.hand_class_index("AA")] = 1.0
    with pytest.raises(ValueError, match="nenhum combo"):
        postflop.equity_vs_range(mao("Kc", "Kd"), mao("Ah", "As", "Ad"), aa)


def test_rejects_malformed_input():
    r = ranges.parse_range("22+")
    with pytest.raises(ValueError, match="repetida"):
        postflop.equity_vs_range(mao("Ah", "Kh"), mao("Ah", "7c", "2d"), r)
    with pytest.raises(ValueError, match="repetida"):
        postflop.equity_vs_range(mao("Ah", "Ah"), mao("Qs", "7c", "2d"), r)
    with pytest.raises(ValueError):                    # board de 2 cartas
        postflop.equity_vs_range(mao("Ah", "Kh"), mao("Qs", "7c"), r)
    with pytest.raises(ValueError):                    # board de 6
        postflop.equity_vs_range(mao("Ah", "Kh"),
                                 mao("Qs", "7c", "2d", "5h", "9s", "Tc"), r)
    with pytest.raises(ValueError):                    # mão de 1 carta
        postflop.equity_vs_range([P("Ah")], mao("Qs", "7c", "2d"), r)


def test_turn_leaves_only_the_river_to_enumerate():
    heroi = mao("Ah", "Kh")
    board = mao("Qh", "7h", "2c", "5d")
    r = ranges.parse_range("22+, A2s+")
    got = postflop.equity_vs_range(heroi, board, r)
    assert len(got.by_next_card) == 52 - 6           # 46 rivers possíveis
    assert 0.0 < got.equity < 1.0


@pytest.mark.slow
def test_empty_board_reproduces_the_verified_preflop_engine():
    """Degeneração: sem board, a enumeração completa tem de reproduzir a
    equity preflop combo-a-combo, que já foi verificada contra enumeração
    combinatória exata nos marcos 1-2.

    Usa UM combo de vilão para manter a enumeração em um C(48,5); com um range
    inteiro seriam minutos.
    """
    heroi = mao("Ah", "Kh")
    vilao = mao("Qc", "Qd")
    peso = np.zeros(169)
    peso[cards.hand_class_index("QQ")] = 1.0
    got = postflop.equity_vs_range(heroi, [], peso)
    # o range QQ tem 6 combos; restringe ao par exato via bloqueio
    esperado = equity.hand_vs_hand(heroi, vilao)
    assert abs(got.equity - esperado) < 0.01
```

Se o último teste divergir além de 0.01, **pare**: o range QQ tem seis combos e o
`hand_vs_hand` só um, então a diferença esperada é o efeito de naipe entre eles. Ajuste
o teste para comparar contra `equity.hand_vs_range(heroi, peso)`, que é a comparação
correta, em vez de relaxar a tolerância.

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_postflop.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'gambitt.postflop'`

- [ ] **Step 3: Implementar `gambitt/postflop.py`**

Requisitos que a implementação precisa cumprir, além de passar os testes:

1. **Uma passada só.** A enumeração do flop já percorre todo par (turn, river);
   agrupar por carta de turn no mesmo passo é de graça. Calcular a distribuição depois,
   carta a carta, custa 20× (medido: 10,5s contra 0,46s).
2. **Peso condicional por carta**, acumulado junto do numerador — sem ele a
   reconciliação da §5 do spec não fecha.
3. **Chunking** do array de runouts (`chunk`), porque `C(48,5)` são 1,7M linhas × 7
   cartas e o pico de memória não pode crescer com o tamanho do range.
4. **Validação antes de qualquer cálculo:** cartas repetidas entre mão e board,
   tamanho de mão (2) e de board (0, 3, 4 ou 5), range vazio após bloqueadores.

- [ ] **Step 4: Rodar, confirmar que passam, e INJETAR OS BUGS**

Run: `python3 -m pytest tests/test_postflop.py -v -m "not slow"`

Injetar e confirmar que ao menos um teste falha em cada caso:
- peso uniforme por carta em vez de condicional
- empate contado como vitória (`h >= v`)
- bloqueadores do board não removidos do range do vilão
- herói e vilão trocados na comparação

- [ ] **Step 5: Commit**

---

### Task 2: `potodds.py` — a aritmética da decisão

**Files:**
- Create: `gambitt/potodds.py`
- Test: `tests/test_potodds.py`

**Interfaces:**
- `required_equity(to_call, pot_before_call) -> float`
- `call_ev(equity, to_call, pot_before_call) -> float`
- `verdict(equity, to_call, pot_before_call) -> Decision` (dataclass: `action`, `required`, `edge`)

**Convenção, fixada aqui porque é onde se erra.** `pot_before_call` é o pote **já
incluindo a aposta do vilão**; `to_call` é o que o herói precisa pôr. Se ele vence,
leva `pot_before_call` de lucro (recupera o próprio call); se perde, perde `to_call`.

    required_equity = to_call / (pot_before_call + to_call)
    call_ev         = equity * pot_before_call - (1 - equity) * to_call

Exemplo conferido à mão: pote 12, vilão aposta 6 → `pot_before_call = 18`,
`to_call = 6`. Required = 6/24 = 25%. Com equity 0,6381 o EV do call é
`0.6381*18 - 0.3619*6 = +9.31bb`.

**Um mockup anterior deste projeto anunciou +4.6bb para esse mesmo caso e estava
errado por um fator de dois.** Era número escrito de memória — o motivo de a Global
Constraint proibir isso. Todo teste desta task calcula o esperado na própria asserção.

- [ ] **Step 1: Escrever os testes que falham**

```python
import pytest
from gambitt import potodds


def test_required_equity_is_the_share_of_the_final_pot():
    assert abs(potodds.required_equity(6, 18) - 6 / 24) < 1e-12
    assert abs(potodds.required_equity(10, 10) - 0.5) < 1e-12
    assert abs(potodds.required_equity(1, 99) - 0.01) < 1e-12


def test_call_ev_is_zero_exactly_at_the_required_equity():
    """A fronteira é onde as duas fórmulas têm de concordar. Se `required` e
    `call_ev` divergirem na convenção de pote, isto acusa."""
    for to_call, pot in ((6, 18), (10, 10), (1, 99), (33, 67)):
        req = potodds.required_equity(to_call, pot)
        assert abs(potodds.call_ev(req, to_call, pot)) < 1e-9


def test_call_ev_matches_a_hand_computed_case():
    got = potodds.call_ev(0.638119, 6, 18)
    assert abs(got - (0.638119 * 18 - 0.361881 * 6)) < 1e-9
    assert got > 9.0            # e não ~4.6, que é o erro de fator dois


def test_verdict_flips_on_both_sides_of_the_boundary():
    req = potodds.required_equity(6, 18)
    assert potodds.verdict(req + 0.01, 6, 18).action == "CALL"
    assert potodds.verdict(req - 0.01, 6, 18).action == "FOLD"


def test_rejects_invalid_amounts():
    for bad in ((0, 18), (-1, 18), (6, -1), (float("nan"), 18), (6, float("inf"))):
        with pytest.raises(ValueError):
            potodds.required_equity(*bad)
    with pytest.raises(ValueError):
        potodds.call_ev(1.5, 6, 18)          # equity fora de [0, 1]
```

- [ ] **Step 2–5:** falhar, implementar, passar, injetar (trocar `pot_before_call` por
  `pot_before_call + to_call` na fórmula do EV — o erro clássico — e confirmar que o
  teste de fronteira acusa), commit.

---

### Task 3: `spotcache.py` — o cache que torna o painel viável

**Files:**
- Create: `gambitt/spotcache.py`
- Test: `tests/test_spotcache.py`

**Interfaces:**
- `cache_key(players, stacks, payouts, blinds) -> str`
- `load(key) -> dict | None`, `save(key, payload)`
- `lookup(spot, *, resolve=False) -> tuple[Solution, str]` — devolve a solução e a
  **procedência** (`"cache"` / `"resolvido agora"`).

Store em `~/.gambitt/cache/` (env `GAMBITT_CACHE_DIR`). **Nunca dentro do repo** —
mesma política de `finding_state` no Stiglitz: dado de execução não se versiona.

**Três coisas que o cache tem de acertar:**

1. **Versão do motor na chave.** Mudança no solver invalida spots gravados; servir
   número velho é pior que recomputar.
2. **Arredondamento visível.** Se o operador pede 12,3bb e o cache responde o spot de
   12bb, a resposta diz isso. Aproximação silenciosa é o modo de falha deste módulo.
3. **Miss não resolve em silêncio.** Devolve `None` ou resolve com o custo declarado,
   nunca 143s de espera sem aviso.

- [ ] **Step 1: Testes** — chave estável sob reordenação irrelevante mas **diferente**
  para stacks diferentes (o teste que pega chave colidente); round-trip de save/load;
  chave muda com a versão do motor; miss devolve `None`; arredondamento reportado.
- [ ] **Steps 2–5:** falhar, implementar, passar, injetar (chave que ignora um dos
  stacks — deve fazer dois spots distintos colidirem), commit.

---

### Task 4: `ranges_seed.py` — cartas convencionais, rotuladas

**Files:**
- Create: `gambitt/ranges_seed.py`
- Test: `tests/test_ranges_seed.py`

**Interfaces:**
- `opening_range(position, stack_bb) -> tuple[np.ndarray, str]` — o range e a
  **origem** como texto.

Tabela estática por posição (BTN/SB/BB em 3-handed). A origem devolvida diz
`"convenção de mercado, não equilíbrio"` e a interface exibe isso junto do range.

**Por que existe (spec §3/§6):** a árvore de push/fold não tem flop, então nenhum
range do solver se aplica ao postflop. Sem uma tabela declaradamente convencional, o
operador partiria de um range do solver que não vale para a situação — número exato
sobre premissa inaplicável.

- [ ] Testes: ranges são monotônicos em stack (mais curto abre mais largo);
  toda entrada é um vetor de 169 válido em [0,1]; a origem NUNCA diz "equilíbrio".
- [ ] Injetar: trocar dois ranges de posição — o teste de monotonicidade deve acusar.

---

### Task 5: servidor e página

**Files:**
- Create: `gambitt/panel.py` (servidor + handlers JSON)
- Create: `gambitt/static/index.html` (página única, CSS e JS inline)
- Test: `tests/test_panel.py`

**Interfaces:**
- `python3 -m gambitt.panel [--port 8000]` sobe o servidor local.
- Endpoints JSON: `POST /api/preflop`, `POST /api/postflop`, `GET /api/seed`.

**Requisitos de apresentação, que são requisitos de correção disfarçados:**

- Toda equity postflop aparece com **o range que a produziu** e a contagem de combos.
  Número sem premissa ao lado é afirmação sem premissa.
- Toda resposta carrega sua **fonte**: `equilíbrio resolvido` / `enumeração exata` /
  `convenção`. As três têm confiabilidades diferentes e o operador precisa distinguir.
- A distribuição por carta seguinte é exibida como distribuição, **não** como
  contagem de outs (spec §5).
- Erro de amostragem do preflop e procedência do cache aparecem sempre.

- [ ] Testes: os handlers são funções puras testáveis sem subir socket; carta repetida
  devolve 400 com o campo nomeado; resposta de postflop sempre inclui range e combos;
  nenhuma resposta contém `NaN`.
- [ ] Injetar: remover o range da resposta — o teste deve acusar.
- [ ] Verificação manual: subir o servidor, rodar um spot preflop e um postflop.

---

## O que este plano entrega

Painel local que responde push/fold preflop pelo equilíbrio (via cache) e odds
postflop exatas por street, sempre exibindo a premissa junto do número.

## O que fica para depois

Recomendação de sizing postflop (exige CFR), postflop multiway, árvore preflop de
stack médio, modo drill com pontuação.
