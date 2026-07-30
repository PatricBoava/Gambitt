# Gambitt — Painel unificado: fluxo único de decisão

**Data:** 2026-07-30
**Status:** aprovado para planejamento
**Depende de:** painel web (`2026-07-26-gambitt-painel-web.md`) e modo drill
(`2026-07-27-gambitt-modo-drill.md`) — os dois já entregues e testados.
**Specs anteriores:** `2026-07-24-gambitt-design.md`, `2026-07-25-gambitt-3handed-design.md`,
`2026-07-26-gambitt-painel-web.md`, `2026-07-27-gambitt-modo-drill.md`

---

## 1. Problema

O painel atual expõe preflop (3-handed), postflop e o editor de range 13×13 como
conceitos separados, com jargão de procedência ("equilíbrio resolvido" / "enumeração
exata" / "convenção") que exige entender a arquitetura interna do motor pra navegar. O
operador quer um fluxo único: informar mão, board (se já saiu), posição, stacks e — se
já há aposta na mesa — pote e valor a pagar; receber a equity e uma recomendação direta
de ir ou não.

Isso é, em grande parte, **composição** de handlers que já existem e já estão
testados — não um motor novo. A exceção real: **heads-up nunca foi exposto pelo
painel**, só pela CLI (`gambitt.cli spot`). O painel hoje só liga preflop a 3-handed
(`spot3`/`nash3`, via `handle_preflop`).

## 2. Restrição de uso — inalterada e reafirmada

Vale integralmente a §2 do spec do painel web (`2026-07-26`). O painel é **ferramenta
de revisão e drill**, entrada 100% manual, sem captura de tela, hook de janela, OCR ou
integração com cliente de poker. Não é desenhado para consulta durante uma mão em
andamento — assistência em tempo real viola os termos da PokerStars. Esta entrega não
adiciona superfície nenhuma que aproxime o painel de RTA; é rearranjo de fluxo sobre a
mesma entrada manual.

## 3. Escopo

**Dentro:**

- **Nova tela padrão** do painel: um formulário único que roteia, pela presença do
  board, para o ramo preflop ou o ramo postflop. Dentro do ramo preflop, o número de
  jogadores informado (2 ou 3) decide entre heads-up e 3-handed.
- **Backend, heads-up (peça nova):**
  - `spotcache.encode_solution_hu` / `decode_solution_hu` — espelham
    `encode_solution3`/`decode_solution3`, mas para `nash.Solution` (campos `shove`,
    `call`, sem `sample_error`/`limited_by_sampling` — heads-up não usa Monte Carlo).
    Reaproveitam integralmente `cache_key`/`load`/`save`/`round_stacks`/`lookup`, que já
    são genéricos.
  - `spotcache.precompute_hu(stack_grid, payouts, blinds, ...)` — espelha `precompute`,
    trocando `product(..., repeat=3)`/`ThreeSpot`/`solve_pushfold_3` por
    `product(..., repeat=2)`/`HuSpot`/`solve_pushfold_hu`.
  - CLI de pré-cômputo (`spotcache._main`) ganha um jeito de pré-computar heads-up —
    reaproveitando o grosso do parsing já existente, sem duplicar a validação de
    argumentos.
  - `panel.handle_preflop_hu(body)` — espelha `handle_preflop`, mas para dois stacks
    (`sb`/`bb`) e as decisões de `nash.Solution` (`sb_shove`, `bb_call`), registrado na
    rota nova `/api/preflop_hu`.
- **Frontend orquestra rotas já existentes** — nenhuma rota nova além de
  `/api/preflop_hu`:
  - Ramo preflop 3-handed: chama `/api/preflop` como já é chamado hoje.
  - Ramo postflop: chama `/api/seed` (posição do vilão + stack) pra obter
    `range_weights`, repassa esse vetor pra `/api/postflop` junto com
    `hand`/`board`/`to_call`/`pot_before_call`. `_parse_range` já aceita
    `range_weights` — zero mudança em `handle_postflop`.
- Modo drill continua como aba separada, sem nenhuma alteração de comportamento.

**Fora:**

- Qualquer decisão preflop que não seja push/fold (pagar um raise sem ir all-in). A
  árvore de push/fold não tem flop — estender isso é o motor de stack médio
  (open/3bet/4bet), deliberadamente fora desta entrega.
- Postflop com mais de um vilão vivo na mão (multiway). `postflop.equity_vs_range`
  calcula herói-contra-um-range; não muda aqui.
- Qualquer mudança de comportamento nos handlers/motores já testados
  (`handle_preflop`, `handle_postflop`, `handle_seed`, `postflop`, `potodds`,
  `ranges_seed`, `nash3`). O trabalho novo é aditivo — nada existente é
  reescrito.
- Range manual/editor 13×13 não desaparece: continua acessível pra quem quiser
  ajustar à mão, o fluxo novo só passa a oferecer o preenchimento automático como
  caminho padrão.

## 4. Contrato de entrada do formulário único

Correção sobre a apresentação inicial deste design: o motor de equilíbrio precisa do
stack de **todos** os jogadores ativos na mão (é o que já vale para `handle_preflop` e
pra CLI `--sb`/`--bb`/`--btn`), não só do herói — "meu stack" sozinho não determina o
equilíbrio.

Campos sempre presentes:

- `hand` — mão do herói.
- `players` — 2 ou 3.
- `hero_seat` — `sb`/`bb` (2 jogadores) ou `btn`/`sb`/`bb` (3 jogadores).
- stacks de **todos** os assentos ativos, em bb.
- `payouts`/`blinds` — opcionais, com os mesmos defaults já usados hoje
  (`0.5,0.3,0.2` e `0.5,1.0`) quando omitidos.

Campos adicionais só quando `board` tem 3+ cartas:

- `board` — 3 a 5 cartas.
- `villain_seat` — posição de quem o herói está de fato disputando o pote (alimenta
  `/api/seed`).
- `pot_before_call`, `to_call`.

## 5. Fluxo de dados

```
board vazio, players=2  -> POST /api/preflop_hu {sb, bb, seat, hand, payouts?, blinds?}
board vazio, players=3  -> POST /api/preflop     {btn, sb, bb, seat, hand, payouts?, blinds?}   (já existe)

board com 3-5 cartas    -> POST /api/seed        {position: villain_seat, stack}                (já existe)
                            recebe range_weights
                         -> POST /api/postflop    {hand, board, range_weights, to_call?, pot_before_call?}  (já existe)
```

O frontend decide qual sequência disparar só olhando o próprio formulário — não há
handler novo de composição no backend além de `handle_preflop_hu`. Cada resposta
carrega a procedência (`equilíbrio resolvido` / `enumeração exata` + a origem do range,
`convenção`) exatamente como hoje; a tela nova não esconde isso, só não exige que o
operador escolha a aba certa.

## 6. Erros e casos de borda

- Spot heads-up não cacheado: mesma UX que já existe pro 3-handed — `cached: false` com
  mensagem de custo estimado (heads-up converge bem mais rápido que 3-handed, então o
  custo informado deve refletir isso, não reusar o número de ~2min do 3-handed).
- Cartas repetidas/mão ou board inválidos: os `ValueError` já lançados por
  `cards`/`ranges`/`postflop` seguem propagando como erro de formulário via
  `PanelError`, sem mudança.
- `villain_seat` sem faixa de stack coberta por `ranges_seed`: `opening_range` já
  lança `ValueError` nesse caso — mesma propagação.
- Decisão marginal (`potodds.verdict(..., marginal=True)`): a tela precisa exibir isso
  com destaque, não só a ação — é o mesmo campo que `handle_postflop` já devolve hoje.

## 7. Testes

- `spotcache`: `encode_solution_hu`/`decode_solution_hu` fazem round-trip (espelha o
  teste equivalente de `solution3`); `precompute_hu` grava e pula corretamente, no
  padrão dos testes existentes de `precompute`.
- `panel`: `handle_preflop_hu` testado no padrão de `handle_preflop` — cache hit exato,
  cache hit arredondado, cache miss, mão/seat inválidos.
- Motores reaproveitados (`nash`, `postflop`, `potodds`, `ranges_seed`,
  `handle_postflop`, `handle_preflop`, `handle_seed`) **não são retestados** — já têm
  cobertura e este trabalho não muda seu comportamento.
- Frontend: teste manual guiado (não há suíte de UI no projeto hoje) cobrindo os
  quatro caminhos do fluxo de dados da §5 — critério de aceite explícito no plano de
  implementação, não uma suíte automatizada nova.
