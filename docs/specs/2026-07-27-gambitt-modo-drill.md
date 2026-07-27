# Gambitt — Modo drill: sorteio, decisão e pontuação contra o equilíbrio

**Data:** 2026-07-27
**Status:** aprovado para planejamento
**Depende de:** motor 3-handed (`nash3`/`spot3`), painel web (`panel.py`, `spotcache.py`,
`static/index.html`)
**Specs anteriores:** `2026-07-24-gambitt-design.md`, `2026-07-25-gambitt-3handed-design.md`,
`2026-07-26-gambitt-painel-web.md`

---

## 1. Problema

O painel responde "qual a decisão certa nesta mão" quando o operador a digita. O modo
drill inverte a direção: o painel sorteia a mão, o operador decide sem ver a resposta,
e só depois vê o quanto acertou. É a diferença entre consultar uma tabela e ser
cobrado por ela — repetição é o que fixa o equilíbrio na cabeça de quem joga, não a
leitura isolada de um número.

## 2. Restrição de uso — inalterada e reafirmada

Vale integralmente a §2 dos specs anteriores. O drill é **ferramenta de estudo fora da
mesa**: nenhuma entrada vem de captura de tela, hook de janela ou integração com
cliente de poker, e nenhuma issue deste escopo deve reintroduzir latência-de-mesa como
requisito. O drill não observa jogo ao vivo — ele sorteia spots já pré-computados.

## 3. Escopo

**Dentro:**

- Sorteio de um spot preflop 3-handed dentre os já presentes no cache (`spotcache`).
- Sorteio do assento, da situação daquele assento e da mão (169 classes, peso uniforme).
- Interface esconde a resposta até o operador escolher uma ação; ao decidir, revela o
  equilíbrio e pontua.
- Estatística de sessão: número de mãos, score médio, histórico curto das últimas
  tentativas.

**Fora:**

- **Drill postflop.** A árvore de push/fold não tem flop (§3 do spec do painel); não há
  equilíbrio postflop para pontuar contra, só um veredito de pot odds correto/incorreto
  por limiar — sem mistura, sem o que este modo acrescentaria.
- **Pontuação por EV$.** Rejeitada nesta rodada em favor da pontuação por frequência
  (§5) — ver a decisão registrada ali.
- **Persistência de sessão entre recargas de página.** Estado vive em memória do
  JavaScript; recarregar a página zera as estatísticas. Sem conta, sem localStorage,
  sem servidor guardando histórico.
- **Filtro por faixa de stack ou assento específico.** O sorteio é uniforme sobre tudo
  que está no cache; escolher um subconjunto fica para quando houver pedido concreto.

## 4. Pré-requisito: o cache precisa saber que spot cada arquivo é

`spotcache.encode_solution3` hoje grava só a estratégia resolvida (as seis frequências)
— não os `stacks`/`payouts`/`blinds` que produziram aquele arquivo. A chave de cada
entrada é um hash SHA-256; não há volta dela para o spot em claro. Sortear um spot
exige exatamente o oposto: listar o diretório e saber, de cada arquivo, qual spot ele
representa.

`encode_solution3` passa a receber `stacks`, `payouts` e `blinds` e gravá-los em claro
no payload, ao lado da estratégia. Não é mudança de formato retrocompatível — e não
precisa ser: o cache não é dado versionado, vive fora do repo, e já se invalida
sozinho por `engine_fingerprint()` a cada mudança no motor. Os poucos call-sites que
hoje chamam `encode_solution3` direto (produção em `precompute`, fixtures de teste)
passam a fornecer os três campos.

`spotcache.list_all()` (novo, puro) varre `cache_dir()`, decodifica cada entrada válida
e devolve `[{"stacks": [...], "payouts": [...], "blinds": [...]}, ...]`. Arquivo
corrompido é pulado — mesma tolerância que `load()` já tem, por não caber derrubar o
painel por um `.json` truncado.

## 5. Pontuação: por frequência, não por EV$

`score = frequência do equilíbrio para a ação que o operador escolheu.` Escolher CALL
num spot que o equilíbrio paga 56% das vezes pontua 0,56; escolher FOLD no mesmo spot
pontua 0,44. Um spot 50/50 pontua perto de 0,5 nos dois lados — o próprio número já
ensina "isso quase não importa" sem precisar de EV em dólar.

Foi cogitada pontuação pelo custo em EV$ da escolha (o quanto a decisão custou em
fichas frente à melhor ação). Rejeitada porque o EV$ por decisão é descartado ao fim
do solve — `solve_pushfold_3` o calcula em `_action_values` mas devolve só a
estratégia — e persisti-lo exigiria estender o formato do cache de novo e recomputar
toda a grade pré-computada. A pontuação por frequência já está gravada, não custa
nada a mais, e captura o essencial: quanto mais próxima de indiferente a decisão, menor
o preço de errá-la — que é o mesmo comportamento qualitativo que o EV$ daria, sem o
custo de engenharia.

## 6. Arquitetura: quase tudo no cliente

Reaproveitando o padrão de handlers puros já usado em `panel.py`:

- **`spotcache.list_all()`** (novo) — descrito na §4.
- **`panel.handle_drill_spots(body)`** (novo, trivial) — expõe `list_all()` como
  `/api/drill/spots`.
- **`handle_preflop` ganha um campo `key`** em cada item de `decisions` (hoje só tem o
  texto em prosa da situação, ex. `"BTN e SB all-in"`). O cliente precisa de um
  identificador estável (o nome do atributo em `Strategy3`, ex. `"bb_call_vs_two"`)
  para casar a situação que sorteou com a entrada certa da resposta.
- **Sorteio, esconder/revelar, pontuação e estatística de sessão vivem inteiramente em
  `static/index.html`** (JS puro). O cliente busca a lista de spots uma vez por sessão,
  sorteia localmente (spot, assento, situação, mão), chama o `/api/preflop` já
  existente passando os `payouts`/`blinds` daquele spot específico (não os defaults do
  handler — um spot pré-computado com prêmios diferentes dos default resultaria em
  miss de cache), esconde a resposta, e só a revela quando o operador decide.

Nenhum endpoint novo de "responder" e nenhuma sessão nova no servidor: o servidor
continua inteiramente sem estado entre requisições, o mesmo desenho de
`handle_seed`/`handle_preflop`/`handle_postflop`.

## 7. Mecânica do sorteio

Cada sorteio escolhe, em sequência e de forma independente:

1. **Spot** — uniforme entre os presentes no cache (resposta de `/api/drill/spots`).
2. **Assento** — uniforme entre BTN/SB/BB.
3. **Situação** — uniforme entre as que o assento sorteado enfrenta (BTN tem uma, SB
   tem duas, BB tem três — tabela replicada no JS a partir de `_DECISOES`, a mesma
   prosa que `cli.py` já usa para as mesmas situações).
4. **Mão** — uniforme entre as 169 classes, **não** ponderada pela frequência real de
   ser servida. AA precisa do mesmo tanto de repetição que 72o para fixar, mesmo sendo
   rara na mesa — ponderar por frequência real afogaria as mãos raras (e mais caras de
   errar) em mãos de lixo.

## 8. Interface

Nova aba "Drill" na página existente, ao lado de preflop/postflop. Fluxo:

1. Botão "sortear" — desenha spot/assento/situação/mão, mostra os stacks, o assento, a
   situação em prosa e a mão. As duas ações possíveis (a que o texto da situação exige
   — SHOVE ou CALL — e FOLD) aparecem como botões; nenhum número do equilíbrio é
   mostrado ainda.
2. Operador escolhe uma ação. A interface revela a frequência do equilíbrio, a ação
   majoritária, e o score da escolha (§5).
3. Estatística de sessão atualiza: contagem, score médio, e uma lista curta das
   últimas tentativas (assento, situação, mão, ação escolhida, score).
4. Botão "próximo" repete o sorteio; botão "reiniciar sessão" zera a estatística.

Se `/api/drill/spots` devolver lista vazia (nenhum spot pré-computado ainda), a aba
explica o comando de pré-cômputo em vez de mostrar um sorteio impossível — mesma
disciplina de "miss de cache não resolve em silêncio" que `handle_preflop` já segue.

## 9. Tratamento de erro

Vale a política dos specs anteriores.

- Cache vazio é informado com o comando de pré-cômputo, nunca um sorteio sem opções.
- Arquivo de cache corrompido é ignorado na listagem, não derruba `/api/drill/spots`.
- Nenhum caminho da interface devolve `nan` no score.

## 10. Estratégia de teste

| Alvo | Âncora |
|---|---|
| `list_all()` | Diretório vazio devolve lista vazia; uma entrada volta com os mesmos `stacks`/`payouts`/`blinds` gravados; arquivo corrompido é pulado, não propaga exceção |
| `list_all()` | Duas entradas com spots diferentes aparecem as duas — a listagem não deduplica por engano |
| `handle_drill_spots` | Espelha `list_all()`; cache vazio devolve lista vazia, não erro |
| `handle_preflop` | Todo item de `decisions` carrega `key`, e `key` é o nome do atributo correto de `Strategy3` para aquela situação |
| Pontuação (âncora manual, fora do código de produção) | Frequência 0,56 para CALL: escolher CALL pontua 0,56; escolher FOLD pontua 0,44; os dois somam 1 |

Todo teste novo segue a disciplina já estabelecida no projeto: validado por injeção do
bug que existe para pegar, e nenhum fixture pode ser simétrico a ponto de anular a
grandeza medida (a lição do review do 3-handed, onde stacks iguais anulavam o sinal sob
teste).

## 11. Riscos

**Mão sorteada não bate com o spot servido.** Se o cliente esquecer de passar os
`payouts`/`blinds` do spot sorteado (em vez dos defaults do handler), a consulta erra
de cache — spot certo, resposta de outro. Mitigação: `/api/drill/spots` devolve os três
campos completos, e o cliente sempre os repassa integralmente ao consultar
`/api/preflop`, nunca confiando no default do handler.

**Cache pequeno demais para sorteio útil.** Um cache com poucos spots repete a mesma
mão cedo demais. Não é bug — é reflexo direto do que foi pré-computado; o painel já
mostra quantos spots existem via `/api/drill/spots`, e o operador decide se quer
rodar mais `spotcache --stacks` antes de treinar.

**Deriva de escopo para uso ao vivo.** Vale a mitigação já registrada no spec do
painel: não otimizar para latência-de-mesa, não construir atalho que só faz sentido com
mão em andamento na mesa.

## 12. Marcos

1. **`spotcache.py`** — `encode_solution3` grava `stacks`/`payouts`/`blinds` em claro;
   `list_all()` novo; `precompute()` e os call-sites de teste atualizados.
2. **`panel.py`** — `handle_drill_spots`; campo `key` em `handle_preflop`; rota
   `/api/drill/spots`.
3. **`static/index.html`** — aba Drill: sorteio, esconder/revelar, pontuação,
   estatística de sessão.
