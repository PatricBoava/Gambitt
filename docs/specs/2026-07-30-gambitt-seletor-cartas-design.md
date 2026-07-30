# Gambitt — Seletor visual de cartas (rank → naipe)

**Data:** 2026-07-30
**Status:** aprovado para planejamento
**Depende de:** painel unificado (`2026-07-30-gambitt-painel-unificado-design.md`, entregue)
**Specs anteriores:** `2026-07-24-gambitt-design.md`, `2026-07-25-gambitt-3handed-design.md`,
`2026-07-26-gambitt-painel-web.md`, `2026-07-27-gambitt-modo-drill.md`,
`2026-07-30-gambitt-painel-unificado-design.md`

---

## 1. Problema

Cartas específicas (mão do herói pós-flop e board) hoje só entram por digitação livre
— `"Ah Kh"`, `"Qh 7h 2c"` — na notação que `cards.parse_card` espera (rank `23456789TJQKA`
+ naipe `cdhs`, ex. `Ah` = Ás de copas). Depois de usar o painel, o operador pediu uma
forma mais fácil de escolher o naipe do que lembrar/digitar a letra certa.

## 2. Escopo

**Dentro:**

- Um componente JS reaproveitável de seleção de carta (rank → naipe, dois cliques por
  carta), acoplado a **quatro campos**: mão do herói e board, tanto na aba "Decisão"
  (`d-hand`/`d-board`) quanto na aba "Postflop" antiga (`mao`/`board`).
- Botão de atalho (ícone de carta) ao lado de cada um desses quatro campos, que abre o
  seletor num popup por cima do formulário — não desloca o resto da tela.
- Exclusividade entre mão e board: uma carta já escolhida num dos dois campos aparece
  desabilitada no seletor do outro, evitando de antemão o erro de "carta repetida" que
  hoje só aparece depois de enviar.
- Teste automatizado no mesmo padrão leve já usado no arquivo (checagem de string/
  função no HTML) + roteiro de verificação manual no navegador.

**Fora:**

- Qualquer mudança de backend. É 100% frontend — os campos continuam mandando a mesma
  notação de texto que já mandam hoje; a validação (`_parse_cards`/`cards.parse_card`)
  não muda.
- Remover a digitação direta. O campo de texto continua editável à mão; o seletor é um
  caminho alternativo, não substitui o que já funciona.
- Seleção de naipe no lado preflop (`ranges_seed`/mão por classe tipo `"55"`/`"AKo"`) —
  essa notação não tem naipe, não se aplica.

## 3. Comportamento do componente

**Abrir:** clicar no botão-ícone ao lado do campo abre um popup ancorado nele. O popup
mostra, nesta ordem: os chips das cartas já escolhidas (lidas do valor atual do campo,
se houver), uma linha de 13 botões de rank, e uma linha de 4 botões de naipe —
desabilitada até um rank ser escolhido. Escolher rank + naipe completa uma carta: ela
vira um chip, é escrita no campo de texto na notação padrão (`Ah Kh`, espaço-separado)
**imediatamente**, não só no fechamento, e some da lista de ranks/naipes disponíveis
pros dois campos (exclusividade mão↔board).

**Fechar:**
- Campo de mão (sempre 2 cartas): fecha sozinho depois da 2ª carta confirmada.
- Campo de board (3 a 5 cartas): fecha só por ação explícita — botão "Pronto" dentro do
  popup, ou clicar fora dele. As duas formas mantêm o que já foi escolhido até ali (não
  há "cancelar" que descarta parcial).

**Editar depois de fechado:** reabrir o seletor de um campo já preenchido (por
digitação ou por uso anterior do seletor) parte do que já está no campo — não zera.
Clicar num chip já escolhido remove aquela carta (equivalente a apagar); um botão
"Limpar" reseta o campo inteiro.

**Estados inválidos residuais** (ex. operador fecha o board com só 1 carta, ou digita
algo à mão que o seletor não gerou) continuam pegos pela validação que já existe no
servidor (`PanelError` com o campo nomeado) — não é escopo novo desta spec.

## 4. Reuso

Uma função JS única de abertura do seletor, parametrizada por `inputId` e pela regra de
fechamento (contagem fixa = 2, ou botão "Pronto"), chamada nos quatro pontos de uso.
Não há quatro cópias do popup — o mesmo componente liga a campos diferentes.

## 5. Testes

Automatizado: mesmo padrão já estabelecido no arquivo (`test_decision_tab_...` como
precedente) — checagem de presença de string/função no `index.html`, sem framework de
teste de UI (o projeto não tem um, e isso é intencional). Cobre: existência do botão de
atalho nos quatro campos, existência da função de abertura do seletor, e existência da
regra de exclusividade no código-fonte.

Manual: roteiro no navegador cobrindo, no mínimo — abrir o seletor da mão e completar 2
cartas (fecha sozinho); abrir o do board, escolher 3, confirmar com "Pronto"; tentar
escolher no board uma carta já usada na mão (deve estar desabilitada); editar um campo
já preenchido por digitação e confirmar que o seletor parte do valor existente; digitar
manualmente sem nunca abrir o seletor (caminho antigo continua funcionando).

## 6. Notação (referência, não motor novo)

`RANKS = "23456789TJQKA"`, `SUITS = "cdhs"` (`gambitt/cards.py:5-6`) — o seletor
produz exatamente essa notação (rank maiúsculo + naipe minúsculo, ex. `Ah`, `Td`,
`2c`), a mesma que `cards.parse_card` já consome. Nenhuma tradução nova é necessária no
backend.
