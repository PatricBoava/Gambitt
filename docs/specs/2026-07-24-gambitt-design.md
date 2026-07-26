# Gambitt — Design

**Data:** 2026-07-24
**Status:** aprovado para planejamento
**Escopo:** treinador e solver de decisão para Sit & Go (Spin & Go 3-handed e SNG regular 9/6-max)

---

## 1. Problema

Decisões de Sit & Go são poucas, repetitivas e matematicamente determináveis — e é exatamente por isso que erros nelas custam caro de forma consistente. Um shove marginal no SB com 12bb na bolha ou um call dominado de 3bb são spots que se repetem dezenas de vezes por sessão, e a diferença entre a decisão certa e a errada é sistemática, não aleatória.

Gambitt calcula a decisão correta para um spot dado e treina o operador até que a lógica seja executável sem a ferramenta. O produto final desejado não é o app: é o jogador conseguir chegar à mesma conclusão sozinho, na mesa, em cinco segundos.

## 2. Restrição de uso — o que Gambitt deliberadamente não é

**Gambitt não lê a tela do PokerStars, não captura janela, não injeta overlay e não observa a mesa ao vivo.**

Assistência em tempo real durante o jogo (RTA) é proibida pelos termos da PokerStars, a detecção mira precisamente esse padrão de comportamento, e a consequência praticada é banimento com confisco de saldo. Além disso, o edge obtido assim é retirado dos demais jogadores por meio de auxílio vedado.

Esta restrição é uma decisão de arquitetura, não uma omissão de escopo. Nenhuma issue futura deve reintroduzir captura de tela, hook de janela, OCR de mesa ou leitura de processo do cliente de poker. Toda entrada de spot é manual, feita pelo operador, fora da mesa.

## 3. Escopo

**Dentro:**

- Solver de spot preflop com rigor matemático — push/fold Nash, call ranges, open/3bet/4bet sobre árvore discretizada, sizing, ajuste ICM.
- Leitura de mão postflop assistida por heurística explícita — estreitamento de range por textura e linha, equity contra o range restante, comparação com pot odds.
- Modo drill com geração de spots ponderada pela frequência real e adaptativa ao erro do operador.
- Estatística pessoal de EV perdido por mão, posição e faixa de stack.
- Formatos: Spin & Go (3-handed, hyper-turbo) e SNG regular 9-max e 6-max.

**Fora:**

- Qualquer forma de captura de tela, overlay ou integração com o cliente de poker (ver §2).
- Solver postflop de verdade (CFR/MCCFR). Postflop é heurística declarada, nunca apresentada como solução de equilíbrio.
- Importação e análise de hand histories. Pode virar projeto subsequente; não faz parte deste.
- Multiusuário, autenticação, deploy remoto. É uma ferramenta local de um operador.
- Cash game. O motor é construído em torno de ICM e estrutura de torneio.

## 4. Arquitetura

Processo Python único. `server.py` sobe HTTP em `127.0.0.1:8777` usando a stdlib, serve `web/` como estático e expõe uma API JSON. O frontend é HTML/CSS/JS puro, sem build e sem framework. A única dependência externa é `numpy`.

O operador desenvolve em WSL2 e consome no Windows: o encaminhamento de localhost do WSL2 torna `localhost:8777` acessível do browser do Windows sem configuração adicional.

### 4.1 Fluxo de uma consulta

```
frontend  ──POST /api/spot──▸  server.py  (valida, monta Spot)
                                   │
                    preflop? ──────┼────── com board?
                         │                     │
                    nash.py / preflop.py   postflop.py
              (grade → cache → resolve)  (estreita range do vilão)
                         │                     │
                         └──── equity.py ──────┘
                                   │
                                 icm.py   (EV em $, bubble factor)
                                   │
              JSON: decisão · EV por opção · range 13×13 · números
```

### 4.2 Estratégia híbrida de cálculo

O núcleo aritmético — equity, ICM, EV de um spot dados os ranges — roda sempre em runtime, porque é barato e exato. Os ranges de equilíbrio vêm de uma grade pré-computada; spot fora da grade é resolvido em runtime e gravado em cache. Isso dá resposta instantânea no caso comum sem introduzir erro de aproximação silencioso nos casos de borda.

### 4.3 Camadas de dado

| Caminho | Conteúdo | Versionado |
|---|---|---|
| `data/preflop_equity.npz` | Matriz de equity 169×169, artefato de build | Sim |
| `data/nash_grid/*.npz` | Grade de ranges de equilíbrio | Sim |
| `~/.gambitt/cache/` | Spots resolvidos fora da grade | Não |
| `~/.gambitt/drill.db` | Histórico de drill (SQLite) | Não — dado pessoal |

A matriz de equity é gerada por `tools/build_equity_matrix.py` (Monte Carlo vetorizado em numpy), roda uma vez em minutos, e o artefato é versionado. Ela é a fundação de todo o resto: Nash, EV de call e leitura postflop consomem essa tabela.

## 5. Módulos

Cada módulo tem uma responsabilidade e é testável sem os demais. Lógica pura em todos, exceto `server.py` e a persistência de `drill.py`.

### `cards.py`
Representação e notação. Carta como inteiro `0..51` (`rank * 4 + suit`) para velocidade; conversão de e para string (`"As"`). Classes de mão como os 169 índices canônicos (`"AKs"`, `"AKo"`, `"77"`), com expansão para combos concretos (4 para suited, 12 para offsuit, 6 para par).

Interface: `parse_card`, `card_str`, `hand_class_index`, `hand_class_str`, `expand_class`.

### `ranges.py`
Range como vetor de 169 pesos em `[0,1]`. Parse e serialização de notação padrão (`"22+, A2s+, KTo+"`). Operações: união, interseção, `top_percent` (ordenado por equity contra mão aleatória), conversão para combos concretos **com remoção de bloqueadores** — o range do vilão não pode conter cartas que estão na mão do herói ou no board. Ignorar bloqueadores desloca a equity em pontos percentuais inteiros e é uma fonte clássica de erro.

Interface: `parse_range`, `range_str`, `top_percent`, `to_combos(range, dead_cards)`, `combo_count`.

### `evaluator.py`
Força de mão. `eval7` devolve um inteiro comparável (maior é melhor) codificando categoria e desempate. Versão vetorizada `eval7_batch` para os laços de enumeração, que é o que sustenta o build da matriz e a análise postflop.

### `equity.py`
- Preflop mão×mão: lookup na matriz 169×169.
- Mão×range: média ponderada pelos combos, com bloqueadores removidos.
- Com board: **enumeração exata** dos runouts restantes (990 combinações no flop, 44 no turn). Postflop não usa Monte Carlo — é barato o suficiente para ser exato.

Interface entregue: `matrix`, `tie_matrix`, `hand_vs_hand`, `hand_vs_range`, `class_ordering`, `availability_matrix`, `MissingEquityMatrix`. O `range_vs_range` previsto aqui não foi entregue nos marcos 1–2 — nada no motor heads-up precisa dele, e a leitura postflop que o justificaria vive no marco 3.

### `icm.py`
Malmuth-Harville exato por programação dinâmica sobre subconjuntos — `O(2^n · n²)`, trivial para até 9 jogadores. Daqui sai o **bubble factor**: a razão entre o que o herói perde em dólares ao quebrar e o que ganha ao dobrar. É esse número que governa Sit & Go **com três ou mais jogadores**, e é por causa dele que um call positivo em fichas pode ser negativo em dinheiro.

Suporte a estrutura de payout configurável, com dois casos em que ICM fica **inerte** — ambos importam para o operador e ambos devem ser exibidos explicitamente, porque a intuição precisa acompanhar:

1. **Winner-take-all**, qualquer número de jogadores. Só a primeira posição paga, o EV\$ é `stack/total`, e o bubble factor é exatamente 1. Spin & Go de multiplicador baixo cai aqui; os multiplicadores altos pagam 2º e 3º e reativam ICM.

2. **Heads-up, qualquer estrutura de payout.** Este é menos óbvio e foi estabelecido durante a implementação, contra o que uma versão anterior deste spec afirmava. Com dois jogadores existem apenas duas posições de chegada, então `P(vitória)` é linear em fichas e

   ```
   EV_0 = pay_1 + (s_0 / S) · (pay_0 − pay_1)
   ```

   é uma transformação **afim positiva** da fração de fichas. Best responses são invariantes a transformações afins positivas, logo o equilíbrio é idêntico ao de chip EV e o bubble factor é 1 para todo ladder de dois prêmios. Verificado numericamente: os ranges de equilíbrio a 10bb sob WTA e sob 65/35 diferem em exatamente 0.0.

   A consequência prática é forte e vale ser dita ao operador: **na fase heads-up de qualquer Sit & Go, joga-se chip EV puro** — a estrutura de prêmios não muda uma única decisão. Pressão de ICM exige três ou mais jogadores, onde a probabilidade de chegada deixa de ser linear em fichas.

Interface entregue: `icm_ev(stacks, payouts)`, `bubble_factor(stacks, payouts, hero, villain)`, `WTA`. O `risk_premium` previsto aqui não foi entregue: em heads-up ele é identicamente zero (ver acima), então só passa a ter conteúdo com três ou mais jogadores.

### `nash.py`
Equilíbrio push/fold por fictitious play, com payoff medido em **EV\$ via `icm.py`**, não em fichas. Cada iteração é uma multiplicação de matriz contra a tabela de equity, então converge em segundos. Estratégia por posição sobre as 169 classes.

Interface entregue: `HuSpot(sb_stack, bb_stack, payouts, sb_blind, bb_blind)`, `shove_ev`, `call_ev`, `fold_ev`, `bb_fold_ev`, `range_percent`, `Solution`, `solve_pushfold_hu(spot, iterations, tol, check_every) -> Solution`.

A assinatura genérica `solve_pushfold(stacks, payouts, positions, blinds)` prevista aqui foi substituída pela forma heads-up explícita. O motivo é de escopo, não de gosto: push/fold com três jogadores exige equity de pote 3-way, que a matriz 169×169 não fornece, então uma assinatura n-jogadores prometeria uma generalidade que o motor não tem. O 3-handed ganha plano próprio e provavelmente um tipo de spot próprio ao lado deste.

O critério de parada é **exploitability**, não a variação da estratégia: o passo de fictitious play é `1/(t+1)` e encolhe sozinho, esteja a estratégia perto do equilíbrio ou não. `Solution.converged` reporta o caso em que o teto de iterações é atingido — nunca silenciado.

### `preflop.py`
Árvore de stack médio sobre **sizings discretizados** — open 2–2.5bb, 3bet 3x, 4bet shove. Resolver a árvore com sizings contínuos seria um solver completo; a discretização é a mesma prática das ferramentas de estudo estabelecidas, e a saída declara explicitamente qual árvore foi resolvida em vez de sugerir precisão inexistente.

Interface: `Spot` (dataclass), `solve(spot) -> Decision` com opções e EV de cada uma.

### `postflop.py`
Não é solver e não se apresenta como um. Parte do range com que o vilão tomou a ação preflop e o estreita por regras explícitas de textura de board e de linha. Devolve o range restante em grade, a equity do herói contra ele, as pot odds requeridas e o veredito — **com o critério aplicado visível na saída**, para que o operador possa discordar com fundamento em vez de obedecer.

Interface: `board_texture(board)`, `narrow_range(range, board, actions)`, `analyze(spot) -> Analysis`.

### `drill.py`
Geração de spots e correção. Duas decisões de design carregam o valor do modo:

**Spots sorteados pela frequência real.** A distribuição de stack efetivo e posição em Spin & Go é concentrada; sorteio uniforme treinaria situações que raramente aparecem. O gerador é adicionalmente adaptativo — categorias em que o operador erra mais passam a aparecer mais.

**A métrica é EV perdido, não taxa de acerto.** Boa parte dos spots de push/fold é quase indiferente, e errar neles custa centésimos de bb; outros custam bb inteiros. Um contador de acertos trata os dois como iguais e produz uma nota sem significado. Medindo EV perdido, é possível acertar 70% e estar jogando bem, ou acertar 85% e estar sangrando exatamente onde importa.

Persistência em SQLite (`~/.gambitt/drill.db`): histórico por categoria de spot, EV perdido acumulado, evolução temporal.

Interface: `generate_spot(profile, history)`, `score(answer, decision) -> ev_lost`, camada de storage.

### `server.py`
HTTP local e roteamento. Sem lógica de domínio.

| Rota | Função |
|---|---|
| `GET /` | Frontend estático |
| `POST /api/spot` | Análise de um spot |
| `POST /api/drill/next` | Próximo spot do drill |
| `POST /api/drill/answer` | Correção e registro |
| `GET /api/stats` | Estatística agregada |
| `GET /api/health` | Estado do servidor e dos artefatos de dado |

### `web/`
Três abas — Solver, Drill, Estatística — sobre um componente central reutilizado: a **grade 13×13**, que serve para escolher mão, exibir range do vilão e desenhar o heatmap de EV perdido. No drill, ação por tecla (`F` fold, `C` call, `R` raise, `S` shove), porque velocidade de resposta faz parte do treino.

## 6. Tratamento de erro e validação

**Entrada.** Spots impossíveis falham alto e nomeiam o campo inválido: carta repetida entre mão e board, stacks incoerentes com o pot, ação inexistente para a posição, payout que não soma o prize pool. Se o spot não é representável, o app recusa — nunca chuta um número.

**Artefatos de dado.** Sem `data/preflop_equity.npz`, ou com o arquivo corrompido, o servidor **recusa subir** e instrui a rodar o build. Operar com matriz vazia produziria recomendações erradas sem nenhum sinal visível. Cache corrompido é descartado e recalculado.

**Degradação.** Um range vazio levanta erro em vez de dividir por zero. Falha de convergência do fictitious play dentro do teto de iterações é reportada na resposta, não silenciada.

## 7. Estratégia de teste

O risco dominante do projeto não é o crash — é o **número silenciosamente errado**. Um desvio de 3% na matriz de equity não lança exceção, não aparece na tela e degrada as decisões do operador por meses sem sinal. Por isso cada camada é ancorada em valores conhecidos externamente, e não apenas em auto-consistência.

| Módulo | Âncora |
|---|---|
| `evaluator.py` | Casos canônicos de ranking + comparação exaustiva contra um segundo avaliador ingênuo sobre amostra aleatória |
| `equity.py` | Valores publicamente tabelados, sempre com o lado explícito e os naipes fixados no teste — a equity varia com a combinação de naipes (AA vs. KK ≈ 82%, favorecendo AA; 22 vs. AKs ≈ 50%, com o par marginalmente à frente; QQ vs. AKo ≈ 57%, favorecendo QQ). Tolerância apertada |
| `icm.py` | Exemplos de mesa publicados + propriedade de que a soma dos EV\$ fecha o prize pool exato |
| `nash.py` | Reprodução das tabelas Nash push/fold heads-up publicadas; divergência significa solver errado |
| `ranges.py` | Contagem de combos com e sem bloqueadores; `top_percent` monotônico |
| `postflop.py` | Estreitamento nunca aumenta o range; equity dentro de `[0,1]` |

Propriedades gerais verificadas: `equity(A,B) + equity(B,A) + empate = 1`; ICM monotônico em stack; bubble factor igual a 1 sob winner-take-all **e em todo confronto heads-up** (ver §5, `icm.py`); soma dos EV\$ fechando o prize pool exato mesmo com jogadores eliminados.

Framework: pytest. Lógica pura testável sem servidor; servidor testável sem browser.

## 8. Riscos

**A matriz de equity é o ponto único de falha.** Todo o resto a consome. Erro nela se propaga para Nash, para EV de call e para a leitura postflop, sempre em silêncio. Mitigação: os testes de âncora de `equity.py` são gate de build, não opcionais.

**Convergência do fictitious play.** Fictitious play converge para equilíbrio em jogos de soma zero de dois jogadores; em três jogadores a garantia é mais fraca. Mitigação: teto de iterações com critério de estabilidade explícito, divergência reportada na resposta, e validação contra tabelas publicadas nos casos heads-up onde a garantia existe.

**Heurística postflop confundida com solução.** Se a saída postflop parecer tão autoritativa quanto a preflop, o operador vai tratá-la como equilíbrio. Mitigação: o critério aplicado é sempre visível na resposta e a seção é rotulada como leitura assistida.

## 9. Marcos

1. **Fundação** — `cards`, `ranges`, `evaluator`, e o build da matriz de equity com seus testes de âncora. Nada depende de nada além disso.
2. **Motor de decisão** — `equity`, `icm`, `nash`. Ao fim deste marco o push/fold correto é calculável por CLI.
3. **Árvore completa** — `preflop` (árvore discretizada) e `postflop` (leitura assistida).
4. **Servidor e Solver** — `server.py`, frontend, aba Solver com a grade 13×13.
5. **Drill e Estatística** — `drill.py`, geração adaptativa, SQLite, heatmap de EV perdido.
