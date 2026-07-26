# Gambitt — Push/fold 3-handed

**Data:** 2026-07-25
**Status:** aprovado para planejamento
**Depende de:** marcos 1–2 (`cards`, `ranges`, `evaluator`, matriz de equity, `equity`, `icm`, `nash` heads-up)
**Spec anterior:** `2026-07-24-gambitt-design.md`

---

## 1. Problema

O motor entregue resolve heads-up, que é a fase final de todo Sit & Go. A maior parte das mãos de um Spin & Go acontece com **três** jogadores, e ali o motor não tem resposta. Este spec cobre a lacuna: push/fold 3-handed com rigor de equilíbrio.

O salto de dificuldade é real e vem de três lugares, nenhum deles presente no escopo anterior: showdown com três mãos, potes laterais quando os stacks são desiguais, e a perda da garantia de convergência que o fictitious play tem em jogos de dois jogadores.

## 2. Restrição de uso — inalterada

Vale integralmente a §2 do spec anterior. Gambitt é ferramenta de estudo: **sem captura de tela, sem hook de janela, sem OCR, sem integração com o cliente de poker**. Assistência em tempo real viola os termos da PokerStars. Nenhuma issue deste escopo reintroduz isso.

## 3. Escopo

**Dentro:** a árvore de push/fold 3-handed completa (§4), equity de pote 3-way, potes laterais com stacks desiguais, ICM com três jogadores vivos, e a extensão da CLI para spots 3-handed.

**Fora:** limp, open/3bet/4bet, postflop, o painel web e o modo drill (todos permanecem no roadmap, depois deste). Mesas de quatro ou mais jogadores.

## 4. A árvore

```
BTN: shove | fold
├─ shove → SB: call | fold
│           ├─ call → BB: call | fold
│           │          ├─ call → showdown 3-way (potes laterais)
│           │          └─ fold → showdown 2-way, BTN x SB
│           └─ fold → BB: call | fold
│                      ├─ call → showdown 2-way, BTN x BB
│                      └─ fold → BTN leva os blinds
└─ fold → SB: shove | fold
            ├─ shove → BB: call | fold
            │           ├─ call → showdown 2-way, SB x BB
            │           └─ fold → SB leva os blinds
            └─ fold → BB leva o small blind
```

**Seis estratégias a resolver**, não quatro — o BB decide de forma diferente conforme enfrenta um all-in ou dois, porque as pot odds e o número de adversários mudam:

| Estratégia | Decisão |
|---|---|
| `btn_shove` | BTN dá shove ou folda |
| `sb_call` | SB paga o shove do BTN |
| `bb_call_vs_one` | BB paga o shove do BTN, com o SB tendo foldado |
| `bb_call_vs_two` | BB paga entrando num pote **3-way** |
| `sb_shove` | SB dá shove depois do fold do BTN |
| `bb_call_vs_sb` | BB paga o shove do SB |

## 5. A refatoração que a árvore força

O ramo `BTN folda` deixa dois jogadores **na mão**, mas o torneio continua com **três**. O ICM enxerga três stacks, e o `HuSpot` atual chama `icm_ev` com exatamente dois — correto no escopo anterior, onde isso era toda a verdade.

A consequência é contraintuitiva e precisa estar visível no produto: **o ICM volta a morder no ramo heads-up.** O resultado estabelecido no spec anterior — a estrutura de prêmios não altera decisão em heads-up — vale quando o *torneio* tem dois jogadores, não quando dois jogadores disputam uma mão num torneio de três. Com um terceiro vivo, a probabilidade de chegada deixa de ser linear em fichas e o bubble factor sai de 1.

`HuSpot` ganha um campo opcional com os stacks dos jogadores vivos que não estão na mão. `_sb_ev`/`_bb_ev` passam todos a `icm_ev` e leem os índices dos dois envolvidos. Sem esse campo, o comportamento é idêntico ao atual — a refatoração é aditiva e não invalida nenhum teste existente.

## 6. Equity 3-way

**A tabela é o objeto errado.** Uma `equity(A,B,C)` completa tem 818.805 células mesmo explorando simetria, o que nas taxas medidas no build da tabela 2-way custa ~30 horas de CPU. E o solver nunca precisa de uma célula isolada: precisa da equity do herói contra o **par de ranges** dos vilões.

`equity3.py` estima isso direto por Monte Carlo: amostra (combo do herói, combo de cada vilão, board) respeitando bloqueadores, avalia com o `eval7_batch` existente e acumula o resultado do showdown. Como os ranges evoluem devagar no fictitious play, a estimativa é recalculada a cada N iterações, não a cada uma.

Custo medido em cima das taxas conhecidas: 169 classes × 5.000 amostras × 3 avaliações ≈ 2,5M avaliações ≈ 3 s por recálculo; com 1.000 iterações recalculando a cada 50, cerca de **um minuto por spot**.

O Monte Carlo é semeado e a seed é parâmetro, para que o mesmo comando produza o mesmo resultado. O erro de amostragem é reportado, não escondido.

Interface: `showdown_ev_all_classes(hero_seat, villain_ranges, commits, samples, rng, dead=()) -> tuple[np.ndarray, np.ndarray]`.

`hero_seat` é o índice do herói dentro de `commits`, e `villain_ranges` traz os ranges dos outros assentos na mesma ordem posicional — sem isso a função não saberia qual camada de pote o herói disputa, já que os potes laterais dependem de quem comprometeu quanto. Devolve dois vetores de 169: o valor esperado em fichas por classe do herói, e o **desvio-padrão estimado** dessa média, que é como o erro de amostragem chega ao chamador em vez de ficar implícito.

A mesma função serve os showdowns 2-way da árvore: basta um `villain_ranges` de um só elemento. Isso é deliberado — é o que permite o teste de degeneração da §10 comparar caminhos novos e antigos sobre exatamente a mesma entrada.

## 7. Potes laterais

`sidepot.py` é aritmética pura, sem rede e sem numpy obrigatório. É a peça mais fácil de errar em silêncio e a mais fácil de testar exaustivamente.

Com BTN 20bb, SB 8bb e BB 15bb all-in, as camadas são:

| Camada | Pote | Quem disputa |
|---|---|---|
| 0 → 8 | 8 × 3 = 24bb | os três |
| 8 → 15 | 7 × 2 = 14bb | BTN e BB |
| 15 → 20 | 5 × 1 = 5bb | devolvido ao BTN |

Total 43bb = 20 + 8 + 15. O ponto que o motor heads-up nunca precisou representar: **o EV depende do ranking completo das três mãos, não de quem ganhou** — o segundo colocado leva o pote lateral quando o vencedor está all-in por menos.

Interface: `distribute(commits, ranks) -> list[float]`, com `ranks[i]` a força da mão (maior é melhor) e empates representados por ranks iguais.

## 8. Solver

`nash3.py` roda fictitious play sobre as seis estratégias da §4, com payoff em EV\$ via `icm.icm_ev` sobre os três stacks.

**Convergência não é garantida.** Fictitious play converge para equilíbrio em jogos de soma zero de dois jogadores; com três, essa garantia não existe. Na prática ele costuma convergir em push/fold, mas o resultado carrega a exploitability medida e um sinalizador de convergência, e a CLI diz claramente quando não convergiu em vez de apresentar o resultado como equilíbrio. Isto é continuação da política já adotada no motor heads-up, não uma exceção.

A exploitability soma três termos, um por jogador, cada um ponderado por contagem de combos sobre 1326.

## 9. Tratamento de erro

Vale a §6 do spec anterior. Especificamente para este escopo:

- Stacks não-finitos ou não-positivos, e payouts que não formem um ladder válido, são rejeitados antes de qualquer cálculo — mesma política e mesmas mensagens da CLI atual.
- `distribute` rejeita commits negativos e listas de tamanhos incompatíveis.
- O erro de amostragem acompanha o resultado como desvio-padrão estimado da média (§6), e a CLI o exibe quando ele é grande o bastante para pôr a decisão em dúvida — isto é, quando a margem entre as duas ações é da ordem do próprio erro.
- Falta de convergência é reportada, nunca apresentada como equilíbrio.

## 10. Estratégia de teste

O risco dominante continua sendo o **número silenciosamente errado**, e a lição dos marcos anteriores é que testes escritos junto com a implementação tendem a confirmar o esperado em vez de construir o caso que separa certo de errado. Cada camada aqui é ancorada em algo externo a ela.

| Alvo | Âncora |
|---|---|
| `sidepot.distribute` | Conservação exata (soma dos payouts = soma dos commits) em toda configuração; casos canônicos conferidos à mão; empates em cada camada; o caso que define o módulo — all-in curto vence o pote principal e o segundo colocado leva o lateral |
| `equity3` | **Degeneração para 2-way:** com um dos ranges vazio, o resultado tem de bater com o motor heads-up já validado. É o teste mais forte disponível, porque amarra o motor novo ao antigo verificado por enumeração exata |
| `equity3` | Soma das equities dos três jogadores igual a 1, dentro do erro de amostragem declarado |
| `equity3` | Determinismo sob seed fixa |
| `nash3` | **Degeneração para heads-up:** com o BTN em stack tal que folda sempre, o sub-jogo SB×BB deve reproduzir `solve_pushfold_hu` com os mesmos três stacks no ICM |
| `nash3` | Monotonicidade: ranges de shove alargam conforme os stacks encurtam |
| `nash3` | Exploitability decrescente ao longo das iterações |
| `icm` 3-way | Bubble factor **acima de 1** com três jogadores e ladder — o oposto do que vale em heads-up, e a verificação de que a §5 foi implementada de fato |

Todo teste que afirme uma propriedade deve ser validado por **injeção do bug que ele existe para pegar**. Um teste que passa igualmente com e sem o defeito não é proteção.

## 11. Riscos

**A degeneração para 2-way é a rede de segurança principal.** Se ela falhar, o problema está no motor novo, não no antigo — que foi verificado contra enumeração combinatória exata. Ela é gate, não teste opcional.

**Ruído de Monte Carlo perto da fronteira.** Mãos de indiferença podem oscilar entre execuções. Mitigação: seed fixa por padrão, erro de amostragem reportado, e o parâmetro de amostras exposto para quem quiser refinar.

**Não-convergência com três jogadores.** Sem garantia teórica. Mitigação: reportar sempre, nunca apresentar resultado não-convergido como equilíbrio.

**Custo por spot da ordem de um minuto.** Aceitável em CLI, ruim para o painel web que vem depois. O painel precisará de cache por spot; isso é problema do plano seguinte e não deve ser antecipado aqui.

## 12. Onde a implementação divergiu deste spec

Registrado aqui porque spec que envelhece em silêncio vira armadilha para quem o lê
depois. Ver os commits `1990f8f..feba4ad` e o plano correspondente.

**§6 — a interface do Monte Carlo mudou de nome e de contrato.** Ficou
`expected_value_all_classes(hero_seat, villain_ranges, commits, values_by_code,
samples, rng, dead=())`. O parâmetro novo, `values_by_code`, é o que resolve um
problema que este spec não tinha visto: o ICM **não é linear em fichas**, então
mediar payoffs em fichas e converter no fim dá resposta errada — a conversão da média
não é a média da conversão. A solução é pré-computar o EV\$ de cada **padrão de
ranking** (no máximo 27 chamadas de `icm_ev` por nó) e deixar o Monte Carlo acumular
valores já em dólares. `sidepot.order_code` faz a codificação.

**§4 — foldar quase nunca encerra a mão.** O spec já registrava isso para o BTN
(§5), mas vale para mais dois nós: quando o SB folda, o BB ainda decide; quando o BB
folda contra dois all-ins, BTN e SB ainda vão ao showdown. Em ambos o valor de foldar
é a média sobre o que vem depois, com quem saiu como espectador
(`subgame.showdown_split`).

**§6 — só os showdowns 3-way usam Monte Carlo.** Seis dos nove nós da árvore são
2-way, e para esses a matriz 169×169 já dá win/tie/lose exato com correção de
bloqueador. Além de cortar o custo por spot de ~10 min para ~2, deixa o sub-jogo
SB×BB **sem erro de amostragem** — o que aperta o gate de degeneração da §10 para
0,21pp no call e 0,63pp no shove.

**§8 — a exploitability soma seis termos, não três**: uma por decisão, não uma por
jogador. É soma sem ponderar pela probabilidade de alcançar cada nó, portanto um
limite superior — parar abaixo de `tol` é conservador.

**§9 — o erro de amostragem também é um piso para a convergência.** A exploitability
não pode ser medida abaixo dele, então `tol` menor que o erro é alvo inalcançável por
construção. O solver reporta `limited_by_sampling` quando foi esse o limite que
prendeu, em vez de chamar de equilíbrio o que a estimativa não consegue enxergar.

**Aproximação declarada, ausente do spec:** a probabilidade de SB e BB pagarem é
tratada como condicionalmente independente dada a mão do herói. Cada uma vem corrigida
por bloqueador contra o herói, mas o bloqueio entre os dois vilões é ignorado — efeito
de segunda ordem, e o que os solvers de push/fold fazem.

**Regra de eliminação simultânea, ausente do spec.** Num all-in 3-way o vencedor leva
tudo e DOIS jogadores zeram na mesma mão. A regra praticada (PokerStars, TDA) dá a
colocação melhor a quem **começou a mão** com mais fichas; dividir 2º e 3º igualmente
só é correto quando eles empataram. `icm_ev` ganhou o parâmetro `tiebreak` para isso.
Vale 0,05 do prize pool por jogador em 20/8/15, e move o call do BB contra dois
all-ins de 6,1% para 10,4%.

**Nota de cobertura, aprendida de um review adversarial.** Stacks iguais anulam
identicamente duas grandezas centrais deste módulo — a diferença de colocação entre
dois eliminados simultâneos, e a assimetria de desfecho para quem assiste o showdown
alheio. Um suite inteiro em 10/10/10 aceitava, sem uma única falha entre 206 testes,
tanto a divisão igual errada quanto uma inversão de sinal em quem ganha o pote.
**Todo teste de nível de solver precisa de pelo menos uma configuração desigual.**

**§9 — a CLI exibe o erro de amostragem sempre**, não só quando a margem é da ordem
dele. Deliberado: a margem varia por mão e a linha é uma só; omitir o número em alguns
spots faria o leitor supor precisão onde não há.

## 13. Marcos

1. **`sidepot.py`** — divisão de pote com stacks desiguais. Pura, sem dependências, testável exaustivamente.
2. **Refatoração de `nash.py`** — stacks dos vivos fora da mão, aditiva e retrocompatível.
3. **`equity3.py`** — Monte Carlo sobre ranges, com o teste de degeneração para 2-way como gate.
4. **`nash3.py`** — fictitious play sobre as seis estratégias, com o teste de degeneração para heads-up como gate.
5. **CLI 3-handed** — extensão do comando existente, com o regime de ICM exibido corretamente para três jogadores.
