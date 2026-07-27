# Gambitt

Gambitt é um treinador e solver de decisão para Sit & Go: dado um spot (stacks,
estrutura de prêmios, mão), ele calcula a decisão matematicamente correta e explica
o porquê — para que o operador chegue à mesma conclusão sozinho, na mesa, sem a
ferramenta.

**Gambitt é uma ferramenta de estudo, explicitamente não um assistente em tempo
real.** Não lê a tela do PokerStars, não captura janela, não injeta overlay e não
observa a mesa ao vivo — nenhuma issue futura deve reintroduzir isso. Assistência em
tempo real durante o jogo (RTA) é proibida pelos termos da PokerStars, com
consequência praticada de banimento e confisco de saldo. Toda entrada de spot é
manual, feita pelo operador, fora da mesa.

## O que está entregue (e o que não)

**Push/fold heads-up** com equity preflop exata (matriz 169×169, calibrada contra
enumeração combinatorial completa) e ajuste ICM (Malmuth-Harville).

**Push/fold 3-handed** (ver `docs/specs/2026-07-25-gambitt-3handed-design.md`): a
árvore completa das seis estratégias, potes laterais com stacks desiguais e ICM de
três jogadores. Showdowns 2-way saem da matriz exata; só os 3-way usam Monte Carlo
sobre ranges, o que mantém o sub-jogo livre de erro de amostragem.

**Painel local no navegador** (`docs/specs/2026-07-26-gambitt-painel-web.md`):
consulta o equilíbrio preflop já resolvido (via cache) e calcula odds postflop
**exatas** por enumeração completa, com o range que produziu o número sempre à vista.

**Modo drill:** o painel sorteia um spot preflop já pré-computado, depois sorteia o
assento e, dentro do assento sorteado, a situação (cada etapa é uniforme, mas o
resultado sobre as seis decisões não é: BTN só tem uma situação e sai 1/3 das vezes,
o BB tem três e cada uma sai 1/9) e a mão. Esconde a resposta até você decidir, e
pontua a escolha pela frequência do equilíbrio — errar uma decisão 56/44 custa pouco,
errar uma 95/5 custa caro, e o score reflete essa diferença sem precisar de EV em
dólar.

**Fora do escopo por enquanto:** recomendação de sizing postflop (exige CFR, é outro
motor), postflop multiway, árvore preflop de stack médio (open/3bet/4bet), drill
postflop (a árvore de push/fold não tem flop — não há equilíbrio postflop para pontuar
contra). Mesas de quatro ou mais jogadores.

## O painel

```bash
python3 -m gambitt.spotcache --stacks 8,10,12,15,20   # pré-computa (~2 min/spot)
python3 -m gambitt.panel                              # http://127.0.0.1:8000
```

O pré-cômputo é necessário porque um solve 3-handed custa ~2 min: sem ele o painel
avisaria a cada consulta em vez de responder. `--dry-run` diz quantos spots faltam e
o custo antes de gastar.

**Postflop é exato, não amostrado.** Com o board na mesa o que falta enumerar é
pequeno — 0,46s no flop, 0,23s no turn, direto no river. Não há erro estatístico a
reportar porque não há amostragem.

**Três procedências, três confiabilidades**, e o painel nunca as mistura:

| Rótulo | O que é |
|---|---|
| `equilíbrio resolvido` | saída do solver, com exploitability e erro de amostragem |
| `enumeração exata` | equity postflop; sem erro estatístico |
| `convenção` | range de abertura de mercado — **chute calibrado, não equilíbrio** |

**A contagem de outs não existe aqui.** "9 flush + 3 A + 3 K = 15" dupla-conta,
ignora outs envenenados e pressupõe que você está atrás. No lugar vai a equity exata
por carta seguinte. O peso de cada carta não é uniforme: um combo que contém a carta
nunca coexiste com ela, então os pesos variam ~18% e a média ingênua erra a equity da
street em 0,15pp.

**O limite não é o cálculo, é o range.** A árvore de push/fold não tem flop — todo
terminal dela é "alguém leva os blinds" ou showdown de all-in. Se a mão chegou ao
flop, ela não foi push/fold, e nenhum range do solver se aplica. Postflop o range é
premissa sua, e o painel a exibe junto de todo número em vez de escondê-la.

## Instalação e uso

Dependência de runtime: só `numpy`. Dependência de dev: `pytest`.

```bash
pip install numpy          # ou: pip install -e ".[dev]" para incluir pytest
python3 -m pytest tests/ -m "not slow"
```

CLI:

```bash
python3 -m gambitt.cli spot --sb 10 --bb 10 --hand AJo
```

```
HEADS-UP  SB 10bb  x  BB 10bb
Regime: chip EV (heads-up)   ·   bubble factor 1.000
Prêmios winner-take-all: sem prêmio de sobrevivência a considerar.
Equilíbrio: SB shove 58.4%  ·  BB call 37.3%

Mão: AJo   ▸  SHOVE
  EV shove +11.309bb   EV fold +9.500bb   diferença +1.809bb
  (prize pool: shove +0.5655   fold +0.4750)
  Frequência de shove no equilíbrio: 100%
```

`--sb`/`--bb` são os stacks totais de cada jogador em bb, antes de postar os
blinds. `--hand` é opcional (notação padrão, ex.: `AJo`, `T9s`, `AA`); sem ela o
comando só reporta o equilíbrio, sem uma decisão de mão específica. `--payouts` aceita
uma lista de prêmios separados por vírgula (ex.: `--payouts 0.65,0.35`); sem a flag,
assume winner-take-all.

### 3-handed

```bash
python3 -m gambitt.cli spot3 --btn 20 --sb 8 --bb 15 --hand 55 --seat bb \
        --payouts 0.5,0.3,0.2
```

```
3-HANDED  BTN 20bb  ·  SB 8bb  ·  BB 15bb
Regime: ICM ativo   ·   bubble factor vs BTN 1.563   ·   vs SB 1.098
  Com três jogadores a chegada deixa de ser linear em fichas: arriscar custa mais do que dobrar rende.

Equilíbrio:
  BTN shove                 40.3%
  SB call vs BTN            10.8%
  SB shove (BTN foldou)     57.3%
  BB call vs 1 all-in        8.1%
  BB call vs 2 all-ins      10.2%
  BB call vs shove do SB    35.9%

Assento: BB   ·   Mão: 55
  BTN deu shove, SB foldou   ▸  FOLD   (freq. 0%)
  BTN e SB all-in            ▸  CALL   (freq. 56%)
  BTN foldou, SB deu shove   ▸  CALL   (freq. 100%)

  Erro de amostragem estimado: ±0.0015 (aumente --samples para reduzir)
  Exploitability: 0.00010 em 950 iterações
```

Duas leituras não-óbvias saem daqui. Os bubble factors explicam por que a mesma
mão folda contra um adversário e paga contra o outro: o BTN cobre o herói
(1.563), o SB não (1.098). E o BB paga **mais largo** contra dois all-ins
(10,2%) do que contra um (8,1%) — o inverso da heurística usual, porque o BTN o
cobre nos dois casos (mesmo risco) mas as 8bb do SB curto quase dobram o pote
disputado. A inversão some quando o terceiro não é curto.

`--seat` escolhe o assento do herói (`btn`, `sb` ou `bb`) e a saída lista **todas**
as decisões que aquele assento enfrenta — o SB decide duas vezes e o BB três, porque
a resposta certa muda com a situação. `--samples` e `--iterations` controlam o custo:
os defaults (5000/1000) levam cerca de dois minutos por spot; valores menores saem
mais rápido com erro de amostragem maior, e o número é reportado.

**Convergência:** fictitious play tem garantia de convergência em jogos de soma zero
de dois jogadores; com três, não tem. O solver reporta sempre a exploitability medida
e avisa quando não convergiu — resultado não-convergido nunca é apresentado como
equilíbrio. Quando a exploitability fica abaixo do erro de amostragem, isso é dito
explicitamente: ali ela não é distinguível de zero.

## Rebuild da matriz de equity

`data/preflop_equity.npz` (a matriz 169×169 de equity preflop, versionada no repo) é
gerada por amostragem estratificada:

```bash
python3 -m tools.build_equity_matrix --samples 40000
```

Leva **~24 minutos** para o default de 40000 amostras por célula (medido: 24m17s).
Não precisa rodar isso para usar o CLI — o artefato já vem pronto no repo; só é
necessário para regenerar a matriz do zero (ex.: mudando o método de amostragem).

`tools/exact_equity.py` é a referência de verdade por enumeração combinatorial
completa (sem amostragem) usada para calibrar `build_equity_matrix.py` — é lento por
design (minutos por matchup) e não roda em CI; serve para verificação pontual e para
o teste de âncora marcado `slow`:

```bash
python3 -m tools.exact_equity AA KK
```

## O resultado de ICM heads-up

O fato não-óbvio mais útil deste repositório: **em heads-up (2 jogadores), a
estrutura de prêmios não muda nenhuma decisão** — joga-se chip EV puro, qualquer que
seja o ladder de prêmios. Pressão de ICM de verdade (que aperta ranges) exige três ou
mais jogadores restantes.

O motor 3-handed mostra o outro lado do mesmo fato. Com 10bb em cada assento e
prêmios 50/30/20, o range de shove do BTN cai de 33,8% (chip EV) para 23,0%, e o call
do BB contra dois all-ins despenca de 14,6% para 1,7% — a assinatura de que sobreviver
passou a valer dinheiro. E a fronteira entre os dois regimes é fina: no ramo em que o
BTN folda, restam dois jogadores **na mão** mas ainda três **no torneio**, e o ICM
continua mordendo. É por isso que `nash.HuSpot` tem `other_stacks`.

Um detalhe de regra que muda número: quando dois jogadores zeram na mesma mão — o que
acontece em todo all-in 3-way em que o maior stack vence — a colocação melhor vai a
quem **começou a mão** com mais fichas (PokerStars, TDA). Dividir 2º e 3º igualmente
só é correto se eles empataram. Com BTN 20 / SB 8 / BB 15 a diferença move o call do
BB contra dois all-ins de 6,1% para 10,4%.
