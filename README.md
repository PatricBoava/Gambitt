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

## O que os marcos 1–2 entregam (e o que não)

**Entregue:** push/fold heads-up com equity preflop exata (matriz 169×169,
calibrada contra enumeração combinatorial completa) e ajuste ICM (Malmuth-Harville),
via `gambitt/cli.py`.

**Fora do escopo destes marcos** (ver `docs/specs/2026-07-24-gambitt-design.md`):
push/fold 3-handed (exige equity de pote 3-way, que a matriz 169×169 não fornece —
problema próprio, com decisão de arquitetura própria), árvore preflop de stack médio
(open/3bet/4bet), leitura postflop assistida, e o servidor/frontend/modo drill
previstos no spec completo.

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
