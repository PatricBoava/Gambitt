# Gambitt — Painel web: preflop push/fold + odds postflop exatas

**Data:** 2026-07-26
**Status:** aprovado para planejamento
**Depende de:** marcos 1–2 (heads-up) e o motor 3-handed (`sidepot`/`equity3`/`spot3`/`subgame`/`nash3`)
**Specs anteriores:** `2026-07-24-gambitt-design.md`, `2026-07-25-gambitt-3handed-design.md`

---

## 1. Problema

O motor resolve push/fold com rigor, mas só pela CLI e a 143s por spot 3-handed. O
operador pediu um painel local no navegador onde informa a mão e recebe a decisão, e
que sirva também ao postflop com odds atualizadas por street.

São dois problemas de tamanhos diferentes e este spec os separa deliberadamente,
porque tratá-los como um só é o caminho mais curto para um número com aparência de
precisão apoiado em premissa escondida.

## 2. Restrição de uso — inalterada e reafirmada

Vale integralmente a §2 dos specs anteriores. O painel é **ferramenta de revisão e
drill**: carregar uma mão, andar pelas streets, ver o número e o porquê. Não há
captura de tela, hook de janela, OCR nem integração com o cliente de poker; toda
entrada é manual. O painel **não é desenhado para consulta durante uma mão em
andamento** — assistência em tempo real viola os termos da PokerStars. A matemática é
a mesma; o enquadramento do produto não é, e nenhuma issue deste escopo deve
reintroduzir latência-de-mesa como requisito.

## 3. Os dois regimes, e por que não se misturam

**Push/fold (stacks curtos).** O solver dá o equilíbrio e os ranges do vilão saem do
próprio equilíbrio. É exato até o erro de amostragem reportado.

**Postflop (stacks mais fundos).** Aqui está o achado que corrige o desenho original:
**a árvore de push/fold não tem flop.** Todo terminal dela é "alguém leva os blinds"
ou um showdown de all-in, onde não sobra decisão nenhuma. Se a mão chegou ao flop, ela
não foi jogada em push/fold — logo os ranges do solver **não se aplicam** e não podem
semear o range do vilão postflop.

Consequência de produto: no postflop o range do vilão é **premissa do operador**, não
resultado do motor. O painel precisa mostrar isso o tempo todo, porque é a maior fonte
de erro do número exibido e a única que nenhuma precisão de cálculo compensa.

## 4. Escopo

**Dentro:**

- Painel local no navegador (stdlib apenas, sem framework, sem CDN).
- **Preflop:** consulta ao equilíbrio já resolvido, via cache em disco. Heads-up e
  3-handed.
- **Postflop:** equity **exata** por enumeração completa contra um range, com board
  conhecido (flop/turn/river), mais a aritmética de pot odds.
- **Editor de range 13×13** com seed por posição e ajuste manual por street.
- Cache de spots preflop, com CLI de pré-cômputo.

**Fora:**

- Recomendação de ação postflop além do veredito de pot odds. Dizer "aposte 65%"
  exige árvore de apostas resolvida por CFR — outro motor, não uma extensão deste.
  Decisão do operador, registrada.
- Postflop multiway (dois vilões): custo medido em ~50s por street contra dois ranges
  de 200 combos, incompatível com uso interativo. Fica para depois.
- Árvore preflop de stack médio (open/3bet/4bet). Sua ausência é o que força o seed
  convencional da §6.

## 5. Postflop: exato, e o que "exato" custa

Medido no protótipo, contra um range de ~20% (198 combos), enumerando todas as cartas
que faltam — sem amostragem:

| Street | Tempo |
|---|---|
| Flop (C(45,2) runouts por combo) | 0,46s |
| Turn (44 rivers por combo) | 0,23s |
| River (showdown direto) | 0,21s |

Com range de ~50% (462 combos) o flop sobe para 1,05s. Interativo o bastante.

**A contagem de outs sai, e é uma melhoria.** "9 flush + 3 A + 3 K = 15" é folclore:
dupla-conta, ignora outs envenenados, e pressupõe que o herói está atrás. No exemplo
medido (AhKh em Qh7h2c contra 20%) o herói já está em 63,8% e **43 das 47 cartas de
turn o deixam acima de 50%** — a moldura de "contar outs" ensina o oposto do que os
números dizem.

No lugar dela, a **equity exata por carta de turn**. E ela é de graça: a enumeração
do flop já percorre todo par (turn, river), então agrupar por carta de turn no mesmo
passo dá a distribuição inteira sem trabalho adicional. Calculá-la depois, carta a
carta, custaria 10,5s — o mesmo resultado por 20× o preço. Isto é requisito de
implementação, não otimização opcional.

## 6. O range do vilão

**Preflop, push/fold:** vem do equilíbrio (`nash3.Solution3` / `nash.Solution`), que
é o que o motor calcula.

**Postflop:** seed por **cartas de abertura convencionais**, por posição, marcadas na
interface como convenção de mercado e **não** como equilíbrio — porque não há solver
de open/3bet neste projeto e fingir que há seria o erro que este spec existe para
evitar. Sobre o seed, o operador aperta ou alarga na grade 13×13 a cada street.

A interface deve exibir, junto de toda equity postflop, o range que a produziu e sua
contagem de combos. Um número de equity sem o range ao lado é uma afirmação sem
premissa.

## 7. Cache de spots preflop

Um solve 3-handed custa 143s: consulta interativa exige pré-cômputo.

Chave: `(stacks arredondados, payouts, blinds, jogadores)`. Store JSON/npz em
`~/.gambitt/cache/` — **fora do repo**, mesma política de `finding_state` no Stiglitz:
nunca versionar dado de execução.

CLI de pré-cômputo varre uma grade de stacks e popula o cache. O painel consulta; em
falta de cache, oferece resolver na hora com o custo declarado, nunca em silêncio.

Arredondamento de stack é aproximação e o painel diz qual spot exato respondeu — o
operador precisa saber que pediu 12,3bb e recebeu o spot de 12bb.

## 8. Interface

Página única, servida por `http.server` da stdlib. Sem framework, sem CDN, sem
dependência de rede — o painel roda offline.

Layout: entrada de mão e board no topo; grade 13×13 do range do vilão à esquerda;
resultado à direita. O resultado sempre carrega três coisas juntas: o número, o range
que o produziu, e a fonte (equilíbrio resolvido / enumeração exata / convenção).

## 9. Tratamento de erro

Vale a política dos specs anteriores. Especificamente:

- Carta repetida entre mão e board é rejeitada nomeando a carta, nunca silenciada.
- Board de tamanho inválido (1, 2 ou 6+ cartas) é rejeitado.
- Range vazio após remover bloqueadores do board é erro nomeado, não equity zero — a
  mesma lição de `equity3._check_feasible`.
- Falta de cache é informada com o custo do solve, nunca resolvida em silêncio.
- Nenhum caminho da interface devolve `nan`.

## 10. Estratégia de teste

O risco dominante continua sendo o **número silenciosamente errado**, e a lição
acumulada é que fixture simétrico anula a grandeza sob teste (ver o review do 3-handed:
206 testes verdes aceitavam inversão de sinal porque tudo usava stacks iguais).

| Alvo | Âncora |
|---|---|
| Equity postflop | River com board completo tem resposta fechada: comparar contra `eval7` direto, mão a mão, sem enumeração |
| Equity postflop | Degeneração: board vazio tem de reproduzir a matriz preflop 169×169 já verificada por enumeração exata |
| Equity postflop | Bloqueadores: cartas do board saem do range do vilão; um range de AA num board com dois ases tem combos reduzidos |
| Equity por carta de turn | Média ponderada das 47 cartas tem de reproduzir a equity do flop, exatamente |
| Pot odds | Aritmética conferida à mão; fronteira de indiferença testada dos dois lados |
| Cache | Acerto devolve o mesmo objeto que o solve; erro de chave nunca devolve spot de outro stack |
| Interface | Board com carta repetida da mão é erro, não resultado |

Todo teste que afirme uma propriedade deve ser validado por **injeção do bug que ele
existe para pegar**, e nenhum caso de teste pode ser simétrico a ponto de anular a
grandeza medida.

## 11. Riscos

**O range é a premissa, não o cálculo.** A equity postflop é exata *dado* o range, e o
range é um chute do operador. Mitigação: exibi-lo sempre junto do número, com a
contagem de combos, e rotular sua origem.

**Cache desatualizado.** Mudança no motor invalida spots já gravados. Mitigação:
versão do motor na chave; incompatibilidade recomputa em vez de servir número velho.

**Deriva de escopo para uso ao vivo.** O painel é de estudo (§2). Mitigação: não
otimizar para latência-de-mesa e não construir atalhos que só fazem sentido com uma
mão em andamento.

## 12. Marcos

1. **`postflop.py`** — equity exata com board conhecido + distribuição por carta de
   turn no mesmo passo. Puro, testável contra a matriz preflop e contra `eval7`.
2. **`potodds.py`** — pot odds, equity necessária, EV de call. Aritmética pura.
3. **`spotcache.py` + CLI de pré-cômputo** — resolve o custo de 143s.
4. **Servidor e página** — stdlib, offline, grade 13×13.
5. **Seed de ranges convencionais** — tabela estática por posição, rotulada como
   convenção.
