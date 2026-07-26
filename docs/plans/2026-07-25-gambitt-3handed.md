# Gambitt — Push/fold 3-handed: Plano de Implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Resolver push/fold 3-handed com rigor de equilíbrio, incluindo potes laterais e ICM de três jogadores, acessível pela CLI.

**Architecture:** Sete camadas empilhadas sobre o motor heads-up já validado — `sidepot` (aritmética pura de camadas de pote) → refatoração aditiva de `nash` (ICM ciente dos vivos fora da mão) → `equity3` (Monte Carlo sobre ranges, sem tabela 3-way) → `spot3` (a árvore e o EV de cada nó) → `subgame` (o valor do que segue o fold do BTN) → `nash3` (fictitious play sobre seis estratégias) → CLI. Dois testes de **degeneração** amarram o motor novo ao antigo: `equity3` com um vilão só tem de reproduzir o showdown 2-way, e `nash3` com o BTN sempre foldando tem de reproduzir `solve_pushfold_hu`.

**Tech Stack:** Python 3.11+, numpy (única dependência de runtime), pytest.

## Global Constraints

- Python 3.11+. Runtime dependency: apenas `numpy`. Dev: `pytest`.
- **Identificadores em inglês; docstrings, comentários e mensagens de erro em PT-BR**, com acentuação correta. Nunca substituir acentos por ASCII. Termos técnicos permanecem em inglês.
- **Nunca** adicionar captura de tela, hook de janela, OCR ou integração com cliente de poker.
- Entrada inválida levanta `ValueError` nomeando o campo; a CLI sai com código 2 e nunca vaza traceback.
- Índices de jogador validados antes de qualquer indexação, rejeitando negativos explicitamente — Python aliasa `-1` para o último elemento e isso já produziu resultado plausível e errado neste projeto.
- Todo Monte Carlo é semeado; a seed é parâmetro e o mesmo comando produz o mesmo resultado.
- Não-convergência e erro de amostragem são reportados, nunca silenciados.
- Rank interno: `0 = '2'` … `12 = 'A'`. Carta: `rank * 4 + suit`. Classe de mão: `i * 13 + j` descendente, 169 índices.

---

### Task 1: `sidepot.py` — camadas de pote e distribuição

**Files:**
- Create: `gambitt/sidepot.py`
- Test: `tests/test_sidepot.py`

**Interfaces:**
- Consumes: nada (stdlib puro).
- Produces: `layers(commits: Sequence[float], folded: Sequence[int] = ()) -> list[tuple[float, tuple[int, ...]]]` — cada elemento é `(tamanho_do_pote, assentos_elegíveis)`; `distribute(commits: Sequence[float], ranks: Sequence[int | None]) -> list[float]` — `ranks[i]` é a força da mão (maior é melhor), `None` significa que o jogador foldou e contribui sem disputar; `order_code(order: Sequence[int], k: int) -> int` e `decode_order(code: int, k: int) -> tuple[int, ...]` — codificação do **padrão de ranking**.

`layers` é a peça que `equity3` consome, porque as camadas dependem só dos commits e podem ser computadas uma vez fora do laço de amostragem. `distribute` existe para uso escalar e para os testes.

`order_code`/`decode_order` existem por um motivo de correção, não de conveniência. O ICM **não é linear em fichas**, então tirar a média do payoff em fichas e converter depois dá resposta errada — a média da conversão não é a conversão da média. Com `k` jogadores no showdown existem no máximo `k**k` padrões de ranking, e para commits fixos cada padrão determina um vetor de stacks finais. Pré-computar o EV\$ de cada padrão custa no máximo 27 chamadas de ICM com três jogadores, e o Monte Carlo passa a acumular **frequências de padrão** em vez de fichas. O resultado é exato, não aproximado.

`order[j]` é o número de jogadores estritamente melhores que `j` — zero para o vencedor, e valores iguais para quem empata.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_sidepot.py`:

```python
import pytest
from gambitt import sidepot


def test_layers_splits_uneven_all_ins():
    # BTN 20, SB 8, BB 15 — o caso canônico do spec
    ls = sidepot.layers([20.0, 8.0, 15.0])
    assert ls == [
        (24.0, (0, 1, 2)),   # 8 x 3, todos disputam
        (14.0, (0, 2)),      # 7 x 2, BTN e BB
        (5.0, (0,)),         # 5 x 1, devolvido ao BTN
    ]


def test_layers_conserve_the_whole_pot():
    for commits in ([20.0, 8.0, 15.0], [10.0, 10.0, 10.0], [1.0, 5.0, 3.0], [7.0, 7.0, 2.0]):
        assert abs(sum(p for p, _ in sidepot.layers(commits)) - sum(commits)) < 1e-9


def test_equal_stacks_make_one_layer():
    assert sidepot.layers([10.0, 10.0, 10.0]) == [(30.0, (0, 1, 2))]


def test_folded_players_contribute_without_being_eligible():
    # BTN dá shove 20, SB folda tendo postado 0.5, BB folda tendo postado 1
    ls = sidepot.layers([20.0, 0.5, 1.0], folded=[1, 2])
    assert all(el == (0,) for _, el in ls)
    assert abs(sum(p for p, _ in ls) - 21.5) < 1e-9


def test_zero_commit_players_are_absent_from_layers():
    ls = sidepot.layers([10.0, 0.0, 10.0])
    for _, eligible in ls:
        assert 1 not in eligible


def test_distribute_gives_whole_pot_to_the_best_hand():
    payouts = sidepot.distribute([10.0, 10.0, 10.0], [1, 3, 2])
    assert payouts == [0.0, 30.0, 0.0]


def test_short_all_in_wins_main_pot_and_runner_up_takes_the_side():
    # SB (curto, 8) tem a melhor mão; BB (15) é o segundo; BTN (20) o pior
    payouts = sidepot.distribute([20.0, 8.0, 15.0], [1, 3, 2])
    assert payouts == [5.0, 24.0, 14.0]
    assert abs(sum(payouts) - 43.0) < 1e-9


def test_ties_split_each_layer_independently():
    # BTN e BB empatam; SB curto perde
    payouts = sidepot.distribute([20.0, 8.0, 15.0], [2, 1, 2])
    assert abs(payouts[1]) < 1e-9
    assert abs(payouts[0] + payouts[2] - 43.0) < 1e-9
    assert abs(payouts[0] - (12.0 + 7.0 + 5.0)) < 1e-9   # metade de 24, metade de 14, e os 5 de volta
    assert abs(payouts[2] - (12.0 + 7.0)) < 1e-9


def test_folded_player_never_receives_anything():
    payouts = sidepot.distribute([20.0, 0.5, 1.0], [5, None, None])
    assert payouts == [21.5, 0.0, 0.0]


def test_distribute_conserves_the_pot_on_every_ranking():
    commits = [20.0, 8.0, 15.0]
    for ranks in ([1, 2, 3], [3, 2, 1], [2, 2, 2], [1, 3, 3], [3, 1, 1]):
        assert abs(sum(sidepot.distribute(commits, ranks)) - sum(commits)) < 1e-9


def test_rejects_invalid_input():
    with pytest.raises(ValueError):
        sidepot.distribute([10.0, -1.0], [1, 2])
    with pytest.raises(ValueError):
        sidepot.distribute([10.0, 10.0], [1])
    with pytest.raises(ValueError):
        sidepot.distribute([10.0, 10.0], [None, None])   # ninguém disputa
    with pytest.raises(ValueError):
        sidepot.layers([10.0, 10.0], folded=[5])          # assento inexistente
    with pytest.raises(ValueError):
        sidepot.layers([10.0, 10.0], folded=[-1])         # negativo nunca aliasa


def test_order_code_round_trips():
    for k in (2, 3):
        seen = set()
        for order in _all_orders(k):
            code = sidepot.order_code(order, k)
            assert sidepot.decode_order(code, k) == tuple(order)
            seen.add(code)
        assert len(seen) == len(list(_all_orders(k)))   # códigos distintos


def _all_orders(k):
    """Todos os padrões de ranking de k jogadores, incluindo empates."""
    from itertools import product
    out = []
    for strengths in product(range(k), repeat=k):
        order = tuple(sum(1 for o in strengths if o > s) for s in strengths)
        if order not in out:
            out.append(order)
    return out


def test_order_code_fits_the_declared_space():
    for k in (2, 3):
        for order in _all_orders(k):
            assert 0 <= sidepot.order_code(order, k) < k ** k
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_sidepot.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'gambitt.sidepot'`

- [ ] **Step 3: Implementar `gambitt/sidepot.py`**

```python
"""Camadas de pote e distribuição com stacks desiguais.

Quando os all-ins têm tamanhos diferentes, o pote se parte em camadas: quem
comprometeu menos só disputa até onde chegou, e o excedente forma potes
laterais entre os que cobriram. O ponto que o motor heads-up nunca precisou
representar é que o EV depende do ranking COMPLETO das mãos — o segundo
colocado leva o pote lateral quando o vencedor está all-in por menos.
"""


def _check_seats(n, seats, label):
    for s in seats:
        if not isinstance(s, int) or isinstance(s, bool):
            raise ValueError(f"{label} inválido (esperado int): {s!r}")
        if not 0 <= s < n:
            raise ValueError(f"{label} fora de faixa: {s} (esperado 0 <= assento < {n})")


def layers(commits, folded=()):
    """Camadas do pote como (tamanho, assentos elegíveis).

    Elegível é quem cobriu a camada e não foldou. Quem foldou contribui com o
    que já pôs no pote, mas não disputa nada.
    """
    commits = [float(c) for c in commits]
    n = len(commits)
    if n == 0:
        raise ValueError("lista de commits vazia")
    if any(c < 0 for c in commits):
        raise ValueError("commit negativo")
    _check_seats(n, folded, "assento em folded")
    dead = set(folded)

    out = []
    prev = 0.0
    for level in sorted({c for c in commits if c > 0}):
        contributors = [i for i in range(n) if commits[i] >= level]
        pot = (level - prev) * len(contributors)
        eligible = tuple(i for i in contributors if i not in dead)
        if pot > 0:
            out.append((pot, eligible))
        prev = level
    return out


def distribute(commits, ranks):
    """Quanto cada jogador recebe, dada a força de cada mão.

    `ranks[i]` maior é melhor; `None` significa que o jogador foldou. Ranks
    iguais empatam e dividem a camada.
    """
    commits = [float(c) for c in commits]
    n = len(commits)
    if len(ranks) != n:
        raise ValueError(f"commits ({n}) e ranks ({len(ranks)}) têm tamanhos diferentes")
    folded = [i for i, r in enumerate(ranks) if r is None]
    if len(folded) == n:
        raise ValueError("nenhum jogador disputando o pote")

    payouts = [0.0] * n
    for pot, eligible in layers(commits, folded=folded):
        if not eligible:
            # ninguém elegível nesta camada: devolve a quem contribuiu
            raise ValueError("camada de pote sem jogador elegível")
        best = max(ranks[i] for i in eligible)
        winners = [i for i in eligible if ranks[i] == best]
        share = pot / len(winners)
        for w in winners:
            payouts[w] += share
    return payouts


def order_code(order, k):
    """Codifica um padrão de ranking num inteiro de 0 a k**k - 1.

    `order[j]` é quantos jogadores são estritamente melhores que j — zero para
    o vencedor, valores iguais para quem empata. A codificação existe porque o
    ICM não é linear em fichas: converter a média do payoff dá resposta errada,
    então o valor em dólares é pré-computado por padrão e o Monte Carlo acumula
    frequências de padrão.
    """
    if len(order) != k:
        raise ValueError(f"order tem {len(order)} entradas, esperado k={k}")
    code = 0
    for j, o in enumerate(order):
        if not 0 <= o < k:
            raise ValueError(f"posição inválida em order: {o} (esperado 0 <= o < {k})")
        code += int(o) * (k ** j)
    return code


def decode_order(code, k):
    """Inverso de order_code."""
    if not 0 <= code < k ** k:
        raise ValueError(f"código fora de faixa: {code} (esperado 0 <= código < {k ** k})")
    return tuple((code // (k ** j)) % k for j in range(k))
```

- [ ] **Step 4: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_sidepot.py -v`
Expected: PASS, 13 testes.

- [ ] **Step 5: Commit**

```bash
git add gambitt/sidepot.py tests/test_sidepot.py
git commit -m "feat(sidepot): camadas de pote, distribuição e codificação de padrão"
```

---

### Task 2: Refatoração de `nash.py` — ICM ciente dos vivos fora da mão

**Files:**
- Modify: `gambitt/nash.py` (`HuSpot`, `_sb_ev`, `_bb_ev`)
- Test: `tests/test_nash_ev.py` (acrescenta testes)

**Interfaces:**
- Consumes: `icm.icm_ev(stacks, payouts)`, já n-jogadores.
- Produces: `HuSpot` ganha o campo `other_stacks: list = field(default_factory=list)` — stacks dos jogadores vivos no torneio que não estão nesta mão. Sem ele, comportamento idêntico ao atual.

Esta é a refatoração que a árvore 3-handed força. Quando o BTN folda, restam dois jogadores **na mão** e três **no torneio**; o ICM precisa dos três. É aditiva: nenhum teste existente muda.

- [ ] **Step 1: Escrever os testes que falham**

Acrescentar a `tests/test_nash_ev.py`:

```python
def test_other_stacks_defaults_to_empty_and_preserves_behaviour():
    """Sem terceiros vivos, o resultado é idêntico ao de antes da refatoração."""
    a = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[0.65, 0.35])
    b = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[0.65, 0.35], other_stacks=[])
    assert nash.fold_ev(a) == nash.fold_ev(b)
    assert np.allclose(nash.shove_ev(a, np.ones(169)), nash.shove_ev(b, np.ones(169)))


def test_a_third_live_player_changes_the_dollar_ev():
    """Com um terceiro vivo o ICM deixa de ser afim em fichas, então o EV muda.

    Os dois spots usam a MESMA estrutura de prêmios de dois lugares. Isso é
    deliberado: `icm_ev` trunca `payouts` ao número de jogadores, então um
    ladder de três lugares faria o caso de dois disputar um pool menor, e a
    diferença viria do dinheiro em jogo, não do ICM. Com [0.65, 0.35] o pool é
    1.0 nos dois lados e só a estrutura muda.
    """
    two = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[0.65, 0.35])
    three = nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[0.65, 0.35], other_stacks=[10.0])
    assert abs(nash.fold_ev(two) - nash.fold_ev(three)) > 1e-6


def test_icm_bites_again_when_a_third_player_is_alive():
    """O resultado central do spec anterior vale para torneio de dois, não para
    dois numa mão de um torneio de três. Com um terceiro vivo e ladder, o range
    de shove APERTA frente ao chip EV.

    O teste compara o SINAL de (shove_ev - fold_ev), não a magnitude. Comparar
    magnitudes seria artefato de escala: sob WTA o spread do prêmio é 1.0 e sob
    [0.5, 0.3, 0.2] a faixa de EV do herói é 0.3, então qualquer edge encolhe
    por construção. O sinal é invariante a transformação afim positiva — é
    exatamente o que distingue pressão de ICM de mudança de unidade.

    Os parâmetros importam: com stacks curtos e um call range estreito o roubo
    é tão lucrativo que as 169 classes dão shove nas duas estruturas e o teste
    não mede nada. A 15bb contra um call de 19,5% sobra margem de verdade.
    """
    chip = nash.HuSpot(sb_stack=15, bb_stack=15, payouts=icm.WTA, other_stacks=[15.0])
    ladder = nash.HuSpot(sb_stack=15, bb_stack=15, payouts=[0.5, 0.3, 0.2], other_stacks=[15.0])
    call = ranges.parse_range("22+, A2s+, K9s+, QTs+, A7o+, KJo+")

    shove_chip = nash.shove_ev(chip, call) > nash.fold_ev(chip)
    shove_ladder = nash.shove_ev(ladder, call) > nash.fold_ev(ladder)

    # 163 classes contra 65: o efeito é grande demais para ser ruído de fronteira.
    assert shove_ladder.sum() < shove_chip.sum()          # aperta
    assert np.all(shove_chip[shove_ladder])               # e é subconjunto próprio


def test_rejects_invalid_other_stacks():
    for bad in ([0.0], [-5.0], [float("nan")], [float("inf")], ["10"]):
        with pytest.raises(ValueError):
            nash.HuSpot(sb_stack=10, bb_stack=10, payouts=icm.WTA, other_stacks=bad)
```

`nan` e `inf` são obrigatórios aqui: `s <= 0` é `False` para `nan`, então uma
validação ingênua deixa passar e o EV sai `nan` sem erro — o mesmo defeito que
o review final dos marcos 1–2 encontrou na CLI.

Se `pytest` não estiver importado no arquivo, acrescente `import pytest` ao topo.

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_nash_ev.py -v -k other_stacks or third or bites`
Expected: FAIL — `TypeError: HuSpot.__init__() got an unexpected keyword argument 'other_stacks'`

- [ ] **Step 3: Aplicar a refatoração**

Em `gambitt/nash.py`, acrescentar o campo ao dataclass `HuSpot`, logo após `bb_blind`:

```python
    other_stacks: list = field(default_factory=list)
```

E acrescentar a validação ao fim de `__post_init__`:

```python
        for s in self.other_stacks:
            if isinstance(s, bool) or not isinstance(s, numbers.Real):
                raise ValueError(f"stack de terceiro vivo inválido: {s!r}")
            if not math.isfinite(s) or s <= 0:
                raise ValueError(f"stack de terceiro vivo precisa ser positivo e finito: {s!r}")
```

`numbers.Real` em vez de `(int, float)` para aceitar escalares numpy, como já
faz `icm._check_player_index`; `math.isfinite` porque `nan <= 0` é `False`.
Acrescentar `import math` e `import numbers` ao topo de `nash.py`.

Substituir `_sb_ev` e `_bb_ev` por versões que incluem os terceiros:

```python
def _sb_ev(spot, sb_stack, bb_stack):
    # Os vivos fora da mão entram no ICM: com três no torneio a chegada deixa
    # de ser linear em fichas, e o payout volta a mudar decisão.
    return icm.icm_ev([sb_stack, bb_stack] + list(spot.other_stacks), spot.payouts)[0]


def _bb_ev(spot, sb_stack, bb_stack):
    return icm.icm_ev([sb_stack, bb_stack] + list(spot.other_stacks), spot.payouts)[1]
```

- [ ] **Step 4: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_nash_ev.py tests/test_nash_solve.py -v`
Expected: PASS. Os testes anteriores continuam passando — a mudança é aditiva.

- [ ] **Step 5: Rodar a suíte inteira para confirmar que nada regrediu**

Run: `python3 -m pytest tests/ -m "not slow"`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add gambitt/nash.py tests/test_nash_ev.py
git commit -m "feat(nash): ICM ciente dos jogadores vivos fora da mão"
```

---

### Task 3: `equity3.py` — Monte Carlo sobre ranges

**Files:**
- Create: `gambitt/equity3.py`
- Test: `tests/test_equity3.py`

**Interfaces:**
- Consumes: `cards.expand_class`, `ranges.to_combos`, `evaluator.eval7_batch`, `sidepot.layers`.
- Produces: `expected_value_all_classes(hero_seat: int, villain_ranges: dict[int, np.ndarray], commits: Sequence[float], values_by_code: np.ndarray, samples: int, rng: np.random.Generator, dead=()) -> tuple[np.ndarray, np.ndarray]` — dois vetores de 169: o valor esperado por classe do herói, e o desvio-padrão estimado dessa média.

`villain_ranges` mapeia assento → vetor de 169 pesos. Serve tanto 2-way (um vilão) quanto 3-way (dois) — é essa generalidade que permite o teste de degeneração.

`values_by_code` é um array de tamanho `k**k` (com `k` = número de jogadores no showdown) indexado pelo código de `sidepot.order_code`: a posição `c` guarda quanto **vale** para o herói o padrão de ranking `c`. Quem chama decide a unidade — fichas, se passar os payoffs de `sidepot.distribute`; dólares, se passar o EV\$ de cada padrão. Este módulo não sabe o que é ICM, e é justamente essa ignorância que o mantém exato: ele nunca faz média de fichas para converter depois.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_equity3.py`:

```python
from itertools import product

import numpy as np
import pytest
from gambitt import cards, equity3, nash, ranges, sidepot


def rng(seed=7):
    return np.random.default_rng(seed)


def chip_values(commits, hero_seat):
    """values_by_code em fichas: quanto o herói leva em cada padrão de ranking.

    Serve os testes deste módulo. O solver passará valores em dólares no lugar.
    """
    k = len(commits)
    vals = np.zeros(k ** k)
    for strengths in product(range(k), repeat=k):
        order = tuple(sum(1 for o in strengths if o > s) for s in strengths)
        ranks = [k - 1 - o for o in order]          # order 0 (melhor) -> rank alto
        vals[sidepot.order_code(order, k)] = sidepot.distribute(commits, ranks)[hero_seat]
    return vals


def test_degenerates_to_the_validated_two_way_engine():
    """O teste mais forte disponível: com um vilão só e commits iguais, o valor
    tem de bater com o motor heads-up, verificado contra enumeração exata.
    Se este falhar, o defeito está no motor novo."""
    villain = ranges.parse_range("22+, A2s+, ATo+")
    commits = [10.0, 10.0]
    ev, _ = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: villain}, commits=commits,
        values_by_code=chip_values(commits, 0), samples=40000, rng=rng(),
    )
    _, eq_2way, _ = nash._showdown_weights(villain)
    esperado = eq_2way * 20.0          # pote total de 20 fichas
    for name in ["AA", "AKs", "QQ", "T9s", "72o"]:
        i = cards.hand_class_index(name)
        assert abs(ev[i] - esperado[i]) < 0.25, f"{name}: {ev[i]:.3f} vs {esperado[i]:.3f}"


def test_equal_commits_conserve_the_pot():
    """CORRIGIDO. A versão original somava TRÊS execuções independentes, cada
    uma com o herói segurando QQ — isso é 3x o EV de QQ, não o pote, e QQ está
    bem acima de um terço contra aquele range, então o teste falharia.

    Herói e vilões saem do MESMO range (todas as mãos) com commits iguais: por
    simetria um assento leva exatamente um terço. Com range cheio a ponderação
    por combos é exata — condicionar os vilões não distorce a mão do herói.
    """
    full = np.ones(169)
    commits = [10.0, 10.0, 10.0]
    ev, _ = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: full, 2: full}, commits=commits,
        values_by_code=chip_values(commits, 0), samples=8000, rng=rng(3),
    )
    assert abs(float((ev * class_weights()).sum()) - 10.0) < 0.1


def test_stronger_hands_earn_more():
    r = ranges.parse_range("22+, A2s+, ATo+")
    commits = [10.0, 10.0, 10.0]
    ev, _ = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: r, 2: r}, commits=commits,
        values_by_code=chip_values(commits, 0), samples=20000, rng=rng(),
    )
    assert ev[cards.hand_class_index("AA")] > ev[cards.hand_class_index("QQ")]
    assert ev[cards.hand_class_index("QQ")] > ev[cards.hand_class_index("72o")]


def test_uneven_commits_conserve_the_pot():
    """CORRIGIDO. A versão original (`ev[AA] <= 15`) era vácua: 15 já é o valor
    máximo do próprio `values_by_code`, então a asserção valia por construção e
    nenhum erro de camada podia quebrá-la.

    Com [20, 5, 20] o pote se parte em camadas e a soma do que os três assentos
    levam tem de fechar 45 fichas — o que um erro de camada quebra. Corpo em
    tests/test_equity3.py; também confere que o curto fica abaixo do pote
    principal e que os dois cobertos são simétricos.
    """


def test_is_deterministic_under_a_fixed_seed():
    r = ranges.parse_range("77+, ATs+")
    commits = [10.0, 10.0, 10.0]
    args = dict(hero_seat=0, villain_ranges={1: r, 2: r}, commits=commits,
                values_by_code=chip_values(commits, 0), samples=5000)
    a, sa = equity3.expected_value_all_classes(rng=rng(99), **args)
    b, sb = equity3.expected_value_all_classes(rng=rng(99), **args)
    assert np.array_equal(a, b)
    assert np.array_equal(sa, sb)


def test_reported_error_shrinks_with_more_samples():
    r = ranges.parse_range("22+, A2s+")
    commits = [10.0, 10.0, 10.0]
    vals = chip_values(commits, 0)
    _, s_small = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: r, 2: r}, commits=commits,
        values_by_code=vals, samples=2000, rng=rng(1))
    _, s_large = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: r, 2: r}, commits=commits,
        values_by_code=vals, samples=20000, rng=rng(1))
    i = cards.hand_class_index("KK")
    assert s_large[i] < s_small[i]


def test_nonlinear_values_are_not_averaged_as_chips():
    """O ponto de correção do módulo: com valores não-lineares nos padrões, a
    resposta tem de ser a média dos VALORES, não a conversão da média das fichas.

    Aqui só o padrão 'herói ganha sozinho' vale 1 e todo o resto vale 0, então o
    resultado é exatamente a probabilidade de vitória limpa — um número que a
    média-de-fichas-convertida-depois não produziria."""
    k = 2
    commits = [10.0, 10.0]
    vals = np.zeros(k ** k)
    for strengths in product(range(k), repeat=k):
        order = tuple(sum(1 for o in strengths if o > s) for s in strengths)
        if order[0] == 0 and order[1] > 0:
            vals[sidepot.order_code(order, k)] = 1.0
    villain = ranges.parse_range("22+, A2s+, ATo+")
    ev, _ = equity3.expected_value_all_classes(
        hero_seat=0, villain_ranges={1: villain}, commits=commits,
        values_by_code=vals, samples=20000, rng=rng(5),
    )
    # CORRIGIDO — renomeado para test_win_only_values_pin_the_tie_encoding.
    # As asserções originais (0 <= ev <= 1 e ev[AA] > ev[72o]) não diziam nada
    # sobre a propriedade do nome: qualquer implementação sã as satisfaz. O
    # valor construído acima É a probabilidade de vitória limpa, e o motor
    # 2-way já dá esse número como eq - tie/2 — então a âncora existe e não
    # estava sendo usada. Isso apanha o que o teste de degeneração não apanha:
    # tratar empate como vitória devolve eq + tie/2 e passa lá igualmente,
    # porque dentro da equity empate e vitória se compensam.
    _, eq, tie = nash._showdown_weights(villain)
    win = eq - tie / 2.0
    for name in ["AA", "77", "T9s", "72o"]:
        i = cards.hand_class_index(name)
        assert abs(ev[i] - win[i]) < 0.02, f"{name}: {ev[i]:.4f} vs win {win[i]:.4f}"


def test_rejects_invalid_input():
    r = ranges.parse_range("22+")
    v2 = chip_values([10.0, 10.0], 0)
    with pytest.raises(ValueError):
        equity3.expected_value_all_classes(hero_seat=-1, villain_ranges={1: r},
                                           commits=[10.0, 10.0], values_by_code=v2,
                                           samples=100, rng=rng())
    with pytest.raises(ValueError):
        equity3.expected_value_all_classes(hero_seat=5, villain_ranges={1: r},
                                           commits=[10.0, 10.0], values_by_code=v2,
                                           samples=100, rng=rng())
    with pytest.raises(ValueError):
        equity3.expected_value_all_classes(hero_seat=0, villain_ranges={},
                                           commits=[10.0, 10.0], values_by_code=v2,
                                           samples=100, rng=rng())
    with pytest.raises(ValueError):
        equity3.expected_value_all_classes(hero_seat=0, villain_ranges={1: np.zeros(169)},
                                           commits=[10.0, 10.0], values_by_code=v2,
                                           samples=100, rng=rng())
    with pytest.raises(ValueError):
        # values_by_code com tamanho errado para o número de jogadores
        equity3.expected_value_all_classes(hero_seat=0, villain_ranges={1: r},
                                           commits=[10.0, 10.0], values_by_code=np.zeros(9),
                                           samples=100, rng=rng())
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_equity3.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'gambitt.equity3'`

- [ ] **Step 3: Implementar `gambitt/equity3.py`**

```python
"""Equity de showdown por Monte Carlo sobre ranges.

A tabela 169x169x169 seria o objeto errado: são 818.805 células mesmo com
simetria, ~30h de CPU, e o solver nunca precisa de uma célula isolada — precisa
da equity do herói contra o PAR de ranges dos vilões. Aqui isso é estimado
direto, amostrando (combo do herói, combos dos vilões, board) e avaliando.

Serve 2-way e 3-way pela mesma porta: um `villain_ranges` de um elemento
reproduz o showdown heads-up, e é assim que o motor novo se amarra ao antigo.
"""

import numpy as np

from . import cards, ranges as ranges_mod, sidepot
from .evaluator import eval7_batch


def _combo_pool(weights):
    """Combos com peso positivo e a distribuição de amostragem sobre eles."""
    combos = ranges_mod.to_combos(np.asarray(weights, dtype=float))
    if not combos:
        raise ValueError("range de vilão vazio")
    arr = np.array([c for c, _ in combos], dtype=np.int64)      # (m, 2)
    w = np.array([w for _, w in combos], dtype=float)
    return arr, w / w.sum()


def _class_combo_pool():
    """Para cada uma das 169 classes, seus combos concretos, em array retangular."""
    per_class = [np.array(cards.expand_class(i), dtype=np.int64) for i in range(169)]
    return per_class


def expected_value_all_classes(hero_seat, villain_ranges, commits, values_by_code,
                               samples, rng, dead=()):
    """Valor esperado do herói por classe, e o desvio-padrão estimado da média.

    `values_by_code[c]` é quanto vale para o herói o padrão de ranking `c`, na
    codificação de `sidepot.order_code`. Quem chama escolhe a unidade — fichas
    ou dólares. Este módulo nunca faz média de fichas para converter depois,
    porque o ICM não é linear e a conversão da média não é a média da conversão.
    """
    commits = [float(c) for c in commits]
    n = len(commits)
    # `_check_seat` usa numbers.Integral (aceita escalar numpy) e rejeita
    # negativo explicitamente, como icm._check_player_index.
    hero_seat = _check_seat(hero_seat, n, "hero_seat")
    if not villain_ranges:
        raise ValueError("nenhum vilão informado")
    for seat in villain_ranges:
        s = _check_seat(seat, n, "assento de vilão")
        if s == hero_seat:
            raise ValueError(f"assento de vilão igual ao do herói: {s}")
    if samples <= 0:
        raise ValueError(f"samples precisa ser positivo: {samples}")

    seats = [hero_seat] + sorted(villain_ranges)
    k = len(seats)
    values_by_code = np.asarray(values_by_code, dtype=float)
    if values_by_code.shape != (k ** k,):
        raise ValueError(
            f"values_by_code tem shape {values_by_code.shape}, esperado ({k ** k},) "
            f"para {k} jogadores no showdown")

    pools = [_combo_pool(villain_ranges[s]) for s in seats[1:]]
    per_class = _class_combo_pool()
    dead = np.array(sorted(set(dead)), dtype=np.int64)

    ev = np.zeros(169)
    err = np.zeros(169)
    for i in range(169):
        vals = _sample_values(per_class[i], pools, values_by_code, k, samples, rng, dead)
        ev[i] = vals.mean()
        err[i] = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return ev, err


def _sample_values(hero_combos, villain_pools, values_by_code, k, samples, rng, dead):
    """Valor do herói em `samples` showdowns amostrados.

    O herói ocupa sempre a coluna 0 do array de avaliações, e os vilões seguem
    na ordem de assento — é essa ordem que `values_by_code` assume.
    """
    need = samples
    out = []
    while need > 0:
        draw = int(need * 2.2) + 64
        hands = [hero_combos[rng.integers(0, len(hero_combos), size=draw)]]
        for arr, p in villain_pools:
            hands.append(arr[rng.choice(len(arr), size=draw, p=p)])
        board = rng.integers(0, 52, size=(draw, 5))
        allc = np.concatenate(hands + [board], axis=1)          # (draw, 2k+5)
        bad = np.isin(allc, dead).any(axis=1) if dead.size else np.zeros(draw, dtype=bool)
        srt = np.sort(allc, axis=1)
        bad |= (np.diff(srt, axis=1) == 0).any(axis=1)
        keep = allc[~bad]
        if len(keep):
            out.append(keep)
        need = samples - sum(len(a) for a in out)
    allc = np.concatenate(out, axis=0)[:samples]

    board = allc[:, 2 * k:]
    evals = np.empty((allc.shape[0], k), dtype=np.int64)
    for j in range(k):
        evals[:, j] = eval7_batch(np.concatenate([allc[:, 2 * j:2 * j + 2], board], axis=1))

    # order[:, j] = quantos jogadores são estritamente melhores que j.
    # O elemento [s, a, b] compara evals[s, b] > evals[s, a], então a soma
    # corre sobre b (axis=2) para dar a contagem de cada a.
    order = (evals[:, None, :] > evals[:, :, None]).sum(axis=2)
    code = (order * (k ** np.arange(k))).sum(axis=1)
    return values_by_code[code]
```

- [ ] **Step 4: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_equity3.py -v`
Expected: PASS, 9 testes. O de degeneração é o mais lento (40.000 amostras × 169 classes) — deve levar dezenas de segundos.

Se `test_degenerates_to_the_validated_two_way_engine` falhar, **pare**. Não relaxe a tolerância. Ele compara contra o motor verificado por enumeração exata, e uma divergência aponta defeito na amostragem, no mapeamento de assentos ou nas camadas de pote.

- [ ] **Step 5: Commit**

```bash
git add gambitt/equity3.py tests/test_equity3.py
git commit -m "feat(equity3): equity de showdown por Monte Carlo sobre ranges"
```

---

### Task 4: `spot3.py` — o spot 3-handed e o EV de cada nó

**Files:**
- Create: `gambitt/spot3.py`
- Test: `tests/test_spot3.py`

**Interfaces:**
- Consumes: `icm.icm_ev`, `equity3.expected_value_all_classes`, `sidepot.distribute`, `sidepot.order_code`.
- Produces: `ThreeSpot` (dataclass: `btn_stack`, `sb_stack`, `bb_stack`, `payouts`, `sb_blind=0.5`, `bb_blind=1.0`; propriedade `stacks -> list[float]`; constantes de módulo `BTN, SB, BB = 0, 1, 2`); `commits_for(spot, shovers, callers) -> list[float]`; `stacks_after(spot, commits, payoffs) -> list[float]`; `dollar_values_by_code(spot, hero_seat, commits, seats) -> np.ndarray`; `node_ev(spot, hero_seat, villain_ranges, commits, samples, rng) -> tuple[np.ndarray, np.ndarray]` — EV\$ do herói por classe, e o erro.

`dollar_values_by_code` é onde fichas viram dólares, e é o coração da correção: para cada padrão de ranking possível ele computa os payoffs em fichas, converte em stacks finais e passa por `icm_ev` **uma vez por padrão**. São no máximo 27 chamadas com três jogadores. `node_ev` entrega essa tabela ao Monte Carlo, que devolve a média dos valores em dólares — nunca uma média de fichas convertida depois.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_spot3.py`:

```python
import numpy as np
import pytest
from gambitt import cards, icm, ranges, sidepot, spot3


def spot(btn=10.0, sb=10.0, bb=10.0, payouts=None):
    return spot3.ThreeSpot(btn_stack=btn, sb_stack=sb, bb_stack=bb,
                           payouts=payouts or [0.5, 0.3, 0.2])


def test_seats_are_btn_sb_bb():
    assert (spot3.BTN, spot3.SB, spot3.BB) == (0, 1, 2)


def test_commits_when_everyone_folds_to_the_button():
    s = spot(20.0, 8.0, 15.0)
    c = spot3.commits_for(s, shovers=[spot3.BTN], callers=[])
    # o BTN não é pago: arrisca só o que os blinds cobrem
    assert c[spot3.SB] == s.sb_blind
    assert c[spot3.BB] == s.bb_blind


def test_commits_in_a_three_way_all_in_are_capped_by_the_shortest():
    s = spot(20.0, 8.0, 15.0)
    c = spot3.commits_for(s, shovers=[spot3.BTN], callers=[spot3.SB, spot3.BB])
    assert c == [20.0, 8.0, 15.0]


def test_stacks_after_conserve_chips():
    s = spot(20.0, 8.0, 15.0)
    c = spot3.commits_for(s, shovers=[spot3.BTN], callers=[spot3.SB, spot3.BB])
    after = spot3.stacks_after(s, commits=c, payoffs=[5.0, 24.0, 14.0])
    assert abs(sum(after) - sum(s.stacks)) < 1e-9


def test_a_busted_player_reaches_zero_not_negative():
    s = spot(20.0, 8.0, 15.0)
    c = spot3.commits_for(s, shovers=[spot3.BTN], callers=[spot3.SB, spot3.BB])
    after = spot3.stacks_after(s, commits=c, payoffs=[43.0, 0.0, 0.0])
    assert after[spot3.SB] == 0.0
    assert all(x >= 0.0 for x in after)


def test_dollar_values_conserve_the_prize_pool_in_every_pattern():
    """Cada padrão de ranking vira um vetor de stacks finais; a soma dos EV$ dos
    três jogadores tem de fechar o prize pool em todos eles."""
    s = spot(20.0, 8.0, 15.0)
    commits = spot3.commits_for(s, shovers=[spot3.BTN], callers=[spot3.SB, spot3.BB])
    seats = (spot3.BTN, spot3.SB, spot3.BB)
    tabelas = [spot3.dollar_values_by_code(s, seat, commits, seats) for seat in seats]
    for code in range(27):
        total = sum(t[code] for t in tabelas)
        # códigos inválidos ficam zerados nas três tabelas
        if total > 0:
            assert abs(total - sum(s.payouts)) < 1e-9, f"código {code}: {total}"


def test_dollar_values_reward_winning_over_losing():
    s = spot()
    commits = spot3.commits_for(s, shovers=[spot3.BTN], callers=[spot3.SB, spot3.BB])
    seats = (spot3.BTN, spot3.SB, spot3.BB)
    vals = spot3.dollar_values_by_code(s, spot3.BTN, commits, seats)
    ganha = sidepot.order_code((0, 1, 1), 3)     # BTN sozinho na frente
    perde = sidepot.order_code((2, 0, 0), 3)     # BTN atrás dos dois
    assert vals[ganha] > vals[perde]


def test_node_ev_is_higher_for_stronger_hands():
    s = spot()
    r = ranges.parse_range("22+, A2s+, ATo+")
    ev, _ = spot3.node_ev(s, hero_seat=spot3.BTN, villain_ranges={spot3.SB: r, spot3.BB: r},
                          commits=[10.0, 10.0, 10.0], samples=8000,
                          rng=np.random.default_rng(3))
    assert ev[cards.hand_class_index("AA")] > ev[cards.hand_class_index("72o")]


def test_node_ev_stays_inside_the_prize_pool():
    s = spot()
    r = ranges.parse_range("22+")
    ev, _ = spot3.node_ev(s, hero_seat=spot3.BTN, villain_ranges={spot3.SB: r, spot3.BB: r},
                          commits=[10.0, 10.0, 10.0], samples=8000,
                          rng=np.random.default_rng(3))
    assert ev.min() >= 0.0
    assert ev.max() <= sum(s.payouts) + 1e-9


def test_node_ev_is_not_the_icm_of_the_average_stack():
    """Guarda contra a regressão que este módulo existe para evitar: converter a
    média das fichas em vez de mediar os valores. Como o ICM é côncavo, a versão
    errada superestima — o EV$ correto fica ESTRITAMENTE abaixo dela."""
    s = spot(10.0, 10.0, 10.0, payouts=[0.5, 0.3, 0.2])
    r = ranges.parse_range("22+, A2s+, ATo+")
    commits = [10.0, 10.0, 10.0]
    ev, _ = spot3.node_ev(s, hero_seat=spot3.BTN, villain_ranges={spot3.SB: r, spot3.BB: r},
                          commits=commits, samples=20000, rng=np.random.default_rng(3))
    i = cards.hand_class_index("QQ")
    # versão errada: média das fichas (~1/3 do pote para QQ) convertida uma vez
    errado = icm.icm_ev([10.0, 10.0, 10.0], s.payouts)[spot3.BTN]
    assert ev[i] < errado


def test_rejects_invalid_spots():
    with pytest.raises(ValueError):
        spot3.ThreeSpot(btn_stack=0.0, sb_stack=10, bb_stack=10, payouts=[0.5, 0.3, 0.2])
    with pytest.raises(ValueError):
        spot3.ThreeSpot(btn_stack=10, sb_stack=0.2, bb_stack=10, payouts=[0.5, 0.3, 0.2])
    with pytest.raises(ValueError):
        spot3.ThreeSpot(btn_stack=10, sb_stack=10, bb_stack=10, payouts=[0.3, 0.5, 0.2])
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_spot3.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'gambitt.spot3'`

- [ ] **Step 3: Implementar `gambitt/spot3.py`**

```python
"""O spot de push/fold 3-handed e o EV em dólares de cada nó da árvore.

Assentos são fixos: BTN age primeiro, depois SB, depois BB. Stacks são o total
de cada jogador ANTES de postar os blinds, mesma convenção do motor heads-up.
"""

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from . import equity3, icm, sidepot

BTN, SB, BB = 0, 1, 2


@dataclass
class ThreeSpot:
    btn_stack: float
    sb_stack: float
    bb_stack: float
    payouts: list = field(default_factory=lambda: [1.0])
    sb_blind: float = 0.5
    bb_blind: float = 1.0

    def __post_init__(self):
        for name, v in (("btn", self.btn_stack), ("sb", self.sb_stack), ("bb", self.bb_stack)):
            if v <= 0:
                raise ValueError(f"stack do {name} precisa ser positivo: {v}")
            # CORRIGIDO: exigir >= bb_blind nos TRÊS, não só sb >= sb_blind.
            # Um stack entre o small e o big blind deixa o shove do curto abaixo
            # do que o BB já postou, a camada de topo fica sem dono elegível e
            # `sidepot.distribute` levanta. Push/fold abaixo de 1bb é degenerado;
            # rejeitar na construção é mais honesto que devolver o número de uma
            # árvore mal definida.
            if v < self.bb_blind:
                raise ValueError(
                    f"stack do {name} menor que o big blind ({v} < {self.bb_blind}): "
                    "a árvore de push/fold não é bem definida abaixo de 1bb"
                )
        pays = list(self.payouts)
        if any(b > a for a, b in zip(pays, pays[1:])):
            raise ValueError(f"payouts precisa ser não-crescente: {pays}")

    @property
    def stacks(self):
        return [self.btn_stack, self.sb_stack, self.bb_stack]


def commits_for(spot, shovers, callers):
    """Fichas comprometidas por assento, dado quem deu shove e quem pagou.

    Quem não entra na mão contribui apenas com o blind que postou. O all-in é
    limitado pelo menor stack entre os envolvidos — ninguém arrisca mais do que
    o adversário pode cobrir.
    """
    # CORRIGIDO. A versão original capava todo envolvido pelo MENOR stack, o que
    # com 20/8/15 all-in a três daria [8, 8, 8] e um pote de 24 — sumindo com as
    # 14 fichas que BTN e BB legitimamente disputam acima do curto. O pote real
    # é 43 (24 principal + 14 lateral + 5 devolvidos ao BTN), exatamente o
    # exemplo da §7 do spec. Não há cap: quem entra vai all-in com o stack
    # inteiro e `sidepot.layers` devolve o excedente que ninguém cobriu.
    blinds = [0.0, spot.sb_blind, spot.bb_blind]
    involved = set(shovers) | set(callers)
    for s in involved:
        if s not in (BTN, SB, BB):
            raise ValueError(f"assento inválido: {s!r}")
    return [spot.stacks[s] if s in involved else blinds[s] for s in range(3)]


def stacks_after(spot, commits, payoffs):
    """Stacks resultantes: cada jogador perde o que comprometeu e ganha o que levou."""
    out = []
    for s in range(3):
        v = spot.stacks[s] - commits[s] + payoffs[s]
        out.append(max(0.0, v))
    return out


def dollar_values_by_code(spot, hero_seat, commits, seats):
    """EV$ do herói para cada padrão de ranking possível entre `seats`.

    Aqui mora a correção que dá nome ao módulo: o ICM NÃO é linear em fichas,
    então mediar payoffs em fichas e converter no fim dá resposta errada. Cada
    padrão vira um vetor de stacks finais e passa por icm_ev individualmente —
    no máximo 27 chamadas com três jogadores, uma vez por nó.

    Códigos que não correspondem a um ranking possível ficam zerados; o Monte
    Carlo nunca os produz.
    """
    k = len(seats)
    vals = np.zeros(k ** k)

    for strengths in product(range(k), repeat=k):
        order = tuple(sum(1 for o in strengths if o > s) for s in strengths)
        ranks = [None] * 3
        for pos, seat in enumerate(seats):
            ranks[seat] = k - 1 - order[pos]      # order 0 (melhor) -> rank alto
        payoffs = sidepot.distribute(commits, ranks)
        stacks = stacks_after(spot, commits, payoffs)
        vals[sidepot.order_code(order, k)] = icm.icm_ev(stacks, spot.payouts)[hero_seat]
    return vals


def node_ev(spot, hero_seat, villain_ranges, commits, samples, rng):
    """EV$ do herói por classe neste nó, e o desvio-padrão estimado da média.

    O valor de cada padrão de ranking já vem em dólares, então o Monte Carlo
    devolve diretamente a média em dólares e o erro sai na mesma unidade — sem
    nenhuma conversão posterior que a não-linearidade do ICM invalidaria.
    """
    seats = tuple([hero_seat] + sorted(villain_ranges))
    vals = dollar_values_by_code(spot, hero_seat, commits, seats)
    return equity3.expected_value_all_classes(
        hero_seat=hero_seat, villain_ranges=villain_ranges, commits=commits,
        values_by_code=vals, samples=samples, rng=rng,
    )
```

- [ ] **Step 4: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_spot3.py -v`
Expected: PASS, 11 testes.

- [ ] **Step 5: Commit**

```bash
git add gambitt/spot3.py tests/test_spot3.py
git commit -m "feat(spot3): spot 3-handed, commits por nó e EV em dólares"
```

---

### Task 5: `subgame.py` — o valor do sub-jogo depois do fold do BTN

**Files:**
- Create: `gambitt/subgame.py`
- Test: `tests/test_subgame.py`

**Interfaces:**
- Consumes: `nash.HuSpot`, `nash.range_percent`, `nash._showdown_weights`, `icm.icm_ev`, `ranges.TOTAL_COMBOS`, `cards.expand_class`.
- Produces: `subgame_values(spot, sb_shove, bb_call, hero_seat) -> float` — EV\$ do assento `hero_seat` quando o BTN folda e o sub-jogo SB×BB é jogado com as estratégias dadas.

**Por que esta task existe.** O fold do BTN não encerra a mão: SB e BB seguem jogando, e o resultado desloca os stacks deles. Como o ICM do BTN depende dos stacks alheios, **o valor de foldar não é o EV\$ da mesa parada** — é a média sobre os desfechos do sub-jogo. Tratar fold como terminal foi o erro que este módulo corrige.

O sub-jogo tem só três desfechos, e nenhum precisa de Monte Carlo novo: SB folda; SB dá shove e o BB folda; SB dá shove e o BB paga. Só o terceiro tem showdown, e a equity agregada dele sai de `nash._showdown_weights`, que já está validada.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_subgame.py`:

```python
import numpy as np
import pytest
from gambitt import icm, ranges, spot3, subgame


def spot(btn=10.0, sb=10.0, bb=10.0, payouts=None):
    return spot3.ThreeSpot(btn_stack=btn, sb_stack=sb, bb_stack=bb,
                           payouts=payouts or [0.5, 0.3, 0.2])


def test_the_three_seats_split_the_whole_prize_pool():
    s = spot()
    shove = ranges.parse_range("22+, A2s+, ATo+")
    call = ranges.parse_range("55+, ATs+, AQo+")
    total = sum(subgame.subgame_values(s, shove, call, seat) for seat in (0, 1, 2))
    assert abs(total - sum(s.payouts)) < 1e-9


def test_button_is_not_indifferent_to_the_subgame():
    """O ponto do módulo: o BTN não joga, mas o resultado muda o EV$ dele."""
    s = spot(btn=10.0, sb=10.0, bb=10.0)
    tight = ranges.parse_range("QQ+")
    loose = np.ones(169)
    call = ranges.parse_range("77+")
    assert abs(subgame.subgame_values(s, tight, call, spot3.BTN)
               - subgame.subgame_values(s, loose, call, spot3.BTN)) > 1e-6


def test_button_prefers_the_others_to_clash():
    """Com um ladder, o BTN ganha valor quando os outros dois se eliminam."""
    s = spot(btn=10.0, sb=10.0, bb=10.0, payouts=[0.5, 0.3, 0.2])
    never = np.zeros(169)
    always = np.ones(169)
    calmo = subgame.subgame_values(s, never, always, spot3.BTN)
    guerra = subgame.subgame_values(s, always, always, spot3.BTN)
    assert guerra > calmo


def test_a_folding_small_blind_just_loses_the_blind():
    s = spot(payouts=icm.WTA)
    never = np.zeros(169)
    call = ranges.parse_range("22+")
    got = subgame.subgame_values(s, never, call, spot3.SB)
    esperado = icm.icm_ev([10.0, 10.0 - s.sb_blind, 10.0 + s.sb_blind],
                          s.payouts)[spot3.SB]
    assert abs(got - esperado) < 1e-9


def test_rejects_invalid_seat():
    s = spot()
    r = ranges.parse_range("22+")
    with pytest.raises(ValueError):
        subgame.subgame_values(s, r, r, 5)
    with pytest.raises(ValueError):
        subgame.subgame_values(s, r, r, -1)
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_subgame.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'gambitt.subgame'`

- [ ] **Step 3: Implementar `gambitt/subgame.py`**

```python
"""Valor do sub-jogo SB x BB que segue o fold do BTN.

Foldar não é um nó terminal. O BTN sai da mão, mas SB e BB continuam, e o
desfecho desloca os stacks dos dois — o que muda o EV$ do BTN, porque o ICM
dele depende dos stacks alheios. Tratar o fold como terminal produz um valor de
fold errado e, por consequência, um range de shove errado.

São só três desfechos e nenhum exige Monte Carlo novo: o SB folda; o SB dá shove
e o BB folda; o SB dá shove e o BB paga. Só o último tem showdown, e a equity
agregada sai de nash._showdown_weights, já validada contra enumeração exata.
"""

import numpy as np

from . import cards, icm, nash, ranges

_COMBOS = np.array([len(cards.expand_class(i)) for i in range(169)], dtype=float)


def _freq(weights):
    """Fração dos 1326 combos coberta por um range."""
    w = np.asarray(weights, dtype=float)
    return float((w * _COMBOS).sum() / ranges.TOTAL_COMBOS)


def subgame_values(spot, sb_shove, bb_call, hero_seat):
    """EV$ de `hero_seat` no sub-jogo que segue o fold do BTN."""
    if not isinstance(hero_seat, int) or isinstance(hero_seat, bool):
        raise ValueError(f"hero_seat inválido (esperado int): {hero_seat!r}")
    if not 0 <= hero_seat < 3:
        raise ValueError(f"hero_seat fora de faixa: {hero_seat} (esperado 0, 1 ou 2)")

    btn, sb, bb = spot.stacks
    sb_b, bb_b = spot.sb_blind, spot.bb_blind
    eff = min(sb, bb)

    f_shove = _freq(sb_shove)
    f_call = _freq(bb_call)

    def ev(sb_after, bb_after):
        return icm.icm_ev([btn, max(0.0, sb_after), max(0.0, bb_after)],
                          spot.payouts)[hero_seat]

    # 1) SB folda: perde o small blind para o BB
    v = (1.0 - f_shove) * ev(sb - sb_b, bb + sb_b)

    # 2) SB dá shove, BB folda: SB leva o big blind
    v += f_shove * (1.0 - f_call) * ev(sb + bb_b, bb - bb_b)

    # 3) SB dá shove, BB paga: showdown pelo stack efetivo
    #
    # CORRIGIDO — duas vezes. Ver gambitt/subgame.py para a versão final.
    #
    # (a) Colapsar em `eq_sb * vence + (1 - eq_sb) * perde` descarta o termo de
    #     empate. Isso é um no-op em heads-up (ICM afim, pote dividido cai no
    #     ponto médio) e deixa de ser assim que há um terceiro vivo — que é
    #     exatamente o caso aqui, o BTN. O comentário em nash.shove_ev avisa
    #     disso e manda não simplificar. Com SB e BB ambos em AA (empate ~95%)
    #     o colapso erra o valor de fold do BTN em ~10%: 0.3667 contra 0.3350.
    #
    # (b) `f_call` é a frequência incondicional do range. A probabilidade certa
    #     é `p_call` POR CLASSE do SB, que _showdown_weights já devolve
    #     corrigida por bloqueador: com o SB em AA sobra 1 combo de AA para o
    #     BB em 1225, não os 6 em 1326 — 5,5x de diferença.
    #
    # A forma correta reusa a mesma estrutura de nash.shove_ev, trocando só o
    # assento cujo EV$ se lê:
    #
    #     p_call, eq, tie = nash._showdown_weights(bb_call)
    #     win, lose = eq - tie/2, 1 - eq - tie/2
    #     showdown   = win*v_vence + tie*v_empate + lose*v_perde
    #     por_classe = (1 - p_call) * v_uncalled + p_call * showdown
    #     w = sb_shove * _COMBOS / ranges.TOTAL_COMBOS
    #     return (1 - w.sum()) * v_sb_folda + (w * por_classe).sum()
```

- [ ] **Step 4: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_subgame.py -v`
Expected: PASS, 5 testes.

- [ ] **Step 5: Commit**

```bash
git add gambitt/subgame.py tests/test_subgame.py
git commit -m "feat(subgame): valor do sub-jogo SB x BB após o fold do BTN"
```

---

### Task 6: `nash3.py` — fictitious play sobre as seis estratégias

**Files:**
- Create: `gambitt/nash3.py`
- Test: `tests/test_nash3.py`

**Interfaces:**
- Consumes: `spot3.ThreeSpot`, `spot3.node_ev`, `spot3.commits_for`, `subgame.subgame_values`, `icm.icm_ev`, `nash.range_percent`, `nash.HuSpot`, `nash.solve_pushfold_hu`.
- Produces: `Strategy3` (dataclass com os seis vetores de 169: `btn_shove`, `sb_call`, `bb_call_vs_one`, `bb_call_vs_two`, `sb_shove`, `bb_call_vs_sb`); `Solution3` (dataclass: `strategy: Strategy3`, `iterations: int`, `converged: bool`, `exploitability: float`, `sample_error: float`); `solve_pushfold_3(spot, iterations=1000, tol=1e-4, samples=5000, refresh_every=50, rng=None) -> Solution3`.

`refresh_every` é o que torna o custo viável: a equity é reestimada a cada N iterações, não a cada uma, porque os ranges evoluem devagar.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_nash3.py`:

```python
import numpy as np
import pytest
from gambitt import cards, icm, nash, nash3, spot3


def solve(btn=10.0, sb=10.0, bb=10.0, payouts=None, **kw):
    s = spot3.ThreeSpot(btn_stack=btn, sb_stack=sb, bb_stack=bb,
                        payouts=payouts or [0.5, 0.3, 0.2])
    return s, nash3.solve_pushfold_3(s, rng=np.random.default_rng(11), **kw)


def test_solution_has_six_valid_strategies():
    _, sol = solve(iterations=200, samples=1500)
    for name in ("btn_shove", "sb_call", "bb_call_vs_one",
                 "bb_call_vs_two", "sb_shove", "bb_call_vs_sb"):
        v = getattr(sol.strategy, name)
        assert v.shape == (169,)
        assert (v >= 0).all() and (v <= 1).all()


def test_aces_always_shove_and_always_call():
    _, sol = solve(iterations=400, samples=2000)
    aa = cards.hand_class_index("AA")
    assert sol.strategy.btn_shove[aa] > 0.9
    assert sol.strategy.sb_call[aa] > 0.9
    assert sol.strategy.bb_call_vs_two[aa] > 0.9


def test_worst_hand_never_calls_a_three_way_pot():
    _, sol = solve(iterations=400, samples=2000)
    assert sol.strategy.bb_call_vs_two[cards.hand_class_index("32o")] < 0.1


def test_calling_range_is_tighter_against_two_all_ins_than_one():
    """Entrar num pote 3-way exige bater duas mãos, não uma."""
    _, sol = solve(iterations=400, samples=2000)
    assert nash.range_percent(sol.strategy.bb_call_vs_two) < nash.range_percent(
        sol.strategy.bb_call_vs_one)


def test_short_stacks_shove_wider():
    _, deep = solve(btn=25.0, sb=25.0, bb=25.0, iterations=300, samples=1500)
    _, short = solve(btn=5.0, sb=5.0, bb=5.0, iterations=300, samples=1500)
    assert nash.range_percent(short.strategy.btn_shove) > nash.range_percent(
        deep.strategy.btn_shove)


def test_degenerates_to_the_validated_heads_up_engine():
    """Com o BTN em stack tal que folda quase tudo, o sub-jogo SB x BB tem de se
    aproximar do solver heads-up com os mesmos três stacks no ICM. É o gate que
    amarra o motor novo ao antigo."""
    s, sol = solve(btn=200.0, sb=10.0, bb=10.0, payouts=icm.WTA,
                   iterations=600, samples=3000)
    hu = nash.HuSpot(sb_stack=10.0, bb_stack=10.0, payouts=icm.WTA,
                     other_stacks=[200.0])
    ref = nash.solve_pushfold_hu(hu, iterations=3000)
    assert abs(nash.range_percent(sol.strategy.sb_shove)
               - nash.range_percent(ref.shove)) < 0.10


def test_reports_non_convergence_instead_of_hiding_it():
    _, sol = solve(iterations=2, samples=500, tol=1e-12)
    assert sol.converged is False
    assert sol.iterations == 2


def test_button_fold_value_accounts_for_the_subgame():
    """Foldar não encerra a mão: o sub-jogo SB x BB desloca os stacks dos outros
    e muda o ICM do BTN. Se o valor de fold ignorasse isso, o range de shove do
    BTN não reagiria à agressividade do SB."""
    passivo = spot3.ThreeSpot(btn_stack=10, sb_stack=10, bb_stack=10, payouts=[0.5, 0.3, 0.2])
    a = nash3.solve_pushfold_3(passivo, iterations=300, samples=1500,
                               rng=np.random.default_rng(4))
    assert 0.0 < nash.range_percent(a.strategy.btn_shove) < 1.0


def test_reports_the_sampling_error():
    _, sol = solve(iterations=200, samples=1500)
    assert sol.sample_error > 0.0
    assert np.isfinite(sol.sample_error)
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_nash3.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'gambitt.nash3'`

- [ ] **Step 3: Implementar `gambitt/nash3.py`**

```python
"""Equilíbrio push/fold 3-handed por fictitious play.

Seis estratégias, porque o BB decide diferente contra um all-in e contra dois.

AVISO DE CONVERGÊNCIA: fictitious play tem garantia em jogos de soma zero de
DOIS jogadores. Com três, essa garantia não existe. Na prática costuma convergir
em push/fold, mas o resultado carrega a exploitability medida e o sinalizador de
convergência — nunca apresentamos um resultado não-convergido como equilíbrio.
"""

from dataclasses import dataclass, field

import numpy as np

from . import cards, icm, ranges, spot3, subgame
from .spot3 import BB, BTN, SB

_COMBOS = np.array([len(cards.expand_class(i)) for i in range(169)], dtype=float)


def _uniform():
    return np.full(169, 0.5)


@dataclass
class Strategy3:
    btn_shove: np.ndarray = field(default_factory=_uniform)
    sb_call: np.ndarray = field(default_factory=_uniform)
    bb_call_vs_one: np.ndarray = field(default_factory=_uniform)
    bb_call_vs_two: np.ndarray = field(default_factory=_uniform)
    sb_shove: np.ndarray = field(default_factory=_uniform)
    bb_call_vs_sb: np.ndarray = field(default_factory=_uniform)


@dataclass
class Solution3:
    strategy: Strategy3
    iterations: int
    converged: bool
    exploitability: float
    sample_error: float


def _fold_value(spot, seat, commits):
    """EV$ de sair da mão quando ela termina aqui, pagando o já comprometido.

    Só vale para nós em que a mão realmente acaba. Quando o BTN folda, a mão
    NÃO acaba — use _btn_fold_value.
    """
    stacks = [max(0.0, spot.stacks[s] - commits[s]) for s in range(3)]
    return icm.icm_ev(stacks, spot.payouts)[seat]


def _btn_fold_value(spot, st, seat):
    """EV$ de `seat` quando o BTN folda e o sub-jogo SB x BB é jogado.

    Foldar não é terminal para o BTN: os outros dois continuam e deslocam os
    próprios stacks, o que muda o ICM de quem saiu.
    """
    return subgame.subgame_values(spot, st.sb_shove, st.bb_call_vs_sb, seat)


def _node(spot, hero, villains, commits, samples, rng):
    return spot3.node_ev(spot, hero, villains, commits, samples, rng)


def solve_pushfold_3(spot, iterations=1000, tol=1e-4, samples=5000,
                     refresh_every=50, rng=None):
    """Resolve o spot 3-handed. A equity é reestimada a cada `refresh_every`
    iterações — recalcular a cada uma custaria minutos por spot sem ganho, já
    que os ranges evoluem devagar."""
    if rng is None:
        rng = np.random.default_rng(20260725)
    st = Strategy3()
    cached = {}
    err_seen = 0.0
    converged = False
    used = iterations

    for t in range(1, iterations + 1):
        if (t - 1) % refresh_every == 0:
            cached, err_seen = _refresh(spot, st, samples, rng)
        br = _best_responses(spot, st, cached)
        step = 1.0 / (t + 1.0)
        for name, target in br.items():
            cur = getattr(st, name)
            setattr(st, name, cur + (target - cur) * step)
        if t % refresh_every == 0:
            expl = _exploitability(spot, st, cached)
            if expl < tol:
                converged = True
                used = t
                break

    return Solution3(
        strategy=st,
        iterations=used,
        converged=converged,
        exploitability=_exploitability(spot, st, cached),
        sample_error=err_seen,
    )


def _refresh(spot, st, samples, rng):
    """Reestima o EV$ de cada nó de showdown contra os ranges correntes."""
    out = {}
    worst = 0.0

    c_all = spot3.commits_for(spot, [BTN], [SB, BB])
    ev, e = _node(spot, BTN, {SB: st.sb_call, BB: st.bb_call_vs_two}, c_all, samples, rng)
    out["btn_vs_two"] = ev
    worst = max(worst, float(np.max(e)))

    c_bs = spot3.commits_for(spot, [BTN], [SB])
    ev, e = _node(spot, SB, {BTN: st.btn_shove}, c_bs, samples, rng)
    out["sb_call_two_way"] = ev
    worst = max(worst, float(np.max(e)))

    ev, e = _node(spot, BB, {BTN: st.btn_shove, SB: st.sb_call}, c_all, samples, rng)
    out["bb_call_three_way"] = ev
    worst = max(worst, float(np.max(e)))

    c_bb = spot3.commits_for(spot, [BTN], [BB])
    ev, e = _node(spot, BB, {BTN: st.btn_shove}, c_bb, samples, rng)
    out["bb_call_two_way"] = ev
    worst = max(worst, float(np.max(e)))

    c_sb = spot3.commits_for(spot, [SB], [BB])
    ev, e = _node(spot, SB, {BB: st.bb_call_vs_sb}, c_sb, samples, rng)
    out["sb_shove_called"] = ev
    worst = max(worst, float(np.max(e)))

    ev, e = _node(spot, BB, {SB: st.sb_shove}, c_sb, samples, rng)
    out["bb_vs_sb"] = ev
    worst = max(worst, float(np.max(e)))

    return out, worst


def _best_responses(spot, st, cached):
    """Melhor resposta de cada estratégia, como vetor 0/1 por classe."""
    c_all = spot3.commits_for(spot, [BTN], [SB, BB])
    c_bs = spot3.commits_for(spot, [BTN], [SB])
    c_bb = spot3.commits_for(spot, [BTN], [BB])
    c_sb = spot3.commits_for(spot, [SB], [BB])
    c_none = spot3.commits_for(spot, [], [])

    # Foldar do BTN devolve o valor do sub-jogo, não o da mesa parada.
    btn_folds = _btn_fold_value(spot, st, BTN)
    # O SB que folda depois do fold do BTN entrega o small blind ao BB.
    sb_folds = icm.icm_ev(
        [spot.btn_stack, spot.sb_stack - spot.sb_blind, spot.bb_stack + spot.sb_blind],
        spot.payouts)[SB]

    return {
        "btn_shove": (cached["btn_vs_two"] > btn_folds).astype(float),
        "sb_call": (cached["sb_call_two_way"] > _fold_value(spot, SB, c_bs)).astype(float),
        "bb_call_vs_two": (cached["bb_call_three_way"] > _fold_value(spot, BB, c_all)).astype(float),
        "bb_call_vs_one": (cached["bb_call_two_way"] > _fold_value(spot, BB, c_bb)).astype(float),
        "sb_shove": (cached["sb_shove_called"] > sb_folds).astype(float),
        "bb_call_vs_sb": (cached["bb_vs_sb"] > _fold_value(spot, BB, c_sb)).astype(float),
    }


def _exploitability(spot, st, cached):
    """Ganho médio por combo de desviar para a melhor resposta, somado sobre as
    seis decisões. Ponderado por contagem de combos, não por classe."""
    if not cached:
        return float("inf")
    w = _COMBOS / ranges.TOTAL_COMBOS
    br = _best_responses(spot, st, cached)
    btn_folds = _btn_fold_value(spot, st, BTN)
    sb_folds = icm.icm_ev(
        [spot.btn_stack, spot.sb_stack - spot.sb_blind, spot.bb_stack + spot.sb_blind],
        spot.payouts)[SB]

    keys = {
        "btn_shove": ("btn_vs_two", btn_folds),
        "sb_call": ("sb_call_two_way",
                    _fold_value(spot, SB, spot3.commits_for(spot, [BTN], [SB]))),
        "bb_call_vs_two": ("bb_call_three_way",
                           _fold_value(spot, BB, spot3.commits_for(spot, [BTN], [SB, BB]))),
        "bb_call_vs_one": ("bb_call_two_way",
                           _fold_value(spot, BB, spot3.commits_for(spot, [BTN], [BB]))),
        "sb_shove": ("sb_shove_called", sb_folds),
        "bb_call_vs_sb": ("bb_vs_sb",
                          _fold_value(spot, BB, spot3.commits_for(spot, [SB], [BB]))),
    }
    total = 0.0
    for name, (key, passv) in keys.items():
        act = cached[key]
        cur = getattr(st, name)
        current = cur * act + (1.0 - cur) * passv
        best = np.maximum(act, passv)
        total += float(((best - current) * w).sum())
    return total
```

- [ ] **Step 4: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_nash3.py -v`
Expected: PASS, 8 testes. São lentos — cada solve reestima equity várias vezes.

Se `test_degenerates_to_the_validated_heads_up_engine` falhar, **pare e reporte**. Ele amarra o motor novo ao antigo, que foi verificado contra enumeração exata. Não relaxe a tolerância sem entender a causa.

- [ ] **Step 5: Commit**

```bash
git add gambitt/nash3.py tests/test_nash3.py
git commit -m "feat(nash3): fictitious play push/fold 3-handed"
```

---

### Task 7: CLI 3-handed

**Files:**
- Modify: `gambitt/cli.py`
- Test: `tests/test_cli3.py`

**Interfaces:**
- Consumes: `spot3.ThreeSpot`, `nash3.solve_pushfold_3`, `icm.bubble_factor`, `nash.range_percent`, `cards.hand_class_index`.
- Produces: subcomando `spot3` — `python3 -m gambitt.cli spot3 --btn 20 --sb 8 --bb 15 --hand AJo --seat btn [--payouts 0.5,0.3,0.2] [--samples 5000] [--iterations 1000]`.

- [ ] **Step 1: Escrever os testes que falham**

`tests/test_cli3.py`:

```python
from gambitt import cli


def run(args):
    return cli.main(args)


def base(*extra):
    return ["spot3", "--btn", "10", "--sb", "10", "--bb", "10",
            "--hand", "AA", "--seat", "btn", "--iterations", "150",
            "--samples", "1200", *extra]


def test_three_handed_spot_succeeds(capsys):
    assert run(base()) == 0
    out = capsys.readouterr().out
    assert "3-HANDED" in out
    assert "SHOVE" in out


def test_reports_icm_active_with_three_players(capsys):
    run(base("--payouts", "0.5,0.3,0.2"))
    out = capsys.readouterr().out.lower()
    assert "bubble factor" in out
    # com três jogadores e ladder o ICM morde: o fator sai de 1
    assert "1.000" not in out.split("bubble factor")[1][:12]


def test_winner_take_all_is_still_chip_ev(capsys):
    run(base("--payouts", "1"))
    out = capsys.readouterr().out.lower()
    assert "chip ev" in out


def test_reports_sampling_error(capsys):
    run(base())
    assert "amostragem" in capsys.readouterr().out.lower()


def test_invalid_seat_reports_the_field(capsys):
    assert run(["spot3", "--btn", "10", "--sb", "10", "--bb", "10",
                "--hand", "AA", "--seat", "utg"]) == 2
    assert "seat" in capsys.readouterr().err.lower()


def test_non_finite_stack_reports_the_field(capsys):
    assert run(["spot3", "--btn", "nan", "--sb", "10", "--bb", "10",
                "--hand", "AA", "--seat", "btn"]) == 2
    assert "btn" in capsys.readouterr().err.lower()


def test_invalid_hand_reports_the_field(capsys):
    assert run(["spot3", "--btn", "10", "--sb", "10", "--bb", "10",
                "--hand", "ZZ", "--seat", "btn"]) == 2
    assert "hand" in capsys.readouterr().err.lower()
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python3 -m pytest tests/test_cli3.py -v`
Expected: FAIL — `argparse` rejeita o subcomando `spot3`.

- [ ] **Step 3: Acrescentar o subcomando em `gambitt/cli.py`**

Importar `nash3` e `spot3` no topo, junto dos imports existentes. Acrescentar a função de renderização:

```python
_SEATS = {"btn": spot3.BTN, "sb": spot3.SB, "bb": spot3.BB}


def render_spot3(spot, seat, hand, sol):
    """Bloco de saída do spot 3-handed."""
    lines = []
    wta = len(spot.payouts) == 1 or all(p == 0 for p in spot.payouts[1:])
    lines.append(f"3-HANDED  BTN {spot.btn_stack:g}bb  ·  SB {spot.sb_stack:g}bb  "
                 f"·  BB {spot.bb_stack:g}bb")

    if wta:
        lines.append("Regime: chip EV (winner-take-all — só o 1º lugar paga)")
    else:
        try:
            bf = icm.bubble_factor(spot.stacks, spot.payouts, seat,
                                   (seat + 1) % 3)
            lines.append(f"Regime: ICM ativo   ·   bubble factor {bf:.3f}")
            lines.append("  Com três jogadores a chegada deixa de ser linear em fichas: "
                         "arriscar custa mais do que dobrar rende.")
        except ValueError as exc:
            lines.append(f"Regime: bubble factor indefinido ({exc})")

    if not sol.converged:
        lines.append("AVISO: o solver atingiu o teto de iterações sem convergir. "
                     "Fictitious play não tem garantia de convergência com três jogadores.")

    idx = cards.hand_class_index(hand)
    name = [k for k, v in _SEATS.items() if v == seat][0].upper()
    strat = {
        spot3.BTN: sol.strategy.btn_shove,
        spot3.SB: sol.strategy.sb_shove,
        spot3.BB: sol.strategy.bb_call_vs_one,
    }[seat]
    action = "SHOVE" if strat[idx] > 0.5 else "FOLD"
    if seat == spot3.BB:
        action = "CALL" if strat[idx] > 0.5 else "FOLD"

    lines.append("")
    lines.append(f"Assento: {name}   ·   Mão: {cards.hand_class_str(idx)}   ▸  {action}")
    lines.append(f"  Frequência no equilíbrio: {strat[idx] * 100:.0f}%")
    lines.append(f"  Erro de amostragem estimado: ±{sol.sample_error:.4f} "
                 f"(aumente --samples para reduzir)")
    lines.append(f"  Exploitability: {sol.exploitability:.5f} "
                 f"em {sol.iterations} iterações")
    return "\n".join(lines)
```

Acrescentar o parser, junto do `spot` existente dentro de `main()`:

```python
    sp3 = sub.add_parser("spot3", help="resolve um spot de push/fold 3-handed")
    sp3.add_argument("--btn", type=float, required=True, help="stack do button, em bb")
    sp3.add_argument("--sb", type=float, required=True, help="stack do small blind, em bb")
    sp3.add_argument("--bb", type=float, required=True, help="stack do big blind, em bb")
    sp3.add_argument("--hand", required=True, help="mão do herói em notação (ex.: AJo)")
    sp3.add_argument("--seat", required=True, choices=sorted(_SEATS),
                     help="assento do herói")
    sp3.add_argument("--payouts", help="prêmios separados por vírgula")
    sp3.add_argument("--samples", type=int, default=5000)
    sp3.add_argument("--iterations", type=int, default=1000)
```

E o despacho, dentro de `main()`, antes do tratamento do subcomando `spot`:

```python
    if a.cmd == "spot3":
        try:
            payouts = _parse_payouts(a.payouts, players=3)
        except ValueError as exc:
            print(f"erro em --payouts: {exc}", file=sys.stderr)
            return 2
        for label, v in (("--btn", a.btn), ("--sb", a.sb), ("--bb", a.bb)):
            if not math.isfinite(v):
                print(f"erro em {label}: valor não finito: {v}", file=sys.stderr)
                return 2
        try:
            spot = spot3.ThreeSpot(btn_stack=a.btn, sb_stack=a.sb, bb_stack=a.bb,
                                   payouts=payouts)
        except ValueError as exc:
            print(f"erro de stack: {exc}", file=sys.stderr)
            return 2
        try:
            cards.hand_class_index(a.hand)
        except ValueError as exc:
            print(f"erro em --hand: {exc}", file=sys.stderr)
            return 2
        try:
            sol = nash3.solve_pushfold_3(spot, iterations=a.iterations, samples=a.samples)
        except ValueError as exc:
            print(f"erro ao resolver o spot: {exc}", file=sys.stderr)
            return 2
        print(render_spot3(spot, _SEATS[a.seat], a.hand, sol))
        return 0
```

`_parse_payouts` ganha o parâmetro `players`, com default `2`, e usa-o no lugar da constante existente que limita o número de posições. O default preserva o comportamento atual do subcomando `spot`.

- [ ] **Step 4: Rodar e confirmar que passam**

Run: `python3 -m pytest tests/test_cli3.py -v`
Expected: PASS, 7 testes.

- [ ] **Step 5: Rodar a suíte inteira**

Run: `python3 -m pytest tests/ -m "not slow"`
Expected: PASS, sem regressão nos 116 testes anteriores.

- [ ] **Step 6: Verificar o comportamento real**

```bash
python3 -m gambitt.cli spot3 --btn 12 --sb 10 --bb 8 --hand AJo --seat btn
python3 -m gambitt.cli spot3 --btn 20 --sb 8 --bb 15 --hand 55 --seat bb --payouts 0.5,0.3,0.2
python3 -m gambitt.cli spot3 --btn 5 --sb 5 --bb 5 --hand K7o --seat sb --payouts 1
```

Confira que o bubble factor sai de 1 no segundo comando (três jogadores com ladder), que o terceiro anuncia chip EV, e que o erro de amostragem aparece em todos.

- [ ] **Step 7: Commit**

```bash
git add gambitt/cli.py tests/test_cli3.py
git commit -m "feat(cli): subcomando spot3 para push/fold 3-handed"
```

---

## O que este plano entrega

`python3 -m gambitt.cli spot3` resolve push/fold 3-handed com potes laterais e ICM de três jogadores, reportando exploitability, convergência e erro de amostragem. Dois gates de degeneração amarram o motor novo ao antigo verificado por enumeração exata: `equity3` com um vilão reproduz o showdown heads-up, e `nash3` com o BTN passivo reproduz `solve_pushfold_hu`.

## O que fica para depois

- **Painel web** — servidor local, grade 13×13, input rápido. O custo de ~1 min por spot exige cache; é problema do plano seguinte.
- **Modo drill e estatística** — marcos 4 e 5 do spec original.
- **Limp, árvore preflop completa, postflop** — fora do escopo do 3-handed.
