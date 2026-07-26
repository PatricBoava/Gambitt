import numpy as np
import pytest
from gambitt import cards, icm, nash, nash3, ranges, sidepot, spot3


def make(btn=10.0, sb=10.0, bb=10.0, payouts=None):
    return spot3.ThreeSpot(btn_stack=btn, sb_stack=sb, bb_stack=bb,
                           payouts=payouts or [0.5, 0.3, 0.2])


def solve(spot, **kw):
    kw.setdefault("iterations", 200)
    kw.setdefault("samples", 800)
    return nash3.solve_pushfold_3(spot, rng=np.random.default_rng(11), **kw)


@pytest.fixture(scope="module")
def sol():
    """Um solve compartilhado: cada um custa dezenas de segundos."""
    return solve(make())


@pytest.fixture(scope="module")
def sol_desigual():
    """Solve com STACKS DESIGUAIS.

    Stacks iguais anulam identicamente duas grandezas que este módulo existe
    para modelar: a diferença de colocação entre dois eliminados na mesma mão,
    e a assimetria de desfecho para quem assiste o showdown alheio. Um suite
    inteiro em 10/10/10 aceita, sem uma única falha, uma inversão de sinal em
    quem ganha o pote.
    """
    return solve(make(20.0, 8.0, 15.0))


# ------------------------------------------------------------ estrutura da árvore

def test_shove_value_collapses_to_the_blinds_when_nobody_calls():
    """O ramo mais frequente de um shove é ninguém pagar, e ele tem de dominar
    o EV quando os vilões nunca pagam.

    É o teste que apanha o defeito estrutural mais caro possível aqui: avaliar
    o shove só pelo pote 3-way. Esse pote é o ramo MENOS frequente, e um solver
    que o tomasse pelo todo foldaria quase tudo enquanto reportava equilíbrio.
    """
    s = make()
    nunca = np.zeros(169)
    st = nash3.Strategy3(sb_call=nunca, bb_call_vs_one=nunca,
                         bb_call_vs_two=nunca, bb_call_vs_sb=nunca)
    ev, _ = nash3._refresh(s, st, 500, np.random.default_rng(1))
    agir, _ = nash3._action_values(s, st, ev)["btn_shove"]
    esperado = nash3._uncontested(s, spot3.commits_for(s, [spot3.BTN], []),
                                  spot3.BTN, spot3.BTN)
    assert np.allclose(agir, esperado)


def test_shove_value_weighs_all_four_call_patterns():
    """Com os vilões pagando às vezes, o EV do shove fica ESTRITAMENTE entre o
    ramo não pago e o pote 3-way — prova de que os quatro ramos entram."""
    s = make()
    r = ranges.parse_range("22+, A2s+, ATo+")
    st = nash3.Strategy3(sb_call=r, bb_call_vs_one=r, bb_call_vs_two=r, bb_call_vs_sb=r)
    ev, _ = nash3._refresh(s, st, 2000, np.random.default_rng(1))
    agir, _ = nash3._action_values(s, st, ev)["btn_shove"]
    sem_call = nash3._uncontested(s, spot3.commits_for(s, [spot3.BTN], []),
                                  spot3.BTN, spot3.BTN)
    lixo = cards.hand_class_index("72o")
    assert ev["btn_x_two"][lixo] < agir[lixo] < sem_call


def test_folding_is_never_terminal_where_the_hand_continues():
    """Três dos seis folds deixam a mão viva. O valor de foldar tem de reagir ao
    que os outros fazem depois — se fosse terminal, seria constante."""
    s = make(btn=12.0, sb=9.0, bb=14.0)
    r = ranges.parse_range("22+, A2s+, ATo+")
    apertado = ranges.parse_range("QQ+")
    ev, _ = nash3._refresh(s, nash3.Strategy3(), 500, np.random.default_rng(1))

    solto = nash3.Strategy3(sb_shove=np.ones(169), btn_shove=np.ones(169), sb_call=r,
                            bb_call_vs_sb=r, bb_call_vs_one=r, bb_call_vs_two=r)
    frouxo = nash3.Strategy3(sb_shove=apertado, btn_shove=apertado, sb_call=apertado,
                             bb_call_vs_sb=apertado, bb_call_vs_one=apertado,
                             bb_call_vs_two=apertado)
    a = nash3._action_values(s, solto, ev)
    b = nash3._action_values(s, frouxo, ev)
    # BTN folda -> sub-jogo SB x BB
    assert abs(a["btn_shove"][1] - b["btn_shove"][1]) > 1e-6
    # SB folda -> o BB ainda decide
    assert abs(a["sb_call"][1] - b["sb_call"][1]) > 1e-6
    # BB folda contra dois all-ins -> BTN x SB ainda vão ao showdown
    assert abs(a["bb_call_vs_two"][1] - b["bb_call_vs_two"][1]) > 1e-6


def test_spectator_value_tracks_who_is_likely_to_win():
    """Orientação do valor de espectador, com STACKS DESIGUAIS.

    Com stacks iguais os desfechos "a vence" e "b vence" valem exatamente o
    mesmo para quem assiste, por simetria — então inverter os dois é invisível.
    O fixture 10/10/10 anulava a própria grandeza que o teste precisa medir, e
    uma inversão de sinal em quem ganha o pote passava por 206 testes verdes.
    """
    s = make(btn=20.0, sb=8.0, bb=15.0)
    commits = spot3.commits_for(s, [spot3.BTN], [spot3.SB])
    forte = np.zeros(169); forte[cards.hand_class_index("AA")] = 1.0
    fraco = np.zeros(169); fraco[cards.hand_class_index("72o")] = 1.0

    v_a, _, v_b = nash3._outcome_values(s, commits, spot3.BTN, spot3.SB, spot3.BB)
    assert abs(v_a - v_b) > 0.01, "com stacks desiguais o BB não é indiferente"

    perto_de_a = nash3._spectator_value(s, commits, spot3.BTN, spot3.SB,
                                        forte, fraco, spot3.BB)
    perto_de_b = nash3._spectator_value(s, commits, spot3.BTN, spot3.SB,
                                        fraco, forte, spot3.BB)
    assert abs(perto_de_a - v_a) < abs(perto_de_a - v_b)
    assert abs(perto_de_b - v_b) < abs(perto_de_b - v_a)


def test_exact_two_way_matches_the_sampled_engine():
    """Os nós 2-way saem da matriz exata, não do Monte Carlo. Os dois caminhos
    têm de concordar dentro do erro de amostragem — é o que autoriza trocar um
    pelo outro e é o que torna o sub-jogo livre de ruído."""
    s = make(btn=12.0, sb=9.0, bb=14.0)
    r = ranges.parse_range("22+, A2s+, ATo+")
    commits = spot3.commits_for(s, [spot3.BTN], [spot3.SB])
    exato = nash3._two_way_ev(s, commits, spot3.BTN, spot3.SB, r)
    amostrado, err = spot3.node_ev(s, spot3.BTN, {spot3.SB: r}, commits,
                                   20000, np.random.default_rng(7))
    for name in ["AA", "AKs", "88", "T9s", "72o"]:
        i = cards.hand_class_index(name)
        assert abs(exato[i] - amostrado[i]) < 5 * err[i] + 1e-4, name


def test_two_way_keeps_the_tie_term():
    """Âncora exata sobre o nó 2-way, com AA contra AA — empate quase certo.

    Colapsar em eq/(1-eq) descarta o empate. Isso passa despercebido tanto pelo
    gate de degeneração quanto pelos testes de range: empate preflop é raro o
    bastante para não mover porcentagens agregadas acima da tolerância. Só um
    caso construído para empatar quase sempre expõe o erro — aqui a diferença é
    de 0.016 em EV\\$, contra tolerância de 1e-12.

    É a terceira vez que esta mesma classe de defeito aparece no projeto; ver o
    comentário em nash.shove_ev e o teste equivalente em test_subgame.
    """
    s = make(payouts=[0.5, 0.3, 0.2])
    commits = spot3.commits_for(s, [spot3.SB], [spot3.BB])
    aa = np.zeros(169)
    aa[cards.hand_class_index("AA")] = 1.0
    got = nash3._two_way_ev(s, commits, spot3.SB, spot3.BB, aa)

    _, eq, tie = nash._showdown_weights(aa)
    i = cards.hand_class_index("AA")
    assert tie[i] > 0.9
    v_win, v_tie, v_lose = nash3._outcome_values(s, commits, spot3.SB, spot3.BB, spot3.SB)
    esperado = (eq[i] - tie[i] / 2) * v_win + tie[i] * v_tie + (1 - eq[i] - tie[i] / 2) * v_lose
    assert abs(got[i] - esperado) < 1e-12
    # e a forma colapsada erraria por muito mais que qualquer tolerância de ruído
    assert abs(esperado - (eq[i] * v_win + (1 - eq[i]) * v_lose)) > 0.01


def test_subgame_decisions_equal_the_heads_up_engine_exactly():
    """O sub-jogo depois do fold do BTN É o motor heads-up com três vivos no
    ICM. Como esses nós agora saem da matriz exata, a igualdade vale à precisão
    de máquina — não "dentro da tolerância".

    Isto substitui, no gate rápido, o que só o gate lento cobria: trocar
    `sb_shove_called` por `bb_x_sb` (ler o EV\\$ do vilão) levava `sb_shove` de
    60% a 77% e passava batido nos 15 testes rápidos.
    """
    s = make(btn=20.0, sb=8.0, bb=15.0)
    r = ranges.parse_range("22+, A2s+, ATo+")
    st = nash3.Strategy3(sb_shove=r, bb_call_vs_sb=r, btn_shove=r, sb_call=r,
                         bb_call_vs_one=r, bb_call_vs_two=r)
    c = nash3._commits(s)
    ev = {k: np.zeros(169) for k in
          ("btn_x_two", "sb_call_x_two", "bb_x_two",
           "btn_x_sb", "btn_x_bb", "sb_call_x_btn", "bb_x_btn")}
    ev["sb_shove_called"] = nash3._two_way_ev(s, c["sb_bb"], spot3.SB, spot3.BB, r)
    ev["bb_x_sb"] = nash3._two_way_ev(s, c["sb_bb"], spot3.BB, spot3.SB, r)
    v = nash3._action_values(s, st, ev)

    hu = nash.HuSpot(sb_stack=8.0, bb_stack=15.0, payouts=[0.5, 0.3, 0.2],
                     other_stacks=[20.0])
    assert np.allclose(v["sb_shove"][0], nash.shove_ev(hu, r), atol=1e-14)
    assert abs(v["sb_shove"][1] - nash.fold_ev(hu)) < 1e-14
    assert np.allclose(v["bb_call_vs_sb"][0], nash.call_ev(hu, r), atol=1e-14)
    assert abs(v["bb_call_vs_sb"][1] - nash.bb_fold_ev(hu)) < 1e-14


# ------------------------------------------------------------------- o solver

def test_solution_has_six_valid_strategies(sol):
    for name in ("btn_shove", "sb_call", "bb_call_vs_one",
                 "bb_call_vs_two", "sb_shove", "bb_call_vs_sb"):
        v = getattr(sol.strategy, name)
        assert v.shape == (169,)
        assert (v >= 0).all() and (v <= 1).all()


def test_aces_always_shove_and_always_call(sol):
    aa = cards.hand_class_index("AA")
    assert sol.strategy.btn_shove[aa] > 0.9
    assert sol.strategy.sb_call[aa] > 0.9
    assert sol.strategy.bb_call_vs_two[aa] > 0.9


def test_worst_hand_never_calls_a_three_way_pot(sol):
    assert sol.strategy.bb_call_vs_two[cards.hand_class_index("32o")] < 0.1


def test_uneven_stacks_solve_coherently(sol_desigual):
    """O solver inteiro sobre stacks desiguais — a configuração para a qual o
    módulo existe, e que nenhum teste de nível de solver exercitava."""
    st = sol_desigual.strategy
    aa, lixo = cards.hand_class_index("AA"), cards.hand_class_index("32o")
    for name in ("btn_shove", "sb_call", "bb_call_vs_one",
                 "bb_call_vs_two", "sb_shove", "bb_call_vs_sb"):
        v = getattr(st, name)
        assert v[aa] > 0.9, f"{name}: AA tem de agir"
        assert (v >= 0).all() and (v <= 1).all()
    assert st.bb_call_vs_two[lixo] < 0.1


def test_a_short_all_in_widens_the_overcall_instead_of_tightening_it():
    """Com BTN 20 / SB 8 / BB 15 o BB paga MAIS largo contra dois all-ins que
    contra um — o inverso da heurística usual, e correto.

    O BTN cobre o BB nos dois casos, então o BB arrisca os mesmos 14bb; mas
    com o SB curto dentro, o pote que ele disputa vai de 20,5 para 38 fichas
    (principal de 24 + lateral de 14). As 8bb do SB são dinheiro morto obtido
    de graça. A heurística "bater duas mãos exige range mais apertado" só vale
    quando o terceiro não é curto — verificado varrendo stacks: a inversão
    aparece em 20/8/15 e 20/4/15 e some em 20/12/15, 20/15/8 e 15/15/15.
    """
    s = make(20.0, 8.0, 15.0)
    r = ranges.parse_range("22+, A2s+, ATo+")
    c = nash3._commits(s)
    i = cards.hand_class_index("88")

    ev2, _ = spot3.node_ev(s, spot3.BB, {spot3.BTN: r, spot3.SB: r}, c["all"],
                           20000, np.random.default_rng(3))
    fold2 = nash3._spectator_value(s, c["btn_sb"], spot3.BTN, spot3.SB, r, r, spot3.BB)
    ev1 = nash3._two_way_ev(s, c["btn_bb"], spot3.BB, spot3.BTN, r)
    fold1 = nash3._uncontested(s, c["btn_only"], spot3.BTN, spot3.BB)

    assert ev2[i] - fold2 > 0, "88 paga contra dois"
    assert ev1[i] - fold1 < 0, "88 folda contra um"

    # A razão é o que o BB GANHA vencendo, já que arrisca os mesmos 15bb nos
    # dois casos (o BTN o cobre sempre): 23bb contra 15,5bb.
    def ganho(commits, folded=()):
        disputado = sum(pot for pot, el in sidepot.layers(commits, folded=folded)
                        if spot3.BB in el)
        return disputado - commits[spot3.BB]

    assert c["all"][spot3.BB] == c["btn_bb"][spot3.BB], "risco idêntico nos dois nós"
    assert ganho(c["all"]) > 1.4 * ganho(c["btn_bb"], folded=[spot3.SB])


def test_the_short_stack_calls_wider_than_the_covered_stack(sol_desigual):
    """Com BTN 20 / SB 8 / BB 15, o SB é o curto: pagar arrisca 8bb e não a
    colocação inteira, enquanto o BB arrisca ser coberto. Bubble factor menor
    para o curto, range de call mais largo.

    A propriedade não existe com stacks iguais — é literalmente indefinida ali.
    """
    s = make(20.0, 8.0, 15.0)
    bf_sb = icm.bubble_factor(s.stacks, s.payouts, spot3.SB, spot3.BTN)
    bf_bb = icm.bubble_factor(s.stacks, s.payouts, spot3.BB, spot3.BTN)
    assert bf_sb < bf_bb, "o curto arrisca menos ao pagar o cobridor"
    st = sol_desigual.strategy
    assert nash.range_percent(st.sb_call) > nash.range_percent(st.bb_call_vs_one)


def test_calling_range_is_tighter_against_two_all_ins_than_one(sol):
    """Entrar num pote 3-way exige bater duas mãos, não uma.

    Vale com stacks COMPARÁVEIS, que é o caso deste fixture. Não é lei geral:
    quando o terceiro está all-in por bem menos, o dinheiro morto dele quase
    dobra o pote sem aumentar o risco e o overcall fica mais largo — ver
    `test_a_short_all_in_widens_the_overcall_instead_of_tightening_it`.
    """
    assert nash.range_percent(sol.strategy.bb_call_vs_two) < nash.range_percent(
        sol.strategy.bb_call_vs_one)


def test_icm_tightens_the_button_against_chip_ev():
    """Com ladder o BTN arrisca a colocação, não só fichas: o range aperta
    frente ao chip EV puro. É a pressão de ICM medida no solver inteiro."""
    fichas = solve(make(payouts=icm.WTA))
    ladder = solve(make(payouts=[0.5, 0.3, 0.2]))
    assert nash.range_percent(ladder.strategy.btn_shove) < nash.range_percent(
        fichas.strategy.btn_shove)
    assert nash.range_percent(ladder.strategy.sb_call) < nash.range_percent(
        fichas.strategy.sb_call)


def test_short_stacks_shove_wider():
    fundo = solve(make(25.0, 25.0, 25.0))
    curto = solve(make(5.0, 5.0, 5.0))
    assert nash.range_percent(curto.strategy.btn_shove) > nash.range_percent(
        fundo.strategy.btn_shove)


@pytest.mark.slow
@pytest.mark.parametrize("payouts", [[1.0], [0.5, 0.3, 0.2]])
def test_degenerates_to_the_validated_heads_up_engine(payouts):
    """O gate. Depois do fold do BTN o sub-jogo é heads-up com três vivos no
    ICM, exatamente o que `nash.solve_pushfold_hu` resolve com `other_stacks`.
    Como esses nós são 2-way, saem da matriz exata e não carregam ruído — a
    diferença que sobra é só contagem de iterações.

    Se este falhar, o defeito está no motor novo: o antigo foi verificado
    contra enumeração combinatória exata.
    """
    s = make(payouts=payouts)
    sol = nash3.solve_pushfold_3(s, iterations=1000, samples=2500,
                                 rng=np.random.default_rng(11))
    ref = nash.solve_pushfold_hu(
        nash.HuSpot(sb_stack=10.0, bb_stack=10.0, payouts=payouts,
                    other_stacks=[10.0]), iterations=3000)
    assert abs(nash.range_percent(sol.strategy.sb_shove)
               - nash.range_percent(ref.shove)) < 0.04
    assert abs(nash.range_percent(sol.strategy.bb_call_vs_sb)
               - nash.range_percent(ref.call)) < 0.03


def test_reports_non_convergence_instead_of_hiding_it():
    sol = nash3.solve_pushfold_3(make(), iterations=2, samples=400, tol=1e-12,
                                 check_every=1, rng=np.random.default_rng(4))
    assert sol.converged is False
    assert sol.iterations == 2


def test_reports_the_sampling_error(sol):
    assert sol.sample_error > 0.0
    assert np.isfinite(sol.sample_error)


def test_flags_when_the_stop_was_the_noise_floor():
    """Exploitability abaixo do erro de amostragem não é distinguível de zero.
    Chamar isso de equilíbrio sem ressalva seria afirmar mais do que a
    estimativa sustenta."""
    sol = solve(make(), samples=400)
    if sol.converged:
        assert sol.limited_by_sampling == (sol.exploitability >= 1e-4)


def test_rejects_invalid_budgets():
    with pytest.raises(ValueError):
        nash3.solve_pushfold_3(make(), iterations=0)
    with pytest.raises(ValueError):
        nash3.solve_pushfold_3(make(), check_every=0)
