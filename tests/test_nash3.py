import numpy as np
import pytest
from gambitt import cards, icm, nash, nash3, ranges, spot3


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


def test_calling_range_is_tighter_against_two_all_ins_than_one(sol):
    """Entrar num pote 3-way exige bater duas mãos, não uma."""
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
                                 refresh_every=1, rng=np.random.default_rng(4))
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
        nash3.solve_pushfold_3(make(), refresh_every=0)
