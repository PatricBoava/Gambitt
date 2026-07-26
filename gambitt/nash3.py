"""Equilíbrio push/fold 3-handed por fictitious play.

Seis estratégias, porque o BB decide diferente contra um all-in e contra dois.

AVISO DE CONVERGÊNCIA: fictitious play tem garantia em jogos de soma zero de
DOIS jogadores. Com três, essa garantia não existe. Na prática costuma convergir
em push/fold, mas o resultado carrega a exploitability medida e o sinalizador de
convergência — nunca apresentamos um resultado não-convergido como equilíbrio.

DUAS COISAS QUE A ÁRVORE 3-HANDED EXIGE E A DE DOIS NÃO TINHA:

1. Um shove pode ser pago por ninguém, por um, ou por dois, e cada caso é um
   pote diferente. O EV de dar shove é a média sobre os quatro desfechos, não o
   valor do pote 3-way — que é o ramo menos frequente de todos.

2. Foldar quase nunca encerra a mão. Só três dos seis folds são terminais; nos
   outros os jogadores restantes seguem e deslocam os próprios stacks, o que
   muda o ICM de quem saiu. O valor de fold é a média sobre o que vem depois.

APROXIMAÇÃO DECLARADA: a probabilidade de SB e BB pagarem é tratada como
condicionalmente independente dada a mão do herói. Cada uma vem corrigida por
bloqueador contra o herói (`nash._showdown_weights`), mas o bloqueio entre os
dois vilões é ignorado. É efeito de segunda ordem e é o que os solvers de
push/fold fazem; fica registrado aqui em vez de escondido.
"""

from dataclasses import dataclass, field

import numpy as np

from . import cards, icm, nash, ranges, sidepot, spot3, subgame
from .spot3 import BB, BTN, SB

_COMBOS = np.array([len(cards.expand_class(i)) for i in range(169)], dtype=float)

_NAMES = ("btn_shove", "sb_call", "bb_call_vs_one",
          "bb_call_vs_two", "sb_shove", "bb_call_vs_sb")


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
    #: True quando a parada veio do piso de ruído, não de `tol`. A exploitability
    #: não pode ser medida abaixo do erro de amostragem: insistir seria perseguir
    #: um alvo que a estimativa não consegue enxergar. O resultado continua
    #: utilizável, mas quem lê precisa saber qual limite prendeu.
    limited_by_sampling: bool = False


# ---------------------------------------------------------------- terminais

def _uncontested(spot, commits, winner, hero_seat):
    """EV$ do herói quando `winner` leva o pote sem showdown."""
    ranks = [None, None, None]
    ranks[winner] = 0
    payoffs = sidepot.distribute(commits, ranks)
    stacks = spot3.stacks_after(spot, commits, payoffs)
    return icm.icm_ev(stacks, spot.payouts, tiebreak=spot.stacks)[hero_seat]


def _outcome_values(spot, commits, seat_a, seat_b, hero_seat):
    """EV$ do herói nos três desfechos de um showdown entre `seat_a` e `seat_b`."""
    def val(ra, rb):
        ranks = [None, None, None]
        ranks[seat_a], ranks[seat_b] = ra, rb
        payoffs = sidepot.distribute(commits, ranks)
        return icm.icm_ev(spot3.stacks_after(spot, commits, payoffs),
                          spot.payouts, tiebreak=spot.stacks)[hero_seat]
    return val(1, 0), val(1, 1), val(0, 1)


def _spectator_value(spot, commits, seat_a, seat_b, range_a, range_b, hero_seat):
    """EV$ de quem saiu da mão enquanto `seat_a` e `seat_b` vão ao showdown.

    Escalar, não vetor por classe: as cartas de quem foldou só influem por
    bloqueio sobre os ranges alheios, que é efeito de segunda ordem.
    """
    vence, empata, perde = subgame.showdown_split(range_a, range_b)
    if vence == empata == perde == 0.0:
        # ninguém pode chegar ao showdown; o pote fica com quem apostou
        return _uncontested(spot, commits, seat_a, hero_seat)
    v_a, v_tie, v_b = _outcome_values(spot, commits, seat_a, seat_b, hero_seat)
    return vence * v_a + empata * v_tie + perde * v_b


def _p_call(villain_range):
    """P(vilão paga) por classe do herói, corrigida por bloqueador."""
    return nash._showdown_weights(np.asarray(villain_range, dtype=float))[0]


def _two_way_ev(spot, commits, hero_seat, villain_seat, villain_range):
    """EV$ do herói num showdown 2-way, EXATO — sem Monte Carlo.

    Seis dos nove showdowns da árvore são entre dois jogadores, e para esses a
    matriz de equity 169x169 (verificada contra enumeração combinatória exata)
    já dá win/tie/lose por classe com correção de bloqueador. Amostrar aqui
    seria trocar um número exato por um ruidoso e ainda pagar caro: é o grosso
    do custo do solver.

    Fica idêntico em forma a `nash.shove_ev`; muda só o assento cujo EV$ se lê
    e o fato de os stacks passarem por `sidepot`, que trata o pote lateral.
    """
    villain_range = np.asarray(villain_range, dtype=float)
    if not np.any(villain_range):
        # Mesmo cuidado que `nash.call_ev` documenta: sem o freio de um p_call
        # multiplicando, eq=0/tie=0 devolveria em silêncio "o herói sempre
        # perde" — um showdown que não pode acontecer não é uma derrota.
        raise ValueError(
            "range de vilão vazio: não existe showdown para avaliar neste nó")
    _, eq, tie = nash._showdown_weights(villain_range)
    v_win, v_tie, v_lose = _outcome_values(spot, commits, hero_seat, villain_seat, hero_seat)
    return (eq - tie / 2.0) * v_win + tie * v_tie + (1.0 - eq - tie / 2.0) * v_lose


# ------------------------------------------------------------------ commits

def _commits(spot):
    return {
        "all": spot3.commits_for(spot, [BTN], [SB, BB]),      # BTN, SB e BB all-in
        "btn_sb": spot3.commits_for(spot, [BTN], [SB]),       # BB foldou
        "btn_bb": spot3.commits_for(spot, [BTN], [BB]),       # SB foldou
        "btn_only": spot3.commits_for(spot, [BTN], []),       # os dois foldaram
        "sb_bb": spot3.commits_for(spot, [SB], [BB]),         # BTN foldou, SB x BB
        "sb_only": spot3.commits_for(spot, [SB], []),         # BTN e BB foldaram
        "none": spot3.commits_for(spot, [], []),              # todos foldam
    }


# --------------------------------------------------------------- estimativa

def _refresh(spot, st, samples, rng):
    """EV$ de cada showdown alcançável: exato onde é 2-way, Monte Carlo onde é 3-way."""
    c = _commits(spot)
    out, worst = {}, 0.0

    def duplo(key, hero, villain, commits, villain_range):
        if not np.any(villain_range):
            # Nó inalcançável: entra multiplicado por p_call = 0 em todo uso.
            out[key] = np.zeros(169)
            return
        out[key] = _two_way_ev(spot, commits, hero, villain, villain_range)

    def triplo(key, hero, villains, commits):
        nonlocal worst
        if any(not np.any(r) for r in villains.values()):
            # Vilão que nunca paga: o nó é inalcançável e seu EV entra
            # multiplicado por p_call = 0. Amostrar um range vazio não tem
            # sentido — zerar é o valor certo e evita o erro do combo pool.
            out[key] = np.zeros(169)
            return
        ev, err = spot3.node_ev(spot, hero, villains, commits, samples, rng)
        out[key] = ev
        worst = max(worst, float(np.max(err)))

    # o BTN deu shove e foi pago por um, pelo outro, ou pelos dois
    duplo("btn_x_sb", BTN, SB, c["btn_sb"], st.sb_call)
    duplo("btn_x_bb", BTN, BB, c["btn_bb"], st.bb_call_vs_one)
    triplo("btn_x_two", BTN, {SB: st.sb_call, BB: st.bb_call_vs_two}, c["all"])

    # o SB pagou; o BB ainda decide
    duplo("sb_call_x_btn", SB, BTN, c["btn_sb"], st.btn_shove)
    triplo("sb_call_x_two", SB, {BTN: st.btn_shove, BB: st.bb_call_vs_two}, c["all"])

    # o BB paga contra dois all-ins, ou contra o BTN sozinho
    triplo("bb_x_two", BB, {BTN: st.btn_shove, SB: st.sb_call}, c["all"])
    duplo("bb_x_btn", BB, BTN, c["btn_bb"], st.btn_shove)

    # sub-jogo depois do fold do BTN — 2-way, então sai exato e o
    # equilíbrio aqui reproduz o motor heads-up sem erro de amostragem
    duplo("sb_shove_called", SB, BB, c["sb_bb"], st.bb_call_vs_sb)
    duplo("bb_x_sb", BB, SB, c["sb_bb"], st.sb_shove)

    return out, worst


# ------------------------------------------------------- EV de cada decisão

def _action_values(spot, st, ev):
    """Para cada decisão, (EV$ de agir, EV$ de passar) por classe.

    Agir é dar shove ou pagar; passar é foldar. Ambos os lados agregam o que
    vem DEPOIS da decisão — é aqui que a árvore 3-handed difere da de dois.
    """
    c = _commits(spot)
    p_sb_call = _p_call(st.sb_call)
    p_bb1 = _p_call(st.bb_call_vs_one)
    p_bb2 = _p_call(st.bb_call_vs_two)
    p_bb_sb = _p_call(st.bb_call_vs_sb)

    # --- BTN: shove x fold ------------------------------------------------
    # Quatro desfechos, e o mais frequente é ninguém pagar.
    btn_uncalled = _uncontested(spot, c["btn_only"], BTN, BTN)
    btn_shove_ev = (
        (1 - p_sb_call) * (1 - p_bb1) * btn_uncalled
        + (1 - p_sb_call) * p_bb1 * ev["btn_x_bb"]
        + p_sb_call * (1 - p_bb2) * ev["btn_x_sb"]
        + p_sb_call * p_bb2 * ev["btn_x_two"]
    )
    # Foldar não encerra a mão: SB e BB jogam o sub-jogo e deslocam os stacks.
    btn_fold_ev = subgame.subgame_values(spot, st.sb_shove, st.bb_call_vs_sb, BTN)

    # --- SB: pagar o shove do BTN x foldar --------------------------------
    sb_call_ev = (1 - p_bb2) * ev["sb_call_x_btn"] + p_bb2 * ev["sb_call_x_two"]
    # Se o SB folda, o BB ainda decide; o SB vira espectador. A frequência de
    # call do BB é agregada sobre a mão do BTN (é ele quem o BB enfrenta),
    # ponderada por COMBOS — a média simples sobre as 169 classes trataria um
    # par de bolso (6 combos) como uma mão offsuit (12) e não é a marginal certa.
    peso_btn = np.asarray(st.btn_shove, dtype=float) * _COMBOS
    total_btn = float(peso_btn.sum())
    f_bb1 = float((peso_btn * p_bb1).sum() / total_btn) if total_btn > 0 else float(p_bb1.mean())
    sb_fold_ev = (
        (1 - f_bb1) * _uncontested(spot, c["btn_only"], BTN, SB)
        + f_bb1 * _spectator_value(
            spot, c["btn_bb"], BTN, BB, st.btn_shove, st.bb_call_vs_one, SB)
    )

    # --- BB: pagar dois all-ins x foldar ----------------------------------
    bb2_call_ev = ev["bb_x_two"]
    # Se o BB folda, BTN e SB ainda vão ao showdown entre si.
    bb2_fold_ev = _spectator_value(
        spot, c["btn_sb"], BTN, SB, st.btn_shove, st.sb_call, BB)
    if not (np.any(st.btn_shove) and np.any(st.sb_call)):
        # Nó inalcançável (alguém nunca chega até aqui). O zero que `_refresh`
        # deixa está FORA da faixa possível de EV$, e este é o único nó cujo
        # valor entra sem ser multiplicado por uma probabilidade — usado como
        # está, inflaria a exploitability desta decisão em vez de neutralizá-la.
        # Igualar agir a passar zera o ganho, que é o certo: não há decisão.
        bb2_call_ev = np.full(169, bb2_fold_ev)

    # --- BB: pagar o shove do BTN com o SB fora x foldar ------------------
    bb1_call_ev = ev["bb_x_btn"]
    bb1_fold_ev = _uncontested(spot, c["btn_only"], BTN, BB)       # terminal

    # --- SB: dar shove depois do fold do BTN x foldar ---------------------
    sb_uncalled = _uncontested(spot, c["sb_only"], SB, SB)
    sb_shove_ev = (1 - p_bb_sb) * sb_uncalled + p_bb_sb * ev["sb_shove_called"]
    sb_shove_fold_ev = _uncontested(spot, c["none"], BB, SB)       # terminal

    # --- BB: pagar o shove do SB x foldar ---------------------------------
    bbsb_call_ev = ev["bb_x_sb"]
    bbsb_fold_ev = _uncontested(spot, c["sb_only"], SB, BB)        # terminal

    return {
        "btn_shove": (btn_shove_ev, btn_fold_ev),
        "sb_call": (sb_call_ev, sb_fold_ev),
        "bb_call_vs_two": (bb2_call_ev, bb2_fold_ev),
        "bb_call_vs_one": (bb1_call_ev, bb1_fold_ev),
        "sb_shove": (sb_shove_ev, sb_shove_fold_ev),
        "bb_call_vs_sb": (bbsb_call_ev, bbsb_fold_ev),
    }


def _best_responses(values):
    return {name: (np.asarray(act) > np.asarray(passv)).astype(float)
            for name, (act, passv) in values.items()}


def _exploitability(values, st):
    """Ganho médio por combo de desviar para a melhor resposta, somado sobre as
    seis decisões.

    Soma sem ponderar pela probabilidade de alcançar cada nó: é um limite
    SUPERIOR da exploitability alcançável, então parar abaixo de `tol` é
    conservador. Ponderar por alcance exigiria a distribuição de chegada, que
    depende da própria estratégia em atualização.
    """
    w = _COMBOS / ranges.TOTAL_COMBOS
    total = 0.0
    for name, (act, passv) in values.items():
        cur = getattr(st, name)
        atual = cur * act + (1.0 - cur) * passv
        melhor = np.maximum(act, passv)
        total += float(((melhor - atual) * w).sum())
    return total


def solve_pushfold_3(spot, iterations=1000, tol=1e-4, samples=5000,
                     check_every=50, rng=None):
    """Resolve o spot 3-handed.

    `check_every` é a cadência do teste de exploitability, o mesmo papel que
    tem em `nash.solve_pushfold_hu`. A REESTIMATIVA da equity segue cronograma
    próprio, geométrico (t = 1, 2, 4, 8, ...), porque o passo do fictitious
    play é 1/(t+1): a estratégia se move muito no começo e quase nada no fim,
    então reestimar em cadência fixa gastaria o mesmo nos dois regimes.

    O parâmetro se chamava `refresh_every` e não controlava reestimativa
    nenhuma — 64 iterações davam 7 refreshes tanto com 1 quanto com 1000.
    """
    if iterations < 1:
        raise ValueError(f"iterations precisa ser positivo: {iterations}")
    if check_every < 1:
        raise ValueError(f"check_every precisa ser positivo: {check_every}")
    if rng is None:
        rng = np.random.default_rng(20260725)

    st = Strategy3()
    ev, err_seen = {}, 0.0
    converged = ruido = False
    used = iterations

    for t in range(1, iterations + 1):
        # Cronograma geométrico: o passo é 1/(t+1), então a estratégia se move
        # muito no começo e quase nada no fim. Reestimar a cada N iterações
        # gastava o mesmo em ambos os regimes; aqui as reestimativas ficam onde
        # os ranges de fato mudam.
        if t == 1 or (t & (t - 1)) == 0:
            ev, err_seen = _refresh(spot, st, samples, rng)
        step = 1.0 / (t + 1.0)
        for name, target in _best_responses(_action_values(spot, st, ev)).items():
            cur = getattr(st, name)
            setattr(st, name, cur + (target - cur) * step)
        if t % check_every == 0 or (t & (t - 1)) == 0:
            if _exploitability(_action_values(spot, st, ev), st) < tol:
                used = t
                break

    # Parar no piso de ruído seria desperdício: só o refresh custa caro, e com
    # os nós 2-way exatos as iterações extras são quase de graça — elas apertam
    # o sub-jogo, cuja exploitability não tem componente de amostragem nenhuma.
    # Então gasta-se o orçamento inteiro e a honestidade fica no relatório: a
    # exploitability abaixo do erro de amostragem não é distinguível de zero, e
    # `limited_by_sampling` diz qual dos dois limites prendeu.
    expl = _exploitability(_action_values(spot, st, ev), st)
    converged = expl < max(tol, err_seen)
    ruido = converged and expl >= tol

    return Solution3(
        strategy=st,
        iterations=used,
        converged=converged,
        exploitability=expl,
        sample_error=err_seen,
        limited_by_sampling=ruido,
    )
