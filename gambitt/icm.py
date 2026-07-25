"""ICM (Malmuth-Harville) e bubble factor.

A probabilidade de um jogador terminar em cada posição é calculada por
programação dinâmica sobre subconjuntos: prob[mask] é a chance de que
exatamente os jogadores de mask ocupem as |mask| primeiras colocações.
Custo O(2^n * n), imediato para até 9 jogadores.
"""

import numbers

WTA = [1.0]     # winner-take-all


def _check_player_index(idx, n, label):
    """Valida um índice de jogador (herói/vilão), aceitando int e inteiros
    numpy. Rejeita índices negativos explicitamente: a indexação negativa do
    Python devolveria o último jogador da lista em vez de sinalizar erro,
    mascarando um índice inválido como um resultado numérico plausível.
    """
    if not isinstance(idx, numbers.Integral):
        raise ValueError(f"índice de {label} inválido: {idx!r}")
    idx_int = int(idx)
    if not 0 <= idx_int < n:
        raise ValueError(
            f"índice de {label} inválido: {idx_int!r} "
            f"(esperado 0 <= índice < {n})"
        )
    return idx_int


def icm_ev(stacks, payouts):
    """EV em dinheiro de cada jogador. Stacks zerados já estão eliminados."""
    stacks = [float(s) for s in stacks]
    n = len(stacks)
    if n == 0:
        raise ValueError("lista de stacks vazia")
    if any(s < 0 for s in stacks):
        raise ValueError("stack negativo")
    if not any(s > 0 for s in stacks):
        raise ValueError("nenhum jogador com fichas")

    pay = (list(float(p) for p in payouts) + [0.0] * n)[:n]
    alive = [i for i in range(n) if stacks[i] > 0]
    dead = [i for i in range(n) if stacks[i] <= 0]

    ev = [0.0] * n
    if dead:
        tail = pay[len(alive):]
        share = sum(tail) / len(dead)
        for i in dead:
            ev[i] = share
        pay = pay[: len(alive)]

    a = len(alive)
    alive_stacks = [stacks[i] for i in alive]
    total = sum(alive_stacks)

    prob = [0.0] * (1 << a)
    prob[0] = 1.0
    for mask in range(1 << a):
        p = prob[mask]
        if p <= 0.0:
            continue
        k = bin(mask).count("1")
        if k >= a:
            continue
        placed = sum(alive_stacks[i] for i in range(a) if mask >> i & 1)
        rem = total - placed
        if rem <= 0.0:
            continue
        for i in range(a):
            if mask >> i & 1:
                continue
            q = p * alive_stacks[i] / rem
            ev[alive[i]] += q * pay[k]
            prob[mask | (1 << i)] += q
    return ev


def bubble_factor(stacks, payouts, hero, villain):
    """Razão entre o EV$ arriscado e o EV$ ganho num confronto herói x vilão.

    Igual a 1 quando o EV$ é linear em fichas (winner-take-all); acima de 1
    quando o ladder de prêmios cobra um prêmio por sobreviver.
    """
    stacks = [float(s) for s in stacks]
    n = len(stacks)
    hero = _check_player_index(hero, n, "herói")
    villain = _check_player_index(villain, n, "vilão")
    if hero == villain:
        raise ValueError("herói e vilão precisam ser jogadores distintos")
    amount = min(stacks[hero], stacks[villain])
    if amount <= 0:
        raise ValueError("confronto exige que ambos tenham fichas")

    now = icm_ev(stacks, payouts)[hero]

    win = list(stacks)
    win[hero] += amount
    win[villain] -= amount
    gain = icm_ev(win, payouts)[hero] - now

    lose = list(stacks)
    lose[hero] -= amount
    lose[villain] += amount
    risk = now - icm_ev(lose, payouts)[hero]

    if gain <= 0:
        raise ValueError(
            "estrutura de prêmios torna o EV$ do herói independente do "
            "tamanho do stack neste confronto (gain == 0): bubble factor "
            "indefinido, não é um erro na entrada"
        )
    return risk / gain
