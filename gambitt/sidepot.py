"""Camadas de pote e distribuição com stacks desiguais.

Quando os all-ins têm tamanhos diferentes, o pote se parte em camadas: quem
comprometeu menos só disputa até onde chegou, e o excedente forma potes
laterais entre os que cobriram. O ponto que o motor heads-up nunca precisou
representar é que o EV depende do ranking COMPLETO das mãos — o segundo
colocado leva o pote lateral quando o vencedor está all-in por menos.
"""

import numbers


def _check_seats(n, seats, label):
    for s in seats:
        # numbers.Integral aceita escalar numpy, como icm._check_player_index
        # e equity3._check_seat — os três precisam concordar, porque assentos
        # circulam entre eles.
        if isinstance(s, bool) or not isinstance(s, numbers.Integral):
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
            # Camada formada só por fichas de quem foldou. Não sai de uma
            # sequência legal de apostas — quem detém o maior commit total não
            # pode ser quem foldou, porque só se folda diante de uma aposta de
            # alguém que já comprometeu pelo menos o mesmo. Se chegou aqui, o
            # chamador montou commits/ranks inconsistentes; falhar alto é mais
            # seguro que inventar uma devolução e devolver número errado.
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
        # Checar a faixa ANTES de converter deixava `1.5` passar como 1: o
        # float satisfaz `0 <= o < k` e o `int()` truncava em silêncio, dando
        # um código válido para um padrão que não existe.
        if isinstance(o, bool) or not isinstance(o, numbers.Integral):
            raise ValueError(f"posição inválida em order (esperado int): {o!r}")
        o = int(o)
        if not 0 <= o < k:
            raise ValueError(f"posição inválida em order: {o} (esperado 0 <= o < {k})")
        code += o * (k ** j)
    return code


def decode_order(code, k):
    """Inverso de order_code."""
    if not 0 <= code < k ** k:
        raise ValueError(f"código fora de faixa: {code} (esperado 0 <= código < {k ** k})")
    return tuple((code // (k ** j)) % k for j in range(k))
