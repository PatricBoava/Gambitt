import re

import numpy as np
import pytest
from gambitt import cards, nash, ranges_seed


def pct(pesos):
    return nash.range_percent(pesos)


def test_every_entry_is_a_valid_169_vector():
    for pos in ranges_seed.POSICOES:
        for stack in (5, 10, 12, 15, 20, 30, 100):
            pesos, _ = ranges_seed.opening_range(pos, stack)
            assert pesos.shape == (169,)
            assert (pesos >= 0).all() and (pesos <= 1).all()
            assert pesos.any(), f"{pos} @ {stack}bb não pode ser range vazio"


def test_shorter_stacks_open_wider():
    """Menos manobra postflop e mais valor em levar os blinds."""
    for pos in ranges_seed.POSICOES:
        curto = pct(ranges_seed.opening_range(pos, 10)[0])
        medio = pct(ranges_seed.opening_range(pos, 18)[0])
        fundo = pct(ranges_seed.opening_range(pos, 40)[0])
        assert curto > medio > fundo, pos


def test_the_big_blind_defends_wider_than_the_others_open():
    """O BB já pagou 1bb: o desconto justifica defender mais largo do que os
    outros abrem no mesmo stack."""
    for stack in (10, 18, 40):
        bb = pct(ranges_seed.opening_range("bb", stack)[0])
        assert bb > pct(ranges_seed.opening_range("btn", stack)[0]), stack
        assert bb > pct(ranges_seed.opening_range("sb", stack)[0]), stack


def test_the_button_opens_wider_than_the_small_blind():
    """Posição vale: o BTN age antes mas fecha a ação preflop com vantagem
    posicional postflop contra os dois blinds."""
    for stack in (10, 18, 40):
        assert (pct(ranges_seed.opening_range("btn", stack)[0])
                > pct(ranges_seed.opening_range("sb", stack)[0])), stack


def test_premium_hands_are_always_in():
    for pos in ranges_seed.POSICOES:
        for stack in (5, 15, 50):
            pesos, _ = ranges_seed.opening_range(pos, stack)
            for mao in ("AA", "KK", "AKs"):
                assert pesos[cards.hand_class_index(mao)] > 0, (pos, stack, mao)


def test_the_origin_never_claims_equilibrium():
    """O rótulo é o produto deste módulo tanto quanto o range.

    A árvore de push/fold não tem flop, então nenhum range de equilíbrio se
    aplica aqui. Deixar a interface sugerir o contrário seria número exato
    apoiado em premissa inaplicável.
    """
    for pos in ranges_seed.POSICOES:
        _, origem = ranges_seed.opening_range(pos, 15)
        assert "convenção" in origem
        # Toda menção a equilíbrio tem de ser uma NEGAÇÃO. Proibir a palavra
        # inteira rejeitaria o próprio rótulo correto ("não equilíbrio"); o que
        # não pode existir é uma menção afirmativa, do tipo "equilíbrio
        # resolvido", que daria ao número uma procedência que ele não tem.
        for m in re.finditer("equilíbrio", origem):
            assert origem[max(0, m.start() - 4):m.start()] == "não ", origem
        assert "não equilíbrio" in origem


def test_rejects_invalid_input():
    with pytest.raises(ValueError, match="posição"):
        ranges_seed.opening_range("utg", 10)
    for bad in (0, -5, float("nan"), float("inf"), "dez"):
        with pytest.raises(ValueError):
            ranges_seed.opening_range("btn", bad)


def test_the_open_ended_band_is_described_in_words():
    """A última faixa não tem teto; formatar `inf` produzia "até infbb"."""
    _, origem = ranges_seed.opening_range("btn", 40)
    assert "inf" not in origem
    assert "acima de" in origem
