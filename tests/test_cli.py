import re

import pytest
from gambitt import cli


def run(args):
    return cli.main(args)


def _action_from_output(out):
    """Extrai SHOVE/FOLD da linha 'Mão: ... ▸ AÇÃO' do output renderizado."""
    m = re.search(r"▸\s+(SHOVE|FOLD)", out)
    assert m, f"nenhuma ação encontrada em: {out!r}"
    return m.group(1)


def test_spot_command_succeeds(capsys):
    assert run(["spot", "--sb", "10", "--bb", "10", "--hand", "AA"]) == 0
    out = capsys.readouterr().out
    assert "SHOVE" in out
    assert "bubble factor" in out.lower()


def test_marginal_hand_is_reported_with_its_ev(capsys):
    run(["spot", "--sb", "10", "--bb", "10", "--hand", "K5o"])
    out = capsys.readouterr().out
    assert "EV" in out


def test_worst_hand_folds_deep(capsys):
    run(["spot", "--sb", "25", "--bb", "25", "--hand", "32o"])
    assert "FOLD" in capsys.readouterr().out


def test_winner_take_all_regime_is_announced(capsys):
    run(["spot", "--sb", "10", "--bb", "10", "--hand", "AA"])
    out = capsys.readouterr().out.lower()
    assert "winner-take-all" in out or "chip ev" in out


def test_ladder_regime_is_announced(capsys):
    """Heads-up ICM é idêntico a chip EV (ver gambitt/icm.py e
    tests/test_nash_solve.py::test_payout_structure_does_not_change_the_heads_up_equilibrium).
    Um ladder real (0.65/0.35) não pode ser anunciado como "ICM ativo" — o
    bubble factor é exatamente 1, e o texto precisa explicar a equivalência
    heads-up em vez de afirmar algo que o próprio número contradiz.
    """
    run(["spot", "--sb", "10", "--bb", "10", "--hand", "AA", "--payouts", "0.65,0.35"])
    out = capsys.readouterr().out.lower()
    assert "duas colocações possíveis" in out
    assert "bubble factor 1.000" in out


def test_ladder_and_wta_agree_on_the_recommended_action(capsys):
    """Pina a propriedade que o texto do regime agora afirma: com os mesmos
    stacks e a mesma mão, um payout ladder e winner-take-all têm que
    recomendar a MESMA ação — é exatamente isso que "o ladder não muda
    nenhuma decisão aqui" quer dizer. Se essa propriedade um dia divergir do
    texto, este teste quebra antes que o texto vire uma afirmação falsa."""
    run(["spot", "--sb", "10", "--bb", "10", "--hand", "K5o"])
    wta_action = _action_from_output(capsys.readouterr().out)

    run(["spot", "--sb", "10", "--bb", "10", "--hand", "K5o", "--payouts", "0.65,0.35"])
    ladder_action = _action_from_output(capsys.readouterr().out)

    assert wta_action == ladder_action


def test_invalid_hand_reports_the_field(capsys):
    assert run(["spot", "--sb", "10", "--bb", "10", "--hand", "ZZ"]) == 2
    assert "hand" in capsys.readouterr().err.lower()


def test_invalid_stack_reports_the_field(capsys):
    assert run(["spot", "--sb", "0", "--bb", "10", "--hand", "AA"]) == 2
    assert "stack" in capsys.readouterr().err.lower()


def test_nan_stack_reports_the_field(capsys):
    """`argparse` com type=float aceita "nan" silenciosamente, e nan falha
    toda comparação (sb_stack <= 0 dá False), então HuSpot.__post_init__
    sozinho não barra isso — sem uma checagem explícita de finitude, este
    input faz o ValueError de "nenhum jogador com fichas" (de dentro do
    solver) subir como traceback para o operador."""
    assert run(["spot", "--sb", "nan", "--bb", "10", "--hand", "AA"]) == 2
    assert "--sb" in capsys.readouterr().err


def test_infinite_stack_reports_the_field(capsys):
    """inf passa incólume pelas checagens de HuSpot (inf > 0, inf > blind),
    e o pior desfecho possível: sem a validação de finitude, o comando sai
    0 e imprime "bubble factor nan"/"EV shove +nan" — um resultado de
    aparência confiável construído sobre lixo, sem nenhum sinal de erro."""
    assert run(["spot", "--sb", "inf", "--bb", "10", "--hand", "AA"]) == 2
    assert "--sb" in capsys.readouterr().err


def test_non_finite_payout_reports_the_field(capsys):
    assert run(["spot", "--sb", "10", "--bb", "10", "--hand", "AA",
                "--payouts", "nan,0.5"]) == 2
    assert "payouts" in capsys.readouterr().err.lower()


def test_inverted_ladder_is_rejected(capsys):
    """pay[0] < pay[1] faz EV_0 = pay[1] + frac*(pay[0]-pay[1]) uma
    transformação afim DECRESCENTE — todo best response inverteria, e o
    parágrafo de invariância afim impresso no mesmo output teria uma
    precondição (pay[0] > pay[1]) falsa sem essa checagem. Spec §6: "se o
    spot não é representável, o app recusa — nunca chuta um número"."""
    assert run(["spot", "--sb", "10", "--bb", "10", "--hand", "AA",
                "--payouts", "0.3,0.7"]) == 2
    assert "payouts" in capsys.readouterr().err.lower()


def test_all_zero_payouts_are_rejected(capsys):
    """Pool zerado não é um spot representável — precisa de ao menos um
    prêmio estritamente positivo."""
    assert run(["spot", "--sb", "10", "--bb", "10", "--hand", "AA",
                "--payouts", "0,0"]) == 2
    assert "payouts" in capsys.readouterr().err.lower()


def test_too_many_payout_tiers_are_rejected(capsys):
    """Este CLI só resolve heads-up (2 jogadores). Antes desta validação,
    `--payouts 0.5,0.3,0.2` era truncado em silêncio para `[0.5, 0.3]` —
    o operador via o resultado de um modelo diferente do que pediu."""
    assert run(["spot", "--sb", "10", "--bb", "10", "--hand", "AA",
                "--payouts", "0.5,0.3,0.2"]) == 2
    assert "payouts" in capsys.readouterr().err.lower()


def test_flat_payout_short_circuits_without_solving(capsys):
    """Prêmios empatados (chop 50/50): o EV$ não depende do resultado,
    então nenhuma estratégia é melhor que outra. O comando não deve
    solucionar nem imprimir um "Equilíbrio" — só declarar a indiferença.
    Estrutura válida (exit 0), não um erro de entrada."""
    assert run(["spot", "--sb", "10", "--bb", "10", "--hand", "AA",
                "--payouts", "0.5,0.5"]) == 0
    out = capsys.readouterr().out
    assert "empatados" in out.lower()
    assert "Equilíbrio" not in out
    assert "indiferente" in out.lower()


def test_indifference_threshold_is_in_big_blinds_not_prize_pool_fraction(capsys):
    """A6o a 25bb: o mesmo erro real em fichas (~0.28bb, ver EV shove/EV
    fold em bb no output) tinha diferença em EV$ de 0.0055 sob WTA (não
    disparava a nota com o limiar antigo de 0.002) e de 0.0017 sob um
    ladder 65/35 (disparava — um "erro que custa quase nada" que na
    verdade vale ~0.28bb, uma reversão real de push/fold). Limiar em bb
    trata os dois casos da mesma forma, como deveria: mesmo spot, mesma
    mão, mesma ação, mesmo custo real."""
    run(["spot", "--sb", "25", "--bb", "25", "--hand", "A6o"])
    out_wta = capsys.readouterr().out
    assert "Spot de indiferença" not in out_wta

    run(["spot", "--sb", "25", "--bb", "25", "--hand", "A6o",
         "--payouts", "0.65,0.35"])
    out_ladder = capsys.readouterr().out
    assert "Spot de indiferença" not in out_ladder
