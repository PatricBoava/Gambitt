from gambitt import cli, icm, spot3


def run(args):
    return cli.main(args)


def base(*extra):
    return ["spot3", "--btn", "10", "--sb", "10", "--bb", "10",
            "--hand", "AA", "--seat", "btn", "--iterations", "60",
            "--samples", "600", *extra]


def test_three_handed_spot_succeeds(capsys):
    assert run(base()) == 0
    out = capsys.readouterr().out
    assert "3-HANDED" in out
    assert "SHOVE" in out


def test_reports_icm_active_with_three_players(capsys):
    run(base("--payouts", "0.5,0.3,0.2"))
    out = capsys.readouterr().out
    assert "ICM ativo" in out
    # o valor impresso tem de ser o bubble factor de verdade, não um rótulo
    esperado = icm.bubble_factor([10.0, 10.0, 10.0], [0.5, 0.3, 0.2],
                                 spot3.BTN, spot3.SB)
    assert esperado > 1.0, "com três jogadores e ladder o ICM tem de morder"
    assert f"{esperado:.3f}" in out


def test_reports_the_bubble_factor_against_each_opponent(capsys):
    """Com stacks desiguais os dois adversários não valem o mesmo risco;
    escolher um vilão arbitrário esconderia a diferença."""
    run(["spot3", "--btn", "20", "--sb", "6", "--bb", "12", "--hand", "AA",
         "--seat", "btn", "--payouts", "0.5,0.3,0.2",
         "--iterations", "60", "--samples", "600"])
    out = capsys.readouterr().out
    a = icm.bubble_factor([20.0, 6.0, 12.0], [0.5, 0.3, 0.2], spot3.BTN, spot3.SB)
    b = icm.bubble_factor([20.0, 6.0, 12.0], [0.5, 0.3, 0.2], spot3.BTN, spot3.BB)
    assert abs(a - b) > 1e-6, "os dois adversários deveriam diferir neste spot"
    assert f"{a:.3f}" in out and f"{b:.3f}" in out


def test_winner_take_all_is_still_chip_ev(capsys):
    run(base("--payouts", "1"))
    out = capsys.readouterr().out.lower()
    assert "chip ev" in out


def test_equal_second_and_third_prizes_are_chip_ev_not_icm(capsys):
    """Com 2º e 3º pagando igual, EV = p1 + P(1º)·(p0−p1) é afim em fichas e o
    bubble factor é exatamente 1.

    Antes a CLI rotulava isso "ICM ativo" e imprimia, na mesma linha, a prosa
    "arriscar custa mais do que dobrar rende" ao lado de um 1.000 que a
    desmentia. Winner-take-all é só o caso particular desses prêmios serem zero.
    """
    assert abs(icm.bubble_factor([10.0, 10.0, 10.0], [0.5, 0.25, 0.25], 0, 1) - 1.0) < 1e-12
    run(base("--payouts", "0.5,0.25,0.25"))
    out = capsys.readouterr().out
    assert "chip EV" in out
    assert "ICM ativo" not in out


def test_flat_payouts_report_indifference_instead_of_solving(capsys):
    """Prêmios todos iguais: o EV$ não depende do resultado da mão, então não
    existe equilíbrio determinado.

    Rodar o solver ali produzia uma tabela de "Equilíbrio" completa e plausível
    a partir de ruído de ponto flutuante — chegando a recomendar FOLD com AA.
    Mesma política do caminho heads-up, que já curto-circuita esse caso.
    """
    assert run(base("--payouts", "0.33,0.33,0.33")) == 0
    out = capsys.readouterr().out
    assert "indiferente" in out
    assert "Equilíbrio" not in out
    assert "FOLD" not in out


def test_shows_every_decision_the_seat_faces(capsys):
    """O SB decide duas vezes e o BB três — mostrar uma só esconderia metade
    da resposta, incluindo, para o SB, a situação mais comum: o BTN age antes."""
    run(base("--seat", "sb"))
    out = capsys.readouterr().out
    assert "BTN deu shove" in out and "BTN foldou" in out

    run(base("--seat", "bb"))
    out = capsys.readouterr().out
    assert "SB foldou" in out
    assert "BTN e SB all-in" in out
    assert "SB deu shove" in out


def test_shows_all_six_equilibrium_ranges(capsys):
    run(base())
    out = capsys.readouterr().out
    for rotulo, _ in cli._RESUMO:
        assert rotulo in out


def test_reports_sampling_error(capsys):
    run(base())
    assert "amostragem" in capsys.readouterr().out.lower()


def test_warns_when_it_did_not_converge(capsys):
    """Uma iteração não converge nunca, então o aviso TEM de sair.

    A versão anterior era `if "AVISO" in out:` — se o aviso sumisse, o teste
    que existe para garanti-lo passaria calado.
    """
    run(base("--iterations", "1", "--samples", "400"))
    out = capsys.readouterr().out
    assert "AVISO" in out
    assert "NÃO é um equilíbrio" in out


def test_invalid_seat_reports_the_field(capsys):
    try:
        run(["spot3", "--btn", "10", "--sb", "10", "--bb", "10",
             "--hand", "AA", "--seat", "utg"])
    except SystemExit as exc:                 # argparse rejeita a escolha
        assert exc.code == 2
    assert "seat" in capsys.readouterr().err.lower()


def test_non_finite_stack_reports_the_field(capsys):
    assert run(["spot3", "--btn", "nan", "--sb", "10", "--bb", "10",
                "--hand", "AA", "--seat", "btn"]) == 2
    assert "btn" in capsys.readouterr().err.lower()


def test_infinite_stack_reports_the_field(capsys):
    assert run(["spot3", "--btn", "inf", "--sb", "10", "--bb", "10",
                "--hand", "AA", "--seat", "btn"]) == 2
    assert "btn" in capsys.readouterr().err.lower()


def test_invalid_hand_reports_the_field(capsys):
    assert run(["spot3", "--btn", "10", "--sb", "10", "--bb", "10",
                "--hand", "ZZ", "--seat", "btn"]) == 2
    assert "hand" in capsys.readouterr().err.lower()


def test_stack_below_the_big_blind_reports_the_field(capsys):
    assert run(["spot3", "--btn", "10", "--sb", "0.6", "--bb", "10",
                "--hand", "AA", "--seat", "btn"]) == 2
    assert "big blind" in capsys.readouterr().err.lower()


def test_four_payout_positions_are_rejected(capsys):
    assert run(["spot3", "--btn", "10", "--sb", "10", "--bb", "10",
                "--hand", "AA", "--seat", "btn",
                "--payouts", "0.4,0.3,0.2,0.1"]) == 2
    assert "payouts" in capsys.readouterr().err.lower()


def test_heads_up_subcommand_still_rejects_three_positions(capsys):
    """A generalização de _parse_payouts não pode afrouxar o spot heads-up."""
    assert run(["spot", "--sb", "10", "--bb", "10",
                "--payouts", "0.5,0.3,0.2"]) == 2
    assert "payouts" in capsys.readouterr().err.lower()
