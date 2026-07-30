import json

import numpy as np
import pytest
from gambitt import nash3, spot3, spotcache


@pytest.fixture(autouse=True)
def cache_isolado(tmp_path, monkeypatch):
    """Cada teste com seu próprio store: o cache real vive em ~/.gambitt."""
    monkeypatch.setenv("GAMBITT_CACHE_DIR", str(tmp_path))
    yield tmp_path


PAY = [0.5, 0.3, 0.2]
BL = [0.5, 1.0]


def test_key_distinguishes_spots_that_differ_only_by_seat_order():
    """A posição é BTN/SB/BB: [20,8,15] e [8,20,15] são spots diferentes.

    Uma chave invariante a permutação serviria o spot errado com aparência de
    acerto — é o modo de colisão que mais custa aqui.
    """
    a = spotcache.cache_key([20, 8, 15], PAY, BL)
    b = spotcache.cache_key([8, 20, 15], PAY, BL)
    c = spotcache.cache_key([15, 8, 20], PAY, BL)
    assert len({a, b, c}) == 3


def test_key_distinguishes_every_input():
    base = spotcache.cache_key([20, 8, 15], PAY, BL)
    assert spotcache.cache_key([20, 8, 16], PAY, BL) != base       # stack
    assert spotcache.cache_key([20, 8, 15], [1.0], BL) != base     # payouts
    assert spotcache.cache_key([20, 8, 15], PAY, [0.5, 2.0]) != base  # blinds


def test_key_is_stable_across_calls():
    a = spotcache.cache_key([20, 8, 15], PAY, BL)
    b = spotcache.cache_key([20.0, 8.0, 15.0], PAY, BL)
    assert a == b


def test_key_changes_when_the_engine_changes(monkeypatch):
    """Solver alterado invalida o gravado. Servir número velho de um motor
    antigo é pior que pagar o recômputo."""
    antes = spotcache.cache_key([20, 8, 15], PAY, BL)
    monkeypatch.setattr(spotcache, "_fingerprint", "outro-motor")
    assert spotcache.cache_key([20, 8, 15], PAY, BL) != antes


def test_round_trip_preserves_the_solution():
    sol = nash3.solve_pushfold_3(
        __import__("gambitt.spot3", fromlist=["x"]).ThreeSpot(
            btn_stack=10, sb_stack=10, bb_stack=10, payouts=PAY),
        iterations=8, samples=300, rng=np.random.default_rng(1))
    key = spotcache.cache_key([10, 10, 10], PAY, BL)
    spotcache.save(key, spotcache.encode_solution3(
        sol, stacks=[10, 10, 10], payouts=PAY, blinds=BL))
    voltou = spotcache.decode_solution3(spotcache.load(key))
    for n in ("btn_shove", "sb_call", "bb_call_vs_one",
              "bb_call_vs_two", "sb_shove", "bb_call_vs_sb"):
        assert np.allclose(getattr(voltou.strategy, n), getattr(sol.strategy, n))
    assert voltou.converged == sol.converged
    assert voltou.iterations == sol.iterations
    assert abs(voltou.exploitability - sol.exploitability) < 1e-12


def test_encode_solution3_embeds_the_spot_in_the_clear():
    """A chave é um hash sem volta; sem o spot em claro no payload, nada
    consegue dizer qual spot um arquivo do cache representa."""
    sol = nash3.solve_pushfold_3(
        spot3.ThreeSpot(btn_stack=10, sb_stack=10, bb_stack=10, payouts=PAY),
        iterations=4, samples=200, rng=np.random.default_rng(1))
    payload = spotcache.encode_solution3(
        sol, stacks=[10, 10, 10], payouts=PAY, blinds=BL)
    assert payload["spot"] == {"stacks": [10.0, 10.0, 10.0],
                               "payouts": PAY, "blinds": BL}


def test_miss_returns_none_and_never_solves():
    assert spotcache.lookup([13, 9, 21], PAY, BL) is None


def test_rounding_is_reported_not_hidden():
    """Quem pede 12,3bb e recebe o spot de 12bb precisa saber."""
    key = spotcache.cache_key([12.0, 8.0, 15.0], PAY, BL)
    spotcache.save(key, {"kind": "teste"})

    exato = spotcache.lookup([12.0, 8.0, 15.0], PAY, BL)
    assert exato is not None and exato.rounded is False
    assert "exato" in exato.note()

    aprox = spotcache.lookup([12.3, 8.1, 15.0], PAY, BL)
    assert aprox is not None and aprox.rounded is True
    assert aprox.served_stacks == [12.0, 8.0, 15.0]
    assert "12.3" in aprox.note() and "12" in aprox.note()


def test_rounding_respects_the_step():
    assert spotcache.round_stacks([12.3, 8.1, 15.4], step=1.0) == [12.0, 8.0, 15.0]
    assert spotcache.round_stacks([12.3, 8.1, 15.4], step=0.5) == [12.5, 8.0, 15.5]
    with pytest.raises(ValueError):
        spotcache.round_stacks([10.0], step=0)


def test_corrupt_file_is_treated_as_absent(cache_isolado):
    """Arquivo corrompido não derruba o painel nem vira resultado."""
    key = spotcache.cache_key([10, 10, 10], PAY, BL)
    (cache_isolado / f"{key}.json").write_text("{isto não é json")
    assert spotcache.load(key) is None


def test_save_is_atomic_leaving_no_partial_file(cache_isolado):
    key = spotcache.cache_key([10, 10, 10], PAY, BL)
    spotcache.save(key, {"kind": "teste", "v": 1})
    assert json.loads((cache_isolado / f"{key}.json").read_text())["v"] == 1
    assert not list(cache_isolado.glob("*.tmp"))


def test_precompute_skips_what_is_already_cached():
    """Rodar de novo não repaga os 143s por spot já resolvido."""
    grade = [10.0]
    a = spotcache.precompute(grade, PAY, BL, iterations=4, samples=200)
    b = spotcache.precompute(grade, PAY, BL, iterations=4, samples=200)
    assert a == (1, 0)
    assert b == (0, 1)


def test_precompute_stores_a_decodable_solution():
    spotcache.precompute([10.0], PAY, BL, iterations=4, samples=200)
    hit = spotcache.lookup([10.0, 10.0, 10.0], PAY, BL)
    assert hit is not None
    sol = spotcache.decode_solution3(hit.payload)
    assert sol.strategy.btn_shove.shape == (169,)


def test_list_all_is_empty_for_an_empty_cache():
    assert spotcache.list_all() == []


def test_list_all_returns_the_stacks_payouts_and_blinds_of_each_entry():
    sol = nash3.solve_pushfold_3(
        spot3.ThreeSpot(btn_stack=10, sb_stack=10, bb_stack=10, payouts=PAY),
        iterations=4, samples=200, rng=np.random.default_rng(1))
    spotcache.save(
        spotcache.cache_key([10, 10, 10], PAY, BL),
        spotcache.encode_solution3(sol, stacks=[10, 10, 10], payouts=PAY, blinds=BL))
    assert spotcache.list_all() == [{"stacks": [10.0, 10.0, 10.0],
                                     "payouts": PAY, "blinds": BL}]


def test_list_all_does_not_deduplicate_distinct_spots():
    """Duas entradas diferentes têm de aparecer as duas — a listagem não
    pode colapsar por engano em algo tipo um `set` de dicts."""
    sol = nash3.solve_pushfold_3(
        spot3.ThreeSpot(btn_stack=10, sb_stack=10, bb_stack=10, payouts=PAY),
        iterations=4, samples=200, rng=np.random.default_rng(1))
    for stacks in ([10, 10, 10], [20, 8, 15]):
        spotcache.save(
            spotcache.cache_key(stacks, PAY, BL),
            spotcache.encode_solution3(sol, stacks=stacks, payouts=PAY, blinds=BL))
    assert len(spotcache.list_all()) == 2


def test_list_all_skips_corrupt_files(cache_isolado):
    (cache_isolado / "lixo.json").write_text("{isto não é json")
    assert spotcache.list_all() == []


def test_list_all_ignores_entries_without_a_spot():
    """Payload sem `spot` (fixture crua de outro teste, ou formato antigo)
    não derruba a listagem — só fica de fora dela."""
    spotcache.save(spotcache.cache_key([9, 9, 9], PAY, BL), {"kind": "teste"})
    assert spotcache.list_all() == []


def test_list_all_drops_entries_from_a_stale_engine_generation(monkeypatch):
    """`lookup()` já fica cego a uma entrada gravada por um motor anterior (a
    chave recomputada com o fingerprint novo não bate mais com o arquivo) —
    `list_all()` tinha de acompanhar, senão o drill oferece um spot que o
    próprio painel não consegue responder."""
    sol = nash3.solve_pushfold_3(
        spot3.ThreeSpot(btn_stack=10, sb_stack=10, bb_stack=10, payouts=PAY),
        iterations=4, samples=200, rng=np.random.default_rng(1))
    spotcache.save(
        spotcache.cache_key([10, 10, 10], PAY, BL),
        spotcache.encode_solution3(sol, stacks=[10, 10, 10], payouts=PAY, blinds=BL))
    assert len(spotcache.list_all()) == 1

    monkeypatch.setattr(spotcache, "_fingerprint", "outro-motor")
    assert spotcache.list_all() == []


def test_list_all_ignores_a_malformed_spot(cache_isolado):
    """`spot` presente mas incompleto (`{}`) não pode escapar pro JS do drill
    — sem `stacks`/`payouts`/`blinds` o front quebraria tentando indexar."""
    (cache_isolado / "malformado.json").write_text(json.dumps({"spot": {}}))
    assert spotcache.list_all() == []


def test_dry_run_reports_without_solving(capsys):
    assert spotcache._main(["--stacks", "10,12", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "8 spots" in out and "faltando" in out
    assert "custo estimado" in out


def test_cli_rejects_malformed_blinds(capsys):
    assert spotcache._main(["--blinds", "0.5", "--dry-run"]) == 2
    assert "blinds" in capsys.readouterr().err.lower()


PAY_HU = [1.0]


def test_round_trip_preserves_the_solution_hu():
    from gambitt import nash
    sol = nash.solve_pushfold_hu(
        nash.HuSpot(sb_stack=10, bb_stack=10, payouts=PAY_HU), iterations=50)
    key = spotcache.cache_key([10, 10], PAY_HU, BL)
    spotcache.save(key, spotcache.encode_solution_hu(
        sol, stacks=[10, 10], payouts=PAY_HU, blinds=BL))
    voltou = spotcache.decode_solution_hu(spotcache.load(key))
    assert np.allclose(voltou.shove, sol.shove)
    assert np.allclose(voltou.call, sol.call)
    assert voltou.converged == sol.converged
    assert voltou.iterations == sol.iterations
    assert abs(voltou.exploitability - sol.exploitability) < 1e-12


def test_encode_solution_hu_embeds_the_spot_in_the_clear():
    """Mesma razão da versão 3-handed: a chave é hash sem volta, e sem o spot
    em claro no payload nada consegue dizer o que um arquivo do cache é."""
    from gambitt import nash
    sol = nash.solve_pushfold_hu(
        nash.HuSpot(sb_stack=10, bb_stack=10, payouts=PAY_HU), iterations=20)
    payload = spotcache.encode_solution_hu(
        sol, stacks=[10, 10], payouts=PAY_HU, blinds=BL)
    assert payload["spot"] == {"stacks": [10.0, 10.0],
                               "payouts": PAY_HU, "blinds": BL}
    assert payload["kind"] == "solution_hu"


def test_precompute_hu_skips_what_is_already_cached():
    grade = [10.0]
    a = spotcache.precompute_hu(grade, PAY_HU, BL, iterations=50)
    b = spotcache.precompute_hu(grade, PAY_HU, BL, iterations=50)
    assert a == (1, 0)
    assert b == (0, 1)


def test_precompute_hu_stores_a_decodable_solution():
    spotcache.precompute_hu([10.0], PAY_HU, BL, iterations=50)
    hit = spotcache.lookup([10.0, 10.0], PAY_HU, BL)
    assert hit is not None
    sol = spotcache.decode_solution_hu(hit.payload)
    assert sol.shove.shape == (169,)
    assert sol.call.shape == (169,)


def test_list_all_excludes_heads_up_entries():
    """O drill indexa spot.stacks[0..2] e as chaves de estratégia 3-handed —
    um spot heads-up (2 stacks) no mesmo store quebraria o sorteio em
    silêncio se `list_all()` o devolvesse."""
    spotcache.precompute_hu([10.0], PAY_HU, BL, iterations=50)
    sol3 = nash3.solve_pushfold_3(
        spot3.ThreeSpot(btn_stack=10, sb_stack=10, bb_stack=10, payouts=PAY),
        iterations=4, samples=200, rng=np.random.default_rng(1))
    spotcache.save(
        spotcache.cache_key([10, 10, 10], PAY, BL),
        spotcache.encode_solution3(sol3, stacks=[10, 10, 10], payouts=PAY, blinds=BL))
    assert spotcache.list_all() == [{"stacks": [10.0, 10.0, 10.0],
                                     "payouts": PAY, "blinds": BL}]


def test_cli_hu_dry_run_reports_without_solving(capsys):
    assert spotcache._main(["--stacks", "10,12", "--hu", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "4 spots" in out and "faltando" in out


def test_cli_hu_defaults_payouts_to_winner_take_all():
    """Sem --payouts, --hu não pode herdar por engano o default 3-handed
    (0.5,0.3,0.2) — o default certo é WTA, o mesmo de `nash.HuSpot`."""
    assert spotcache._main(["--stacks", "10", "--hu", "--iterations", "50"]) == 0
    assert spotcache.lookup([10.0, 10.0], [1.0], [0.5, 1.0]) is not None
