import math
from pathlib import Path

import numpy as np
import pytest
from gambitt import cards, panel, ranges, spotcache


@pytest.fixture(autouse=True)
def cache_isolado(tmp_path, monkeypatch):
    monkeypatch.setenv("GAMBITT_CACHE_DIR", str(tmp_path))
    yield tmp_path


def sem_nan(obj):
    """Nenhuma resposta pode conter NaN — nan escapa de toda comparação e
    viraria decisão silenciosa no navegador."""
    if isinstance(obj, dict):
        return all(sem_nan(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(sem_nan(v) for v in obj)
    if isinstance(obj, float):
        return math.isfinite(obj)
    return True


# ------------------------------------------------------------------ postflop

def base_postflop(**extra):
    return {"hand": "Ah Kh", "board": "Qh 7h 2c",
            "range": "22+, A2s+, KTs+, ATo+, KQo", **extra}


def test_postflop_answers_with_the_range_that_produced_the_number():
    """Equity sem o range ao lado é afirmação sem premissa. O postflop não tem
    solver, então o range é suposição do operador — esconder isso transforma
    um chute calibrado em resultado."""
    r = panel.handle_postflop(base_postflop())
    assert 0.0 < r["equity"] < 1.0
    assert r["source"] == panel.FONTE_EXATA
    assert r["range"]["combos"] > 0
    assert len(r["range"]["weights"]) == 169
    assert r["range"]["origin"]
    assert sem_nan(r)


def test_postflop_reports_the_distribution_not_an_outs_count():
    r = panel.handle_postflop(base_postflop())
    d = r["next_card"]
    assert d["total"] == 47
    assert all(0.0 <= c["equity"] <= 1.0 for c in d["cards"])
    assert all(c["weight"] > 0 for c in d["cards"])
    # a distribuição é ordenada por equity, não por "força de out"
    eqs = [c["equity"] for c in d["cards"]]
    assert eqs == sorted(eqs, reverse=True)


def test_postflop_distribution_reconciles_with_the_equity():
    """O peso condicional exposto pela API tem de ser o que reproduz a equity —
    se o painel exportasse peso uniforme, o número da tela não fecharia com a
    própria distribuição que ele mostra."""
    r = panel.handle_postflop(base_postflop())
    cs = r["next_card"]["cards"]
    peso = sum(c["weight"] for c in cs)
    media = sum(c["equity"] * c["weight"] for c in cs) / peso
    assert abs(media - r["equity"]) < 1e-9


def test_postflop_river_has_no_next_card():
    r = panel.handle_postflop(base_postflop(board="Qh 7h 2c 5d Js"))
    assert r["next_card"] is None


def test_postflop_adds_the_pot_odds_verdict_when_asked():
    r = panel.handle_postflop(base_postflop(to_call=6, pot_before_call=18))
    d = r["decision"]
    assert d["action"] == "CALL"
    assert abs(d["required"] - 6 / 24) < 1e-12
    # EV = eq*18 - (1-eq)*6, recalculado aqui em vez de lembrado
    assert abs(d["edge"] - (r["equity"] * 18 - (1 - r["equity"]) * 6)) < 1e-9


def test_postflop_accepts_an_edited_range_vector():
    """A contagem de combos é a do range APÓS bloqueadores, não a nominal.

    AA tem 6 combos; com o herói segurando Ah sobram C(3,2) = 3. Exibir os 6
    nominais ao lado da equity daria ao operador uma premissa que não é a que
    produziu o número.
    """
    w = np.zeros(169)
    w[cards.hand_class_index("AA")] = 1.0
    com_as = panel.handle_postflop(base_postflop(range_weights=w.tolist()))
    assert com_as["range"]["combos"] == 3
    assert "painel" in com_as["range"]["origin"]

    # sem o ás na mão do herói, os 6 combos sobrevivem
    sem_as = panel.handle_postflop(
        base_postflop(hand="Kd Kc", range_weights=w.tolist()))
    assert sem_as["range"]["combos"] == 6


def test_postflop_names_the_field_on_bad_input():
    casos = [
        (base_postflop(hand="Ah Zz"), "hand"),
        (base_postflop(board="Qh 7h"), "board"),          # street inválida
        (base_postflop(hand="Ah Qh"), "repetida"),        # Qh também no board
        (base_postflop(range="lixo"), "range"),
    ]
    for body, esperado in casos:
        with pytest.raises(panel.PanelError, match=esperado):
            panel.handle_postflop(body)


def test_postflop_requires_a_range():
    with pytest.raises(panel.PanelError, match="range"):
        panel.handle_postflop({"hand": "Ah Kh", "board": "Qh 7h 2c"})


# ------------------------------------------------------------------- preflop

def test_preflop_miss_says_so_instead_of_solving_silently():
    """143s de espera sem aviso seria o pior comportamento possível aqui."""
    r = panel.handle_preflop({"btn": 20, "sb": 8, "bb": 15,
                              "seat": "bb", "hand": "55"})
    assert r["cached"] is False
    assert "cache" in r["message"] and "2 minutos" in r["message"]


def test_preflop_serves_the_cached_solution_with_provenance():
    from gambitt import nash3, spot3
    s = spot3.ThreeSpot(btn_stack=20, sb_stack=8, bb_stack=15,
                        payouts=[0.5, 0.3, 0.2])
    sol = nash3.solve_pushfold_3(s, iterations=8, samples=300,
                                 rng=np.random.default_rng(1))
    spotcache.save(spotcache.cache_key([20.0, 8.0, 15.0], [0.5, 0.3, 0.2], [0.5, 1.0]),
                   spotcache.encode_solution3(sol, stacks=[20.0, 8.0, 15.0],
                                              payouts=[0.5, 0.3, 0.2], blinds=[0.5, 1.0]))

    r = panel.handle_preflop({"btn": 20, "sb": 8, "bb": 15,
                              "seat": "bb", "hand": "55"})
    assert r["cached"] is True
    assert r["source"] == panel.FONTE_EQUILIBRIO
    assert "exato" in r["provenance"]
    assert len(r["decisions"]) == 3            # o BB enfrenta três situações
    # payouts é ecoado na resposta: sem isto, "vazio" e "ICM 50/30/20" ficam
    # indistinguíveis no resultado (a premissa some).
    assert r["payouts"] == [0.5, 0.3, 0.2]
    assert sem_nan(r)


def test_preflop_reports_rounding_in_the_provenance():
    from gambitt import nash3, spot3
    s = spot3.ThreeSpot(btn_stack=20, sb_stack=8, bb_stack=15,
                        payouts=[0.5, 0.3, 0.2])
    sol = nash3.solve_pushfold_3(s, iterations=8, samples=300,
                                 rng=np.random.default_rng(1))
    spotcache.save(spotcache.cache_key([20.0, 8.0, 15.0], [0.5, 0.3, 0.2], [0.5, 1.0]),
                   spotcache.encode_solution3(sol, stacks=[20.0, 8.0, 15.0],
                                              payouts=[0.5, 0.3, 0.2], blinds=[0.5, 1.0]))
    r = panel.handle_preflop({"btn": 20.3, "sb": 8.1, "bb": 15.0,
                              "seat": "bb", "hand": "55"})
    assert "20.3" in r["provenance"]


def test_preflop_decisions_carry_a_stable_key():
    """O drill casa a situação sorteada com a entrada certa da resposta por
    este `key` — o texto em prosa de `situation` pode mudar de redação sem
    avisar ninguém que depende dele."""
    from gambitt import nash3, spot3
    s = spot3.ThreeSpot(btn_stack=20, sb_stack=8, bb_stack=15,
                        payouts=[0.5, 0.3, 0.2])
    sol = nash3.solve_pushfold_3(s, iterations=8, samples=300,
                                 rng=np.random.default_rng(1))
    spotcache.save(
        spotcache.cache_key([20.0, 8.0, 15.0], [0.5, 0.3, 0.2], [0.5, 1.0]),
        spotcache.encode_solution3(sol, stacks=[20.0, 8.0, 15.0],
                                   payouts=[0.5, 0.3, 0.2], blinds=[0.5, 1.0]))
    r = panel.handle_preflop({"btn": 20, "sb": 8, "bb": 15,
                              "seat": "bb", "hand": "55"})
    assert {d["key"] for d in r["decisions"]} == \
        {"bb_call_vs_one", "bb_call_vs_two", "bb_call_vs_sb"}


def test_preflop_names_the_field_on_bad_input():
    ok = {"btn": 20, "sb": 8, "bb": 15, "seat": "bb", "hand": "55"}
    with pytest.raises(panel.PanelError, match="seat"):
        panel.handle_preflop({**ok, "seat": "utg"})
    with pytest.raises(panel.PanelError, match="mão"):
        panel.handle_preflop({**ok, "hand": "ZZ"})
    with pytest.raises(panel.PanelError, match="btn"):
        panel.handle_preflop({**ok, "btn": float("nan")})
    with pytest.raises(panel.PanelError, match="sb"):
        panel.handle_preflop({k: v for k, v in ok.items() if k != "sb"})


# --------------------------------------------------------------- preflop hu

def test_preflop_hu_miss_says_so_instead_of_solving_silently():
    r = panel.handle_preflop_hu({"sb": 10, "bb": 10, "seat": "bb", "hand": "55"})
    assert r["cached"] is False
    assert "cache" in r["message"]


def test_preflop_hu_serves_the_cached_solution_sb():
    from gambitt import nash
    sol = nash.solve_pushfold_hu(
        nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[1.0]), iterations=50)
    spotcache.save(spotcache.cache_key([10.0, 10.0], [1.0], [0.5, 1.0]),
                   spotcache.encode_solution_hu(sol, stacks=[10.0, 10.0],
                                                payouts=[1.0], blinds=[0.5, 1.0]))

    r = panel.handle_preflop_hu({"sb": 10, "bb": 10, "seat": "sb", "hand": "AA"})
    assert r["cached"] is True
    assert r["source"] == panel.FONTE_EQUILIBRIO
    assert "cache" in r["provenance"]
    assert len(r["decisions"]) == 1
    assert r["decisions"][0]["key"] == "shove"
    # payouts é ecoado na resposta (default WTA do heads-up, aqui sim correto).
    assert r["payouts"] == [1.0]
    assert sem_nan(r)


def test_preflop_hu_serves_the_cached_solution_bb():
    from gambitt import nash
    sol = nash.solve_pushfold_hu(
        nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[1.0]), iterations=50)
    spotcache.save(spotcache.cache_key([10.0, 10.0], [1.0], [0.5, 1.0]),
                   spotcache.encode_solution_hu(sol, stacks=[10.0, 10.0],
                                                payouts=[1.0], blinds=[0.5, 1.0]))

    r = panel.handle_preflop_hu({"sb": 10, "bb": 10, "seat": "bb", "hand": "72o"})
    assert r["decisions"][0]["key"] == "call"
    assert r["decisions"][0]["action"] == "FOLD"    # 72o não paga all-in a 10bb


def test_preflop_hu_reports_rounding_in_the_provenance():
    from gambitt import nash
    sol = nash.solve_pushfold_hu(
        nash.HuSpot(sb_stack=10, bb_stack=10, payouts=[1.0]), iterations=50)
    spotcache.save(spotcache.cache_key([10.0, 10.0], [1.0], [0.5, 1.0]),
                   spotcache.encode_solution_hu(sol, stacks=[10.0, 10.0],
                                                payouts=[1.0], blinds=[0.5, 1.0]))
    r = panel.handle_preflop_hu({"sb": 10.4, "bb": 9.6, "seat": "sb", "hand": "AA"})
    assert "10.4" in r["provenance"]


def test_preflop_hu_names_the_field_on_bad_input():
    ok = {"sb": 10, "bb": 10, "seat": "sb", "hand": "AA"}
    with pytest.raises(panel.PanelError, match="seat"):
        panel.handle_preflop_hu({**ok, "seat": "btn"})
    with pytest.raises(panel.PanelError, match="mão"):
        panel.handle_preflop_hu({**ok, "hand": "ZZ"})
    with pytest.raises(panel.PanelError, match="bb"):
        panel.handle_preflop_hu({k: v for k, v in ok.items() if k != "bb"})
    with pytest.raises(panel.PanelError, match="sb"):
        panel.handle_preflop_hu({**ok, "sb": float("nan")})


def test_preflop_hu_route_is_registered():
    assert panel._ROTAS["/api/preflop_hu"] is panel.handle_preflop_hu


# ---------------------------------------------------------------------- seed

def test_seed_labels_its_origin_as_convention():
    """O painel precisa distinguir três confiabilidades diferentes; misturá-las
    num só tipo de letra transforma convenção em resultado."""
    r = panel.handle_seed({"position": "btn", "stack": 15})
    assert r["source"] == panel.FONTE_CONVENCAO
    assert "convenção" in r["origin"]
    assert "não equilíbrio" in r["origin"]
    assert len(r["weights"]) == 169
    assert r["combos"] > 0


def test_seed_names_the_field_on_bad_input():
    with pytest.raises(panel.PanelError, match="posição"):
        panel.handle_seed({"position": "utg", "stack": 15})
    with pytest.raises(panel.PanelError, match="stack"):
        panel.handle_seed({"position": "btn", "stack": "dez"})


def test_the_three_sources_are_distinct_strings():
    assert len({panel.FONTE_EQUILIBRIO, panel.FONTE_EXATA,
                panel.FONTE_CONVENCAO}) == 3


# ---------------------------------------------------------------------- drill

def test_drill_spots_is_empty_when_cache_is_empty():
    assert panel.handle_drill_spots({}) == {"spots": []}


def test_drill_spots_lists_what_is_cached():
    from gambitt import nash3, spot3
    s = spot3.ThreeSpot(btn_stack=10, sb_stack=10, bb_stack=10,
                        payouts=[0.5, 0.3, 0.2])
    sol = nash3.solve_pushfold_3(s, iterations=4, samples=200,
                                 rng=np.random.default_rng(1))
    spotcache.save(
        spotcache.cache_key([10.0, 10.0, 10.0], [0.5, 0.3, 0.2], [0.5, 1.0]),
        spotcache.encode_solution3(sol, stacks=[10.0, 10.0, 10.0],
                                   payouts=[0.5, 0.3, 0.2], blinds=[0.5, 1.0]))
    r = panel.handle_drill_spots({})
    assert r["spots"] == [{"stacks": [10.0, 10.0, 10.0],
                           "payouts": [0.5, 0.3, 0.2], "blinds": [0.5, 1.0]}]


def test_drill_situations_match_between_panel_and_static_html():
    """`panel._DECISOES` alimenta `/api/preflop`; `SITUACOES_DRILL` no
    `index.html` alimenta o sorteio do drill no navegador. As duas cópias são
    mantidas à mão e hoje são idênticas byte a byte — nada além deste teste
    impede uma edição futura de re-parear prosa/atributo/ação num só lado,
    caso em que o drill pergunta uma situação e pontua contra outra, sem
    exceção nem sintoma visível.

    Escopo deliberadamente restrito a panel.py <-> index.html: é o par que de
    fato alimenta o drill via `/api/preflop`. `cli.py` tem sua própria cópia,
    hoje idêntica, mas não alimenta o drill — fica de fora.
    """
    html = (Path(__file__).resolve().parent.parent
            / "gambitt" / "static" / "index.html").read_text()
    for decisoes in panel._DECISOES.values():
        for situacao, attr, acao in decisoes:
            trecho = f'["{situacao}", "{attr}", "{acao}"]'
            assert trecho in html, f"divergência panel <-> index.html: {trecho!r}"


def test_decision_tab_exists_and_calls_the_new_hu_route():
    """A aba nova precisa existir com os campos do formulário único, e o
    heads-up — única rota de fato nova nesta entrega — precisa estar ligado
    a ela. (`/api/preflop`, `/api/seed` e `/api/postflop` já apareciam no
    arquivo antes desta aba, então checá-los aqui não provaria nada novo.)"""
    html = (Path(__file__).resolve().parent.parent
            / "gambitt" / "static" / "index.html").read_text()
    assert 'id="f-dec"' in html
    assert 'id="d-hand"' in html
    assert 'function pedirDecisao' in html
    assert '/api/preflop_hu' in html
