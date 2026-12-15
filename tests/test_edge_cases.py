"""Randfälle (DEMO-PLAYBOOK §1d): die Ecken des Reglerraums und kleine, degenerierte Eingaben."""

import itertools

import numpy as np
import pytest

import dnm_algorithm as A
import dnm_constants as C
import dnm_evaluation as ev
import dnm_lerner as L
import dnm_regeln as R
from dnm_scenario import Instanz


@pytest.mark.parametrize("n,ziel", list(itertools.product((C.N_MIN, C.N_MAX), ("wT", "wC"))))
def test_jede_ecke_der_groesse_laeuft_durch_alle_lerner_und_regeln(n, ziel):
    inst = Instanz.erzeuge(n, 1, ziel)
    for art in L.ARTEN:
        wahl, _ = A.lerner_trainieren(n, ziel, art, C.NINST_MIN)
        order, states = R.regel_ordnung(inst, wahl)
        assert sorted(order) == list(range(n)) and R.regret_der_wahlen(inst, states) >= 0
    for wahl in (R.wahl_spt, R.wahl_edd, R.wahl_wspt, R.wahl_mdd, R.make_atc(C.K_ATC)):
        assert sorted(R.regel_ordnung(inst, wahl)[0]) == list(range(n))


@pytest.mark.parametrize("n", (1, 2))
def test_ein_und_zwei_auftraege(n):
    inst = Instanz.erzeuge(n, 3, "wT")
    pfad = inst.opt_pfad()
    assert len(pfad) == n and inst.kosten_reihenfolge([j for _, j in pfad]) == inst.opt
    wahl, _ = L.lerne("Logit5", L.expertendaten([inst], n))
    assert sorted(R.regel_ordnung(inst, wahl)[0]) == list(range(n))
    wahl, _ = L.lerne("Baum3", L.expertendaten([inst], n))
    assert sorted(R.regel_ordnung(inst, wahl)[0]) == list(range(n))


def test_viele_seeds_im_kleinsten_und_groessten_raster_haben_ein_endliches_optimum_und_lerner_laufen():
    for n in (C.N_MIN, C.N_MAX):
        for seed in range(25):
            inst = Instanz.erzeuge(n, seed, "wT")
            assert np.isfinite(inst.opt) and inst.opt >= 0
    inst = Instanz.erzeuge(C.N_MAX, C.SEED_MAX, "wC")
    assert np.isfinite(inst.opt) and inst.opt > 0


def test_optimum_null_gibt_keine_division_durch_null():
    """Alle Fristen weit hinten: jeder Plan kostet 0. Lücke und Einzelfehler sind dann nicht definiert (nan bzw. übersprungen), nie unendlich."""
    inst = Instanz([2, 3, 4], [100, 100, 100], [1, 2, 1], "wT", memo=True)
    assert inst.opt == 0
    b = R.bewerte([inst], R.wahl_edd)
    assert np.isnan(b["luecke"]) and b["optimal"] == 1.0 and b["fehler"] == 0.0
    tab, cnt = R.einzelfehler_je_schritt([inst])
    assert all(np.isnan(x) for x in tab) and cnt == [0, 0, 0]
    assert R.mehrere_optimale_anteil([inst])[0] == pytest.approx(2 / 3)       # zwei der drei Zustände haben mehrere Kandidaten, alle optimal


def test_lernkurve_mit_einem_pool_einem_n_und_einer_testmenge():
    mengen = A.testmengen(4, "wT", starts=(100000,), je=5)
    k = A.lernkurve(4, "wT", mengen, ns=(1,), pools=(500000,))
    assert set(k) == set(L.ARTEN) and all(len(z) == 1 and len(z[0]["luecke"]) == 1 for z in k.values())
    assert A.art_der_kurve([0.5]) == "flach" and A.art_der_kurve([0.001]) == "null"


def test_verschiebung_ohne_abgewichene_zustaende_hat_kein_verhaeltnis():
    """Ein Lerner, der immer optimal wählt (WSPT bei wC), hat nie abgewichene Zustände."""
    insts = [Instanz.erzeuge(5, 100 + s, "wC", memo=True) for s in range(10)]
    v = R.verschiebung(insts, R.wahl_wspt)
    assert v["zustaende_abgewichen"] == 0 and np.isnan(v["fehler_abgewichen"]) and v["fehler_auf_pfad"] == 0.0 and v["noch_optimal"] == [1.0] * 5
    kind, text = ev.verdict_verschiebung("WSPT", {"Lerner": v, "ATC": v})
    assert kind == "info" and "nicht definiert" in text


def test_der_k_bereich_wird_nie_zu_none_bei_atc_gewichten_und_none_bei_anderen():
    assert L.gelerntes_k(np.array([1.0, -1.0, 0, 0, 0])) == 1.0
    assert ev.k_text([None, 0.8]) == "–, 0,80"


def test_waehrung_hat_je_pool_genau_einen_wert_und_beliebig_viele_pools_sind_erlaubt():
    mengen = A.testmengen(4, "wT", starts=(100000,), je=5)
    k = A.dagger_kurven(4, "wT", mengen, "Logit5", 3, pools=(500000, 600000), runden=2)
    assert set(k) == {"bc", "gleich", "frisch"} and all(len(k[s][r]) == 2 for s in k for r in k[s])
    assert k["gleich"][0] == k["bc"][0] == k["frisch"][0]          # Runde 0 ist bei allen dasselbe Verhaltensklonen
