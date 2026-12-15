"""Eigenschaften (ORACLE-PLAYBOOK, Schicht Eigenschaften): Merkmale ohne Einheit, Daten wachsen, Reihenfolge der Trainingsinstanzen, Lerner deterministisch."""

import numpy as np

import dnm_lerner as L
import dnm_regeln as R
from dnm_scenario import Instanz


def skaliert(inst, faktor):
    return Instanz(inst.p * faktor, inst.d * faktor, inst.w, inst.ziel)


def test_die_wahl_der_regeln_aendert_sich_nicht_wenn_alle_zeiten_mit_demselben_faktor_wachsen():
    """Die Merkmale haben keine Einheit (Zeiten werden durch p̄ geteilt); log(w/p) verschiebt nur alle Kandidaten um dieselbe Zahl."""
    lerner_w = np.array([0.9, -0.7, -2.5, 0.8, -1.9])
    wahlen = {"SPT": R.wahl_spt, "EDD": R.wahl_edd, "WSPT": R.wahl_wspt, "MDD": R.wahl_mdd, "ATC": R.make_atc(0.9), "Logit": R.make_linear(lerner_w)}
    insts = [Instanz.erzeuge(8, 1100 + s, "wT") for s in range(25)]
    for name, wahl in wahlen.items():
        for faktor in (3, 10):
            for inst in insts:
                assert R.regel_ordnung(inst, wahl)[0] == R.regel_ordnung(skaliert(inst, faktor), wahl)[0], (name, faktor)


def test_ein_baum_waehlt_bei_skalierten_zeiten_dasselbe():
    insts = [Instanz.erzeuge(8, 1200 + s, "wT") for s in range(40)]
    wahl, _ = L.lerne("Baum5", L.expertendaten(insts[:30], 8))
    for inst in insts[30:]:
        assert R.regel_ordnung(inst, wahl)[0] == R.regel_ordnung(skaliert(inst, 7), wahl)[0]


def test_der_optimale_plan_aendert_sich_nicht_wenn_alle_zeiten_mit_demselben_faktor_wachsen():
    for s in range(20):
        inst = Instanz.erzeuge(8, 1300 + s, "wT")
        gross = skaliert(inst, 5)
        assert [j for _, j in inst.opt_pfad()] == [j for _, j in gross.opt_pfad()] and abs(gross.opt - 5 * inst.opt) < 1e-6


def test_die_gewichte_des_logit_haengen_nicht_an_der_reihenfolge_der_trainingsinstanzen():
    insts = [Instanz.erzeuge(7, 1400 + s, "wT") for s in range(30)]
    _, w1 = L.lerne("Logit5", L.expertendaten(insts, 7))
    _, w2 = L.lerne("Logit5", L.expertendaten(insts[::-1], 7))
    assert np.allclose(w1, w2, atol=1e-6)


def test_der_lerner_ist_deterministisch():
    insts = [Instanz.erzeuge(7, 1500 + s, "wT") for s in range(20)]
    for art in L.ARTEN:
        _, m1 = L.lerne(art, L.expertendaten(insts, 7))
        _, m2 = L.lerne(art, L.expertendaten(insts, 7))
        assert (np.array_equal(m1, m2) if art.startswith("Logit") else m1 == m2), art


def test_die_daten_wachsen_mit_n_und_ein_kleineres_n_nimmt_die_ersten_zeilen():
    insts = [Instanz.erzeuge(6, 1600 + s, "wT") for s in range(12)]
    gross = L.expertendaten(insts, 6)
    klein = L.expertendaten(insts[:5], 6)
    assert len(gross) == 12 * 6 and len(klein) == 5 * 6
    assert np.array_equal(gross.arrays(5 * 6)[0], klein.arrays()[0]) and np.array_equal(gross.arrays(5 * 6)[3], klein.arrays()[3])
    _, w_prefix = L.lerne("Logit5", gross, zeilen=5 * 6)
    _, w_klein = L.lerne("Logit5", klein)
    assert np.array_equal(w_prefix, w_klein)


def test_die_luecke_ist_nichtnegativ_und_kein_plan_ist_billiger_als_das_optimum():
    insts = [Instanz.erzeuge(8, 1700 + s, "wT") for s in range(30)]
    for wahl in (R.wahl_edd, R.make_atc(0.9), R.wahl_wspt):
        b = R.bewerte(insts, wahl)
        assert b["luecke"] >= 0 and np.all(b["kosten"] >= b["opt"] - 1e-9)


def test_der_zufall_ist_bei_gleichem_zufalls_seed_gleich():
    from dnm_rng import SplitMix64
    inst = Instanz.erzeuge(8, 3, "wT")
    assert R.regel_ordnung(inst, R.make_zufall(SplitMix64(5)))[0] == R.regel_ordnung(inst, R.make_zufall(SplitMix64(5)))[0]
