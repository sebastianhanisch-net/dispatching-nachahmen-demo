"""Verdikte (reine Funktionen): jeder Zweig mit synthetischen Zeilen, damit die festen Regeln (null / fällt / flach, vorn / gleichauf / hinten) genau getestet sind."""

import numpy as np
import pytest

import dnm_algorithm as A
import dnm_constants as C
import dnm_evaluation as ev
from dnm_scenario import Instanz


def _zeilen(mittel, streu=0.0, ns=None):
    ns = ns or C.NS[: len(mittel)]
    return [{"n": n, "luecke": [m - streu, m, m + streu]} for n, m in zip(ns, mittel)]


def test_art_der_kurve_null_faellt_flach_und_die_grenze():
    assert A.art_der_kurve([0.001, 0.0, 0.0]) == "null"
    assert A.art_der_kurve([0.5, 0.3, 0.2]) == "faellt"
    assert A.art_der_kurve([0.5, 0.45, 0.4]) == "flach"
    assert A.art_der_kurve([0.5, 0.8, 0.249]) == "faellt"             # 0,249 < 0,5 · 0,5
    assert A.art_der_kurve([0.5, 0.2, 0.25]) == "flach"                # genau die Hälfte zählt noch nicht als fallend
    assert A.art_der_kurve([0.004, 0.0049]) == "null" and A.art_der_kurve([0.004, 0.005]) == "flach"   # Nullgrenze 0,5 %


def test_lage_vorn_gleichauf_hinten_und_die_grenzen():
    assert A.lage([0.10, 0.11, 0.12], 0.13) == "vorn"
    assert A.lage([0.10, 0.11, 0.12], 0.12) == "gleichauf"            # der größte Pool-Wert gleicht der Referenz: nicht „vorn“
    assert A.lage([0.10, 0.11, 0.12], 0.11) == "gleichauf"
    assert A.lage([0.10, 0.11, 0.12], 0.10) == "gleichauf"
    assert A.lage([0.10, 0.11, 0.12], 0.09) == "hinten"


def test_vergleich_paar_ist_symmetrisch_und_streng():
    assert A.vergleich_paar([1.0, 2.0], [3.0, 4.0]) == "a_vorn" and A.vergleich_paar([3.0, 4.0], [1.0, 2.0]) == "b_vorn"
    assert A.vergleich_paar([1.0, 3.0], [3.0, 4.0]) == "gleichauf"      # 3 gegen 3: nicht „vorn“
    assert A.vergleich_paar([1.0, 5.0], [2.0, 3.0]) == "gleichauf"


def test_verdict_lernkurve_je_zweig_mit_zahlen_im_text():
    art, text = ev.verdict_lernkurve("Logit, alle fünf Merkmale", _zeilen([0.208, 0.2, 0.183], 0.01), "ATC (k = 0,9)", 0.109)
    assert art == "warning" and "0,208" in text and "0,183" in text and "flach" in text and "hinter dieser Regel" in text and "0,109" in text and "über 3 Pools" in text
    art, text = ev.verdict_lernkurve("Baum, Tiefe 5", _zeilen([1.431, 0.6, 0.465], 0.02), "ATC (k = 0,9)", 0.109)
    assert art == "warning" and "fällt" in text and "hinter" in text
    art, text = ev.verdict_lernkurve("Logit, nur ATC-Merkmale", _zeilen([0.123, 0.12, 0.109], 0.01), "ATC (k = 0,9)", 0.109)
    assert art == "info" and "gleichauf" in text and "flach" in text
    art, text = ev.verdict_lernkurve("Lerner", _zeilen([0.2, 0.15, 0.08], 0.01), "ATC (k = 0,9)", 0.109)
    assert art == "success" and "besser als diese Regel" in text
    art, text = ev.verdict_lernkurve("Logit, alle fünf Merkmale", _zeilen([0.001, 0.0, 0.0], 0.0), "WSPT", 0.0)
    assert art == "success" and "unter 0,5 %" in text and "über dem Optimum" in text and "fast immer" not in text
    # mit Nullreferenz (WSPT bei wC) und kleinen positiven Pool-Werten über der Nullgrenze: hinten, nicht „vorn“
    art, text = ev.verdict_lernkurve("Baum, Tiefe 5", _zeilen([0.02, 0.012, 0.01], 0.001), "WSPT", 0.0)
    assert art == "warning" and "hinter" in text


def test_verdict_instanz_regret_null_besser_schlechter_gleich(hand):
    art, text = ev.verdict_instanz(hand, "Lerner", 17.0, 20.0, "WSPT", True)
    assert art == "success" and "Regret 0" in text and "dieselbe Reihenfolge" in text
    art, text = ev.verdict_instanz(hand, "Lerner", 17.0, 20.0, "WSPT", False)
    assert art == "success" and "andere Reihenfolge, gleiche Kosten" in text
    art, text = ev.verdict_instanz(hand, "Lerner", 20.0, 27.0, "ATC", False)
    assert art == "info" and "Regret 3" in text and "besser als ATC" in text and "17,6 %" in text
    art, text = ev.verdict_instanz(hand, "Lerner", 27.0, 20.0, "ATC", False)
    assert art == "warning" and "Regret 10" in text and "58,8 %" in text and "ATC kommt hier auf Kosten 20" in text
    art, text = ev.verdict_instanz(hand, "Lerner", 20.0, 20.0, "ATC", False)
    assert art == "info" and "dieselben Kosten" in text


def _wf(l2_bc, l5_bc, k2=(0.78, 0.78), ue=(0.9, 0.9)):
    def z(art, v, luecke, k):
        return {"art": art, "verfahren": v, "luecke": luecke, "uebereinstimmung": list(ue), "k": list(k), "w": []}
    return [z("Logit2", "Verhaltensklonen", l2_bc, k2), z("Logit2", "DAgger", l2_bc, k2), z("Logit5", "Verhaltensklonen", l5_bc, (None, None)), z("Logit5", "DAgger", l5_bc, (None, None))]


def test_verdict_wiederfinden_alle_zweige():
    art, text = ev.verdict_wiederfinden(0, _wf([0.12, 0.13], [0.17, 0.19]))
    assert art == "warning" and "schlechter" in text and "0,78" in text and "2 von 2 Pools" in text and "90,0 %" in text
    art, text = ev.verdict_wiederfinden(0, _wf([0.17, 0.19], [0.12, 0.13]))
    assert art == "success" and "kleiner" in text
    art, text = ev.verdict_wiederfinden(0, _wf([0.12, 0.17], [0.15, 0.19]))
    assert art == "info" and "kein Unterschied außerhalb der Pool-Streuung" in text
    art, text = ev.verdict_wiederfinden(0, _wf([0.12, 0.13], [0.17, 0.19], k2=(None, None)))
    assert "0 von 2 Pools mit ATC-Form" in text and "–, –" in text and "in keinem Pool eine ATC-artige Regel" in text and "lernt der Logit" not in text
    art, text = ev.verdict_wiederfinden(0, _wf([0.12, 0.13], [0.17, 0.19], k2=(0.78, None)))
    assert "1 von 2 Pools mit ATC-Form" in text and "nur in einem Teil der Pools" in text and "lernt der Logit" not in text
    art, text = ev.verdict_wiederfinden(1, _wf([0.0, 0.0], [0.0, 0.0]))
    assert art == "info" and "WSPT" in text and "gelerntes k gibt es hier nicht" in text


def _v(auf, ab):
    return {"fehler_auf_pfad": auf, "fehler_abgewichen": ab, "zustaende_auf_pfad": 100, "zustaende_abgewichen": 50, "noch_optimal": [1.0]}


def test_verdict_verschiebung_alle_zweige():
    art, text = ev.verdict_verschiebung("Logit", {"Lerner": _v(0.086, 0.238), "ATC": _v(0.104, 0.127)})
    assert art == "warning" and "8,6 %" in text and "23,8 %" in text and "2,77" in text and "1,22" in text and "messbar" in text
    art, text = ev.verdict_verschiebung("Baum", {"Lerner": _v(0.11, 0.195), "ATC": _v(0.104, 0.127)})
    assert art == "info" and "1,77" in text and "nicht mehr als das 1,5-fache" in text
    art, text = ev.verdict_verschiebung("Logit", {"Lerner": _v(0.096, 0.087), "ATC": _v(0.104, 0.127)})
    assert art == "success" and "nicht häufiger" in text
    art, text = ev.verdict_verschiebung("Logit", {"Lerner": _v(0.0, float("nan")), "ATC": _v(0.104, 0.127)})
    assert art == "info" and "nicht definiert" in text
    # ATC irrt auf abgewichenen Zuständen kaum häufiger (Verhältnis 0,5), der Lerner ebenfalls nicht: kein „deutlich häufiger“
    art, text = ev.verdict_verschiebung("Lerner", {"Lerner": _v(0.1, 0.09), "ATC": _v(0.2, 0.1)})
    assert art == "success"


def _kurven(gleich, bc, runden=5):
    return {"gleich": {runden: gleich}, "bc": {runden: bc}}


def test_verdict_dagger_alle_zweige():
    art, text = ev.verdict_dagger("Logit", 100, 5, _kurven([0.10, 0.11], [0.15, 0.16]))
    assert art == "success" and "100 statt 600 gelösten Instanzen" in text and "0,105" in text
    art, text = ev.verdict_dagger("Logit", 20, 5, _kurven([0.2, 0.3], [0.1, 0.15]))
    assert art == "warning" and "Verhaltensklonen liegt vorn" in text
    art, text = ev.verdict_dagger("Logit", 100, 5, _kurven([0.15, 0.18], [0.17, 0.2]))
    assert art == "info" and "gleichauf" in text and "überlappen" in text


def _zelle(art, nd, d, b):
    return {"art": art, "nd": nd, "dagger": d, "bc": b, "urteil": A.vergleich_paar(d, b)}


def test_verdict_zaehlung_zaehlt_vorn_gleichauf_und_mittel():
    zeilen = [_zelle("Logit5", 20, [0.1, 0.11], [0.2, 0.21]), _zelle("Logit5", 100, [0.15, 0.18], [0.17, 0.2]), _zelle("Baum3", 20, [0.5, 0.6], [0.4, 0.45]),
              _zelle("Baum3", 100, [0.3, 0.31], [0.1, 0.12]), _zelle("Baum5", 20, [0.5, 0.52], [0.51, 0.6]), _zelle("Baum5", 100, [0.5, 0.52], [0.2, 0.3])]
    art, text = ev.verdict_zaehlung(zeilen)
    assert "Von 6 Zellen: DAgger vorn in 1, gleichauf in 2, Verhaltensklonen vorn in 3" in text and "in 3 von 6 Zellen niedriger" in text and art == "warning"
    art, text = ev.verdict_zaehlung(zeilen[:2])
    assert art == "info" and "Von 2 Zellen: DAgger vorn in 1, gleichauf in 1, Verhaltensklonen vorn in 0" in text


def test_zahlen_im_deutschen_format():
    assert ev.zahl(3.14159) == "3,142" and ev.zahl(0.0) == "0,000" and ev.prozent(0.056) == "5,6 %" and ev.prozent(0.005, 1) == "0,5 %"
    assert ev.bereich([0.1, 0.2, 0.3]) == "0,200 (0,100 bis 0,300)"
    assert ev.reihenfolge_text([0, 2, 1]) == "1 → 3 → 2"
