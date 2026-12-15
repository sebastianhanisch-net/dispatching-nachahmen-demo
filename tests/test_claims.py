"""Jede Zahl der README (DEMO-PLAYBOOK §4): hier nachgerechnet über dieselben Funktionen wie in der App.

Messbasis, wenn nichts anderes steht: 10 Aufträge, Fristen TF 0,4 und RDD 0,6, Ziel gewichtete Verspätung („wT“), 300 feste Testinstanzen (drei Mengen zu je 100, Zufalls-Seeds ab 100000, 200000, 300000),
fünf Trainingspools (Zufalls-Seeds ab 500000, 600000, 700000, 800000, 900000), „Lücke“ = Summe der Kosten / Summe der Optima − 1, Pool-Werte als „Mittel (kleinster bis größter)“.
„Vorn“ heißt: der größte Pool-Wert des einen liegt unter dem kleinsten des anderen (`A.vergleich_paar`) bzw. unter der festen Zahl der Regel (`A.lage`)."""

import functools

import numpy as np
import pytest

import dnm_algorithm as A
import dnm_constants as C
import dnm_evaluation as ev
import dnm_lerner as L
import dnm_regeln as R

B = ev.bereich
Z = ev.zahl
NAMEN = dict(zip(L.ARTEN, ("Logit5", "Logit2", "Baum3", "Baum5")))


@functools.lru_cache(maxsize=None)
def mengen(ziel):
    return A.testmengen(10, ziel)


@functools.lru_cache(maxsize=None)
def klassisch(ziel):
    return {z["name"]: z for z in A.klassische_regeln(mengen(ziel))}


@functools.lru_cache(maxsize=None)
def kurven(ziel):
    return A.lernkurve(10, ziel, mengen(ziel))


def zeile(ziel, art, n):
    return next(z for z in kurven(ziel)[art] if z["n"] == n)


@functools.lru_cache(maxsize=None)
def wiederfinden(ziel):
    return {(z["art"], z["verfahren"]): z for z in A.wiederfinden(10, ziel, mengen(ziel))}


@functools.lru_cache(maxsize=None)
def dagger_logit5():
    return A.dagger_kurven(10, "wT", mengen("wT"), "Logit5", 100)


@functools.lru_cache(maxsize=None)
def zaehlung():
    return A.zaehlung(10, "wT", mengen("wT"))


# --- Die Instanz-Familie und der Löser --------------------------------------------------------------------------------------------------------------

def test_testmengen_und_pools_sind_wie_beschrieben():
    assert [len(m) for m in mengen("wT")] == [100, 100, 100] and len(A.alle(mengen("wT"))) == 300
    assert C.TEST_STARTS == (100000, 200000, 300000) and C.POOLS == (500000, 600000, 700000, 800000, 900000) and C.NS == (5, 10, 20, 50, 100, 200, 500, 1000)
    assert [i.seed for i in mengen("wT")[1][:2]] == [200000, 200001] and all(i.opt > 0 for i in A.alle(mengen("wT")))      # kein Test mit Optimum 0


def test_gleichstaende_auf_den_optimalen_pfaden():
    anteil, mehr, ges = R.mehrere_optimale_anteil(mengen("wT")[0])
    assert (mehr, ges, Z(anteil * 100, 1)) == (399, 1000, "39,9")
    anteil, mehr, ges = R.mehrere_optimale_anteil(mengen("wC")[0])
    assert (mehr, ges, Z(anteil * 100, 1)) == (26, 1000, "2,6")


# --- Klassische Regeln ----------------------------------------------------------------------------------------------------------------------------

def test_klassische_regeln_bei_der_gewichteten_verspaetung():
    k = klassisch("wT")
    erwartet = {"Zufall": "4,190", "SPT": "2,239", "WSPT": "1,162", "EDD": "1,071", "MDD": "0,518", "ATC k = 0.3": "0,398", "ATC k = 0.5": "0,210", "ATC k = 0.7": "0,145",
                "ATC k = 0.9": "0,109", "ATC k = 1.2": "0,134", "ATC k = 1.6": "0,229", "ATC k = 2.5": "0,458", "ATC k = 4.0": "0,709"}
    assert {name: Z(k[name]["luecke"]) for name in erwartet} == erwartet
    assert " ".join(Z(x) for x in k["ATC k = 0.9"]["je_menge"]) == "0,107 0,110 0,111" and Z(k["ATC k = 0.9"]["optimal"] * 100, 1) == "31,3"
    assert min(k, key=lambda name: k[name]["luecke"]) == "ATC k = 0.9"            # unter allen Regeln und allen k des Rasters die beste


def test_das_k_von_atc_wird_auf_200_trainingsinstanzen_ebenfalls_0_9():
    ks = np.arange(0.3, 3.01, 0.1)
    tr = A.trainingsinstanzen(10, "wT", C.POOLS[0], 200)
    luecken = [R.bewerte(tr, R.make_atc(float(k)))["luecke"] for k in ks]
    assert round(float(ks[int(np.argmin(luecken))]), 1) == 0.9 and Z(min(luecken)) == "0,108"


def test_klassische_regeln_bei_der_gewichteten_fertigstellung():
    k = klassisch("wC")
    assert {n: Z(k[n]["luecke"]) for n in ("WSPT", "SPT", "EDD", "MDD", "ATC k = 0.9", "Zufall")} == {"WSPT": "0,000", "SPT": "0,169", "EDD": "0,609", "MDD": "0,552", "ATC k = 0.9": "0,384", "Zufall": "0,618"}
    assert k["WSPT"]["optimal"] == 1.0 and k["WSPT"]["luecke"] == 0.0


# --- Lernkurve (Verhaltensklonen) -------------------------------------------------------------------------------------------------------------------

def test_lernkurve_bei_der_gewichteten_verspaetung_bei_n_5_100_und_1000():
    erwartet = {
        "Logit5": ("0,208 (0,113 bis 0,313)", "0,181 (0,148 bis 0,207)", "0,183 (0,172 bis 0,196)", "flach"),
        "Logit2": ("0,123 (0,109 bis 0,134)", "0,118 (0,112 bis 0,124)", "0,123 (0,122 bis 0,124)", "flach"),
        "Baum3": ("0,967 (0,592 bis 1,760)", "0,788 (0,574 bis 0,956)", "0,708 (0,608 bis 0,865)", "flach"),
        "Baum5": ("1,431 (0,924 bis 2,080)", "0,531 (0,461 bis 0,565)", "0,465 (0,441 bis 0,490)", "faellt"),
    }
    for art, (n5, n100, n1000, form) in erwartet.items():
        assert (B(zeile("wT", art, 5)["luecke"]), B(zeile("wT", art, 100)["luecke"]), B(zeile("wT", art, 1000)["luecke"])) == (n5, n100, n1000), art
        assert A.art_der_kurve([float(np.mean(z["luecke"])) for z in kurven("wT")[art]]) == form, art


def test_lage_gegen_atc_in_den_acht_werten_von_n():
    atc = klassisch("wT")["ATC k = 0.9"]["luecke"]
    lagen = {art: [A.lage(z["luecke"], atc) for z in kurven("wT")[art]] for art in L.ARTEN}
    assert lagen["Logit5"] == ["hinten"] * 8 and lagen["Baum3"] == ["hinten"] * 8 and lagen["Baum5"] == ["hinten"] * 8
    assert lagen["Logit2"] == ["gleichauf", "hinten", "gleichauf", "gleichauf", "hinten", "hinten", "hinten", "hinten"]
    assert sum(1 for art in L.ARTEN for x in lagen[art] if x == "vorn") == 0                       # in keiner der 32 Zellen vor ATC
    assert any(min(z["luecke"]) < atc for z in kurven("wT")["Logit2"])                              # einzelne Pool-Werte des Logits mit zwei Merkmalen liegen unter ATC


def test_mehr_merkmale_schaden_dem_verhaltensklonen_ab_n_20():
    lagen = [A.vergleich_paar(zeile("wT", "Logit2", n)["luecke"], zeile("wT", "Logit5", n)["luecke"]) for n in C.NS]
    assert lagen == ["gleichauf", "gleichauf"] + ["a_vorn"] * 6                                     # N = 5 und 10 gleichauf, ab N = 20 der Logit mit zwei Merkmalen vorn


def test_alle_vier_lerner_liegen_bei_n_1000_unter_edd_und_wspt_und_der_baum_mit_tiefe_3_hinter_mdd():
    k = klassisch("wT")
    m = {art: float(np.mean(zeile("wT", art, 1000)["luecke"])) for art in L.ARTEN}
    assert all(m[art] < k["EDD"]["luecke"] and m[art] < k["WSPT"]["luecke"] for art in L.ARTEN)
    assert m["Logit5"] < k["MDD"]["luecke"] and m["Logit2"] < k["MDD"]["luecke"] and m["Baum5"] < k["MDD"]["luecke"] < m["Baum3"]
    assert max(max(zeile("wT", art, 1000)["luecke"]) for art in ("Logit5", "Logit2", "Baum5")) < k["MDD"]["luecke"]            # auch der größte Pool-Wert


def test_kontrolle_gewichtete_fertigstellung_logit_findet_wspt_wieder():
    assert klassisch("wC")["WSPT"]["luecke"] == 0.0
    erwartet = {"Logit5": ("0,001 (0,000 bis 0,001)", "0,000 (0,000 bis 0,000)"), "Logit2": ("0,000 (0,000 bis 0,000)", "0,000 (0,000 bis 0,000)"),
                "Baum3": ("0,010 (0,000 bis 0,017)", "0,000 (0,000 bis 0,000)"), "Baum5": ("0,014 (0,000 bis 0,032)", "0,000 (0,000 bis 0,000)")}
    for art, (n5, n1000) in erwartet.items():
        assert (B(zeile("wC", art, 5)["luecke"]), B(zeile("wC", art, 1000)["luecke"])) == (n5, n1000), art
    for art in ("Logit5", "Logit2"):
        assert all(float(np.mean(z["luecke"])) < C.NULL_LUECKE for z in kurven("wC")[art]), art
        assert A.art_der_kurve([float(np.mean(z["luecke"])) for z in kurven("wC")[art]]) == "null"
    for art in ("Baum3", "Baum5"):
        assert all(float(np.mean(z["luecke"])) < 0.005 for z in kurven("wC")[art] if z["n"] >= 50), art
    assert Z(float(np.mean(zeile("wC", "Logit5", 1000)["optimal"])) * 100, 1) == "92,9"


# --- Findet der Lerner nur ATC wieder? --------------------------------------------------------------------------------------------------------------

def test_wiederfinden_bei_der_gewichteten_verspaetung():
    w = wiederfinden("wT")
    l2b, l2d, l5b, l5d = (w[("Logit2", "Verhaltensklonen")], w[("Logit2", "DAgger")], w[("Logit5", "Verhaltensklonen")], w[("Logit5", "DAgger")])
    assert (B(l2b["luecke"]), B(l2d["luecke"]), B(l5b["luecke"]), B(l5d["luecke"])) == ("0,123 (0,122 bis 0,124)", "0,112 (0,108 bis 0,116)", "0,183 (0,172 bis 0,196)", "0,153 (0,131 bis 0,183)")
    assert (B(l2b["uebereinstimmung"]), B(l2d["uebereinstimmung"]), B(l5b["uebereinstimmung"]), B(l5d["uebereinstimmung"])) == (
        "0,917 (0,910 bis 0,922)", "0,980 (0,952 bis 0,998)", "0,797 (0,789 bis 0,804)", "0,834 (0,805 bis 0,868)")
    assert ev.k_text(l2b["k"]) == "0,76, 0,78, 0,78, 0,78, 0,76" and ev.k_text(l2d["k"]) == "0,90, 0,82, 0,88, 0,98, 0,88"
    assert A.vergleich_paar(l2b["luecke"], l5b["luecke"]) == "a_vorn"                       # zwei Merkmale gegen fünf: die Pools überlappen nicht
    atc = klassisch("wT")["ATC k = 0.9"]["luecke"]
    assert A.lage(l2b["luecke"], atc) == "hinten" and A.lage(l2d["luecke"], atc) == "gleichauf" and A.lage(l5b["luecke"], atc) == "hinten" and A.lage(l5d["luecke"], atc) == "hinten"


def test_wiederfinden_gelernte_gewichte_haben_atc_form_nur_beim_logit_mit_zwei_merkmalen():
    w = wiederfinden("wT")
    assert all(k is not None for k in w[("Logit2", "Verhaltensklonen")]["k"]) and all(k is None for k in w[("Logit5", "Verhaltensklonen")]["k"])
    assert [k is None for k in w[("Logit5", "DAgger")]["k"]] == [True, False, False, True, False]
    # das größte k bei fünf Merkmalen ist kein ATC-k: dort sind die übrigen Gewichte nicht null
    assert all(abs(x) > 0.05 for z in w[("Logit5", "Verhaltensklonen")]["w"] for x in (z[2], z[4]))


def test_wiederfinden_bei_der_gewichteten_fertigstellung_stimmt_mit_wspt_ueberein():
    w = wiederfinden("wC")
    assert all(Z(float(np.mean(z["luecke"]))) == "0,000" for z in w.values())
    assert {k: B(z["uebereinstimmung"], 2) for k, z in w.items()} == {("Logit2", "Verhaltensklonen"): "0,98 (0,98 bis 0,98)", ("Logit2", "DAgger"): "0,99 (0,98 bis 0,99)",
                                                                         ("Logit5", "Verhaltensklonen"): "0,98 (0,97 bis 0,98)", ("Logit5", "DAgger"): "0,98 (0,98 bis 0,99)"}


def test_verlust_gegen_kosten():
    zeilen = A.verlust_gegen_kosten(10, "wT", mengen("wT"))
    atc, fit = zeilen
    assert (Z(atc["verlust"], 4), Z(atc["luecke"]), Z(fit["verlust"], 4), Z(fit["luecke"])) == ("1,0865", "0,109", "1,0269", "0,196")
    assert fit["verlust"] < atc["verlust"] and fit["luecke"] > atc["luecke"]          # in diesem Fall: der kleinere Verlust gibt die schlechtere Regel
    assert Z(fit["luecke"]) == Z(max(zeile("wT", "Logit5", 1000)["luecke"]))           # die 0,196 ist der größte der fünf Pool-Werte
    assert np.allclose(atc["w"], [1.0, -1 / 0.9, 0, 0, 0])


def test_weiche_etiketten_aendern_nichts_ausserhalb_der_pool_streuung():
    hart = A.lernkurve(10, "wT", mengen("wT"), ns=(200,), weich=False)
    weich = A.lernkurve(10, "wT", mengen("wT"), ns=(200,), weich=True)
    assert {art: B(hart[art][0]["luecke"]) for art in L.ARTEN} == {"Logit5": "0,189 (0,175 bis 0,196)", "Logit2": "0,122 (0,116 bis 0,125)", "Baum3": "0,723 (0,586 bis 0,880)", "Baum5": "0,525 (0,494 bis 0,545)"}
    assert {art: B(weich[art][0]["luecke"]) for art in L.ARTEN} == {"Logit5": "0,187 (0,180 bis 0,201)", "Logit2": "0,120 (0,118 bis 0,125)", "Baum3": "0,713 (0,657 bis 0,819)", "Baum5": "0,472 (0,412 bis 0,536)"}
    assert all(A.vergleich_paar(hart[art][0]["luecke"], weich[art][0]["luecke"]) == "gleichauf" for art in L.ARTEN)                  # die Pools überlappen bei allen vier
    assert round(100 * (1 - float(np.mean(weich["Baum5"][0]["luecke"])) / float(np.mean(hart["Baum5"][0]["luecke"])))) == 10          # beim Baum Tiefe 5 im Mittel 10 % kleiner


# --- Verschiebung -----------------------------------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def verschiebung(art):
    return A.verschiebung_lerner(10, "wT", mengen("wT"), art, 500)


def test_verschiebung_fehlerrate_auf_dem_pfad_gegen_abgewichen():
    erwartet = {"Logit5": ("8,6", 2150, "23,8", 850, "2,78"), "Baum5": ("11,0", 1908, "19,5", 1092, "1,78"), "Baum3": ("18,3", 1428, "24,2", 1572, "1,33"), "Logit2": ("9,6", 2026, "8,7", 974, "0,91")}
    for art, (auf, n_auf, ab, n_ab, verh) in erwartet.items():
        x = verschiebung(art)["Lerner"]
        assert (Z(100 * x["fehler_auf_pfad"], 1), x["zustaende_auf_pfad"], Z(100 * x["fehler_abgewichen"], 1), x["zustaende_abgewichen"], Z(x["fehler_abgewichen"] / x["fehler_auf_pfad"], 2)) == (auf, n_auf, ab, n_ab, verh), art
        assert x["zustaende_auf_pfad"] + x["zustaende_abgewichen"] == 3000
    a = verschiebung("Logit5")["ATC"]
    assert (Z(100 * a["fehler_auf_pfad"], 1), a["zustaende_auf_pfad"], Z(100 * a["fehler_abgewichen"], 1), a["zustaende_abgewichen"], Z(a["fehler_abgewichen"] / a["fehler_auf_pfad"], 2)) == ("10,4", 1983, "12,7", 1017, "1,22")


def test_verschiebung_spannen_ueber_die_fuenf_pools():
    verh, messbar = {}, {}
    for art in L.ARTEN:
        zeilen = [A.verschiebung_lerner(10, "wT", mengen("wT"), art, 500, pool) for pool in C.POOLS]
        verh[art] = [v["Lerner"]["fehler_abgewichen"] / v["Lerner"]["fehler_auf_pfad"] for v in zeilen]
        atc = [v["ATC"]["fehler_abgewichen"] / v["ATC"]["fehler_auf_pfad"] for v in zeilen]
        messbar[art] = sum(1 for lv, av in zip(verh[art], atc) if lv > 1.0 and lv > 1.5 * av)       # die Regel von verdict_verschiebung
    assert {art: (Z(min(v), 2), Z(max(v), 2)) for art, v in verh.items()} == {"Logit5": ("2,40", "2,78"), "Logit2": ("0,91", "0,99"), "Baum3": ("1,33", "1,65"), "Baum5": ("1,55", "1,91")}
    assert Z(verh["Logit5"][0], 2) == Z(max(verh["Logit5"]), 2)                                      # Pool 0 (Tabelle) ist der größte Wert beim Logit mit fünf Merkmalen
    assert messbar == {"Logit5": 5, "Logit2": 0, "Baum3": 0, "Baum5": 1}
    assert Z(verschiebung("Logit5")["ATC"]["fehler_abgewichen"] / verschiebung("Logit5")["ATC"]["fehler_auf_pfad"], 2) == "1,22"


def test_noch_optimal_nach_k_schritten():
    assert " ".join(Z(100 * q, 0) for q in verschiebung("Logit5")["Lerner"]["noch_optimal"]) == "99 93 88 79 67 60 51 42 39 39"
    assert " ".join(Z(100 * q, 0) for q in verschiebung("Logit5")["ATC"]["noch_optimal"]) == "99 93 83 74 62 49 39 31 31 31"
    assert verschiebung("Logit5")["Lerner"]["noch_optimal"][-1] == pytest.approx(verschiebung("Logit5")["Lerner"]["noch_optimal"][-2], abs=0.1)


def test_einzelfehler_kosten_je_schritt():
    tab, cnt = R.einzelfehler_je_schritt(mengen("wT")[0])
    assert " ".join(Z(x) for x in tab[:9]) == "0,552 0,656 0,757 0,919 0,794 0,768 0,740 0,630 0,543" and np.isnan(tab[9]) and cnt == [99, 99, 100, 100, 100, 100, 100, 100, 100, 0]
    assert int(np.argmax(tab[:9])) + 1 == 4                                                  # am teuersten im 4. Schritt, nicht im ersten
    # nicht allgemein: bei wC (n = 10) und bei wT mit n = 4 liegt das Maximum im ersten Schritt
    tab_wc, _ = R.einzelfehler_je_schritt(mengen("wC")[0])
    assert int(np.nanargmax(tab_wc)) == 0 and Z(tab_wc[0]) == "0,149"
    tab_4, _ = R.einzelfehler_je_schritt(A.testmengen(4, "wT")[0])
    assert int(np.nanargmax(tab_4)) == 0 and Z(tab_4[0]) == "1,464"


# --- DAgger gegen Verhaltensklonen ------------------------------------------------------------------------------------------------------------------

def test_dagger_logit_5_merkmale_100_instanzen_je_runde():
    k = dagger_logit5()
    assert (B(k["bc"][0]), B(k["gleich"][0]), B(k["frisch"][0])) == ("0,181 (0,148 bis 0,207)",) * 3                  # Runde 0 ist bei allen dasselbe Verhaltensklonen
    assert B(k["bc"][5]) == "0,183 (0,166 bis 0,201)" and B(k["gleich"][5]) == "0,153 (0,131 bis 0,183)" and B(k["frisch"][5]) == "0,136 (0,126 bis 0,157)"
    assert A.vergleich_paar(k["gleich"][5], k["bc"][5]) == "gleichauf" and A.vergleich_paar(k["frisch"][5], k["bc"][5]) == "a_vorn"
    # Verhaltensklonen mit mehr Instanzen wird nicht besser: größter Mittelwert / kleinster über die Runden 1 bis 5
    mittel_bc = [float(np.mean(k["bc"][r])) for r in range(6)]
    assert Z(min(mittel_bc)) == "0,179" and Z(max(mittel_bc)) == "0,189"


def test_zaehlung_der_sechs_zellen():
    z = zaehlung()
    assert [(c["art"], c["nd"], c["urteil"]) for c in z] == [("Logit5", 20, "gleichauf"), ("Logit5", 100, "gleichauf"), ("Baum3", 20, "gleichauf"), ("Baum3", 100, "gleichauf"),
                                                              ("Baum5", 20, "gleichauf"), ("Baum5", 100, "gleichauf")]
    assert [(B(c["dagger"]), B(c["bc"])) for c in z] == [
        ("0,163 (0,156 bis 0,179)", "0,177 (0,154 bis 0,199)"), ("0,153 (0,131 bis 0,183)", "0,183 (0,166 bis 0,201)"),
        ("0,552 (0,506 bis 0,618)", "0,871 (0,602 bis 1,041)"), ("0,571 (0,447 bis 0,657)", "0,757 (0,623 bis 0,857)"),
        ("0,635 (0,442 bis 0,801)", "0,553 (0,512 bis 0,575)"), ("0,521 (0,434 bis 0,687)", "0,452 (0,403 bis 0,510)")]
    assert sum(1 for c in z if float(np.mean(c["dagger"])) < float(np.mean(c["bc"]))) == 4
    kind, text = ev.verdict_zaehlung(z)
    assert kind == "info" and "DAgger vorn in 0, gleichauf in 6, Verhaltensklonen vorn in 0" in text and "in 4 von 6 Zellen niedriger" in text


# --- Übertragung auf andere Größen und Fristen ------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def uebertragung():
    return {z["name"]: z for z in A.uebertragung()}


def test_uebertragung_ohne_neuabstimmung_von_atc():
    erwartet = {
        "n = 8": ("0,124", "0,140 (0,131 bis 0,150)", "0,645 (0,547 bis 0,779)", "0,408 (0,384 bis 0,430)"),
        "n = 10 (wie im Training)": ("0,107", "0,149 (0,142 bis 0,155)", "0,776 (0,602 bis 0,994)", "0,459 (0,375 bis 0,560)"),
        "n = 12": ("0,128", "0,236 (0,217 bis 0,252)", "0,760 (0,630 bis 0,930)", "0,537 (0,498 bis 0,628)"),
        "lockere Fristen (TF 0,2, RDD 0,4)": ("0,094", "0,177 (0,168 bis 0,191)", "0,832 (0,505 bis 1,178)", "0,506 (0,401 bis 0,602)"),
        "enge Fristen (TF 0,6, RDD 0,2)": ("0,046", "0,092 (0,087 bis 0,100)", "0,485 (0,448 bis 0,609)", "0,334 (0,296 bis 0,381)"),
    }
    u = uebertragung()
    for name, (atc, l5, b3, b5) in erwartet.items():
        assert (Z(u[name]["atc"]), B(u[name]["Logit5"]), B(u[name]["Baum3"]), B(u[name]["Baum5"])) == (atc, l5, b3, b5), name
    assert all(A.lage(u[name]["Logit5"], u[name]["atc"]) == "hinten" for name in u)                    # der Logit liegt in allen fünf Fällen hinter ATC
