"""Kern gegen Handrechnung: das Beispiel von Hand (vier Aufträge), Merkmale, Regeln, Zufallsquelle, Erzeuger, Lerner an kleinen Fällen."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

import dnm_constants as C
import dnm_lerner as L
import dnm_regeln as R
from dnm_rng import SplitMix64
from dnm_scenario import Instanz, erzeuge_daten
from conftest import HAND_D, HAND_P, HAND_W


def kosten_exakt(p, d, w, order, t0=0):
    """Gewichtete Verspätung einer Reihenfolge ab der Zeit t0, in Brüchen (unabhängig vom Kern, nur Aufzählung)."""
    t, total = Fraction(t0), Fraction(0)
    for j in order:
        t += p[j]
        total += w[j] * max(Fraction(0), t - d[j])
    return total


def maske(offen):
    return sum(1 << j for j in offen)


def test_das_optimum_ist_17_und_der_einzige_optimale_plan_ist_1_2_4_3(hand):
    alle = {o: kosten_exakt(HAND_P, HAND_D, HAND_W, o) for o in itertools.permutations(range(4))}
    assert min(alle.values()) == 17 and hand.opt == 17
    assert [o for o, k in alle.items() if k == 17] == [(0, 1, 3, 2)]
    assert [j for _, j in hand.opt_pfad()] == [0, 1, 3, 2]
    # Fertigstellung 4, 7, 9, 12, Verspätungen 0, 1, 6, 8, gewichtet 0, 3, 6, 8
    assert kosten_exakt(HAND_P, HAND_D, HAND_W, (0, 1, 3, 2)) == 0 + 3 + 6 + 8


def test_tabelle_f_aller_teilmengen_gegen_aufzaehlung_der_reste(hand):
    """f(S) von Hand: beste Restkosten der offenen Aufträge S (1-basiert), wenn die Zeit t(S) = 12 − Summe der offenen p vergangen ist."""
    tabelle = {
        (1,): (8, 16), (2,): (9, 18), (3,): (9, 8), (4,): (10, 9),
        (1, 2): (5, 22), (1, 3): (5, 18), (2, 3): (6, 17), (1, 4): (6, 21), (2, 4): (7, 21), (3, 4): (7, 14),
        (1, 2, 3): (2, 18), (1, 2, 4): (3, 21), (1, 3, 4): (3, 20), (2, 3, 4): (4, 17), (1, 2, 3, 4): (0, 17),
    }
    assert len(tabelle) == 2 ** 4 - 1
    for offen, (zeit, f) in tabelle.items():
        S = maske(j - 1 for j in offen)
        assert hand.t[S] == zeit == 12 - sum(HAND_P[j - 1] for j in offen)
        rest = min(kosten_exakt(HAND_P, HAND_D, HAND_W, [j - 1 for j in o], t0=zeit) for o in itertools.permutations(offen))
        assert rest == f == hand.f[S], offen


def test_q_beim_start_ist_17_20_21_18(hand):
    cand, q = hand.q(hand.voll)
    assert list(cand) == [0, 1, 2, 3] and list(q) == [17, 20, 21, 18]


def test_edd_wspt_mdd_kosten_und_reihenfolgen(hand):
    erwartet = {"EDD": ([3, 0, 2, 1], 27), "WSPT": ([1, 0, 3, 2], 20), "MDD": ([3, 2, 1, 0], 23)}   # 0-basiert: 4, 1, 3, 2 / 2, 1, 4, 3 / 4, 3, 2, 1
    for name, (order, kosten) in erwartet.items():
        o, _ = R.regel_ordnung(hand, R.REGELN[name])
        assert o == order, name
        assert hand.kosten_reihenfolge(o) == kosten == kosten_exakt(HAND_P, HAND_D, HAND_W, order), name


def test_regret_ist_die_summe_der_q_luecken(hand):
    for name, regret in (("EDD", 10), ("WSPT", 3), ("MDD", 6)):
        o, st = R.regel_ordnung(hand, R.REGELN[name])
        assert R.regret_der_wahlen(hand, st) == regret == hand.kosten_reihenfolge(o) - hand.opt
    _, st = R.regel_ordnung(hand, R.wahl_edd)
    assert R.luecke_je_schritt(hand, st) == [1, 3, 6, 0]


def test_ein_fehler_veraendert_den_zustand(hand):
    """Wählt der Lerner Auftrag 4 statt 1, steht er bei Zeit 2 mit {1, 2, 3} und f = 18; Auftrag 1 hat dort Q = 21 gegen 18 (Lücke 3)."""
    S = hand.voll ^ (1 << 3)
    assert hand.t[S] == 2 and hand.f[S] == 18
    cand, q = hand.q(S)
    assert list(cand) == [0, 1, 2] and list(q) == [21, 18, 23]
    z = hand.zustand(S)
    assert list(z.luecke) == [3, 0, 5]
    assert hand.q(hand.voll)[1][3] - hand.opt == 1                  # Lücke des Fehlers im ersten Schritt


def test_merkmale_im_startzustand_von_hand(hand):
    """Zeit 0, p̄ = 3. Je Auftrag 1 bis 4: log(w/p), Reserve⁺/p̄ = max(0, d − p)/p̄, Verspätung bei Start = max(0, p − d)/p̄ (hier überall 0), log(p/p̄), d/p̄."""
    z = hand.zustand(hand.voll)
    erwartet = np.array([[math.log(2 / 4), 0 / 3, 0, math.log(4 / 3), 4 / 3],
                         [math.log(3 / 3), 3 / 3, 0, math.log(3 / 3), 6 / 3],
                         [math.log(1 / 3), 1 / 3, 0, math.log(3 / 3), 4 / 3],
                         [math.log(1 / 2), 1 / 3, 0, math.log(2 / 3), 3 / 3]])
    assert np.allclose(z.X, erwartet, atol=1e-12)
    assert np.allclose(z.G[:, 5], 4)
    # relative Merkmale: Abstand zum besten Kandidaten (größtes log(w/p), kleinste Reserve, …)
    assert np.allclose(z.G[:, 0], erwartet[:, 0] - 0.0) and np.allclose(z.G[:, 1], erwartet[:, 1] - 0.0)


def test_atc_gegen_die_handrechnung_im_startzustand(hand):
    """ATC (k = 0,9): (w/p) · exp(−Reserve/(k p̄)) mit p̄ = 3: Auftrag 1: 0,5; 2: 1 · exp(−3/2,7) = 0,329; 3: 1/3 · exp(−1/2,7) = 0,230; 4: 0,5 · exp(−1/2,7) = 0,345."""
    w = [2 / 4 * math.exp(0), 3 / 3 * math.exp(-3 / 2.7), 1 / 3 * math.exp(-1 / 2.7), 1 / 2 * math.exp(-1 / 2.7)]
    assert max(range(4), key=lambda j: w[j]) == 0
    assert R.make_atc(0.9)(hand, hand.voll) == 0
    assert w[0] == pytest.approx(0.5) and w[1] == pytest.approx(0.329, abs=5e-4) and w[3] == pytest.approx(0.345, abs=5e-4)


def test_gleichstand_entscheidet_der_kleinste_index():
    gleich = Instanz([5, 5, 5], [20, 20, 20], [1, 1, 1], "wT")
    assert R.wahl_edd(gleich, gleich.voll) == 0 and R.wahl_wspt(gleich, gleich.voll) == 0 and R.wahl_spt(gleich, gleich.voll) == 0
    assert R.make_atc(0.9)(gleich, gleich.voll) == 0 and gleich.opt == 0
    assert [j for _, j in gleich.opt_pfad()] == [0, 1, 2]


# --- Zufallsquelle und Erzeuger ---------------------------------------------------------------------------------------------------------------------

def test_splitmix64_gegen_den_bekannten_ausgangswert():
    """Der erste Wert mit Zufalls-Seed 0 ist der bekannte Ausgangswert von SplitMix64 (0xE220A8397B1DCDAF)."""
    assert SplitMix64(0).next_u64() == 0xE220A8397B1DCDAF


def test_erzeuger_gleicher_seed_gleiche_instanz_und_wertebereiche():
    assert erzeuge_daten(10, 5) == erzeuge_daten(10, 5) and erzeuge_daten(10, 5) != erzeuge_daten(10, 6)
    for seed in range(40):
        p, d, w = erzeuge_daten(10, seed)
        assert all(1 <= x <= 100 for x in p) and set(w) <= {1, 2, 4} and all(dj >= pj for dj, pj in zip(d, p))
        total = sum(p)
        assert all(0.3 * total - 1 <= dj or dj == pj for dj, pj in zip(d, p)) and all(dj <= 0.9 * total + 1 or dj == pj for dj, pj in zip(d, p))


def test_gewichte_haben_ungefaehr_die_wahrscheinlichkeiten_0_5_0_3_0_2():
    w = [x for s in range(200) for x in erzeuge_daten(10, s)[2]]
    anteile = [w.count(v) / len(w) for v in (1, 2, 4)]
    assert anteile == pytest.approx([0.5, 0.3, 0.2], abs=0.03)


# --- Lerner an kleinen Fällen ---------------------------------------------------------------------------------------------------------------------

def _linear_daten(wv, anzahl, rng_seed=3, n=6):
    """Zustände mit zufälligen Merkmalen, beschriftet mit dem Kandidaten mit dem größten wv · x (bekannte lineare Regel)."""
    rng = np.random.default_rng(rng_seed)
    X = rng.normal(size=(anzahl, n, 5))
    M = np.ones((anzahl, n), dtype=bool)
    Y = np.zeros((anzahl, n))
    Y[np.arange(anzahl), np.argmax(X @ wv, axis=1)] = 1.0
    return X, M, Y


def test_logit_findet_eine_bekannte_lineare_regel_wieder():
    wv = np.array([1.0, -0.8, 0.0, 0.0, 0.0])
    X, M, Y = _linear_daten(wv, 400)
    w = L.logit_anpassen(X, M, Y)
    # die Richtung stimmt (Kosinus nahe 1) und die Regel wählt fast immer denselben Kandidaten
    assert float(w @ wv / (np.linalg.norm(w) * np.linalg.norm(wv))) > 0.98
    Xt, _, Yt = _linear_daten(wv, 400, rng_seed=4)
    assert np.mean(np.argmax(Xt @ w, axis=1) == np.argmax(Yt, axis=1)) > 0.95


def test_baum_tiefe_1_trennt_ein_trennbares_merkmal_exakt():
    G = np.array([[0.0, 5.0], [1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    y = np.array([1.0, 1.0, 0.0, 0.0])
    b = L.baum_anpassen(G, y, 1)
    assert b[0] == "knoten" and b[1] == 0 and b[2] == 1.5
    assert [L.baum_wert(b, g) for g in G] == [1.0, 1.0, 0.0, 0.0] and L.baum_blaetter(b) == 2
    assert L.baum_anpassen(G, y, 0) == ("blatt", 0.5)


def test_gelerntes_k_aus_den_gewichten():
    assert L.gelerntes_k(np.array([1.0, -1 / 0.9, 0, 0, 0])) == pytest.approx(0.9)
    assert L.gelerntes_k(np.array([2.0, -4.0, 0, 0, 0])) == pytest.approx(0.5)
    assert L.gelerntes_k(np.array([1.0, 0.3, 0, 0, 0])) is None and L.gelerntes_k(np.array([-1.0, -1.0, 0, 0, 0])) is None


def test_logit_mit_den_atc_gewichten_waehlt_wie_atc():
    atc = R.make_atc(0.9)
    lin = R.make_linear([1.0, -1 / 0.9, 0, 0, 0])
    for s in range(20):
        inst = Instanz.erzeuge(8, 800 + s, "wT")
        assert R.regel_ordnung(inst, atc)[0] == R.regel_ordnung(inst, lin)[0]


def test_dagger_runde_0_ist_verhaltensklonen_und_der_datensatz_waechst_um_n_zustaende_je_instanz():
    insts = [Instanz.erzeuge(6, 700 + s, "wT") for s in range(5)]
    (wahl0, w0), (wahl1, w1) = L.dagger("Logit5", [insts, insts], True, 1)
    _, w_bc = L.lerne("Logit5", L.expertendaten(insts, 6))
    assert np.allclose(w0, w_bc, atol=0, rtol=0)
    dat = L.expertendaten(insts, 6)
    assert len(dat) == 5 * 6
    L.besuche_lerner(wahl0, insts, dat)
    assert len(dat) == 2 * 5 * 6
    assert not np.allclose(w1, w0)                                                    # die Besuche des Lerners ändern die Gewichte


def test_expertendaten_beschriften_mit_der_optimalen_aktion_kleinster_index(hand):
    dat = L.expertendaten([hand], 4)
    X, G, M, Y, YS = dat.arrays()
    assert len(dat) == 4 and M.sum() == 4 + 3 + 2 + 1
    # erster Zustand: optimal ist nur Auftrag 1 (Index 0)
    assert list(Y[0]) == [1, 0, 0, 0] and list(YS[0]) == [1, 0, 0, 0]
    assert all(Y[i].sum() == 1 for i in range(4))
