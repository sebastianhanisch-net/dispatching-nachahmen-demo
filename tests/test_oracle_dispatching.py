"""Orakel (ORACLE-PLAYBOOK): der exakte Löser gegen die Aufzählung aller Reihenfolgen, die Teleskopsumme des Regrets, WSPT als bewiesenes Optimum bei der
gewichteten Fertigstellung und ATC gegen eine unabhängig geschriebene Referenz (exp-Form der Regel, wie in der Demo „Gewichtete Verspätung“).

Nicht gebaut: eine Gegenprobe mit einem Constraint-Löser (CP-SAT); die Aufzählung ist der unabhängige Rechenweg."""

import itertools
import math

import numpy as np

import dnm_regeln as R
from dnm_rng import SplitMix64
from dnm_scenario import Instanz


def aufzaehlung(p, d, w, ziel):
    """Beste Kosten über alle Reihenfolgen (reine Python-Rechnung mit ganzen Zahlen)."""
    beste = None
    for order in itertools.permutations(range(len(p))):
        t = k = 0
        for j in order:
            t += p[j]
            k += w[j] * (max(0, t - d[j]) if ziel == "wT" else t)
        beste = k if beste is None else min(beste, k)
    return beste


def test_der_loeser_stimmt_mit_der_aufzaehlung_ueberein_beide_ziele():
    geprueft = 0
    for ziel in ("wT", "wC"):
        for n in (1, 2, 3, 5, 7):
            for s in range(30 if n == 7 else 12):
                inst = Instanz.erzeuge(n, 9000 + 37 * s + n, ziel)
                assert inst.opt == aufzaehlung([int(x) for x in inst.p], [int(x) for x in inst.d], [int(x) for x in inst.w], ziel), (ziel, n, s)
                geprueft += 1
    assert geprueft == 2 * (4 * 12 + 30)


def test_der_loeser_stimmt_auch_bei_vielen_gleichstaenden_und_nullkosten_ueberein():
    rng = SplitMix64(11)
    for _ in range(60):
        n = 1 + rng.below(6)
        p = [1 + rng.below(3) for _ in range(n)]
        d = [rng.below(8) for _ in range(n)]
        w = [1 + rng.below(2) for _ in range(n)]
        for ziel in ("wT", "wC"):
            assert Instanz(p, d, w, ziel).opt == aufzaehlung(p, d, w, ziel)


def test_der_optimale_pfad_hat_die_optimalen_kosten_und_den_regret_0():
    for ziel in ("wT", "wC"):
        for s in range(30):
            inst = Instanz.erzeuge(8, 9300 + s, ziel)
            order = [j for _, j in inst.opt_pfad()]
            assert sorted(order) == list(range(8)) and inst.kosten_reihenfolge(order) == inst.opt


def test_regret_ist_die_summe_der_q_luecken_bei_zufaelligen_reihenfolgen():
    for s in range(30):
        inst = Instanz.erzeuge(8, 9400 + s, "wT")
        order, states = R.regel_ordnung(inst, R.make_zufall(SplitMix64(s)))
        assert abs((inst.kosten_reihenfolge(order) - inst.opt) - R.regret_der_wahlen(inst, states)) < 1e-9


def test_wspt_ist_bei_der_gewichteten_fertigstellung_optimal_in_100_instanzen():
    groesste = 0.0
    for s in range(100):
        inst = Instanz.erzeuge(10, 9500 + s, "wC")
        order, _ = R.regel_ordnung(inst, R.wahl_wspt)
        groesste = max(groesste, inst.kosten_reihenfolge(order) - inst.opt)
    assert groesste == 0.0


def atc_referenz(p, d, w, k):
    """ATC wie in `wt_algorithm.atc_order` der Demo „Gewichtete Verspätung“: größter Index (w/p) · exp(−max(0, d − p − t)/(k p̄)), p̄ = Mittel der offenen p."""
    rest = list(range(len(p)))
    t, order = 0.0, []
    while rest:
        pbar = float(np.mean([p[j] for j in rest]))
        scores = [(float(w[j]) / float(p[j])) * math.exp(-max(float(d[j]) - float(p[j]) - t, 0.0) / (k * pbar)) for j in rest]
        j = rest[int(np.argmax(scores))]
        order.append(j)
        t += p[j]
        rest.remove(j)
    return order


def test_atc_stimmt_mit_der_referenz_in_100_instanzen_und_drei_werten_von_k_ueberein():
    abweichend = 0
    for k in (0.5, 0.9, 2.0):
        for s in range(100):
            inst = Instanz.erzeuge(10, 9600 + s, "wT")
            o1, _ = R.regel_ordnung(inst, R.make_atc(k))
            abweichend += int(o1 != atc_referenz(inst.p, inst.d, inst.w, k))
    assert abweichend == 0


def test_die_loeserzeit_bei_n_12_liegt_unter_einer_sekunde():
    import time
    t0 = time.time()
    Instanz.erzeuge(12, 5, "wT")
    assert time.time() - t0 < 1.0
