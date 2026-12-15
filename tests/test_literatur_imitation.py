"""Schicht Literatur (ORACLE-PLAYBOOK §5): Ross, Gordon und Bagnell (2011), Theorem 2.2 für Verhaltensklonen.

Theorem 2.2: J(π) <= J(π*) + u T ε, mit ε = mittlerem Fehler je Zeitschritt unter der **eigenen** Verteilung des Lerners und u = größtem Zuwachs des Rest-Ertrags
(hier: der Kosten) durch eine einzige Abweichung. Die Theoremnummern stammen aus der arXiv-Fassung (1011.0686). Hier ist der Regret die Summe der Q-Lücken entlang der Wahlen,
jede Lücke höchstens u, und es gibt höchstens T = n Schritte mit Lücke > 0: die Schranke ist nahezu eine Identität und wird nur als **Konformitätstest ohne Anspruch** geprüft.
Es gibt **keine** Aussage der Literatur zu Lernkurven oder zu gelernten Dispatching-Regeln, die diese Demo testet oder behauptet (nicht gelesen)."""

import dnm_algorithm as A
import dnm_constants as C
import dnm_lerner as L
import dnm_regeln as R
from dnm_scenario import Instanz


def test_theorem_2_2_gilt_fuer_verhaltensklonen_bei_n_7_und_jedem_lerner():
    gezaehlt = mit_regret = 0
    for ziel in ("wT", "wC"):
        for s in range(8):
            inst = Instanz.erzeuge(7, 4400 + s, ziel, memo=True)
            u = inst.max_luecke()
            for art in L.ARTEN:
                for ninst in (2, 20):
                    wahl, _ = A.lerner_trainieren(7, ziel, art, ninst)
                    order, states = R.regel_ordnung(inst, wahl)
                    luecken = R.luecke_je_schritt(inst, states)
                    eps = sum(1 for g in luecken if g > 1e-9) / inst.n
                    regret = inst.kosten_reihenfolge(order) - inst.opt
                    assert regret <= u * inst.n * eps + 1e-9, (ziel, s, art, ninst)
                    gezaehlt += 1
                    mit_regret += regret > 1e-9
    assert gezaehlt == 2 * 8 * 4 * 2
    assert 0 < mit_regret <= gezaehlt                       # die übrigen sind Gleichheiten 0 <= 0
