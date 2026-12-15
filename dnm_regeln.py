"""Dispatching-Regeln (ein Auftrag je Zustand) und ihre Bewertung gegen den exakten Löser.

Eine Regel ist eine Funktion `wahl(inst, S) -> j` (Index des nächsten Auftrags). Gleichstände entscheidet der kleinste Index.
ATC (Apparent Tardiness Cost; Fassung der Demo „Gewichtete Verspätung“; die Quelle ist für diese Demo nicht gelesen): größter Wert von
(w/p) · exp(−max(0, d − p − t) / (k · p̄)), also größter Wert von log(w/p) − Reserve⁺ / k mit den Merkmalen 0 und 1."""

import numpy as np

import dnm_constants as C
from dnm_scenario import TOL


def _kleinster_index_max(scores, cand):
    return int(cand[int(np.argmax(scores))])


def wahl_spt(inst, S):
    cand = inst.kandidaten(S)
    return int(cand[int(np.argmin(inst.p[cand]))])


def wahl_edd(inst, S):
    cand = inst.kandidaten(S)
    return int(cand[int(np.argmin(inst.d[cand]))])


def wahl_wspt(inst, S):
    cand = inst.kandidaten(S)
    return _kleinster_index_max(inst.w[cand] / inst.p[cand], cand)


def wahl_mdd(inst, S):
    cand = inst.kandidaten(S)
    t = inst.t[S]
    return int(cand[int(np.argmin(np.maximum(inst.d[cand], t + inst.p[cand])))])


def make_atc(k):
    def wahl(inst, S):
        z = inst.zustand(S)
        return _kleinster_index_max(z.X[:, 0] - z.X[:, 1] / k, z.cand)
    return wahl


def make_linear(wv):
    wv = np.asarray(wv, dtype=np.float64)

    def wahl(inst, S):
        z = inst.zustand(S)
        return _kleinster_index_max(z.X @ wv, z.cand)
    return wahl


def make_zufall(rng):
    """Zufällige Wahl unter den offenen Aufträgen; `rng` ist ein SplitMix64."""
    def wahl(inst, S):
        cand = inst.kandidaten(S)
        return int(cand[rng.below(len(cand))])
    return wahl


REGELN = {"SPT": wahl_spt, "EDD": wahl_edd, "WSPT": wahl_wspt, "MDD": wahl_mdd}


def regel_ordnung(inst, wahl):
    """Läuft die Regel auf der Instanz: (Reihenfolge, Zustände als Liste von (S, j))."""
    S = inst.voll
    order, states = [], []
    while S:
        j = wahl(inst, S)
        order.append(j)
        states.append((S, j))
        S ^= 1 << j
    return order, states


def regret_der_wahlen(inst, states):
    """Summe der Q-Lücken entlang der Wahlen (Teleskopsumme: Kosten − Optimum)."""
    total = 0.0
    for S, j in states:
        z = inst.zustand(S)
        total += float(z.luecke[int(np.nonzero(z.cand == j)[0][0])])
    return total


def luecke_je_schritt(inst, states):
    """Q-Lücke der gewählten Aktion in jedem Schritt."""
    out = []
    for S, j in states:
        z = inst.zustand(S)
        out.append(float(z.luecke[int(np.nonzero(z.cand == j)[0][0])]))
    return out


def bewerte(insts, wahl):
    """Gesamtlücke (Summe Kosten / Summe Optimum − 1), Anteil der Instanzen mit optimalen Kosten, Fehlerrate je Schritt unter der
    eigenen Verteilung der Regel (Anteil der Wahlen, die nicht optimal sind)."""
    kost, opt = [], []
    fehler, schritte = 0, 0
    for it in insts:
        order, states = regel_ordnung(it, wahl)
        kost.append(it.kosten_reihenfolge(order))
        opt.append(it.opt)
        for g in luecke_je_schritt(it, states):
            fehler += int(g > TOL)
            schritte += 1
    kost, opt = np.array(kost), np.array(opt)
    return {
        "luecke": float(kost.sum() / opt.sum() - 1.0) if opt.sum() > TOL else float("nan"),
        "optimal": float(np.mean(kost <= opt + TOL)),
        "fehler": fehler / max(schritte, 1),
        "kosten": kost, "opt": opt,
    }


def uebereinstimmung(wahl, ref, insts):
    """Anteil der Zustände auf dem Pfad der Referenzregel, in denen `wahl` denselben Auftrag wählt."""
    gleich, ges = 0, 0
    for it in insts:
        S = it.voll
        while S:
            j = ref(it, S)
            gleich += int(wahl(it, S) == j)
            ges += 1
            S ^= 1 << j
    return gleich / max(ges, 1)


def verschiebung(insts, wahl):
    """Fehlerrate je Schritt, getrennt nach „noch auf einem optimalen Pfad“ (bisher kein Regret) und „schon abgewichen“,
    dazu der Anteil der Instanzen, die nach k Schritten noch optimal sind (k = 1..n)."""
    n = insts[0].n
    on_fehler = on_n = off_fehler = off_n = 0
    noch = np.zeros(n + 1)
    for it in insts:
        S, acc = it.voll, 0.0
        noch[0] += 1
        for k in range(n):
            j = wahl(it, S)
            z = it.zustand(S)
            gap = float(z.luecke[int(np.nonzero(z.cand == j)[0][0])])
            fehl = gap > TOL
            if acc <= TOL:
                on_n += 1
                on_fehler += fehl
            else:
                off_n += 1
                off_fehler += fehl
            acc += gap
            S ^= 1 << j
            if acc <= TOL:
                noch[k + 1] += 1
    return {
        "fehler_auf_pfad": on_fehler / max(on_n, 1), "zustaende_auf_pfad": on_n,
        "fehler_abgewichen": off_fehler / max(off_n, 1) if off_n else float("nan"), "zustaende_abgewichen": off_n,
        "noch_optimal": [float(x / len(insts)) for x in noch[1:]],
    }


def einzelfehler_je_schritt(insts):
    """Mittlere Q-Lücke einer zufällig gewählten nichtoptimalen Aktion im Schritt k des optimalen Pfads, geteilt durch das Optimum der Instanz
    (Mittel über die Zustände mit Fehlermöglichkeit); dazu die Zahl dieser Zustände je Schritt. „Zufällig“ heißt: Mittel über alle nichtoptimalen Aktionen."""
    n = insts[0].n
    tab, cnt = np.zeros(n), np.zeros(n)
    for it in insts:
        for k, (S, _) in enumerate(it.opt_pfad()):
            z = it.zustand(S)
            bad = z.luecke[z.luecke > TOL]
            if len(bad) and it.opt > TOL:                        # bei Optimum 0 ist „geteilt durch das Optimum“ nicht definiert
                tab[k] += float(np.mean(bad)) / it.opt
                cnt[k] += 1
    return [float(tab[k] / cnt[k]) if cnt[k] else float("nan") for k in range(n)], [int(c) for c in cnt]


def mehrere_optimale_anteil(insts):
    """Anteil der Zustände auf dem optimalen Pfad mit mehr als einer optimalen Aktion (Gleichstände)."""
    mehr = ges = 0
    for it in insts:
        for S, _ in it.opt_pfad():
            z = it.zustand(S)
            mehr += int((z.luecke <= TOL).sum() > 1)
            ges += 1
    return mehr / max(ges, 1), mehr, ges


def feste_testinstanzen(n: int, ziel: str, starts=C.TEST_STARTS, je=C.TEST_JE_MENGE, **kw):
    """Die drei festen Testmengen (Zufalls-Seeds ab 100000, 200000, 300000), je `je` Instanzen, mit Zustands-Merkliste."""
    from dnm_scenario import Instanz
    return [[Instanz.erzeuge(n, s, ziel, memo=True, **kw) for s in range(a, a + je)] for a in starts]
