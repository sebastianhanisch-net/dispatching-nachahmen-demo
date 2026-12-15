"""Lerner und Datensätze: aus den Zuständen, die der exakte Löser beschriftet hat, wird eine Regel gelernt.

Beschriftung eines Zustands = die optimale Aktion (Gleichstand: kleinster Index; „weich“: alle optimalen Aktionen zugleich).
  * Logit: bedingtes lineares Modell, Wert w·x je Kandidat, Softmax über die Kandidaten des Zustands, Adam (400 Schritte, Start bei 0,
    Lernrate 0,1, L2 0,001), deterministisch. „Logit2“ sieht nur die Merkmale 0 und 1 (die der ATC-Regel), „Logit5“ alle fünf.
  * Baum: Gini-Baum der Tiefe 3 oder 5 auf den Kandidaten (Ziel „diese Aktion ist optimal: ja / nein“, relative Merkmale);
    gewählt wird der Kandidat mit dem höchsten Blattanteil.
Nur numpy."""

import numpy as np

from dnm_regeln import make_linear
from dnm_scenario import NF, TOL

ARTEN = ("Logit5", "Logit2", "Baum3", "Baum5")
LOGIT_SPALTEN = {"Logit5": (0, 1, 2, 3, 4), "Logit2": (0, 1)}


class Daten:
    """Beschriftete Zustände, je Zustand aufgefüllt auf n Zeilen: Merkmale X, Baum-Merkmale G, Maske M, harte Beschriftung Y,
    Beschriftung aller optimalen Aktionen YS."""

    def __init__(self, n):
        self.n = n
        self.X, self.G, self.M, self.Y, self.YS = [], [], [], [], []

    def add(self, inst, S):
        z = inst.zustand(S)
        m = len(z.cand)
        ok = z.luecke <= TOL
        Xp = np.zeros((self.n, NF))
        Xp[:m] = z.X
        Gp = np.zeros((self.n, 6))
        Gp[:m] = z.G
        Mp = np.zeros(self.n, dtype=bool)
        Mp[:m] = True
        Yp = np.zeros(self.n)
        Yp[int(np.nonzero(ok)[0][0])] = 1.0                  # Gleichstand: kleinster Index
        YSp = np.zeros(self.n)
        YSp[:m] = ok.astype(float)
        self.X.append(Xp)
        self.G.append(Gp)
        self.M.append(Mp)
        self.Y.append(Yp)
        self.YS.append(YSp)

    def arrays(self, zeilen=None):
        k = len(self.X) if zeilen is None else zeilen
        return (np.array(self.X[:k]), np.array(self.G[:k]), np.array(self.M[:k]), np.array(self.Y[:k]), np.array(self.YS[:k]))

    def __len__(self):
        return len(self.X)


def expertendaten(insts, n, daten=None):
    """Zustände auf den optimalen Pfaden der Instanzen (n Zustände je Instanz)."""
    d = Daten(n) if daten is None else daten
    for it in insts:
        for S, _ in it.opt_pfad():
            d.add(it, S)
    return d


def besuche_lerner(wahl, insts, daten):
    """DAgger: der Lerner läuft allein; jeder besuchte Zustand wird vom exakten Löser beschriftet und zum Datensatz gelegt."""
    for it in insts:
        S = it.voll
        while S:
            daten.add(it, S)
            S ^= 1 << wahl(it, S)


# ---------------------------------------------------------------- Logit

def logit_anpassen(X, M, Y, steps=400, lr=0.1, l2=1e-3):
    S, n, F = X.shape
    w = np.zeros(F)
    m1 = np.zeros(F)
    m2 = np.zeros(F)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for it in range(1, steps + 1):
        z = np.where(M, X @ w, -np.inf)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        pr = e / e.sum(axis=1, keepdims=True)
        gr = np.einsum("sn,snf->f", pr - Y, X) / S + l2 * w
        m1 = b1 * m1 + (1 - b1) * gr
        m2 = b2 * m2 + (1 - b2) * gr * gr
        w = w - lr * (m1 / (1 - b1 ** it)) / (np.sqrt(m2 / (1 - b2 ** it)) + eps)
    return w


def _ziel(daten, weich, zeilen=None):
    X, G, M, Y, YS = daten.arrays(zeilen)
    if weich:
        Y = YS / YS.sum(axis=1, keepdims=True)           # Zielverteilung gleichmäßig auf alle optimalen Aktionen
    return X, G, M, Y, YS


def logit_aus_daten(daten, art="Logit5", weich=False, zeilen=None):
    X, G, M, Y, _ = _ziel(daten, weich, zeilen)
    maske = np.zeros(NF)
    maske[list(LOGIT_SPALTEN[art])] = 1.0
    return logit_anpassen(X * maske, M, Y)


def logit_verlust(w, daten, weich=False):
    """Mittlerer Log-Verlust der Softmax-Regel w auf den Daten (harte oder weiche Beschriftung)."""
    X, G, M, Y, _ = _ziel(daten, weich)
    z = np.where(M, X @ w, -np.inf)
    z = z - z.max(axis=1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=1))
    logp = np.where(M, z - lse[:, None], 0.0)
    return float(-(Y * logp).sum() / len(Y))


# ---------------------------------------------------------------- Baum

def baum_anpassen(G, y, tiefe, min_blatt=1):
    """G: (Zeilen, Merkmale), y: 0/1. Knoten ('blatt', Anteil) oder ('knoten', f, schwelle, links, rechts)."""

    def bauen(idx, rest):
        yy = y[idx]
        anteil = float(yy.mean())
        if rest == 0 or anteil in (0.0, 1.0) or len(idx) < 2 * min_blatt:
            return ("blatt", anteil)
        best = None
        tot = len(idx)
        for f in range(G.shape[1]):
            v = G[idx, f]
            order = np.argsort(v, kind="stable")
            vs, ys = v[order], yy[order]
            cs = np.cumsum(ys)
            ncum = np.arange(1, tot + 1)
            cut = np.where(vs[1:] > vs[:-1])[0]
            if len(cut) == 0:
                continue
            nl = ncum[cut]
            pl = cs[cut]
            nr = tot - nl
            pr_ = cs[-1] - pl
            gl = 2 * (pl / nl) * (1 - pl / nl)
            gr = 2 * (pr_ / nr) * (1 - pr_ / nr)
            score = (nl * gl + nr * gr) / tot
            k = int(np.argmin(score))
            if best is None or score[k] < best[0] - 1e-12:
                best = (float(score[k]), f, float((vs[cut[k]] + vs[cut[k] + 1]) / 2))
        if best is None:
            return ("blatt", anteil)
        _, f, thr = best
        links = idx[G[idx, f] <= thr]
        rechts = idx[G[idx, f] > thr]
        if len(links) == 0 or len(rechts) == 0:
            return ("blatt", anteil)
        return ("knoten", f, thr, bauen(links, rest - 1), bauen(rechts, rest - 1))

    return bauen(np.arange(len(y)), tiefe)


def baum_wert(baum, g):
    k = baum
    while k[0] == "knoten":
        k = k[3] if g[k[1]] <= k[2] else k[4]
    return k[1]


def baum_blaetter(b):
    return 1 if b[0] == "blatt" else baum_blaetter(b[3]) + baum_blaetter(b[4])


def baum_aus_daten(daten, tiefe, weich=False, zeilen=None):
    X, G, M, Y, YS = daten.arrays(zeilen)
    return baum_anpassen(G[M], (YS if weich else Y)[M], tiefe)


def make_baum_wahl(baum):
    def wahl(inst, S):
        z = inst.zustand(S)
        sc = np.array([baum_wert(baum, g) for g in z.G])
        return int(z.cand[int(np.argmax(sc))])           # Gleichstand: kleinster Index
    return wahl


# ---------------------------------------------------------------- gemeinsame Schnittstelle

def lerne(art, daten, weich=False, zeilen=None):
    """(Regel, Modell): bei den Logit-Lernern der Gewichtsvektor (fünf Zahlen, Merkmale ohne Zugriff haben Gewicht 0), bei den Bäumen der Baum."""
    if art in LOGIT_SPALTEN:
        w = logit_aus_daten(daten, art, weich=weich, zeilen=zeilen)
        return make_linear(w), w
    tiefe = int(art[-1])
    b = baum_aus_daten(daten, tiefe, weich=weich, zeilen=zeilen)
    return make_baum_wahl(b), b


def gelerntes_k(w):
    """k der ATC-Regel, die dieselbe Richtung hat wie die Gewichte (ATC: Wert = x0 − x1 / k, also k = −w0 / w1); None, wenn w0 ≤ 0 oder w1 ≥ 0."""
    if w[0] > 0 and w[1] < 0:
        return float(-w[0] / w[1])
    return None


def dagger(art, bloecke, gleich, runden):
    """DAgger-artiges Nachbeschriften. `bloecke[0]` sind die gelösten Instanzen der Runde 0 (optimale Pfade des Lösers). In Runde r läuft der Lerner
    allein auf denselben Instanzen (`gleich`) oder auf `bloecke[r]` (frisch); der Löser beschriftet die besuchten Zustände, sie werden zum Datensatz
    gelegt, und der Lerner wird neu angepasst. Rückgabe: (Regel, Modell) nach Runde 0, 1, …, `runden`."""
    n = bloecke[0][0].n
    dat = expertendaten(bloecke[0], n)
    wahl, modell = lerne(art, dat)
    regeln = [(wahl, modell)]
    for r in range(1, runden + 1):
        besuche_lerner(wahl, bloecke[0] if gleich else bloecke[r], dat)
        wahl, modell = lerne(art, dat)
        regeln.append((wahl, modell))
    return regeln
