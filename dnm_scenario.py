"""Instanz, Erzeuger und exakter Löser (Dynamische Programmierung über Teilmengen) der Demo.

Eine Maschine, n Aufträge mit Bearbeitungszeit p, Frist d und Gewicht w. Zwei Ziele:
  * "wT": Summe w · max(0, C − d) (gewichtete Verspätung); keine einfache optimale Regel bekannt (stark NP-schwer).
  * "wC": Summe w · C (gewichtete Fertigstellung); die Regel „w/p absteigend“ (WSPT) ist als optimal bekannt (Smith-Regel; hier gegen den Löser geprüft).
Ein Zustand ist die Menge S der noch offenen Aufträge (Bitmaske); die Zeit folgt daraus: t(S) = Summe aller p − Summe der offenen p.
f(S) = beste Restkosten, Q(S, j) = Kosten von Auftrag j plus f(S ohne j). Der Regret einer Reihenfolge ist die Summe der Lücken
Q(S_t, j_t) − f(S_t) (Teleskopsumme, exakt).

Erzeuger: das Rezept der Demo „Gewichtete Verspätung“ (`wt_scenario.generate`: p gleichverteilt 1 bis 100, Fristen nach dem TF/RDD-Schema,
w in {1, 2, 4} mit den Wahrscheinlichkeiten 0,5 / 0,3 / 0,2), hier mit dem Zufallsstrom SplitMix64 dieser Demo statt numpy; dieselben Zufalls-Seeds
liefern also **andere** Instanzen als dort. Nur numpy."""

import numpy as np

import dnm_constants as C
from dnm_rng import SplitMix64

TOL = 1e-9
ZIELE = ("wT", "wC")


def erzeuge_daten(n: int, seed: int, tf: float = C.TF, rdd: float = C.RDD):
    """(p, d, w) als Listen ganzer Zahlen. Reihenfolge der Züge: erst alle p, dann alle Fristen, dann alle Gewichte."""
    rng = SplitMix64(seed)
    p = [C.P_MIN + rng.below(C.P_MAX - C.P_MIN + 1) for _ in range(n)]
    total = sum(p)
    d = []
    for j in range(n):
        frac = (1 - tf - rdd / 2) + rdd * rng.random()
        d.append(max(int(round(total * frac)), p[j]))
    w = [C.GEWICHTE[rng.choice(C.GEWICHT_WAHRSCH)] for _ in range(n)]
    return p, d, w


class Zustand:
    """Alles, was eine Regel im Zustand S braucht: Kandidaten, Merkmale, Q-Lücken."""

    __slots__ = ("cand", "X", "G", "luecke")

    def __init__(self, cand, X, G, luecke):
        self.cand = cand          # Indizes der offenen Aufträge (aufsteigend)
        self.X = X                # Merkmale (m, 5) für die Logit-Lerner
        self.G = G                # relative Merkmale (m, 6) für die Bäume
        self.luecke = luecke      # Q(S, j) − f(S) je Kandidat (0 für optimale Aktionen)


NF = 5  # Merkmale je Kandidat


def merkmale(p, d, w, cand, t):
    """Merkmale (alle ohne Einheit): 0 log(w/p) (WSPT-Merkmal), 1 Reserve⁺ = max(0, d − p − t)/p̄ (ATC-Zähler, p̄ = mittleres p der offenen Aufträge),
    2 Verspätung bei sofortigem Start = max(0, t + p − d)/p̄, 3 log(p/p̄) (SPT-Merkmal), 4 (d − t)/p̄ auf [−10, 10] beschnitten (EDD-Merkmal)."""
    pc, dc, wc = p[cand], d[cand], w[cand]
    pbar = pc.mean()
    X = np.empty((len(cand), NF))
    X[:, 0] = np.log(wc / pc)
    X[:, 1] = np.maximum(0.0, dc - pc - t) / pbar
    X[:, 2] = np.maximum(0.0, t + pc - dc) / pbar
    X[:, 3] = np.log(pc / pbar)
    X[:, 4] = np.clip((dc - t) / pbar, -10, 10)
    return X


def baum_merkmale(X):
    """Relative Merkmale für den Baum: Abstand zum besten Kandidaten im selben Zustand, dazu die Zahl der Kandidaten."""
    m = len(X)
    G = np.empty((m, 6))
    G[:, 0] = X[:, 0] - X[:, 0].max()          # w/p groß ist gut
    G[:, 1] = X[:, 1] - X[:, 1].min()          # Reserve klein ist dringend
    G[:, 2] = X[:, 2] - X[:, 2].min()
    G[:, 3] = X[:, 3] - X[:, 3].min()          # p klein ist gut
    G[:, 4] = X[:, 4] - X[:, 4].min()          # d klein ist dringend
    G[:, 5] = m
    return G


class Instanz:
    """Eine Instanz mit der vollen Tabelle f über alle 2^n Teilmengen (n ≤ 12: 4096 Zustände). `memo=True` merkt sich besuchte Zustände
    (für die festen Testmengen, auf denen viele Regeln laufen)."""

    def __init__(self, p, d, w, ziel: str = "wT", memo: bool = False, seed: int | None = None):
        assert ziel in ZIELE
        self.n = len(p)
        self.p = np.asarray(p, dtype=np.float64)
        self.d = np.asarray(d, dtype=np.float64)
        self.w = np.asarray(w, dtype=np.float64)
        self.ziel = ziel
        self.seed = seed
        self.memo = {} if memo else None
        self._dp()

    @classmethod
    def erzeuge(cls, n: int, seed: int, ziel: str = "wT", tf: float = C.TF, rdd: float = C.RDD, memo: bool = False):
        p, d, w = erzeuge_daten(n, seed, tf, rdd)
        return cls(p, d, w, ziel, memo, seed)

    def _kosten(self, j, comp):
        if self.ziel == "wT":
            return self.w[j] * np.maximum(0.0, comp - self.d[j])
        return self.w[j] * comp

    def _dp(self):
        n = self.n
        N = 1 << n
        masks = np.arange(N)
        bits = (masks[:, None] >> np.arange(n)[None, :]) & 1       # (N, n)
        sump = bits @ self.p
        self.t = self.p.sum() - sump                                # Zeit, zu der in S der nächste Auftrag startet
        self.bit = 1 << np.arange(n)
        pc = bits.sum(axis=1)
        f = np.zeros(N)
        for k in range(1, n + 1):
            idx = masks[pc == k]
            best = np.full(len(idx), np.inf)
            for j in range(n):
                sel = ((idx >> j) & 1) == 1
                s = idx[sel]
                c = self._kosten(j, self.t[s] + self.p[j])
                best[sel] = np.minimum(best[sel], c + f[s ^ (1 << j)])
            f[idx] = best
        self.f = f
        self.opt = float(f[N - 1])
        self.voll = N - 1

    # ---------------------------------------------------------------- Zustände

    def kandidaten(self, S: int):
        return np.nonzero((S >> np.arange(self.n)) & 1)[0]

    def q(self, S: int):
        """(Kandidaten, Q-Werte) im Zustand S."""
        cand = self.kandidaten(S)
        c = self._kosten(cand, self.t[S] + self.p[cand])
        return cand, c + self.f[S ^ self.bit[cand]]

    def zustand(self, S: int) -> Zustand:
        if self.memo is not None and S in self.memo:
            return self.memo[S]
        cand, q = self.q(S)
        X = merkmale(self.p, self.d, self.w, cand, self.t[S])
        z = Zustand(cand, X, baum_merkmale(X), q - q.min())
        if self.memo is not None:
            self.memo[S] = z
        return z

    def opt_pfad(self):
        """Eine optimale Reihenfolge (Gleichstand: kleinster Index) als Liste von (S, j)."""
        S, pfad = self.voll, []
        while S:
            z = self.zustand(S)
            j = int(z.cand[np.nonzero(z.luecke <= TOL)[0][0]])
            pfad.append((S, j))
            S ^= 1 << j
        return pfad

    def kosten_reihenfolge(self, order) -> float:
        t, tot = 0.0, 0.0
        for j in order:
            t += self.p[j]
            tot += float(self._kosten(j, t))
        return tot

    def max_luecke(self) -> float:
        """u = größte Lücke Q − f über alle Zustände und Aktionen (für den Literaturtest)."""
        u = 0.0
        for S in range(1, 1 << self.n):
            _, q = self.q(S)
            u = max(u, float(q.max() - q.min()))
        return u
