"""Messreihen der Demo: Lernkurve, Wiederfinden der ATC-Regel, Verschiebung, DAgger gegen Verhaltensklonen, Übertragung.

Alle Messungen laufen auf **festen Testmengen** (drei Mengen zu je 100 Instanzen, Zufalls-Seeds ab 100000, 200000, 300000) und mit
**Trainingspools** (Zufalls-Seeds ab 500000, 600000, …; die Instanzen eines Pools liegen hintereinander, ein kleineres N nimmt die ersten).
Die Lücke einer Regel ist Summe der Kosten / Summe der Optima − 1 über die Testinstanzen."""

import functools

import numpy as np

import dnm_constants as C
import dnm_lerner as L
import dnm_regeln as R
from dnm_rng import SplitMix64
from dnm_scenario import Instanz


def trainingsinstanzen(n, ziel, pool, anzahl):
    return [Instanz.erzeuge(n, s, ziel) for s in range(pool, pool + anzahl)]


def testmengen(n, ziel, **kw):
    return R.feste_testinstanzen(n, ziel, **kw)


def alle(mengen):
    return [i for m in mengen for i in m]


def streuung(werte):
    """(Mittel, kleinster, größter Wert) über die Pools."""
    return float(np.mean(werte)), float(min(werte)), float(max(werte))


# ---------------------------------------------------------------- klassische Regeln

def klassische_regeln(mengen, k_raster=C.K_RASTER):
    """Zeilen {name, luecke, je_menge, optimal}: SPT, EDD, WSPT, MDD, ATC mit k aus dem Raster, Zufall (SplitMix64 mit Zufalls-Seed 7)."""
    test = alle(mengen)
    regeln = dict(R.REGELN)
    for k in k_raster:
        regeln[f"ATC k = {k}"] = R.make_atc(k)
    regeln["Zufall"] = R.make_zufall(SplitMix64(7))
    zeilen = []
    for name, wahl in regeln.items():
        if name == "Zufall":
            r = R.bewerte(test, wahl)                      # der Zufallsstrom läuft einmal durch alle 300 Instanzen
            je = [R.bewerte(m, R.make_zufall(SplitMix64(7 + i)))["luecke"] for i, m in enumerate(mengen)]
        else:
            r = R.bewerte(test, wahl)
            je = [R.bewerte(m, wahl)["luecke"] for m in mengen]
        zeilen.append({"name": name, "luecke": r["luecke"], "je_menge": je, "optimal": r["optimal"], "fehler": r["fehler"]})
    return zeilen


# ---------------------------------------------------------------- Lernkurve (Verhaltensklonen)

def lernkurve(n, ziel, mengen, ns=C.NS, pools=C.POOLS, arten=L.ARTEN, weich=False):
    """{art: [ {n, luecke:[je Pool], optimal:[…], fehler:[…], modell:[…]} je N ]}: Verhaltensklonen aus den optimalen Plänen von N gelösten Instanzen."""
    test = alle(mengen)
    ausgabe = {art: [{"n": N, "luecke": [], "optimal": [], "fehler": [], "modell": []} for N in ns] for art in arten}
    for pool in pools:
        insts = trainingsinstanzen(n, ziel, pool, max(ns))
        dat = L.expertendaten(insts, n)
        for art in arten:
            for zeile in ausgabe[art]:
                wahl, modell = L.lerne(art, dat, weich=weich, zeilen=zeile["n"] * n)
                b = R.bewerte(test, wahl)
                zeile["luecke"].append(b["luecke"])
                zeile["optimal"].append(b["optimal"])
                zeile["fehler"].append(b["fehler"])
                zeile["modell"].append(modell)
    return ausgabe


def art_der_kurve(luecken_mittel, referenz=None):
    """Einstufung einer Lernkurve nach festen Regeln (D8): „null“ (Lücke bei jedem N unter NULL_LUECKE), „faellt“ (Lücke beim größten N
    unter KURVE_FAELLT mal der beim kleinsten), sonst „flach“."""
    if all(x < C.NULL_LUECKE for x in luecken_mittel):
        return "null"
    if luecken_mittel[-1] < C.KURVE_FAELLT * luecken_mittel[0]:
        return "faellt"
    return "flach"


def lage(pool_werte, referenz):
    """Wo liegt ein Lerner (Lücken je Pool) zu einer festen Regel (eine Zahl)? „vorn“: der größte Pool-Wert liegt unter der Referenz;
    „hinten“: der kleinste Pool-Wert liegt über ihr; sonst „gleichauf“ (die Referenz liegt im Bereich der Pools)."""
    if max(pool_werte) < referenz:
        return "vorn"
    if min(pool_werte) > referenz:
        return "hinten"
    return "gleichauf"


def vergleich_paar(a_werte, b_werte):
    """Lage von A gegen B, beide mit Pool-Werten: „a_vorn“ (größter A-Wert unter dem kleinsten B-Wert), „b_vorn“, sonst „gleichauf“."""
    if max(a_werte) < min(b_werte):
        return "a_vorn"
    if max(b_werte) < min(a_werte):
        return "b_vorn"
    return "gleichauf"


# ---------------------------------------------------------------- Wiederfinden der ATC-Regel

def _uebereinstimmung_ref(mengen):
    return mengen[0][: C.UEBEREINSTIMMUNG_INSTANZEN]


def wiederfinden(n, ziel, mengen, pools=C.POOLS, n_bc=1000, n_dagger=100, runden=C.RUNDEN):
    """Logit mit zwei (ATC-Merkmale) gegen fünf Merkmalen, Verhaltensklonen (N = n_bc) und DAgger (n_dagger Instanzen, `runden` Runden, gleiche Instanzen).
    Zeilen {art, verfahren, luecke:[je Pool], uebereinstimmung:[mit ATC k = 0,9, beim Ziel wC mit WSPT], k:[gelerntes k oder None], w:[Richtung w / w0]}."""
    test = alle(mengen)
    ref = _uebereinstimmung_ref(mengen)
    atc = R.make_atc(C.K_ATC) if ziel == "wT" else R.wahl_wspt
    zeilen = {(art, v): {"art": art, "verfahren": v, "luecke": [], "uebereinstimmung": [], "k": [], "w": []}
              for art in ("Logit2", "Logit5") for v in ("Verhaltensklonen", "DAgger")}

    def eintragen(z, wahl, w):
        z["luecke"].append(R.bewerte(test, wahl)["luecke"])
        z["uebereinstimmung"].append(R.uebereinstimmung(wahl, atc, ref))
        z["k"].append(L.gelerntes_k(w))
        z["w"].append(w / w[0] if w[0] != 0 else w)

    for pool in pools:
        dat = L.expertendaten(trainingsinstanzen(n, ziel, pool, n_bc), n)
        insts = trainingsinstanzen(n, ziel, pool, n_dagger)
        for art in ("Logit2", "Logit5"):
            eintragen(zeilen[(art, "Verhaltensklonen")], *L.lerne(art, dat))
            eintragen(zeilen[(art, "DAgger")], *L.dagger(art, [insts] * (runden + 1), True, runden)[-1])
    return [zeilen[(art, v)] for art in ("Logit2", "Logit5") for v in ("Verhaltensklonen", "DAgger")]


def verlust_gegen_kosten(n, ziel, mengen, pool=C.POOLS[0], ninst=1000):
    """Log-Verlust auf den Trainingszuständen und Testlücke: ATC-Gewichte gegen die angepassten Gewichte (Logit mit allen fünf Merkmalen)."""
    test = alle(mengen)
    dat = L.expertendaten(trainingsinstanzen(n, ziel, pool, ninst), n)
    w_fit = L.logit_aus_daten(dat, "Logit5")
    w_atc = np.array([1.0, -1.0 / C.K_ATC, 0.0, 0.0, 0.0])
    zeilen = []
    for name, w in (("ATC-Gewichte (k = 0,9)", w_atc), ("angepasste Gewichte", w_fit)):
        zeilen.append({"name": name, "w": w, "verlust": L.logit_verlust(w, dat), "luecke": R.bewerte(test, R.make_linear(w))["luecke"]})
    return zeilen


# ---------------------------------------------------------------- Verschiebung

@functools.lru_cache(maxsize=8)
def lerner_trainieren(n, ziel, art, ninst, pool=C.POOLS[0]):
    """(Regel, Modell) eines Lerners, der aus den optimalen Plänen von `ninst` gelösten Instanzen des Pools lernt (Verhaltensklonen)."""
    return L.lerne(art, L.expertendaten(trainingsinstanzen(n, ziel, pool, ninst), n))


def verschiebung_lerner(n, ziel, mengen, art, ninst, pool=C.POOLS[0]):
    """Fehlerrate je Schritt auf Zuständen „noch auf einem optimalen Pfad“ und „schon abgewichen“ für den Lerner, dazu ATC (k = 0,9)."""
    test = alle(mengen)
    wahl, _ = lerner_trainieren(n, ziel, art, ninst, pool)
    return {"Lerner": R.verschiebung(test, wahl), "ATC": R.verschiebung(test, R.make_atc(C.K_ATC))}


# ---------------------------------------------------------------- DAgger gegen Verhaltensklonen

def dagger_kurven(n, ziel, mengen, art, nd, pools=C.POOLS, runden=C.RUNDEN, runden_zeigen=None, frisch=True):
    """Für jede gezeigte Runde r: Lücke je Pool für Verhaltensklonen mit nd · (1 + r) Instanzen („bc“), DAgger auf denselben nd Instanzen („gleich“)
    und, wenn `frisch`, DAgger auf je nd frischen Instanzen je Runde („frisch“). Gelöste Instanzen: nd bei „gleich“, nd · (1 + r) bei „frisch“ und
    bei Verhaltensklonen."""
    test = alle(mengen)
    zeigen = tuple(range(runden + 1)) if runden_zeigen is None else tuple(runden_zeigen)
    arten = (("gleich", True), ("frisch", False)) if frisch else (("gleich", True),)
    ausgabe = {"bc": {r: [] for r in zeigen}, "gleich": {r: [] for r in zeigen}}
    if frisch:
        ausgabe["frisch"] = {r: [] for r in zeigen}
    for pool in pools:
        bloecke = [trainingsinstanzen(n, ziel, pool + i * nd, nd) for i in range(runden + 1)]
        for schluessel, gleich in arten:
            regeln = L.dagger(art, bloecke, gleich, runden)
            for r in zeigen:
                ausgabe[schluessel][r].append(R.bewerte(test, regeln[r][0])["luecke"])
        dat = L.expertendaten([i for b in bloecke for i in b], n)
        for r in zeigen:
            wahl, _ = L.lerne(art, dat, zeilen=(r + 1) * nd * n)
            ausgabe["bc"][r].append(R.bewerte(test, wahl)["luecke"])
    return ausgabe


def zaehlung(n, ziel, mengen, arten=("Logit5", "Baum3", "Baum5"), nds=(20, 100), pools=C.POOLS, runden=C.RUNDEN):
    """Sechs Zellen (Lerner × nd): DAgger auf denselben nd Instanzen nach `runden` Runden gegen Verhaltensklonen mit nd · (1 + runden) Instanzen
    (DAgger löst nd Instanzen, Verhaltensklonen nd · (1 + runden)). Zeilen {art, nd, dagger:[je Pool], bc:[je Pool], urteil}."""
    zeilen = []
    for art in arten:
        for nd in nds:
            k = dagger_kurven(n, ziel, mengen, art, nd, pools, runden, runden_zeigen=(runden,), frisch=False)
            d, b = k["gleich"][runden], k["bc"][runden]
            zeilen.append({"art": art, "nd": nd, "dagger": d, "bc": b, "urteil": vergleich_paar(d, b)})
    return zeilen


# ---------------------------------------------------------------- Übertragung auf andere Größen und Fristen

UEBERTRAGUNG_FAELLE = (
    ("n = 8", 8, {}),
    ("n = 10 (wie im Training)", 10, {}),
    ("n = 12", 12, {}),
    ("lockere Fristen (TF 0,2, RDD 0,4)", 10, {"tf": 0.2, "rdd": 0.4}),
    ("enge Fristen (TF 0,6, RDD 0,2)", 10, {"tf": 0.6, "rdd": 0.2}),
)


def uebertragung(ziel="wT", ninst=500, pools=C.POOLS, test_start=100000, test_anzahl=100, arten=("Logit5", "Baum3", "Baum5"), faelle=UEBERTRAGUNG_FAELLE, n_train=C.DEFAULT_N):
    """Lerner mit n_train Aufträgen, TF 0,4 und RDD 0,6 trainiert (Verhaltensklonen), auf anderen Größen und Fristen getestet; ATC mit k = 0,9 ohne Neuabstimmung.
    Zeilen {name, atc, art: [Lücke je Pool]}."""
    wahlen = {art: [] for art in arten}
    for pool in pools:
        dat = L.expertendaten(trainingsinstanzen(n_train, ziel, pool, ninst), n_train)
        for art in arten:
            wahlen[art].append(L.lerne(art, dat)[0])
    zeilen = []
    for name, n, kw in faelle:
        test = [Instanz.erzeuge(n, s, ziel, memo=True, **kw) for s in range(test_start, test_start + test_anzahl)]
        z = {"name": name, "atc": R.bewerte(test, R.make_atc(C.K_ATC))["luecke"]}
        for art in arten:
            z[art] = [R.bewerte(test, w)["luecke"] for w in wahlen[art]]
        zeilen.append(z)
    return zeilen
