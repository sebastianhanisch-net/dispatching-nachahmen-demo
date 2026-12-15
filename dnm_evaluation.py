"""Kennzahlen, Verdikt-Logik und Anzeigeformate der Demo „Dispatching aus optimalen Plänen nachahmen“.
Jedes Verdikt ist eine reine Funktion (Art, Text); „Art“ ist `success`, `info` oder `warning` (Streamlit-Elemente)."""

from dataclasses import dataclass

import numpy as np

import dnm_algorithm as A
import dnm_constants as C
import dnm_lerner as L
import dnm_regeln as R
from dnm_scenario import TOL, Instanz


@dataclass(frozen=True)
class Settings:
    n: int = C.DEFAULT_N
    ziel: int = C.DEFAULT_ZIEL
    seed: int = C.DEFAULT_SEED
    lerner: int = C.DEFAULT_LERNER
    ninst: int = C.DEFAULT_NINST
    nd: int = C.DEFAULT_ND

    @property
    def ziel_kurz(self) -> str:
        return C.ZIEL_KURZ[self.ziel]

    @property
    def art(self) -> str:
        return C.LERNER_ARTEN[self.lerner]

    @property
    def lerner_name(self) -> str:
        return C.LERNER_NAMEN[self.lerner]

    @property
    def referenz_name(self) -> str:
        """Die feste Vergleichsregel: ATC bei der gewichteten Verspätung, WSPT bei der gewichteten Fertigstellung (dort bekanntermaßen optimal)."""
        return "ATC (k = 0,9)" if self.ziel == 0 else "WSPT"


# --- Anzeige ----------------------------------------------------------------------------------------------------------------------------------

def zahl(x: float, stellen: int = 3) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def prozent(x: float, stellen: int = 1) -> str:
    return f"{100 * x:.{stellen}f} %".replace(".", ",")


def bereich(werte, stellen: int = 3) -> str:
    """„0,183 (0,172 bis 0,196)“: Mittel über die Pools, kleinster und größter Wert."""
    m, lo, hi = A.streuung(werte)
    return f"{zahl(m, stellen)} ({zahl(lo, stellen)} bis {zahl(hi, stellen)})"


def auftrag_text(j: int) -> str:
    return str(j + 1)


def reihenfolge_text(order) -> str:
    return " → ".join(auftrag_text(j) for j in order)


def instanz_zeile(inst: Instanz, name: str, order) -> dict:
    kosten = inst.kosten_reihenfolge(order)
    return {"Regel": name, "Reihenfolge": reihenfolge_text(order), "Kosten": kosten, "Regret": kosten - inst.opt}


# --- Eine Instanz --------------------------------------------------------------------------------------------------------------------------------

def plaene(inst: Instanz, wahl_lerner, lerner_name: str):
    """Die Pläne der Regeln auf einer Instanz: {name: (Reihenfolge, Zustände)}. Der Experte ist der exakte Löser (Gleichstand: kleinster Index)."""
    pfad = inst.opt_pfad()
    out = {"Experte (exakt)": ([j for _, j in pfad], pfad)}
    for name, wahl in (("ATC (k = 0,9)", R.make_atc(C.K_ATC)), ("WSPT", R.wahl_wspt), ("EDD", R.wahl_edd), (lerner_name, wahl_lerner)):
        out[name] = R.regel_ordnung(inst, wahl)
    return out


def verdict_instanz(inst: Instanz, lerner_name: str, kosten_lerner: float, kosten_ref: float, ref_name: str, gleiche_reihenfolge: bool) -> tuple:
    """Verdikt für die gezeigte Instanz: Lerner gegen Experte (und gegen ATC bzw. WSPT)."""
    regret = kosten_lerner - inst.opt
    kopf = f"Optimum {zahl(inst.opt, 0)}, {lerner_name}: Kosten {zahl(kosten_lerner, 0)}"
    if regret <= TOL:
        extra = "dieselbe Reihenfolge wie der Experte" if gleiche_reihenfolge else "andere Reihenfolge, gleiche Kosten (mehrere Pläne sind optimal)"
        return "success", f"{kopf}, Regret 0: {extra}. Auf dieser einen Instanz sagt das nichts über die Regel; die Lernkurve unten zählt über 300 feste Testinstanzen."
    rel = regret / inst.opt if inst.opt > TOL else float("nan")
    teil = f"{kopf}, Regret {zahl(regret, 0)}" + (f" ({prozent(rel)} über dem Optimum)" if inst.opt > TOL else "") + ". "
    if kosten_lerner < kosten_ref - TOL:
        return "info", teil + f"Auf dieser Instanz ist der Lerner besser als {ref_name} (Kosten {zahl(kosten_ref, 0)}); eine Instanz entscheidet nichts."
    if kosten_lerner > kosten_ref + TOL:
        return "warning", teil + f"{ref_name} kommt hier auf Kosten {zahl(kosten_ref, 0)}; eine Instanz entscheidet nichts, die Lernkurve unten zählt über 300 feste Testinstanzen."
    return "info", teil + f"{ref_name} hat auf dieser Instanz dieselben Kosten."


# --- Lernkurve -----------------------------------------------------------------------------------------------------------------------------------

def verdict_lernkurve(lerner_name: str, zeilen: list, ref_name: str, ref_luecke: float) -> tuple:
    """Verdikt für die Lernkurve eines Lerners (Zeilen {n, luecke: [je Pool]}). Zwei feste Regeln: die Form (null / fällt / flach, A.art_der_kurve)
    und die Lage des größten N gegen die Vergleichsregel (A.lage: vorn, gleichauf, hinten)."""
    mittel = [float(np.mean(z["luecke"])) for z in zeilen]
    z0, z1 = zeilen[0], zeilen[-1]
    kopf = (f"{lerner_name}: Lücke im Mittel über {len(z1['luecke'])} Pools {zahl(mittel[0])} bei {z0['n']} gelösten Instanzen, "
            f"{zahl(mittel[-1])} bei {z1['n']} (Pools {zahl(min(z1['luecke']))} bis {zahl(max(z1['luecke']))}); {ref_name}: {zahl(ref_luecke)}. ")
    art = A.art_der_kurve(mittel)
    if mittel[-1] < C.NULL_LUECKE:
        return "success", kopf + f"Beim größten N liegt die Lücke unter {prozent(C.NULL_LUECKE)}: die Gesamtkosten liegen weniger als {prozent(C.NULL_LUECKE)} über dem Optimum (Summe der Kosten gegen Summe der Optima)."
    lg = A.lage(z1["luecke"], ref_luecke)
    form = {"faellt": f"Die Kurve fällt (die Lücke beim größten N liegt unter {prozent(C.KURVE_FAELLT, 0)} der Lücke beim kleinsten).",
            "flach": f"Die Kurve bleibt flach (die Lücke beim größten N liegt nicht unter {prozent(C.KURVE_FAELLT, 0)} der Lücke beim kleinsten).",
            "null": "Die Lücke liegt bei jedem N unter der Nullgrenze."}[art]
    if lg == "vorn":
        return "success", kopf + form + f" Beim größten N liegen alle Pools unter {ref_name}: Der Lerner ist besser als diese Regel."
    if lg == "gleichauf":
        return "info", kopf + form + f" Beim größten N liegt {ref_name} im Bereich der Pools: gleichauf."
    return "warning", kopf + form + f" Beim größten N liegen alle Pools über {ref_name}: Der Lerner ist hinter dieser Regel."


# --- Wiederfinden --------------------------------------------------------------------------------------------------------------------------------

def k_text(ks) -> str:
    """Gelerntes k je Pool, „–“ wo die Gewichte keiner ATC-Regel entsprechen (Gewicht der Reserve nicht negativ)."""
    return ", ".join("–" if k is None else zahl(k, 2) for k in ks)


def verdict_wiederfinden(ziel: int, zeilen: list, atc_luecke: float | None = None) -> tuple:
    """Verdikt: Findet der Lerner mit den zwei Merkmalen der ATC-Regel eine ATC-artige Regel, und schadet ein Mehr an Merkmalen?"""
    z = {(r["art"], r["verfahren"]): r for r in zeilen}
    l2, l5 = z[("Logit2", "Verhaltensklonen")], z[("Logit5", "Verhaltensklonen")]
    if ziel == 1:
        return "info", ("Beim Ziel gewichtete Fertigstellung ist WSPT (Gewicht je Zeit) bekanntermaßen optimal (hier gegen den Löser geprüft); ein gelerntes k gibt es hier nicht. "
                        f"Lücke Verhaltensklonen: Logit mit zwei Merkmalen {bereich(l2['luecke'])}, mit fünf {bereich(l5['luecke'])}.")
    ks = [k for k in l2["k"] if k is not None]
    l2_lage = A.vergleich_paar(l2["luecke"], l5["luecke"])
    atc_text = " "
    if atc_luecke is not None:
        l2_dagger = z[("Logit2", "DAgger")]
        wort = {"vorn": "vor", "gleichauf": "gleichauf mit", "hinten": "hinter"}
        atc_text = (f" Gegen ATC (k = 0,9, Lücke {zahl(atc_luecke)}) liegen die Pools von Verhaltensklonen {wort[A.lage(l2['luecke'], atc_luecke)]} ATC, "
                    f"die von DAgger {wort[A.lage(l2_dagger['luecke'], atc_luecke)]} ATC („gleichauf“: ATC liegt im Bereich der Pools). ")
    if len(ks) == len(l2["k"]):
        satz = "lernt der Logit (Verhaltensklonen) eine ATC-artige Regel"
    elif not ks:
        satz = "findet der Logit (Verhaltensklonen) in keinem Pool eine ATC-artige Regel"
    else:
        satz = "findet der Logit (Verhaltensklonen) nur in einem Teil der Pools eine ATC-artige Regel"
    text = (f"Mit nur den zwei ATC-Merkmalen {satz}: gelerntes k {k_text(l2['k'])}"
            f" ({len(ks)} von {len(l2['k'])} Pools mit ATC-Form), Übereinstimmung mit ATC (k = 0,9) {prozent(float(np.mean(l2['uebereinstimmung'])))} der Zustände auf dem ATC-Pfad.{atc_text}")
    if l2_lage == "a_vorn":
        text += f"Mit allen fünf Merkmalen ist Verhaltensklonen hier (N = 1000) schlechter (Lücke {bereich(l5['luecke'])} gegen {bereich(l2['luecke'])}; die Pools überlappen nicht)."
        return "warning", text
    if l2_lage == "b_vorn":
        text += f"Mit allen fünf Merkmalen ist die Lücke kleiner ({bereich(l5['luecke'])} gegen {bereich(l2['luecke'])}; die Pools überlappen nicht)."
        return "success", text
    text += f"Zwischen zwei und fünf Merkmalen liegt kein Unterschied außerhalb der Pool-Streuung ({bereich(l2['luecke'])} gegen {bereich(l5['luecke'])})."
    return "info", text


# --- Verschiebung --------------------------------------------------------------------------------------------------------------------------------

def verdict_verschiebung(lerner_name: str, v: dict) -> tuple:
    """Verdikt: Ist die Fehlerrate auf schon abgewichenen Zuständen höher als auf Zuständen, die noch auf einem optimalen Pfad liegen?
    `v` = {"Lerner": …, "ATC": …} aus A.verschiebung_lerner. Das Verhältnis ist ein grobes Maß (es gibt eine Auslese: wer abweicht, hatte vielleicht die schwierigere Instanz)."""
    def verh(x):
        a, b = x["fehler_abgewichen"], x["fehler_auf_pfad"]
        return float("nan") if (np.isnan(a) or b <= 0) else a / b
    lv, av = verh(v["Lerner"]), verh(v["ATC"])
    if np.isnan(lv) or np.isnan(av):
        return "info", f"{lerner_name}: Es gibt keine Zustände, in denen die Regel schon abgewichen ist (oder keine Fehler auf dem Pfad); ein Verhältnis ist nicht definiert."
    kopf = (f"{lerner_name}: Fehlerrate je Schritt {prozent(v['Lerner']['fehler_auf_pfad'])} auf Zuständen, die noch auf einem optimalen Pfad liegen, "
            f"{prozent(v['Lerner']['fehler_abgewichen'])} auf schon abgewichenen (Verhältnis {zahl(lv, 2)}); ATC: {zahl(av, 2)}. ")
    if lv > 1.0 and lv > 1.5 * av:
        return "warning", kopf + "Der Lerner irrt auf abgewichenen Zuständen deutlich häufiger als auf optimalen und häufiger als ATC: die Verschiebung ist messbar."
    if lv > 1.0:
        return "info", kopf + "Auf abgewichenen Zuständen irrt der Lerner etwas häufiger; das Verhältnis liegt nicht mehr als das 1,5-fache über dem von ATC."
    return "success", kopf + "Auf abgewichenen Zuständen irrt der Lerner nicht häufiger als auf Zuständen, die noch auf einem optimalen Pfad liegen: hier ist keine Verschiebung messbar."


# --- DAgger --------------------------------------------------------------------------------------------------------------------------------------

URTEIL_TEXT = {"a_vorn": "DAgger vorn", "b_vorn": "Verhaltensklonen vorn", "gleichauf": "gleichauf"}


def verdict_dagger(lerner_name: str, nd: int, runden: int, kurven: dict) -> tuple:
    """Verdikt: DAgger (gleiche Instanzen) gegen Verhaltensklonen mit gleich vielen **gelösten Instanzen** in der letzten Runde. DAgger löst nd Instanzen,
    Verhaltensklonen nd · (1 + runden); beide Verfahren haben am Ende gleich viele beschriftete Zustände (n je Lauf)."""
    d, b = kurven["gleich"][runden], kurven["bc"][runden]
    urteil = A.vergleich_paar(d, b)
    kopf = (f"{lerner_name}, {nd} Instanzen je Runde, {runden} Runden: DAgger (löst {nd} Instanzen) Lücke {bereich(d)}; Verhaltensklonen mit {nd * (1 + runden)} gelösten Instanzen {bereich(b)}. ")
    frisch = ""
    if "frisch" in kurven:
        f = kurven["frisch"][runden]
        urteil_f = A.vergleich_paar(f, b)
        frisch = (f" Mit frischen Instanzen in jeder Runde (ebenfalls {nd * (1 + runden)} gelöste Instanzen, Lücke {bereich(f)}) liegt DAgger "
                  + {"a_vorn": "vorn (alle Pools darunter).", "b_vorn": "hinten (alle Pools darüber).", "gleichauf": "gleichauf (die Pool-Bereiche überlappen)."}[urteil_f])
    if urteil == "a_vorn":
        return "success", kopf + f"Alle Pools von DAgger liegen unter allen von Verhaltensklonen: DAgger liegt vorn, mit {nd} statt {nd * (1 + runden)} gelösten Instanzen." + frisch
    if urteil == "b_vorn":
        return "warning", kopf + "Alle Pools von Verhaltensklonen liegen unter allen von DAgger: Verhaltensklonen liegt vorn." + frisch
    return "info", kopf + "Die Pool-Bereiche überlappen: gleichauf (der Unterschied liegt innerhalb der Streuung der Pools)." + frisch


def verdict_zaehlung(zeilen: list) -> tuple:
    """Zählung der sechs Zellen: in wie vielen liegt DAgger vorn, gleichauf, Verhaltensklonen vorn?"""
    k = {u: sum(1 for z in zeilen if z["urteil"] == u) for u in URTEIL_TEXT}
    gesamt = len(zeilen)
    mittel_niedriger = sum(1 for z in zeilen if float(np.mean(z["dagger"])) < float(np.mean(z["bc"])))
    text = (f"Von {gesamt} Zellen: DAgger vorn in {k['a_vorn']}, gleichauf in {k['gleichauf']}, Verhaltensklonen vorn in {k['b_vorn']}. "
            f"(„Vorn“ heißt: der größte Pool-Wert des einen liegt unter dem kleinsten des anderen.) Im Mittel über die Pools liegt DAgger in {mittel_niedriger} von {gesamt} Zellen niedriger.")
    return ("warning" if k["b_vorn"] > k["a_vorn"] else "info"), text
