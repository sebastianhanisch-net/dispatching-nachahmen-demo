"""Dispatching aus optimalen Plänen nachahmen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Zehntes Stück der Reihe „Imitation Learning“. Der Experte ist ein exakter Löser (Dynamische Programmierung über Teilmengen) für die Reihenfolge von Aufträgen auf einer Maschine;
ein Lerner lernt aus seinen optimalen Plänen eine Dispatching-Regel. Die Demo misst, was er findet (die ATC-Regel, die man schon kennt, oder mehr), wie stark die Verschiebung wirkt
und was DAgger bei gleicher Zahl gelöster Instanzen bringt.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import dnm_algorithm as A
import dnm_constants as C
import dnm_evaluation as ev
import dnm_lerner as L
import dnm_regeln as R
from dnm_layout import dunkles_design, kopf_css
from dnm_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from dnm_scenario import Instanz
from dnm_visualization import (
    build_dagger,
    build_einzelfehler,
    build_lernkurve,
    build_noch_optimal,
    build_q_luecken,
    build_verschiebung,
    build_zeitleisten,
)

st.set_page_config(page_title="Dispatching aus optimalen Plänen nachahmen – Sebastian Hanisch", layout="wide")


# --- zwischengespeicherte Messreihen (jede hängt nur an den genannten Einstellungen) -----------------------------------------------------------

@st.cache_resource(show_spinner=False, max_entries=6)
def _mengen(n, ziel):
    return A.testmengen(n, ziel)


@st.cache_resource(show_spinner=False, max_entries=4)
def _klassisch(n, ziel):
    return A.klassische_regeln(_mengen(n, ziel))


@st.cache_resource(show_spinner=False, max_entries=4)
def _lernkurve(n, ziel):
    return A.lernkurve(n, ziel, _mengen(n, ziel))


@st.cache_resource(show_spinner=False, max_entries=4)
def _wiederfinden(n, ziel):
    return A.wiederfinden(n, ziel, _mengen(n, ziel))


@st.cache_resource(show_spinner=False, max_entries=4)
def _verlust(n, ziel):
    return A.verlust_gegen_kosten(n, ziel, _mengen(n, ziel))


@st.cache_resource(show_spinner=False, max_entries=6)
def _verschiebung(n, ziel, art, ninst):
    return A.verschiebung_lerner(n, ziel, _mengen(n, ziel), art, ninst)


@st.cache_resource(show_spinner=False, max_entries=6)
def _einzelfehler(n, ziel):
    return R.einzelfehler_je_schritt(_mengen(n, ziel)[0])


@st.cache_resource(show_spinner=False, max_entries=6)
def _gleichstaende(n, ziel):
    return R.mehrere_optimale_anteil(_mengen(n, ziel)[0])


@st.cache_resource(show_spinner=False, max_entries=6)
def _dagger(n, ziel, art, nd):
    return A.dagger_kurven(n, ziel, _mengen(n, ziel), art, nd)


@st.cache_resource(show_spinner=False, max_entries=4)
def _zaehlung(n, ziel):
    return A.zaehlung(n, ziel, _mengen(n, ziel))


def rechnen_knopf(schluessel: str, text: str) -> bool:
    """Eine Messreihe, die länger als ein paar Sekunden rechnet, startet erst auf Knopfdruck. Danach bleibt der Abschnitt sichtbar
    (die Ergebnisse sind zwischengespeichert, ein erneuter Lauf mit denselben Einstellungen rechnet nichts neu)."""
    flag = f"zeige_{schluessel}"
    if not st.session_state.get(flag, False):
        if st.button(text, key=f"knopf_{schluessel}"):
            st.session_state[flag] = True
            st.rerun()  # damit der Knopf verschwindet und der Abschnitt sofort sichtbar bleibt
    return st.session_state.get(flag, False)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in dnm_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🗂️ Dispatching aus optimalen Plänen nachahmen")
st.markdown(
    """
Auf einer Maschine müssen Aufträge (voreingestellt zehn) in eine Reihenfolge gebracht werden; jeder hat eine Bearbeitungszeit, eine Frist und ein Gewicht. Ein **exakter Löser** (Dynamische Programmierung über Teilmengen) findet für jede Instanz die optimale Reihenfolge.
Ein **Lerner** sieht nur diese optimalen Pläne und lernt daraus eine **Regel**, die in jedem Zustand den nächsten Auftrag wählt. Die Kernfrage: **Was lernt er, und wie nahe kommt er dem Optimum?**
Gemessen wurde (Einstellung wie voreingestellt, Zahlen in der README): Mit den zwei Merkmalen der bekannten ATC-Regel lernt der Logit eine **ATC-artige Regel**, die etwas hinter ATC (k = 0,9) liegt, **nicht eine bessere**; mit allen fünf Merkmalen findet der Logit sie nicht, und Verhaltensklonen ist ab 20 gelösten Instanzen schlechter;
DAgger bei gleicher Zahl beschrifteter Zustände liegt in keiner der sechs gezählten Zellen außerhalb der Streuung der Pools vorn. Die Verschiebung ist nach der Regel der Demo nur beim Logit mit fünf Merkmalen durchgehend messbar (Verhältnis der Fehlerraten 2,4 bis 2,8 über fünf Pools); der Größenvergleich mit dem Labyrinth der ersten vier Stücke ist nur grob.
Dies ist das zehnte Stück einer Reihe zum **Lernen aus Demonstrationen** (Imitation Learning) und das einzige mit einem Planungsproblem; es baut auf „Verteilungsverschiebung“ und „DAgger“ auf.

Weiter unten: die **Lernkurve** über 300 feste Testinstanzen, das **Wiederfinden** der ATC-Regel, die **Verschiebung**, **DAgger** bei gleicher Zahl gelöster Instanzen, ein **🧮 Beispiel von Hand**, **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

with st.expander("So ist die Demo aufgebaut", expanded=True):
    st.markdown(
        """
1. **Eine Instanz:** Aufträge mit Bearbeitungszeit *p* (1 bis 100), Frist *d* und Gewicht *w* (1, 2 oder 4). Ein **Zustand** ist die Menge der noch offenen Aufträge (die Zeit folgt daraus), eine **Aktion** der nächste Auftrag.
   Das Ziel ist die **gewichtete Verspätung** (Summe aus Gewicht mal Verspätung; dafür ist keine einfache optimale Regel bekannt) oder als Kontrolle die **gewichtete Fertigstellung** (dort ist „Gewicht je Zeit“ bekanntermaßen optimal; hier gegen den Löser geprüft).
2. **Der Experte** ist ein exakter Löser: Er kennt für jeden Zustand den besten Rest (*f*) und für jede Aktion die Kosten danach (*Q*). Eine Abfrage ist ein Löser-Aufruf; die Währung dieser Demo ist deshalb die **Zahl gelöster Instanzen**.
3. **Der Lerner** bekommt die Zustände auf den optimalen Plänen, beschriftet mit der optimalen Aktion, und lernt eine Regel (linear mit Softmax über die Kandidaten oder ein flacher Baum; Merkmale ohne Einheit: Gewicht je Zeit, Reserve, Verspätung bei sofortigem Start, Zeit, Frist).
4. **Gemessen wird die Lücke** zum Optimum: Summe der Kosten der Regel geteilt durch die Summe der Optima, minus 1, auf 300 festen Testinstanzen. Der **Regret** einer Reihenfolge ist die Summe der Q-Lücken entlang der Wahlen.

*Abgrenzung:* Hier ist der Experte ein Löser, keine Politik in einer Umgebung wie im Labyrinth der ersten vier Stücke; was der Lerner lernt, ist eine Regel, die sich neben Regeln wie EDD, WSPT und ATC stellen lässt.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("📦 Instanz")
    n = st.slider("Aufträge n", *bounds("n_slider"), key="n_slider", help="Zahl der Aufträge der gezeigten Instanz und aller Messreihen. Der Löser braucht 2ⁿ Zustände; bis n = 12 rechnet er in Millisekunden.")
    ziel = st.selectbox("Ziel", options=list(range(C.ZIEL_MIN, C.ZIEL_MAX + 1)), format_func=lambda i: C.ZIEL_NAMEN[i], key="ziel_select",
                        help="Gewichtete Verspätung: Summe aus Gewicht mal Verspätung gegen die Frist; keine einfache optimale Regel bekannt. Gewichtete Fertigstellung: Summe aus Gewicht mal Fertigstellungszeit; die Regel „Gewicht je Zeit“ ist bekanntermaßen optimal (Kontrollfall; hier gegen den Löser geprüft).")
    seed = st.number_input("Zufalls-Seed der Instanz", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Instanz", width="stretch", on_click=randomize_seed)
    st.header("🎓 Lerner und Pläne")
    lerner = st.selectbox("Lerner", options=list(range(C.LERNER_MIN, C.LERNER_MAX + 1)), format_func=lambda i: C.LERNER_NAMEN[i], key="lerner_select",
                          help="Logit: lineare Regel mit Softmax über die offenen Aufträge, angepasst mit Adam. Mit allen fünf Merkmalen oder nur mit den zwei der ATC-Regel (Gewicht je Zeit und Reserve). Baum: Entscheidungsbaum der Tiefe 3 oder 5 auf dem Abstand zum besten Kandidaten.")
    ninst = st.slider("Gelöste Instanzen N", *bounds("ninst_slider"), key="ninst_slider", help="Aus den optimalen Plänen von so vielen gelösten Instanzen lernt der gewählte Lerner (Verhaltensklonen). Die Lernkurve unten rechnet immer N = 5 bis 1000.")
    nd = st.slider("Instanzen je DAgger-Runde", *bounds("nd_slider"), key="nd_slider", help="Wie viele Instanzen der Abschnitt „DAgger“ je Runde löst (fünf Runden). Gemessen sind 20 und 100.")

sync_query_params({"n_slider": int(n), "ziel_select": int(ziel), "seed_input": int(seed), "lerner_select": int(lerner), "ninst_slider": int(ninst), "nd_slider": int(nd)})

settings = ev.Settings(int(n), int(ziel), int(seed), int(lerner), int(ninst), int(nd))
zk = settings.ziel_kurz
mengen = _mengen(settings.n, zk)

# --- 1. Eine Instanz ------------------------------------------------------------------------------------------------------------------------

st.markdown(f"## 1️⃣ Eine Instanz: {settings.n} Aufträge, {C.ZIEL_NAMEN[settings.ziel]}")
inst = Instanz.erzeuge(settings.n, settings.seed, zk)
with st.spinner("Trainiere den Lerner …"):
    wahl_lerner, modell = A.lerner_trainieren(settings.n, zk, settings.art, settings.ninst)
pl = ev.plaene(inst, wahl_lerner, settings.lerner_name)
ref_name = "ATC (k = 0,9)" if settings.ziel == 0 else "WSPT"
zeilen_plaene = [ev.instanz_zeile(inst, name, order) for name, (order, _s) in pl.items()]
st.plotly_chart(build_zeitleisten(inst, pl), width="stretch", key="zeitleisten")
st.caption(
    ("Jede Zeile ist ein Plan: ein Kasten je Auftrag, Länge = Bearbeitungszeit, Zahl = Nummer des Auftrags. **Grün**: pünktlich, **rot**: nach der Frist fertig. " if settings.ziel == 0
     else "Jede Zeile ist ein Plan: ein Kasten je Auftrag, Länge = Bearbeitungszeit, Zahl = Nummer des Auftrags, dunkler = größeres Gewicht (1, 2, 4). ")
    + "Der Experte ist der exakte Löser (bei mehreren optimalen Plänen der mit den kleinsten Nummern zuerst)."
)
kosten_lerner = next(z["Kosten"] for z in zeilen_plaene if z["Regel"] == settings.lerner_name)
kosten_ref = next(z["Kosten"] for z in zeilen_plaene if z["Regel"] == ref_name)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Optimum (Experte)", ev.zahl(inst.opt, 0))
m2.metric(f"Kosten {settings.lerner_name}", ev.zahl(kosten_lerner, 0), delta=f"Regret {ev.zahl(kosten_lerner - inst.opt, 0)}", delta_color="inverse")
m3.metric(f"Kosten {ref_name}", ev.zahl(kosten_ref, 0), delta=f"Regret {ev.zahl(kosten_ref - inst.opt, 0)}", delta_color="inverse")
m4.metric("Gelernt aus", f"{settings.ninst} Instanzen", delta=f"{settings.ninst * settings.n} beschriftete Zustände", delta_color="off")
kind, text = ev.verdict_instanz(inst, settings.lerner_name, kosten_lerner, kosten_ref, ref_name, pl[settings.lerner_name][0] == pl["Experte (exakt)"][0])
getattr(st, kind)(text)
st.dataframe([{"Regel": z["Regel"], "Reihenfolge": z["Reihenfolge"], "Kosten": ev.zahl(z["Kosten"], 0), "Regret": ev.zahl(z["Regret"], 0)} for z in zeilen_plaene], hide_index=True, width="stretch")
if settings.art in ("Logit5", "Logit2"):
    w = modell / modell[0] if modell[0] != 0 else modell
    k = L.gelerntes_k(modell)
    st.caption("Gelernte Gewichte, geteilt durch das Gewicht von „Gewicht je Zeit“ (Merkmale in der Reihenfolge Gewicht je Zeit, Reserve, Verspätung bei Start, Zeit, Frist): "
               + ", ".join(ev.zahl(float(x), 2) for x in w) + (f". Das entspricht einer ATC-Regel mit k = {ev.zahl(k, 2)}." if k is not None else ". Das hat nicht die Form einer ATC-Regel (Gewicht der Reserve nicht negativ)."))
else:
    st.caption(f"Gelernter Baum mit {L.baum_blaetter(modell)} Blättern.")
st.markdown("**Wo entsteht der Regret?** Q-Lücke der Wahl des Lerners in jedem Schritt (0: die Wahl war optimal):")
order_l, states_l = pl[settings.lerner_name]
st.plotly_chart(build_q_luecken(R.luecke_je_schritt(inst, states_l), order_l), width="stretch", key="qluecken")
with st.expander("Aufträge dieser Instanz"):
    st.dataframe([{"Auftrag": j + 1, "Bearbeitungszeit p": int(inst.p[j]), "Frist d": int(inst.d[j]), "Gewicht w": int(inst.w[j])} for j in range(inst.n)], hide_index=True, width="stretch")

st.markdown("---")

# --- 2. Lernkurve --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Lernkurve: fällt die Lücke mit N?")
st.caption(
    f"{len(A.alle(mengen))} feste Testinstanzen (drei Mengen zu je {C.TEST_JE_MENGE}, Zufalls-Seeds ab {C.TEST_STARTS[0]}, {C.TEST_STARTS[1]} und {C.TEST_STARTS[2]}) mit {settings.n} Aufträgen und dem gewählten Ziel; "
    f"jeder Lerner lernt aus den ersten N gelösten Instanzen von {len(C.POOLS)} Trainingspools (Zufalls-Seeds ab {C.POOLS[0]}, {C.POOLS[1]}, …). Kurve: Mittel über die Pools, Balken: kleinster bis größter Pool. "
    "Die Linien sind feste Regeln. Zum k = 0,9 von ATC: Bei 10 Aufträgen und gewichteter Verspätung (der gemessenen Einstellung) war es unter den acht k-Werten des Rasters auf den Testmengen das beste (k ist also auf denselben Testinstanzen gewählt, auf denen die Lerner gemessen werden), und ein feineres Raster (0,3 bis 3,0 in Schritten von 0,1) wählt auf 200 Trainingsinstanzen ebenfalls 0,9; für andere Einstellungen ist k nicht abgestimmt."
)
if rechnen_knopf("kurve", "▶ Lernkurve rechnen (rund eine Minute)"):
    with st.spinner("Rechne die Lernkurven …"):
        klassisch = _klassisch(settings.n, zk)
        kurven = _lernkurve(settings.n, zk)
    ref_wert = {z["name"]: z["luecke"] for z in klassisch}
    referenzen = {"ATC (k = 0,9)": ref_wert["ATC k = 0.9"], "EDD": ref_wert["EDD"], "WSPT": ref_wert["WSPT"], "MDD": ref_wert["MDD"]}
    st.plotly_chart(build_lernkurve(kurven, C.NS, dict(zip(C.LERNER_ARTEN, C.LERNER_NAMEN)), referenzen, settings.art), width="stretch", key="lernkurve")
    kind, text = ev.verdict_lernkurve(settings.lerner_name, kurven[settings.art], ref_name, referenzen[ref_name])
    getattr(st, kind)(text)
    tabelle = []
    for i, nn in enumerate(C.NS):
        zeile = {"Gelöste Instanzen N": nn}
        for art, name in zip(C.LERNER_ARTEN, C.LERNER_NAMEN):
            zeile[name] = ev.bereich(kurven[art][i]["luecke"])
        tabelle.append(zeile)
    st.dataframe(tabelle, hide_index=True, width="stretch")
    anteil, mehr, ges = _gleichstaende(settings.n, zk)
    st.caption(
        f"Lücke je Pool: Mittel (kleinster bis größter Wert). Gleichstände: auf den optimalen Plänen der ersten Testmenge hat {ev.prozent(anteil)} der Zustände ({mehr} von {ges}) mehr als eine optimale Aktion; "
        "die Beschriftung nimmt dann die mit der kleinsten Nummer. Regeln mit festem k (Lücke je Regel, alle 300 Instanzen): "
        + ", ".join(f"{z['name']} {ev.zahl(z['luecke'])}" for z in klassisch if z["name"].startswith("ATC")) + "."
    )

st.markdown("---")

# --- 3. Wiederfinden -----------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Findet der Lerner nur die ATC-Regel wieder?")
st.caption(
    "Logit mit zwei Merkmalen (Gewicht je Zeit und Reserve: genau der Raum der ATC-Regel) gegen fünf Merkmale. Verhaltensklonen mit 1000 gelösten Instanzen und DAgger mit 100 Instanzen in fünf Runden (derselben 100, gleiche Instanzen). "
    "ATC wertet jeden Auftrag mit log(w/p) − Reserve/k; ein Logit mit diesen zwei Merkmalen hat Gewichte (1, −1/k) bis auf den Faktor, das gelernte k ist −Gewicht 1 geteilt durch Gewicht 2 der Reserve."
)
if rechnen_knopf("wieder", "▶ Wiederfinden rechnen (rund eine Minute)"):
    with st.spinner("Rechne Verhaltensklonen und DAgger …"):
        wf = _wiederfinden(settings.n, zk)
        verlust = _verlust(settings.n, zk)
        ref_wert_atc = next(z["luecke"] for z in _klassisch(settings.n, zk) if z["name"] == "ATC k = 0.9")
    tabelle = []
    for z in wf:
        tabelle.append({"Lerner": "Logit, " + ("nur ATC-Merkmale" if z["art"] == "Logit2" else "alle fünf Merkmale"), "Verfahren": z["verfahren"] + (" (N = 1000)" if z["verfahren"] == "Verhaltensklonen" else " (100 Instanzen, 5 Runden)"),
                        "Lücke": ev.bereich(z["luecke"]), f"Übereinstimmung mit {'ATC' if settings.ziel == 0 else 'WSPT'}": ev.bereich(z["uebereinstimmung"], 2), "gelerntes k je Pool": ev.k_text(z["k"]) if (settings.ziel == 0 and z["art"] == "Logit2") else "–"})
    st.dataframe(tabelle, hide_index=True, width="stretch")
    kind, text = ev.verdict_wiederfinden(settings.ziel, wf, atc_luecke=ref_wert_atc)
    getattr(st, kind)(text)
    st.markdown("**Verlust gegen Kosten** (Logit mit fünf Merkmalen, 1000 gelöste Instanzen, ein Pool): Der Trainingsverlust misst, wie gut die Regel die Beschriftungen trifft, die Lücke, wie gut ihre Pläne sind.")
    st.dataframe([{"Gewichte": z["name"], "Log-Verlust auf den Trainingszuständen": ev.zahl(z["verlust"], 4), "Lücke auf den Testinstanzen": ev.zahl(z["luecke"])} for z in verlust], hide_index=True, width="stretch")
    st.caption(f"Übereinstimmung: Anteil der Zustände auf dem Pfad von {'ATC (k = 0,9)' if settings.ziel == 0 else 'WSPT'}, in denen die gelernte Regel denselben Auftrag wählt, gezählt auf den ersten 100 Testinstanzen. "
               + ("Ein k gibt es nur beim Logit mit zwei Merkmalen („–“ bei fünf Merkmalen und dort, wo die Gewichte nicht die Form einer ATC-Regel haben)." if settings.ziel == 0 else "Ein gelerntes k gibt es hier nicht: die optimale Regel ist WSPT."))

st.markdown("---")

# --- 4. Verschiebung -----------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Verschiebung: irrt der Lerner dort mehr, wo er schon abgewichen ist?")
st.caption(
    f"{settings.lerner_name}, gelernt aus {settings.ninst} gelösten Instanzen (ein Pool), auf den {len(A.alle(mengen))} Testinstanzen. Ein Zustand zählt als **noch auf einem optimalen Pfad**, solange der Regret bis dahin 0 ist, danach als **schon abgewichen**. "
    "Verglichen wird die Fehlerrate je Schritt (Anteil der Wahlen, die nicht optimal sind) in beiden Gruppen. Das ist ein anderes Maß als im Labyrinth (dort: eigene gegen Verteilung des Experten), der Größenvergleich ist grob; "
    "außerdem kann eine Auslese mitspielen (wer abweicht, hatte vielleicht die schwierigere Instanz)."
)
v = _verschiebung(settings.n, zk, settings.art, settings.ninst)
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Fehlerrate je Schritt**")
    st.plotly_chart(build_verschiebung(v, settings.lerner_name), width="stretch", key="verschiebung")
with c2:
    st.markdown("**Noch auf einem optimalen Pfad nach k Schritten**")
    st.plotly_chart(build_noch_optimal(v, settings.lerner_name), width="stretch", key="nochoptimal")
kind, text = ev.verdict_verschiebung(settings.lerner_name, v)
getattr(st, kind)(text)
st.markdown("**Kostet ein früher Fehler mehr?** Mehrkosten einer falschen Wahl im Schritt *k* des optimalen Pfads (Mittel über alle falschen Aktionen und die Zustände der ersten Testmenge), geteilt durch das Optimum der Instanz:")
tab, cnt = _einzelfehler(settings.n, zk)
st.plotly_chart(build_einzelfehler(tab), width="stretch", key="einzelfehler")
_teuerster = int(np.nanargmax(tab)) + 1
st.caption(
    "Im letzten Schritt gibt es keine falsche Wahl (ein Auftrag bleibt). "
    + (f"Bei dieser Einstellung liegen die Kosten im Schritt {_teuerster} am höchsten, nicht am Anfang" if _teuerster > 1
       else "Bei dieser Einstellung liegen die Kosten im ersten Schritt am höchsten")
    + "; gezählt sind die Zustände der ersten Testmenge (100 Instanzen). Das hängt von Ziel und Zahl der Aufträge ab (README)."
)

st.markdown("---")

# --- 5. DAgger -----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 DAgger: der Lerner läuft allein, der Löser beschriftet")
st.caption(
    f"{settings.lerner_name}, {settings.nd} Instanzen je Runde, fünf Runden. In jeder Runde läuft der Lerner allein auf den Instanzen; der exakte Löser beschriftet die besuchten Zustände, sie kommen zum Datensatz, der Lerner wird neu angepasst. "
    f"Verglichen mit **Verhaltensklonen bei gleicher Zahl beschrifteter Zustände** (Runde r: {settings.nd} · (1 + r) gelöste Instanzen); DAgger löst nur die {settings.nd} Instanzen der Runde 0, bei „frischen Instanzen“ jede Runde {settings.nd} neue."
)
if rechnen_knopf("dagger", "▶ DAgger rechnen (rund eine halbe Minute)"):
    with st.spinner("Rechne DAgger und Verhaltensklonen …"):
        dk = _dagger(settings.n, zk, settings.art, settings.nd)
    namen = {"bc": f"Verhaltensklonen mit {settings.nd}·(1+r) Instanzen", "gleich": f"DAgger, dieselben {settings.nd} Instanzen", "frisch": f"DAgger, {settings.nd} frische je Runde"}
    st.plotly_chart(build_dagger(dk, C.RUNDEN_ZEIGEN, namen), width="stretch", key="dagger")
    kind, text = ev.verdict_dagger(settings.lerner_name, settings.nd, C.RUNDEN, dk)
    getattr(st, kind)(text)
    tabelle = [{"Runde r": r, "Verhaltensklonen": ev.bereich(dk["bc"][r]), "DAgger, gleiche Instanzen": ev.bereich(dk["gleich"][r]), "DAgger, frische Instanzen": ev.bereich(dk["frisch"][r]),
                "gelöste Instanzen (BC / DAgger gleich / DAgger frisch)": f"{settings.nd * (1 + r)} / {settings.nd} / {settings.nd * (1 + r)}"} for r in C.RUNDEN_ZEIGEN]
    st.dataframe(tabelle, hide_index=True, width="stretch")
    st.caption("Lücke je Pool: Mittel (kleinster bis größter Wert). Runde 0 ist bei allen dasselbe Verhaltensklonen mit den Instanzen der Runde 0.")

st.markdown("**Zählung: DAgger gegen Verhaltensklonen bei gleicher Zahl beschrifteter Zustände** (drei Lerner, 20 und 100 Instanzen; DAgger auf denselben Instanzen, fünf Runden, gegen Verhaltensklonen mit 6 mal so vielen gelösten Instanzen)")
if rechnen_knopf("zaehlung", "▶ Zählung rechnen (rund zwei bis drei Minuten)"):
    with st.spinner("Rechne die sechs Zellen …"):
        zz = _zaehlung(settings.n, zk)
    st.dataframe([{"Lerner": dict(zip(C.LERNER_ARTEN, C.LERNER_NAMEN))[z["art"]], "Instanzen je Runde": z["nd"], "DAgger (gelöst: nd)": ev.bereich(z["dagger"]),
                   "Verhaltensklonen (gelöst: 6 nd)": ev.bereich(z["bc"]), "Urteil": ev.URTEIL_TEXT[z["urteil"]]} for z in zz], hide_index=True, width="stretch")
    kind, text = ev.verdict_zaehlung(zz)
    getattr(st, kind)(text)

st.markdown("---")

# --- Von Hand ------------------------------------------------------------------------------------------------------------------------------

with st.expander("🧮 Beispiel von Hand: vier Aufträge"):
    kl = Instanz([4, 3, 3, 2], [4, 6, 4, 3], [2, 3, 1, 1], "wT")
    cand, q0 = kl.q(kl.voll)
    q_text = ", ".join(f"Auftrag {int(j) + 1}: {ev.zahl(float(x), 0)}" for j, x in zip(cand, q0))
    st.markdown(
        f"""
Vier Aufträge mit Bearbeitungszeiten $p = (4, 3, 3, 2)$, Fristen $d = (4, 6, 4, 3)$ und Gewichten $w = (2, 3, 1, 1)$, Ziel gewichtete Verspätung. Der Löser schreibt für jede der $2^4 = 16$ Mengen offener Aufträge den besten Rest $f$ auf.

* **Optimum 17** durch die Reihenfolge 1, 2, 4, 3: Fertigstellung 4, 7, 9, 12, Verspätungen 0, 1, 6, 8, gewichtet $0 + 3 + 6 + 8 = 17$. Die Aufzählung aller 24 Reihenfolgen bestätigt, dass dieser Plan **der einzige optimale** ist.
* **Q beim Start** (Kosten der Wahl plus bester Rest): {q_text}. Der Experte wählt Auftrag 1 (17).
* **EDD** (Frist aufsteigend, Gleichstand kleinste Nummer) wählt 4, 1, 3, 2 mit Kosten 27 (Regret 10); **WSPT** (Gewicht je Zeit) 2, 1, 4, 3 mit Kosten 20 (Regret 3); **MDD** 4, 3, 2, 1 mit Kosten 23 (Regret 6).
* **Ein Fehler verändert den Zustand:** Wählt der Lerner Auftrag 4 (Q = 18, Lücke 1), steht er bei Zeit 2 mit den offenen Aufträgen {{1, 2, 3}} und $f = 18$. Dort ist Auftrag 1 mit $Q = 21$ gegen 18 schon teuer (Lücke 3), obwohl er im optimalen Plan der erste war. Der Lerner sieht nach dem Fehler einen Zustand, den kein optimaler Plan enthält: die Verschiebung im Kleinen.
* **Der Regret ist die Summe der Lücken:** Beim EDD-Plan 4, 1, 3, 2 sind die Lücken 1 (Auftrag 4 statt 1), 3 (Auftrag 1 bei Zeit 2), 6 (Auftrag 3 bei Zeit 6) und 0 (der letzte Auftrag ist erzwungen), zusammen 10 = 27 − 17.

Der Test `tests/test_algorithm.py` rechnet das mit Brüchen und Aufzählung nach.
        """
    )

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Der Löser ist schnell genug** | Die Dynamische Programmierung braucht 2ⁿ Zustände; gemessen sind n ≤ 12 (Millisekunden). Der Gedanke „der Lerner ersetzt den zu langsamen Löser“ ist hier **nicht** gezeigt: bei n = 12 liegt der Logit hinter ATC (README). | – |
| **Die Instanzen kommen aus einer Familie** | Gemessen: 10 Aufträge, Fristen nach TF 0,4 und RDD 0,6; andere Größen und Fristen sind nur in der README als Übertragungstest (ohne Neuabstimmung) gemessen. Aussagen über andere Familien sind nicht gedeckt. | – |
| **Die Merkmale sind gut gewählt** | Sie sind von Hand gebaut, ATC liegt absichtlich im Raum des Logit. Gelernte Merkmale und Netze sind nicht untersucht; ein anderer Lerner könnte ATC schlagen, das zeigt diese Demo nicht. | – |
| **Die Beschriftung ist eindeutig** | Bei der gewichteten Verspätung hat ein großer Teil der Zustände auf den optimalen Plänen mehrere optimale Aktionen (Zahl in Abschnitt 2); die Beschriftung nimmt die mit der kleinsten Nummer. Weiche Beschriftungen (alle optimalen Aktionen) änderten die Lücke in der Messreihe der README (N = 200) nicht außerhalb der Pool-Streuung. | – |
| **Der Vergleich mit ATC ist fair** | Das k = 0,9 der Vergleichsregel war bei 10 Aufträgen und gewichteter Verspätung unter den acht k-Werten des Rasters auf den Testmengen das beste (also auf denselben Testinstanzen gewählt, auf denen die Lerner gemessen werden); ein feineres Raster wählt auf 200 Trainingsinstanzen ebenfalls 0,9. Für andere Größen und Fristen ist k nicht abgestimmt (README: Übertragung). | – |
| **Genug Pools und Instanzen** | Fünf Trainingspools, drei Testmengen zu je 100 Instanzen, keine Signifikanztests; „vorn“ heißt hier: der größte Pool-Wert des einen liegt unter dem kleinsten des anderen. | – |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind $n$ Aufträge $j$ mit Bearbeitungszeit $p_j$, Frist $d_j$ und Gewicht $w_j$ auf einer Maschine. Gesucht ist eine Reihenfolge $\sigma$ mit minimalen Kosten
$\sum_j w_j\,\max(0, C_j - d_j)$ (gewichtete Verspätung) oder $\sum_j w_j C_j$ (gewichtete Fertigstellung), mit der Fertigstellungszeit $C_j$ von Auftrag $j$.

| Symbol | Bedeutung |
|---|---|
| $S$ | Menge der noch offenen Aufträge (Zustand), $t(S) = \sum_j p_j - \sum_{j \in S} p_j$ die Startzeit des nächsten Auftrags |
| $f(S)$, $Q(S, j)$ | bester Rest bzw. Kosten von $j$ plus bester Rest danach |
| $\bar p$ | mittlere Bearbeitungszeit der offenen Aufträge |

**Exakter Löser.** $f(\emptyset) = 0$ und $f(S) = \min_{j \in S} Q(S, j)$ mit $Q(S, j) = c_j\big(t(S) + p_j\big) + f(S \setminus \{j\})$, wobei $c_j(C) = w_j \max(0, C - d_j)$ bzw. $w_j C$. Die Tabelle hat $2^n$ Einträge.

**Regret.** Für eine Reihenfolge $j_1, \dots, j_n$ mit Zuständen $S_1, \dots, S_n$ gilt $\text{Kosten} - f(S_1) = \sum_t \big(Q(S_t, j_t) - f(S_t)\big)$ (Teleskopsumme, exakt).

**Regeln.** WSPT wählt $\arg\max w_j / p_j$ (für $\sum w_j C_j$ als optimal bekannt, Smith-Regel; hier gegen den Löser geprüft). ATC wählt $\arg\max \frac{w_j}{p_j}\exp\!\big(-\max(0, d_j - p_j - t)/(k\,\bar p)\big)$, gleichwertig $\arg\max\ \log(w_j/p_j) - \max(0, d_j - p_j - t)/(k\bar p)$.

**Lerner.** Merkmale $x_j \in \mathbb R^5$ je Kandidat. Der Logit wählt $j$ mit Wahrscheinlichkeit $\operatorname{softmax}_{j \in S}(\theta^\top x_j)$ und minimiert den Log-Verlust der optimalen Aktion; als Regel gilt $\arg\max_j \theta^\top x_j$. Mit nur den zwei Merkmalen $x_0 = \log(w/p)$ und $x_1 = \max(0, d - p - t)/\bar p$ ist $\theta = (1, -1/k)$ bis auf den Faktor genau ATC mit dem Parameter $k = -\theta_0/\theta_1$.

**Verschiebung.** Die Wahl des Lerners ändert den nächsten Zustand; $\epsilon$ ist die Fehlerrate je Schritt unter der eigenen Verteilung des Lerners. Ross, Gordon und Bagnell (2011, Theorem 2.2) geben $J(\pi) \le J(\pi^*) + u\,T\,\epsilon$ an; hier gilt es als Konformitätstest, nahezu als Identität über die Q-Lücken (der Test steht in der README). Aussagen zu Lernkurven oder zu gelernten Dispatching-Regeln in der Literatur sind nicht gelesen und werden nicht gemacht.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
