"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: lädt app.py mit den Standardeinstellungen, klickt jeden Button (auch die vier Knöpfe der Messreihen),
fährt jeden Regler an seine Grenzen und prüft, dass kein Python-Fehler auftritt (insbesondere `StreamlitDuplicateElementId` bei mehreren `st.plotly_chart` ohne eindeutiges key= und
`StreamlitAPIException` bei Reglern mit berechneten Grenzen)."""

import os

from streamlit.testing.v1 import AppTest

import dnm_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "600"))  # die Messreihen rechnen beim ersten Klick bis zu einigen Minuten; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "▶"  # Auto-Play-Buttons (Animation mit sleep) wären hier auszulassen; die Knöpfe der Messreihen tragen dieses Zeichen ebenfalls und werden unten gezielt geklickt
KNOEPFE = ("knopf_kurve", "knopf_wieder", "knopf_dagger", "knopf_zaehlung")


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _alle_verdikte(at):
    return list(at.success) + list(at.info) + list(at.warning)


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    """Jeder Button außer den vier Knöpfen der Messreihen (die klicken die Tests unten, weil jede Messreihe Minuten rechnet)."""
    labels = [(b.label, b.key) for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, (label, key) in enumerate(labels):
        if key in KNOEPFE:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert len(labels) == 3, labels
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_jeder_lerner_und_jedes_ziel_laeuft_durch():
    for wert in range(C.LERNER_MIN, C.LERNER_MAX + 1):
        at = _fresh_app()
        at.sidebar.selectbox(key="lerner_select").set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception, (wert, [str(e) for e in at.exception])
    at = _fresh_app()
    at.sidebar.selectbox(key="ziel_select").set_value(1).run(timeout=TIMEOUT)
    assert not at.exception and "Gewichtete Fertigstellung" in at.markdown[[m.value.startswith("## 1") for m in at.markdown].index(True)].value


def test_alle_regler_zugleich_am_minimum_und_am_maximum():
    """Eckfall-Matrix (DEMO-PLAYBOOK §1d): die Kombination aller Minima und aller Maxima der Seitenleiste."""
    for kante in ("min", "max"):
        at = _fresh_app()
        for s in at.sidebar.slider:
            s.set_value(s.min if kante == "min" else s.max)
        at.sidebar.selectbox(key="lerner_select").set_value(C.LERNER_MIN if kante == "min" else C.LERNER_MAX)
        at.sidebar.selectbox(key="ziel_select").set_value(C.ZIEL_MIN if kante == "min" else C.ZIEL_MAX)
        at.run(timeout=TIMEOUT)
        assert not at.exception, (kante, [str(e) for e in at.exception])


def test_die_seite_zeigt_instanz_messreihen_knoepfe_beispiel_und_verdikte():
    at = _fresh_app()
    ueberschriften = [m.value for m in at.markdown]
    assert any(u.startswith("## 1️⃣ Eine Instanz: 10 Aufträge, Gewichtete Verspätung (wT)") for u in ueberschriften)
    unter = [s.value for s in at.subheader]
    for erwartet in ("🔬 Lernkurve: fällt die Lücke mit N?", "🔬 Findet der Lerner nur die ATC-Regel wieder?", "🔬 Verschiebung: irrt der Lerner dort mehr, wo er schon abgewichen ist?",
                     "🔬 DAgger: der Lerner läuft allein, der Löser beschriftet", "🚧 Wo die Annahmen enden"):
        assert erwartet in unter, erwartet
    assert len(at.metric) == 4 and len(_alle_verdikte(at)) >= 2
    assert [b.key for b in at.button if b.key and b.key.startswith("knopf_")] == list(KNOEPFE)
    assert any(e.label == "🧮 Beispiel von Hand: vier Aufträge" for e in at.expander) and any(e.label == "📐 Mathematische Formulierung" for e in at.expander)
    beispiel = next(e for e in at.expander if e.label.startswith("🧮"))
    assert "Optimum 17" in beispiel.markdown[0].value and "Auftrag 1: 17, Auftrag 2: 20, Auftrag 3: 21, Auftrag 4: 18" in beispiel.markdown[0].value


def test_wiederfinden_und_dagger_zeigen_ergebnisse_und_verdikte_beim_ziel_wt():
    at = _fresh_app()
    vorher = len(_alle_verdikte(at))
    for key in ("knopf_wieder", "knopf_dagger"):
        at.button(key=key).click().run(timeout=TIMEOUT)
        assert not at.exception, (key, [str(e) for e in at.exception])
    assert not [b for b in at.button if b.key in ("knopf_wieder", "knopf_dagger")]       # nach dem Klick bleibt der Abschnitt sichtbar, der Knopf verschwindet
    texte = [v.value for v in _alle_verdikte(at)]
    assert len(texte) >= vorher + 2
    assert any(t.startswith("Mit nur den zwei ATC-Merkmalen lernt der Logit") for t in texte)
    assert any("Instanzen je Runde, 5 Runden: DAgger (löst 100 Instanzen)" in t for t in texte)
    assert len(at.dataframe) >= 2


def test_beim_ziel_wc_rechnet_das_wiederfinden_mit_wspt_als_vergleich():
    at = _fresh_app()
    at.sidebar.selectbox(key="ziel_select").set_value(1).run(timeout=TIMEOUT)
    at.button(key="knopf_wieder").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    texte = [v.value for v in _alle_verdikte(at)]
    assert any("Lücke Verhaltensklonen: Logit mit zwei Merkmalen 0,000 (0,000 bis 0,000), mit fünf 0,000 (0,000 bis 0,000)" in t for t in texte)
    assert any(t.startswith("Beim Ziel gewichtete Fertigstellung ist WSPT") for t in texte)


def test_kleinster_und_groesster_auftragszahl_mit_allen_messreihen():
    for n in (C.N_MIN, C.N_MAX):
        at = _fresh_app()
        at.sidebar.slider(key="n_slider").set_value(n)
        at.sidebar.slider(key="nd_slider").set_value(C.ND_MIN)
        at.sidebar.slider(key="ninst_slider").set_value(50)
        at.run(timeout=TIMEOUT)
        at.button(key="knopf_dagger").click().run(timeout=TIMEOUT)
        assert not at.exception, (n, [str(e) for e in at.exception])
        if n == C.N_MIN:
            for key in ("knopf_kurve", "knopf_zaehlung"):                  # die beiden langsamsten Messreihen laufen nur beim kleinsten n (dort rechnet der Löser kaum)
                at.button(key=key).click().run(timeout=TIMEOUT)
                assert not at.exception, (n, key, [str(e) for e in at.exception])
            texte = [v.value for v in _alle_verdikte(at)]
            assert any(t.startswith("Logit, alle fünf Merkmale: Lücke im Mittel über 5 Pools") for t in texte)
            assert any(t.startswith("Von 6 Zellen: DAgger vorn in") for t in texte)
