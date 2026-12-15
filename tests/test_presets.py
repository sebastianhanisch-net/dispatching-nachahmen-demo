"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jedes Preset rechnet."""

import dnm_constants as C
import dnm_evaluation as ev
import dnm_presets as P
import dnm_regeln as R
from dnm_scenario import Instanz


def _settings(p):
    return ev.Settings(p["n"], p["ziel"], p["seed"], p["lerner"], p["ninst"], p["nd"])


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            assert spec.lo <= preset[key] <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    assert _settings(C.PRESETS[next(iter(C.PRESETS))]) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_kein_preset_gleicht_einem_anderen():
    werte = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(set(werte)) == len(werte)


def test_lerner_und_ziel_index_und_namen_passen_zusammen():
    assert len(C.LERNER_NAMEN) == len(C.LERNER_ARTEN) == C.LERNER_MAX - C.LERNER_MIN + 1
    assert [ev.Settings(lerner=i).art for i in range(4)] == ["Logit5", "Logit2", "Baum3", "Baum5"]
    assert ev.Settings(ziel=0).ziel_kurz == "wT" and ev.Settings(ziel=1).ziel_kurz == "wC"
    assert ev.Settings(ziel=0).referenz_name == "ATC (k = 0,9)" and ev.Settings(ziel=1).referenz_name == "WSPT"
    assert len(C.ZIEL_NAMEN) == C.ZIEL_MAX - C.ZIEL_MIN + 1


def test_jedes_preset_rechnet_und_beschreibt_sich_richtig():
    for name, p in C.PRESETS.items():
        s = _settings(p)
        inst = Instanz.erzeuge(s.n, s.seed, s.ziel_kurz)
        assert inst.n == p["n"] and inst.ziel == ("wT" if p["ziel"] == 0 else "wC") and inst.opt > 0
    assert C.PRESETS["Wiederfinden: nur ATC-Merkmale, 1000 Pläne"]["lerner"] == 1 and C.PRESETS["Wiederfinden: nur ATC-Merkmale, 1000 Pläne"]["ninst"] == 1000
    assert C.PRESETS["Kontrolle: gewichtete Fertigstellung"]["ziel"] == 1
    assert C.PRESETS["Kleiner Baum mit wenigen Plänen"]["lerner"] == 2 and C.PRESETS["Kleiner Baum mit wenigen Plänen"]["ninst"] == 20 == C.PRESETS["Kleiner Baum mit wenigen Plänen"]["nd"]
    # Kontrolle: bei wC ist WSPT auf der Instanz des Presets optimal
    s = _settings(C.PRESETS["Kontrolle: gewichtete Fertigstellung"])
    inst = Instanz.erzeuge(s.n, s.seed, s.ziel_kurz)
    assert inst.kosten_reihenfolge(R.regel_ordnung(inst, R.wahl_wspt)[0]) == inst.opt
