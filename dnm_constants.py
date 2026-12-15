"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

N_MIN, N_MAX, DEFAULT_N = 4, 12, 10                  # Aufträge je Instanz
SEED_MAX, DEFAULT_SEED = 999999, 17                  # Zufalls-Seed der gezeigten Instanz
ZIEL_MIN, ZIEL_MAX, DEFAULT_ZIEL = 0, 1, 0           # 0 gewichtete Verspätung (wT), 1 gewichtete Fertigstellung (wC)
ZIEL_NAMEN = ("Gewichtete Verspätung (wT)", "Gewichtete Fertigstellung (wC)")
ZIEL_KURZ = ("wT", "wC")
LERNER_MIN, LERNER_MAX, DEFAULT_LERNER = 0, 3, 0     # Lerner als Index (Permalink)
LERNER_NAMEN = ("Logit, alle fünf Merkmale", "Logit, nur ATC-Merkmale", "Baum, Tiefe 3", "Baum, Tiefe 5")
LERNER_ARTEN = ("Logit5", "Logit2", "Baum3", "Baum5")  # Schlüssel der Lerner (dnm_lerner.py)
NINST_MIN, NINST_MAX, DEFAULT_NINST = 1, 1000, 100   # gelöste Instanzen, aus deren optimalen Plänen der Lerner lernt
ND_MIN, ND_MAX, DEFAULT_ND = 10, 100, 100            # gelöste Instanzen je DAgger-Runde (Abschnitt „DAgger“)

TF, RDD = 0.4, 0.6                                   # Fristenschema (TF/RDD) des Generators aus der Demo „Gewichtete Verspätung“
P_MIN, P_MAX = 1, 100                                # Bearbeitungszeiten 1 bis 100
GEWICHTE, GEWICHT_WAHRSCH = (1, 2, 4), (0.5, 0.3, 0.2)

NS = (5, 10, 20, 50, 100, 200, 500, 1000)            # gelöste Instanzen in der Lernkurve
RUNDEN = 5                                           # DAgger-Runden
RUNDEN_ZEIGEN = (0, 1, 2, 3, 4, 5)
TEST_STARTS = (100000, 200000, 300000)               # drei feste Testmengen
TEST_JE_MENGE = 100                                  # je Testmenge 100 Instanzen, zusammen 300
POOLS = (500000, 600000, 700000, 800000, 900000)     # fünf Trainingspools (Zufalls-Seed-Start); die Instanzen eines Pools liegen hintereinander
K_ATC = 0.9                                          # k der ATC-Regel in allen Vergleichen (nicht neu abgestimmt)
K_RASTER = (0.3, 0.5, 0.7, 0.9, 1.2, 1.6, 2.5, 4.0)  # Raster, aus dem k gewählt wurde
UEBEREINSTIMMUNG_INSTANZEN = 100                     # die Übereinstimmung mit ATC wird auf den ersten 100 Testinstanzen gezählt
KURVE_FAELLT = 0.5                                   # Verdikt „fällt“: Lücke beim größten N unter diesem Anteil der Lücke beim kleinsten N
NULL_LUECKE = 0.005                                  # Lücke unter 0,5 % zählt als „nahe am Optimum“ (Kontrollfall)

COLOR_EXPERTE = "#2F6B65"
COLOR_LERNER = "#E67E22"
COLOR_ATC = "#4c78a8"
COLOR_REGEL = "#8a8a8a"
COLOR_PUENKTLICH = "#2F6B65"
COLOR_SPAET = "#C0392B"
COLOR_LUECKE = "#C0392B"
LERNER_FARBEN = ("#E67E22", "#8e44ad", "#4c78a8", "#2F6B65")

PRESETS = {
    "Standardfall: Logit aus 100 optimalen Plänen": {
        "n": DEFAULT_N, "ziel": 0, "seed": DEFAULT_SEED, "lerner": 0, "ninst": 100, "nd": 100,
    },
    "Wiederfinden: nur ATC-Merkmale, 1000 Pläne": {
        "n": DEFAULT_N, "ziel": 0, "seed": DEFAULT_SEED, "lerner": 1, "ninst": 1000, "nd": 100,
    },
    "Kontrolle: gewichtete Fertigstellung": {
        "n": DEFAULT_N, "ziel": 1, "seed": DEFAULT_SEED, "lerner": 0, "ninst": 50, "nd": 100,
    },
    "Kleiner Baum mit wenigen Plänen": {
        "n": DEFAULT_N, "ziel": 0, "seed": DEFAULT_SEED, "lerner": 2, "ninst": 20, "nd": 20,
    },
}
PRESET_HELP = {
    "Standardfall: Logit aus 100 optimalen Plänen": "Zehn Aufträge auf einer Maschine, Ziel gewichtete Verspätung. Ein linearer Lerner mit fünf Merkmalen lernt aus den optimalen Plänen von 100 gelösten Instanzen.",
    "Wiederfinden: nur ATC-Merkmale, 1000 Pläne": "Der Lerner bekommt nur die zwei Merkmale der ATC-Regel (Gewicht je Zeit und Reserve) und 1000 gelöste Instanzen: Er findet im Mittel eine ATC-artige Regel, nicht eine bessere.",
    "Kontrolle: gewichtete Fertigstellung": "Beim Ziel gewichtete Fertigstellung ist die Regel „Gewicht je Zeit“ (WSPT) bekanntermaßen optimal (hier gegen den Löser geprüft): Der Lerner (hier mit 50 gelösten Instanzen) soll sie wiederfinden, das ist kein neuer Befund.",
    "Kleiner Baum mit wenigen Plänen": "Ein Entscheidungsbaum der Tiefe 3 mit 20 gelösten Instanzen; DAgger arbeitet mit 20 Instanzen je Runde.",
}
