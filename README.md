# Dispatching aus optimalen Plänen nachahmen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-dispatching-nachahmen-demo.streamlit.app/)**

Zehntes Stück der Reihe „Imitation Learning: Lernen aus Demonstrationen“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Das Vehikel wechselt vom Labyrinth der ersten Stücke auf ein **Planungsproblem**: die Reihenfolge von Aufträgen auf **einer Maschine** (Bearbeitungszeit, Frist, Gewicht). Der **Experte** ist ein exakter Löser (Dynamische Programmierung über Teilmengen), der Lerner sieht nur seine optimalen Pläne und lernt daraus eine **Dispatching-Regel**.
Die Kernfrage: **Was lernt er, und wie nahe kommt er dem Optimum?** Verteilungsverschiebung und DAgger aus den Vorgängern kehren wieder.

## Warum dieses Problem

Dispatching-Regeln (EDD, WSPT, MDD, ATC) sind handgemachte Regeln, die hier als Maßstab dienen; bei gewichteter Verspätung sind sie Heuristiken, bei gewichteter Fertigstellung ist WSPT optimal. Hier ist der Maßstab exakt: Für jeden Zustand und jede Aktion ist bekannt, was sie kostet (Q-Werte), und der Regret eines Plans ist die Summe der Q-Lücken entlang der Wahlen. Gemessen wurde (Einstellung wie voreingestellt, Zahlen unten):
**Aus optimalen Plänen lernt ein linearer Lerner, der nur die zwei Merkmale der ATC-Regel sieht, eine ATC-artige Regel und nicht mehr:** Er findet sie mit gelerntem *k* von 0,76 bis 0,78 statt 0,9; mit Verhaltensklonen liegt sie etwas **hinter** ATC (*k* = 0,9) (Lücke 0,123 gegen 0,109);
der lineare Lerner mit allen fünf Merkmalen findet sie nicht, und Verhaltensklonen ist mit ihm ab 20 gelösten Instanzen schlechter (bei *N* = 1000 0,183). DAgger bei gleicher Zahl beschrifteter Zustände liegt in keiner der sechs gezählten Zellen außerhalb der Streuung der Pools vorn. Die Verschiebung ist nach der Regel der Demo nur beim Logit mit fünf Merkmalen in allen fünf Pools messbar (Verhältnis der Fehlerraten 2,4 bis 2,8; beim Baum Tiefe 5 nur in einem von fünf Pools, bei den beiden anderen Lernern in keinem); der Größenvergleich mit dem Labyrinth ist grob. Der Hook trägt damit **abgeschwächt**.

## Modell

* **Instanz** (`dnm_scenario.py`): *n* Aufträge (4 bis 12, voreingestellt 10) mit Bearbeitungszeit *p* gleichverteilt 1 bis 100, Frist *d* nach dem TF/RDD-Schema (TF 0,4, RDD 0,6) und Gewicht *w* ∈ {1, 2, 4} mit den Wahrscheinlichkeiten 0,5 / 0,3 / 0,2. Das Rezept ist das der Demo „Gewichtete Verspätung“ (`wt_scenario.generate`), hier mit dem Zufallsstrom SplitMix64 dieser Demo statt numpy;
  **dieselben Zufalls-Seeds liefern also andere Instanzen als dort**.
* **Ziele:** gewichtete Verspätung **wT** (Σ *w* · max(0, *C* − *d*); keine einfache optimale Regel bekannt) und als **Kontrolle** gewichtete Fertigstellung **wC** (Σ *w* · *C*; die Regel „*w*/*p* absteigend“, WSPT, ist als optimal bekannt, hier gegen den Löser geprüft).
* **Zustand, Aktion, Experte:** Der Zustand ist die Menge der noch offenen Aufträge (die Zeit folgt daraus), die Aktion der nächste Auftrag. Die Dynamische Programmierung über Teilmengen schreibt für alle 2ⁿ Zustände den besten Rest *f* und für jede Aktion *Q*(*S*, *j*) = Kosten von *j* + *f*(*S* ohne *j*) auf.
  Eine Abfrage des Experten ist ein Löser-Aufruf; die **Währung** der Demo ist die **Zahl gelöster Instanzen** (jede liefert *n* beschriftete Zustände). Gleichstände: die Beschriftung nimmt die optimale Aktion mit dem kleinsten Index.
* **Regret** eines Plans = Summe der Q-Lücken *Q*(*S*ₜ, *j*ₜ) − *f*(*S*ₜ) (Teleskopsumme, exakt: Kosten − Optimum).
* **Merkmale** je offenem Auftrag, alle ohne Einheit: log(*w*/*p*); Reserve⁺ = max(0, *d* − *p* − *t*)/*p̄*; Verspätung bei sofortigem Start/*p̄*; log(*p*/*p̄*); (*d* − *t*)/*p̄* (beschnitten auf ±10), mit *p̄* = mittlere Bearbeitungszeit der offenen Aufträge.
  **ATC** wählt log(*w*/*p*) − Reserve⁺/*k*, also liegt die Regel im Raum der zwei ersten Merkmale (Absicht). Gleichstand bei jeder Regel: kleinster Index.
* **Lerner** (`dnm_lerner.py`): **Logit** (bedingtes lineares Modell, Softmax über die offenen Aufträge, Adam, 400 Schritte, Lernrate 0,1, L2 0,001, deterministisch), mit allen fünf Merkmalen oder nur mit den zwei der ATC-Regel; **Baum** (Gini, Tiefe 3 oder 5, auf dem Abstand zum besten Kandidaten im selben Zustand und der Zahl der Kandidaten).
* **Messung:** Lücke = Σ Kosten / Σ Optima − 1 auf **300 festen Testinstanzen** (drei Mengen zu je 100, Zufalls-Seeds ab 100000, 200000, 300000). Trainingsinstanzen aus **fünf Pools** (Zufalls-Seeds ab 500000, 600000, 700000, 800000, 900000, hintereinander gezogen; ein kleineres *N* nimmt die ersten). Angegeben wird je Pool-Wert das Mittel (kleinster bis größter Wert).
  **„Vorn“** heißt: der größte Pool-Wert des einen liegt unter dem kleinsten des anderen (bzw. unter der festen Zahl einer Regel); sonst „gleichauf“. Das ist eine Einstufung dieser Demo, kein Test.
* **DAgger** (Ross, Gordon und Bagnell 2011): In jeder Runde läuft der Lerner allein auf den Instanzen; der exakte Löser beschriftet die besuchten Zustände, sie kommen zum Datensatz, der Lerner wird neu angepasst. Verglichen wird mit Verhaltensklonen bei **gleicher Zahl beschrifteter Zustände** (*n* je Lauf in beiden Fällen);
  DAgger löst dafür nur die Instanzen der Runde 0 („gleiche Instanzen“) oder in jeder Runde neue („frische Instanzen“, dann ebenso viele gelöste Instanzen wie Verhaltensklonen).
* Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App.

## Methodik

* **Alle Zufallsströme** sind SplitMix64 (`dnm_rng.py`): Instanzen, der Zufall als Regel. Die Regel „Zufall“ nutzt in den Befunden einen Zufallsstrom (Zufalls-Seed 7) über alle 300 Testinstanzen; die Einzelwerte je Testmenge nutzen die Zufalls-Seeds 7, 8 und 9.
* **Verdikte** (reine Funktionen in `dnm_evaluation.py`, vorher festgelegt): Form einer Lernkurve — „null“ (Lücke bei jedem *N* unter 0,5 %), „fällt“ (Lücke beim größten *N* unter der Hälfte der beim kleinsten), sonst „flach“; Lage gegen eine feste Regel — „vorn“, „gleichauf“, „hinten“ wie oben.
  Die Verschiebung gilt als „messbar“, wenn das Verhältnis der Fehlerraten (abgewichen zu noch optimal) über 1 und über dem 1,5-fachen des Verhältnisses von ATC liegt.
* **Messreihen** laufen in der App erst auf Knopfdruck (Lernkurve rund eine Minute, Wiederfinden rund eine Minute, DAgger rund eine halbe Minute, Zählung rund zwei bis drei Minuten; Zeiten auf einem Entwicklungsrechner), sind zwischengespeichert und hängen nur an den genannten Einstellungen.
* **Wiederholung der Planungsmessung:** Die Vorab-Messreihe des Plans (`messreihe_18_stueck10_*`) lief mit numpy-Zufall und drei Pools; sie wurde mit den App-Funktionen und fünf Pools wiederholt (`messreihe_18_stueck10_bau*`). Die Zahlen unten sind die der Wiederholung und stehen in `tests/test_claims.py`; sie weichen von der Vorab-Messreihe ab (andere Instanzen), die Richtung blieb bei fast allen Befunden, bei zwei nicht (siehe „Grenzen“).
* **Literatur:** Ross, Gordon und Bagnell (2011), Theorem 2.2 (Regret ≤ *u* · *T* · ε), hier ein Konformitätstest ohne Anspruch (siehe unten; die Theoremnummern stammen aus der arXiv-Fassung 1011.0686). Zu gelernten Dispatching-Regeln und zur ATC-Regel (Vepsalainen und Morton 1987, nach der Demo „Gewichtete Verspätung“) wurden die Quellen **nicht** gelesen; diese Demo macht keine Aussage der Literatur dazu.

## Befunde (gemessen, keine Behauptungen)

Messbasis, wenn nichts anderes steht: 10 Aufträge, Fristen TF 0,4 und RDD 0,6, Ziel wT, 300 Testinstanzen, fünf Pools. Alle Zahlen stammen aus `tests/test_claims.py`, `tests/test_algorithm.py` bzw. dem Literatur-Test.

| Frage | Befund | Test |
|---|---|---|
| Gleichstände | Auf den optimalen Plänen der ersten Testmenge (100 Instanzen) hat bei wT **39,9 %** der Zustände (399 von 1000) mehr als eine optimale Aktion, bei wC 2,6 % (26 von 1000). | `test_gleichstaende_auf_den_optimalen_pfaden` |
| Klassische Regeln, wT | Lücke: Zufall 4,190; SPT 2,239; WSPT 1,162; EDD 1,071; MDD 0,518; ATC mit *k* = 0,3 / 0,5 / 0,7 / **0,9** / 1,2 / 1,6 / 2,5 / 4,0: 0,398 / 0,210 / 0,145 / **0,109** / 0,134 / 0,229 / 0,458 / 0,709. ATC (*k* = 0,9) hat von diesen Regeln die kleinste Lücke, mit den Testmengen einzeln 0,107, 0,110, 0,111 und optimalen Kosten in 31,3 % der Instanzen. Dieses *k* ist auf denselben 300 Testinstanzen gewählt, auf denen die Lerner gemessen werden; die Gegenprobe: Auch ein feineres Raster (*k* = 0,3 bis 3,0 in Schritten von 0,1) wählt auf 200 Trainingsinstanzen *k* = 0,9 (Lücke dort 0,108). | `test_klassische_regeln_bei_der_gewichteten_verspaetung`, `test_das_k_von_atc_wird_auf_200_trainingsinstanzen_ebenfalls_0_9` |
| Lernkurve, Verhaltensklonen, wT (*N* = 5 / 100 / 1000 gelöste Instanzen) | **Logit, fünf Merkmale:** 0,208 (0,113 bis 0,313) → 0,181 (0,148 bis 0,207) → 0,183 (0,172 bis 0,196), flach. **Logit, nur ATC-Merkmale:** 0,123 (0,109 bis 0,134) → 0,118 (0,112 bis 0,124) → 0,123 (0,122 bis 0,124), flach. **Baum Tiefe 3:** 0,967 (0,592 bis 1,760) → 0,788 → 0,708 (0,608 bis 0,865), flach. **Baum Tiefe 5:** 1,431 (0,924 bis 2,080) → 0,531 → 0,465 (0,441 bis 0,490), fällt. | `test_lernkurve_bei_der_gewichteten_verspaetung_bei_n_5_100_und_1000` |
| Lage gegen ATC (*k* = 0,9) in den 8 Werten von *N* | **Hinter ATC** in 8 von 8 Werten bei Logit mit fünf Merkmalen und bei beiden Bäumen; Logit mit zwei Merkmalen hinter ATC in 5 (*N* = 10, 100, 200, 500, 1000) und gleichauf in 3 (*N* = 5, 20, 50). **In keiner der 32 Zellen vor ATC** („vor“ heißt: der größte Pool-Wert liegt unter ATC; ATC mit *k* = 0,9 ist auf den Testinstanzen gewählt, einzelne Pool-Werte des Logits mit zwei Merkmalen liegen unter 0,109). | `test_lage_gegen_atc_in_den_acht_werten_von_n` |
| Lerner gegen andere Regeln | Bei *N* = 1000 liegen alle vier Lerner (Mittel) unter EDD und WSPT; Logit (beide Fassungen) und Baum Tiefe 5 auch unter MDD (0,518), der Baum Tiefe 3 nicht. | `test_alle_vier_lerner_liegen_bei_n_1000_unter_edd_und_wspt_und_der_baum_mit_tiefe_3_hinter_mdd` |
| Kontrolle wC | WSPT hat Lücke 0 (optimal in allen 300 Instanzen); SPT 0,169, MDD 0,552, EDD 0,609, ATC (*k* = 0,9) 0,384, Zufall 0,618. **Der Logit findet WSPT wieder:** Lücke unter 0,5 % bei jedem *N* (fünf Merkmale: 0,001 bei *N* = 5, danach 0,000; zwei Merkmale 0,000; optimal in 92,9 % der Instanzen bei *N* = 1000 mit fünf Merkmalen); Bäume 0,010 (Tiefe 3) und 0,014 (Tiefe 5) bei *N* = 5, 0,000 bei *N* = 1000. **Ein Befund ohne Neuigkeit.** | `test_klassische_regeln_bei_der_gewichteten_fertigstellung`, `test_kontrolle_gewichtete_fertigstellung_logit_findet_wspt_wieder` |
| Findet der Lerner nur ATC wieder? (wT) | **Nur ATC-Merkmale:** Verhaltensklonen (*N* = 1000) Lücke 0,123 (0,122 bis 0,124), gelerntes *k* 0,76, 0,78, 0,78, 0,78, 0,76 (je Pool), Übereinstimmung mit ATC (*k* = 0,9) auf dem ATC-Pfad 0,917 (0,910 bis 0,922); DAgger (100 Instanzen, 5 Runden) 0,112 (0,108 bis 0,116), *k* 0,90, 0,82, 0,88, 0,98, 0,88, Übereinstimmung 0,980 (0,952 bis 0,998). Gegen ATC: Verhaltensklonen **hinter**, DAgger **gleichauf**. **Alle fünf Merkmale:** Verhaltensklonen 0,183 (0,172 bis 0,196), Übereinstimmung 0,797; DAgger 0,153 (0,131 bis 0,183), Übereinstimmung 0,834; beide hinter ATC. **Mehr Merkmale schaden dem Verhaltensklonen** hier ab *N* = 20 (bei *N* = 1000 0,183 gegen 0,123, die Pools überlappen nicht); bei *N* = 5 und 10 liegen beide gleichauf. Gemessen nur für Verhaltensklonen, wT, 10 Aufträge. | `test_wiederfinden_bei_der_gewichteten_verspaetung`, `test_wiederfinden_gelernte_gewichte_haben_atc_form_nur_beim_logit_mit_zwei_merkmalen` |
| Wiederfinden bei wC | Alle vier Fälle haben Lücke 0,000; Übereinstimmung mit WSPT 0,98 (Logit zwei Merkmale, Verhaltensklonen), 0,99 (zwei Merkmale, DAgger), 0,98 (fünf Merkmale, beide Verfahren). | `test_wiederfinden_bei_der_gewichteten_fertigstellung_stimmt_mit_wspt_ueberein` |
| Verlust gegen Kosten (Logit, fünf Merkmale, *N* = 1000, ein Pool) | Log-Verlust auf den Trainingszuständen: ATC-Gewichte (1, −1/0,9, 0, 0, 0) **1,0865**, angepasste Gewichte **1,0269**; Lücke auf den Testinstanzen 0,109 gegen 0,196 (der größte der fünf Pool-Werte des Logits mit fünf Merkmalen bei *N* = 1000). **In diesem Fall hat die ATC-Gewichtung den größeren Trainingsverlust, aber die kleinere Lücke.** | `test_verlust_gegen_kosten` |
| Weiche Etiketten (alle optimalen Aktionen) bei *N* = 200 | Lücke hart → weich: Logit fünf Merkmale 0,189 → 0,187, zwei Merkmale 0,122 → 0,120, Baum Tiefe 3 0,723 → 0,713, Baum Tiefe 5 0,525 → 0,472 (die Pools überlappen bei allen vier: kein Unterschied außerhalb der Pool-Streuung; beim Baum Tiefe 5 im Mittel 10 % kleiner). | `test_weiche_etiketten_aendern_nichts_ausserhalb_der_pool_streuung` |
| Verschiebung: Fehlerrate je Schritt auf Zuständen noch auf einem optimalen Pfad gegen schon abgewichen (300 Instanzen, *N* = 500, erster Pool; Spannen der Verhältnisse über alle fünf Pools: Logit fünf Merkmale 2,40 bis 2,78, Baum Tiefe 5 1,55 bis 1,91, Baum Tiefe 3 1,33 bis 1,65, Logit nur ATC-Merkmale 0,91 bis 0,99, ATC 1,22) | **Logit fünf Merkmale** 8,6 % (2150 Zustände) gegen 23,8 % (850), Verhältnis 2,78 (der größte der fünf Pool-Werte). **Baum Tiefe 5** 11,0 % gegen 19,5 %, 1,78. **Baum Tiefe 3** 18,3 % gegen 24,2 %, 1,33. **ATC** 10,4 % gegen 12,7 %, 1,22. **Logit nur ATC-Merkmale** 9,6 % gegen 8,7 %, **0,91** (keine Verschiebung). Es gibt eine Auslese (wer abweicht, hatte vielleicht die schwierigere Instanz); das Maß ist ein anderes als im Labyrinth, ein Größenvergleich ist grob. | `test_verschiebung_fehlerrate_auf_dem_pfad_gegen_abgewichen` |
| Noch optimal nach *k* Schritten (Logit fünf Merkmale gegen ATC) | Anteil der Instanzen mit Regret 0 nach 1 bis 10 Schritten: Logit 99, 93, 88, 79, 67, 60, 51, 42, 39, 39 %; ATC 99, 93, 83, 74, 62, 49, 39, 31, 31, 31 %. | `test_noch_optimal_nach_k_schritten` |
| Früher Fehler teurer? | Mehrkosten einer falschen Wahl (Mittel über alle falschen Aktionen) geteilt durch das Optimum, im Schritt 1 bis 9 des optimalen Pfads (erste Testmenge): 0,552, 0,656, 0,757, **0,919**, 0,794, 0,768, 0,740, 0,630, 0,543. **Bei wT mit 10 Aufträgen nicht früh am teuersten, am meisten im 4. Schritt.** Das gilt nicht allgemein: bei wC mit 10 Aufträgen (0,149 im 1. Schritt, danach fallend) und bei wT mit 4 Aufträgen (1,464 im 1. Schritt) liegt das Maximum im ersten Schritt. | `test_einzelfehler_kosten_je_schritt` |
| DAgger gegen Verhaltensklonen (Logit, fünf Merkmale, 100 Instanzen je Runde) | Runde 0 ist bei allen dasselbe Verhaltensklonen: 0,181 (0,148 bis 0,207). Runde 5: Verhaltensklonen mit 600 Instanzen 0,183 (0,166 bis 0,201) (mehr Instanzen helfen dem Logit mit fünf Merkmalen hier nicht, Mittel über die Runden 0,179 bis 0,189); DAgger auf denselben 100 Instanzen 0,153 (0,131 bis 0,183), **gleichauf**; DAgger mit frischen Instanzen (600 gelöste, wie Verhaltensklonen) 0,136 (0,126 bis 0,157), **vorn**. | `test_dagger_logit_5_merkmale_100_instanzen_je_runde` |
| Zählung der sechs Zellen (Logit fünf Merkmale, Baum Tiefe 3, Baum Tiefe 5 × 20 und 100 Instanzen; DAgger auf denselben Instanzen, 5 Runden, gegen Verhaltensklonen mit 6-mal so vielen Instanzen) | **DAgger vorn in 0, gleichauf in 6, Verhaltensklonen vorn in 0.** Im Mittel liegt DAgger in 4 von 6 Zellen niedriger (Logit beide, Baum Tiefe 3 beide), in 2 höher (Baum Tiefe 5: 0,635 gegen 0,553 und 0,521 gegen 0,452). Logit: 0,163 (0,156 bis 0,179) gegen 0,177 (0,154 bis 0,199) und 0,153 (0,131 bis 0,183) gegen 0,183 (0,166 bis 0,201); Baum Tiefe 3: 0,552 (0,506 bis 0,618) gegen 0,871 (0,602 bis 1,041) und 0,571 (0,447 bis 0,657) gegen 0,757 (0,623 bis 0,857). | `test_zaehlung_der_sechs_zellen` |
| Übertragung (Lerner mit *n* = 10 und TF 0,4 / RDD 0,6 aus 500 Instanzen trainiert, fünf Pools; 100 Testinstanzen ab Zufalls-Seed 100000; ATC *k* = 0,9 ohne Neuabstimmung) | Logit fünf Merkmale gegen ATC: *n* = 8 0,140 (0,131 bis 0,150) gegen 0,124; *n* = 10 0,149 (0,142 bis 0,155) gegen 0,107; *n* = 12 0,236 (0,217 bis 0,252) gegen 0,128; lockere Fristen (TF 0,2, RDD 0,4) 0,177 (0,168 bis 0,191) gegen 0,094; enge Fristen (TF 0,6, RDD 0,2) 0,092 (0,087 bis 0,100) gegen 0,046. **In allen fünf Fällen hinter ATC.** Bäume weit dahinter (Tiefe 3: 0,485 bis 0,832, Tiefe 5: 0,334 bis 0,537, je Mittel über die Pools). | `test_uebertragung_ohne_neuabstimmung_von_atc` |
| Von Hand: vier Aufträge | *p* = (4, 3, 3, 2), *d* = (4, 6, 4, 3), *w* = (2, 3, 1, 1): Optimum **17** durch 1, 2, 4, 3, **eindeutig** (Aufzählung aller 24 Reihenfolgen, Brüche); *Q* beim Start 17, 20, 21, 18; EDD (4, 1, 3, 2) 27 (Regret 10, Lücken 1, 3, 6, 0), WSPT (2, 1, 4, 3) 20 (Regret 3), MDD (4, 3, 2, 1) 23 (Regret 6). Nach dem Fehler „Auftrag 4 zuerst“ steht der Lerner bei Zeit 2 mit {1, 2, 3}, *f* = 18; dort ist Auftrag 1 mit *Q* = 21 gegen 18 teuer (Lücke 3). | `test_das_optimum_ist_17_und_der_einzige_optimale_plan_ist_1_2_4_3`, `test_tabelle_f_aller_teilmengen_gegen_aufzaehlung_der_reste`, `test_q_beim_start_ist_17_20_21_18`, `test_edd_wspt_mdd_kosten_und_reihenfolgen`, `test_regret_ist_die_summe_der_q_luecken`, `test_ein_fehler_veraendert_den_zustand` |
| Hält Theorem 2.2 für Verhaltensklonen? | Regret ≤ *u* · *T* · ε in 128 von 128 Fällen (2 Ziele × 8 Instanzen mit *n* = 7 × 4 Lerner × *N* = 2 und 20); die Schranke ist hier nahezu eine Identität über die Q-Lücken, der Test ist ein Konformitätstest ohne Anspruch. | `test_theorem_2_2_gilt_fuer_verhaltensklonen_bei_n_7_und_jedem_lerner` |

## Ehrliche Grenzen

* **Ein Instanztyp, ein Ziel mit offener Frage, keine Signifikanztests.** Gemessen sind 10 Aufträge (Übertragung: 8, 12 und andere Fristen), TF 0,4 und RDD 0,6, drei Testmengen zu je 100 Instanzen und fünf Trainingspools. „Vorn“, „gleichauf“ und „hinten“ sind eine Einstufung nach den Pool-Bereichen, kein Test. Fünf Pools sind wenig: In der Zählung der sechs Zellen liegt DAgger in keiner Zelle vorn, obwohl er im Mittel in vier niedriger liegt.
* **Das Ergebnis ist abgeschwächt gegenüber dem Plan.** Aus optimalen Plänen lernt der Logit mit den zwei ATC-Merkmalen eine ATC-artige Regel, die nicht besser ist als ATC (*k* = 0,9); mit Verhaltensklonen liegt sie etwas dahinter (0,123 gegen 0,109), mit DAgger gleichauf. Ein Beleg, dass ein **anderer** Lerner (gelernte Merkmale, Netze) ATC schlägt oder nicht schlägt, ist das nicht.
* **Zwei Befunde der Vorab-Messreihe halten die Wiederholung nicht:** (1) Dort lag der Logit bei lockeren Fristen (TF 0,2, RDD 0,4) mit 0,114 unter ATC (0,131); hier liegt er in allen fünf Übertragungsfällen hinter ATC. (2) Dort lag DAgger bei der Zählung der sechs Zellen mit drei Pools in 3 Zellen vorn; mit fünf Pools und anderen Instanzen in keiner.
  Die Wiederholung hat andere Instanzen (SplitMix64) und zwei Pools mehr; welcher Teil der Abweichung am Zufall liegt, ist nicht untersucht.
* **Handgebaute Merkmale.** ATC liegt im Raum des Logit mit zwei Merkmalen (Absicht). Gelernte Merkmale und Netze sind nicht untersucht. Die Übereinstimmung mit ATC ist auf den ersten 100 Testinstanzen gezählt.
* **Die Verschiebung ist ein grobes Maß.** Das Verhältnis der Fehlerraten (abgewichen zu noch optimal) kennt eine Auslese und ist ein anderes Maß als im Labyrinth (dort eigene gegen Verteilung des Experten); der Größenvergleich ist nicht belegt. Ob der Logit mit zwei Merkmalen keine Verschiebung zeigt (0,91) oder nur das Maß, ist nicht untersucht.
* **Der Löser ist exponentiell.** 2ⁿ Zustände; gemessen ist *n* ≤ 12 (Millisekunden). Der Gedanke „der Lerner ersetzt den zu langsamen Löser“ ist **nicht** gezeigt: bei *n* = 12 liegt der Logit hinter ATC (0,236 gegen 0,128, ohne Neuabstimmung).
* **Gleichstände.** Bei wT haben 39,9 % der Zustände auf den optimalen Plänen mehrere optimale Aktionen; die harte Beschriftung nimmt den kleinsten Index. Weiche Etiketten änderten die Lücke bei *N* = 200 nicht außerhalb der Pool-Streuung (siehe Tabelle); für andere *N* ist das nicht gemessen.
* **Die Erklärungen sind Hypothesen.** Dass in einem Fall (ein Pool, Logit mit fünf Merkmalen, *N* = 1000) der kleinere Trainingsverlust die schlechtere Regel gibt, ist gemessen (1,0269 gegen 1,0865, Lücke 0,196 gegen 0,109); warum (der Verlust bewertet jede Abweichung gleich, die Kosten nicht), ist eine Deutung.
* **Quellen:** nur Ross, Gordon und Bagnell (2011) ist gelesen und nur für Theorem 2.2. Zu gelernten Dispatching-Regeln, zu ATC (Vepsalainen und Morton 1987) und zur Smith-Regel ist nichts gelesen; „WSPT ist für wC optimal“ ist durch Aufzählung (*n* ≤ 7) und den Löser (100 Instanzen mit *n* = 10) geprüft, nicht durch die Quelle belegt.
* **Zufallsquelle SplitMix64:** ausgelegt auf gleiche Instanzen unter Windows und Linux. Die Merkmale benutzen `numpy.log`, das Training numpy-Summen; die Bitgleichheit der Lerner zwischen Plattformen ist nicht geprüft (die Linux-CI ist noch nicht gelaufen), die in der README genannten Zahlen sind unter Windows mit Python 3.14 gemessen.
* **Vorgänger-Demos:** Die Vorgänger „Verhaltensklonen“, „Verteilungsverschiebung“ und „DAgger“ nutzen das Labyrinth; die Zahlen dieser Demo und die des Labyrinths sind verschiedene Maße.

## Verifikation

Die Suite hat 115 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14; die Linux-CI läuft mit Python 3.12, ist aber noch nicht gelaufen.

* **Kern gegen Handrechnung** (`tests/test_algorithm.py`): das Beispiel von Hand mit Brüchen und Aufzählung (Optimum 17, Tabelle *f* aller 15 nichtleeren Teilmengen, *Q* beim Start, EDD/WSPT/MDD, Regret als Summe der Lücken, der Zustand nach dem Fehler), Merkmale, ATC im Startzustand, Gleichstände, der bekannte erste Wert von SplitMix64 mit Zufalls-Seed 0, der Erzeuger, Logit und Baum an kleinen Fällen, DAgger.
* **Orakel** (`tests/test_oracle_dispatching.py`): der Löser gegen die Aufzählung aller Reihenfolgen (beide Ziele, *n* = 1, 2, 3, 5, 7, dazu 60 zufällige Instanzen mit vielen Gleichständen), die Teleskopsumme des Regrets, WSPT bei wC an 100 Instanzen, ATC gegen eine unabhängig geschriebene Referenz (exp-Form) in 300 Läufen (100 Instanzen × 3 Werte von *k*); **keine** Gegenprobe mit einem Constraint-Löser.
* **Literatur** (`tests/test_literatur_imitation.py`): Theorem 2.2 als Konformitätstest.
* **Eigenschaften** (`tests/test_eigenschaften_dispatching.py`): die Wahl der Regeln (ohne „Zufall“) ändert sich nicht, wenn alle Zeiten mit demselben Faktor multipliziert werden; die Gewichte des Logit hängen bis auf Rundung nicht an der Reihenfolge der Trainingsinstanzen; der Lerner ist deterministisch; die Daten wachsen mit *N*.
* **Randfälle** (`tests/test_edge_cases.py`: *n* = 1, 2, 4 und 12, Optimum 0, kein abgewichener Zustand, ein Pool), **Verdikte** (`tests/test_verdicts.py`: jeder Zweig an synthetischen Zeilen), **Zahlen der README** (`tests/test_claims.py`), **Presets** (`tests/test_presets.py`).
* **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler an Minimum und Maximum, jeder Lerner und jedes Ziel, alle Minima und alle Maxima zugleich, die vier Knöpfe der Messreihen bei beiden Zielen, *n* = 4 und 12), Layout (Schnellstart oben, fester Kopf, aktives Preset hervorgehoben) und Footer.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App |
| `dnm_algorithm.py` | Messreihen: Lernkurve, Wiederfinden, Verlust, Verschiebung, DAgger, Zählung, Übertragung |
| `dnm_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Presets |
| `dnm_evaluation.py` | Einstellungen, Pläne, Verdikte, Anzeigeformate |
| `dnm_layout.py` | Fester Kopf (Stylesheet) |
| `dnm_lerner.py` | Datensätze, Logit, Baum, DAgger |
| `dnm_presets.py` | Permalink (Begrenzen), Presets, Zufalls-Seed-Button |
| `dnm_regeln.py` | Dispatching-Regeln (SPT, EDD, WSPT, MDD, ATC, linear, Zufall) und ihre Bewertung |
| `dnm_rng.py` | Zufallsquelle SplitMix64 |
| `dnm_scenario.py` | Erzeuger, Instanz, exakter Löser (Dynamische Programmierung), Merkmale |
| `dnm_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Handrechnung, Orakel, Literatur, Eigenschaften, Randfälle, Verdikte, Zahlen der README, Presets, Layout, AppTest-Rauchtest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Eine Gegenprobe mit CP-SAT:** die Aufzählung ist der unabhängige Rechenweg (kein weiteres Paket).
* **Gelernte Merkmale, Netze, andere Lerner:** die Lerner sind bewusst klein (Logit, flacher Baum), damit jede Zahl nachrechenbar bleibt.
* **Eine Suche nach einem besseren k für jede Instanzgröße und Frist:** ATC bleibt bei *k* = 0,9.
* **Mehr Instanztypen, mehr Ziele, mehrere Maschinen.**
* **PDF-Export:** nicht vorhanden.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
