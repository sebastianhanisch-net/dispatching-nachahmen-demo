"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import dnm_constants as C

REGEL_LINIEN = {"ATC (k = 0,9)": ("#4c78a8", "dot"), "EDD": ("#8a8a8a", "dash"), "WSPT": ("#b07aa1", "dashdot"), "MDD": ("#9c755f", "longdash"), "SPT": ("#bab0ac", "dot")}


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.3), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_zeitleisten(inst, plaene: dict):
    """Je Regel eine Zeitleiste der Reihenfolge. Segmentlänge = Bearbeitungszeit, Text = Nummer des Auftrags.
    Bei der gewichteten Verspätung: grün pünktlich, rot verspätet (Frist überschritten); bei der gewichteten Fertigstellung nach Gewicht schattiert."""
    names = list(plaene)
    ys, xs, bases, farben, texte, hover = [], [], [], [], [], []
    for name in names:
        order = plaene[name][0]
        t = 0.0
        for j in order:
            start, ende = t, t + inst.p[j]
            t = ende
            spaet = max(0.0, ende - inst.d[j])
            ys.append(name)
            xs.append(float(inst.p[j]))
            bases.append(float(start))
            texte.append(str(j + 1))
            if inst.ziel == "wT":
                farben.append(C.COLOR_SPAET if spaet > 0 else C.COLOR_PUENKTLICH)
            else:
                farben.append({1.0: "#bcd2cf", 2.0: "#6fa39d", 4.0: "#2F6B65"}[float(inst.w[j])])
            hover.append(f"Auftrag {j + 1}: p {inst.p[j]:.0f}, Frist {inst.d[j]:.0f}, Gewicht {inst.w[j]:.0f}; Start {start:.0f}, Ende {ende:.0f}"
                         + (f", Verspätung {spaet:.0f}" if inst.ziel == "wT" else ""))
    fig = go.Figure(go.Bar(orientation="h", y=ys, x=xs, base=bases, marker=dict(color=farben, line=dict(color="white", width=1)), text=texte, textposition="inside",
                           insidetextanchor="middle", hovertext=hover, hoverinfo="text", showlegend=False))
    fig.update_layout(barmode="overlay", height=60 + 52 * len(names), margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)")
    fig.update_yaxes(autorange="reversed", categoryorder="array", categoryarray=names)
    fig.update_xaxes(title_text="Zeit", range=[0, float(inst.p.sum())])
    return lock_axes(fig)


def build_q_luecken(luecken, order):
    """Q-Lücke der gewählten Aktion in jedem Schritt (0 = optimale Wahl)."""
    fig = go.Figure(go.Bar(x=[f"{k + 1}: Auftrag {j + 1}" for k, j in enumerate(order)], y=list(luecken),
                           marker_color=[C.COLOR_LUECKE if g > 1e-9 else C.COLOR_EXPERTE for g in luecken],
                           hovertemplate="%{x}: Q-Lücke %{y:.0f}<extra></extra>"))
    fig.update_xaxes(title_text="Schritt: gewählter Auftrag", type="category")
    fig.update_yaxes(title_text="Q-Lücke (Mehrkosten gegen die beste Wahl)", rangemode="tozero")
    return _base(fig, 300)


def _log_achse(fig, ns):
    fig.update_xaxes(title_text="Gelöste Instanzen N (logarithmische Achse)", type="log", tickvals=list(ns), ticktext=[str(n) for n in ns])


def build_lernkurve(kurven: dict, ns, namen: dict, referenzen: dict, markiere_art=None):
    """Lücke über N für die vier Lerner (Mittel über die Pools, Balken = kleinster bis größter Pool) und feste Regeln als waagrechte Linien."""
    fig = go.Figure()
    for i, (art, zeilen) in enumerate(kurven.items()):
        mittel = [float(np.mean(z["luecke"])) for z in zeilen]
        lo = [float(min(z["luecke"])) for z in zeilen]
        hi = [float(max(z["luecke"])) for z in zeilen]
        fig.add_trace(go.Scatter(x=list(ns), y=mittel, mode="lines+markers", name=namen[art], line=dict(color=C.LERNER_FARBEN[i], width=4 if art == markiere_art else 2),
                                 error_y=dict(type="data", symmetric=False, array=[h - m for h, m in zip(hi, mittel)], arrayminus=[m - l for m, l in zip(mittel, lo)], thickness=1),
                                 hovertemplate="N = %{x}: Lücke %{y:.3f}<extra>" + namen[art] + "</extra>"))
    for name, wert in referenzen.items():
        farbe, strich = REGEL_LINIEN.get(name, ("#8a8a8a", "dot"))
        fig.add_trace(go.Scatter(x=[ns[0], ns[-1]], y=[wert, wert], mode="lines", name=f"{name} {wert:.3f}".replace(".", ","), line=dict(color=farbe, dash=strich, width=2), hoverinfo="skip"))
    _log_achse(fig, ns)
    fig.update_yaxes(title_text="Lücke zum Optimum (Summe der Kosten / Summe der Optima − 1)", rangemode="tozero")
    return _base(fig, 420)


def build_verschiebung(v: dict, lerner_name: str):
    """Fehlerrate je Schritt auf Zuständen „noch auf einem optimalen Pfad“ gegen „schon abgewichen“ für den Lerner und ATC."""
    kategorien = ["noch auf einem optimalen Pfad", "schon abgewichen"]
    fig = go.Figure()
    for name, farbe, titel in (("Lerner", C.COLOR_LERNER, lerner_name), ("ATC", C.COLOR_ATC, "ATC (k = 0,9)")):
        x = v[name]
        werte = [100 * x["fehler_auf_pfad"], 100 * x["fehler_abgewichen"] if not np.isnan(x["fehler_abgewichen"]) else None]
        fig.add_trace(go.Bar(x=kategorien, y=werte, name=titel, marker_color=farbe, hovertemplate="%{x}: %{y:.1f} % der Schritte<extra>" + titel + "</extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Fehlerrate je Schritt (%)", rangemode="tozero")
    return _base(fig, 320)


def build_noch_optimal(v: dict, lerner_name: str):
    """Anteil der Instanzen, die nach k Schritten noch auf einem optimalen Pfad sind (bisher kein Regret)."""
    n = len(v["Lerner"]["noch_optimal"])
    ks = list(range(1, n + 1))
    fig = go.Figure()
    for name, farbe, titel in (("Lerner", C.COLOR_LERNER, lerner_name), ("ATC", C.COLOR_ATC, "ATC (k = 0,9)")):
        fig.add_trace(go.Scatter(x=ks, y=[100 * q for q in v[name]["noch_optimal"]], mode="lines+markers", name=titel, line=dict(color=farbe, width=3),
                                 hovertemplate="nach %{x} Schritten: %{y:.0f} % noch optimal<extra>" + titel + "</extra>"))
    fig.update_xaxes(title_text="Schritte", dtick=1)
    fig.update_yaxes(title_text="Instanzen noch auf optimalem Pfad (%)", range=[0, 100])
    return _base(fig, 320)


def build_einzelfehler(tab):
    """Mittlere Q-Lücke einer falschen Wahl im Schritt k des optimalen Pfads, geteilt durch das Optimum der Instanz."""
    ks = [k + 1 for k, x in enumerate(tab) if not np.isnan(x)]
    ys = [x for x in tab if not np.isnan(x)]
    fig = go.Figure(go.Bar(x=ks, y=ys, marker_color=C.COLOR_ATC, hovertemplate="Schritt %{x}: Mehrkosten %{y:.2f} des Optimums<extra></extra>"))
    fig.update_xaxes(title_text="Schritt auf dem optimalen Pfad", dtick=1)
    fig.update_yaxes(title_text="Mehrkosten einer falschen Wahl / Optimum", rangemode="tozero")
    return _base(fig, 300)


def build_dagger(kurven: dict, zeigen, namen: dict):
    """Lücke über die Runden: Verhaltensklonen mit gleich vielen gelösten Instanzen, DAgger auf denselben und auf frischen Instanzen (Balken: kleinster bis größter Pool)."""
    fig = go.Figure()
    farben = {"bc": C.COLOR_ATC, "gleich": C.COLOR_EXPERTE, "frisch": C.COLOR_LERNER}
    for schluessel in ("bc", "gleich", "frisch"):
        if schluessel not in kurven:
            continue
        mittel = [float(np.mean(kurven[schluessel][r])) for r in zeigen]
        lo = [float(min(kurven[schluessel][r])) for r in zeigen]
        hi = [float(max(kurven[schluessel][r])) for r in zeigen]
        fig.add_trace(go.Scatter(x=list(zeigen), y=mittel, mode="lines+markers", name=namen[schluessel], line=dict(color=farben[schluessel], width=3),
                                 error_y=dict(type="data", symmetric=False, array=[h - m for h, m in zip(hi, mittel)], arrayminus=[m - l for m, l in zip(mittel, lo)], thickness=1),
                                 hovertemplate="Runde %{x}: Lücke %{y:.3f}<extra>" + namen[schluessel] + "</extra>"))
    fig.update_xaxes(title_text="Runde", dtick=1)
    fig.update_yaxes(title_text="Lücke zum Optimum", rangemode="tozero")
    return _base(fig, 380)
