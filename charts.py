"""Graphiques Plotly, direction artistique type terminal Bloomberg."""
import numpy as np
import plotly.graph_objects as go

BLACK = "#000000"
ACCENT = "#4EA8DE"   # bleu acier, couleur principale
GREEN = "#3FB68B"    # vert emeraude adouci
RED = "#E5534B"      # rouge adouci
SLATE = "#8794A3"    # gris bleute neutre
WHITE = "#D7DCE2"
GRID = "#1B1F24"
TEXT = "#B8BEC6"
FONT = "Source Sans Pro, Helvetica Neue, Arial, sans-serif"


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _layout(fig, title, height=380, legend=False, hovermode="x unified", spikes=True):
    fig.update_layout(
        title=dict(text=title.upper(), x=0.0, xanchor="left", y=0.96, yanchor="top",
                   font=dict(color=ACCENT, size=13)),
        paper_bgcolor=BLACK, plot_bgcolor=BLACK,
        font=dict(family=FONT, color=TEXT, size=12),
        margin=dict(l=55, r=20, t=90 if legend else 55, b=45),
        height=height, showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom",
                    font=dict(size=11), bgcolor="rgba(0,0,0,0)"),
        hovermode=hovermode,
        hoverlabel=dict(bgcolor="#111418", bordercolor=ACCENT,
                        font=dict(family=FONT, color="#FFFFFF", size=12)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#2A2F36",
                     showspikes=spikes, spikecolor="#555555", spikethickness=1)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#2A2F36")
    return fig


# ------------------------------------------------------------------
# Probabilite de rappel cumulee
# ------------------------------------------------------------------
def recall_chart(times, cum_pct):
    fig = go.Figure(go.Scatter(
        x=list(times), y=list(cum_pct), mode="lines+markers" if len(times) <= 120 else "lines",
        line=dict(color=ACCENT, width=2.5),
        marker=dict(size=7, color=BLACK, line=dict(color=ACCENT, width=2)),
        fill="tozeroy", fillcolor=_rgba(ACCENT, 0.10),
        hovertemplate="Rappel cumulé : %{y:.1f} %<extra></extra>",
    ))
    _layout(fig, "Probabilité de rappel cumulée")
    fig.update_xaxes(title_text="Annees")
    fig.update_yaxes(range=[0, 100], ticksuffix=" %")
    return fig


def recall_compare_chart(tA, cumA, nameA, tB, cumB, nameB):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(tA), y=list(cumA), mode="lines+markers", name=nameA,
        line=dict(color=ACCENT, width=2.5),
        marker=dict(size=7, color=BLACK, line=dict(color=ACCENT, width=2)),
        hovertemplate=nameA + " : %{y:.1f} %<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=list(tB), y=list(cumB), mode="lines+markers", name=nameB,
        line=dict(color=WHITE, width=2.5),
        marker=dict(size=7, color=BLACK, line=dict(color=WHITE, width=2)),
        hovertemplate=nameB + " : %{y:.1f} %<extra></extra>"))
    _layout(fig, "Probabilité de rappel cumulée", legend=True)
    fig.update_xaxes(title_text="Annees")
    fig.update_yaxes(range=[0, 100], ticksuffix=" %")
    return fig


# ------------------------------------------------------------------
# Issues possibles : rappele / terme sans perte / perte en capital
# rows = [(libelle, p_rappel, p_terme_sans_perte, p_perte), ...] en fractions
# ------------------------------------------------------------------
def outcomes_chart(rows):
    labels = [r[0] for r in rows]
    fig = go.Figure()
    series = [("Rappele", GREEN), ("Terme sans perte", SLATE), ("Perte en capital", RED)]
    for idx, (name, color) in enumerate(series):
        vals = [float(r[idx + 1]) * 100 for r in rows]
        fig.add_trace(go.Bar(
            y=labels, x=vals, orientation="h", name=name, marker=dict(color=color),
            text=[f"{v:.0f} %" if v >= 4 else "" for v in vals],
            textposition="inside", insidetextanchor="middle",
            textfont=dict(color="#FFFFFF", size=13),
            hovertemplate=name + " : %{x:.1f} %<extra></extra>"))
    _layout(fig, "Issues possibles du produit", height=160 + 55 * len(rows),
            legend=True, hovermode="closest", spikes=False)
    fig.update_layout(barmode="stack", bargap=0.35)
    fig.update_xaxes(range=[0, 100], ticksuffix=" %")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


# ------------------------------------------------------------------
# Scenarios du sous-jacent : eventail de percentiles + barrieres
# ------------------------------------------------------------------
def scenarios_chart(times, paths, spot, barrier_path, recall_barrier, capital_barrier):
    times = np.asarray(times, dtype=float)
    # Constatation quotidienne : on allege (au plus ~300 dates tracees, 4 000 trajectoires pour
    # les centiles) ; sans effet pour une constatation mensuelle ou moins frequente.
    if len(times) > 400:
        keep = np.unique(np.append(np.arange(len(times) // 300 - 1, len(times), len(times) // 300),
                                   len(times) - 1))
        times = times[keep]
        paths = np.asarray(paths)[:4000][:, keep]
        if barrier_path is not None:
            barrier_path = np.asarray(barrier_path, dtype=float)[keep]
    t_axis = np.concatenate([[0.0], times])
    paths = np.asarray(paths, dtype=float)
    lv = np.concatenate([np.ones((len(paths), 1)), paths / spot], axis=1) * 100.0
    p5, p25, p50, p75, p95 = np.percentile(lv, [5, 25, 50, 75, 95], axis=0)

    fig = go.Figure()
    edge = dict(color=_rgba(SLATE, 0.7), width=1, dash="dot")
    fig.add_trace(go.Scatter(
        x=t_axis, y=p95, mode="lines", line=edge, name="Scénario favorable (95e centile)",
        hovertemplate="Favorable : %{y:.0f} %<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=t_axis, y=p5, mode="lines", line=edge, name="Scénario défavorable (5e centile)",
        fill="tonexty", fillcolor=_rgba(ACCENT, 0.08),
        hovertemplate="Défavorable : %{y:.0f} %<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=t_axis, y=p75, mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=t_axis, y=p25, mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor=_rgba(ACCENT, 0.18),
        showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=t_axis, y=p50, mode="lines", line=dict(color=ACCENT, width=2.5),
        name="Scénario médian", hovertemplate="Médian : %{y:.0f} %<extra></extra>"))

    drawn = False
    if barrier_path is not None:
        bp = np.asarray(barrier_path, dtype=float)
        ok = ~np.isnan(bp)
        if ok.any():
            fig.add_trace(go.Scatter(
                x=times[ok], y=bp[ok] * 100.0, mode="lines",
                line=dict(color=GREEN, width=1.8, dash="dash", shape="hv"),
                name="Barrière de rappel",
                hovertemplate="Barrière de rappel : %{y:.0f} %<extra></extra>"))
            drawn = True
    if not drawn:
        fig.add_trace(go.Scatter(
            x=[0.0, float(times[-1])], y=[recall_barrier * 100.0] * 2, mode="lines",
            line=dict(color=GREEN, width=1.8, dash="dash"), name="Barrière de rappel",
            hovertemplate="Barrière de rappel : %{y:.0f} %<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[0.0, float(times[-1])], y=[capital_barrier * 100.0] * 2, mode="lines",
        line=dict(color=RED, width=1.8, dash="dash"), name="Barrière de capital",
        hovertemplate="Barrière de capital : %{y:.0f} %<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[0.0, float(times[-1])], y=[100.0, 100.0], mode="lines",
        line=dict(color=_rgba(WHITE, 0.5), width=1, dash="dot"), name="Niveau initial",
        hoverinfo="skip"))

    _layout(fig, "Évolution possible du sous-jacent", height=460, legend=True)
    fig.update_xaxes(title_text="Annees")
    fig.update_yaxes(title_text="% du niveau initial", ticksuffix=" %")
    return fig


# ------------------------------------------------------------------
# Correlation : performances comparees + correlation glissante
# ------------------------------------------------------------------
def performance_chart(dates, lvl_a, lvl_b, name_a, name_b):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(dates), y=list(lvl_a), mode="lines", name=name_a,
        line=dict(color=ACCENT, width=1.8),
        hovertemplate=name_a + " : %{y:.1f}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=list(dates), y=list(lvl_b), mode="lines", name=name_b,
        line=dict(color=WHITE, width=1.8),
        hovertemplate=name_b + " : %{y:.1f}<extra></extra>"))
    _layout(fig, "Performances comparées (base 100)", legend=True)
    return fig


def rolling_corr_chart(dates, values, mean_corr):
    dates = list(dates)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=list(values), mode="lines", name="Corrélation glissante 60 jours",
        line=dict(color=ACCENT, width=1.8),
        hovertemplate="Corrélation : %{y:+.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[dates[0], dates[-1]], y=[mean_corr, mean_corr], mode="lines",
        name=f"Moyenne sur la période ({mean_corr:+.2f})",
        line=dict(color=SLATE, width=1.4, dash="dash"), hoverinfo="skip"))
    _layout(fig, "Corrélation glissante 60 jours", legend=True)
    fig.update_yaxes(range=[-1, 1])
    return fig
