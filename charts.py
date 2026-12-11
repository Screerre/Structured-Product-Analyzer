"""Graphiques Plotly, direction artistique type terminal Bloomberg."""
import plotly.graph_objects as go

BLACK = "#000000"
AMBER = "#FB8B1E"
GRID = "#1C1C1C"
TEXT = "#B8B8B8"
FONT = "Consolas, 'Courier New', monospace"


def _layout(fig, title):
    fig.update_layout(
        title=dict(text=title.upper(), x=0.0, xanchor="left",
                   font=dict(color=AMBER, size=13)),
        paper_bgcolor=BLACK, plot_bgcolor=BLACK,
        font=dict(family=FONT, color=TEXT, size=12),
        margin=dict(l=50, r=20, t=50, b=45),
        showlegend=False, height=380,
        hoverlabel=dict(bgcolor="#111111", bordercolor=AMBER,
                        font=dict(family=FONT, color="#FFFFFF", size=12)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#333333",
                     showspikes=True, spikecolor="#555555", spikethickness=1)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#333333")
    return fig


def recall_chart(times, cum_pct):
    """Probabilite de rappel cumulee (en %), une courbe, infobulle par date."""
    fig = go.Figure(go.Scatter(
        x=list(times), y=list(cum_pct), mode="lines+markers",
        line=dict(color=AMBER, width=2.5),
        marker=dict(size=7, color=BLACK, line=dict(color=AMBER, width=2)),
        fill="tozeroy", fillcolor="rgba(251,139,30,0.10)",
        hovertemplate="Annee %{x:.2f}<br>Rappel cumule : %{y:.1f} %<extra></extra>",
    ))
    _layout(fig, "Probabilite de rappel cumulee")
    fig.update_xaxes(title_text="Annees")
    fig.update_yaxes(range=[0, 100], ticksuffix=" %")
    return fig
