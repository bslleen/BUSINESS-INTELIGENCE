"""Chart builders: data in, Plotly figure out (no Streamlit call, so they can be tested).

Style: one axis per chart, thin marks, recessive grid, text in ink colours.
Colours are the project's: blue, orange, aqua, yellow, magenta, in that
order; green / red only for a better / worse verdict.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
BLUE, ORANGE, AQUA = SERIES[:3]
INK, INK_2, GRID, GRAY = "#191919", "#555555", "#ececec", "#9c9c9c"
GOOD, BAD = "#0aac23", "#dc3c3d"
NOTICEABLE_MIN = 0.25                     # 15 s, PLAN.md §7
TIME_METRICS = ("carousel_wait_mean", "carousel_wait_p95", "passport_wait_mean", "total_time_mean")


def style(fig: go.Figure, height: int = 380, **layout) -> go.Figure:
    fig.update_layout(height=height, paper_bgcolor="white", plot_bgcolor="white", bargap=0.35,
                      font=dict(family="Helvetica, Arial, sans-serif", size=14, color=INK),
                      margin=dict(l=10, r=20, t=40, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
                      hoverlabel=dict(bgcolor="white", font_size=13))
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#d0d0d0", tickfont_color=INK_2, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#d0d0d0", tickfont_color=INK_2, automargin=True)
    return fig


def rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


# ---------------------------------------------------------------- single run --

def wait_histogram(waits: pd.DataFrame, mean: float, x: str, y: str, mean_label: str) -> go.Figure:
    """``waits``: columns flight, wait_min. Bins of 1 minute, stacked by flight."""
    top = int(np.ceil(waits["wait_min"].max())) if len(waits) else 1
    edges = np.arange(0, max(top, 1) + 1)
    fig = go.Figure()
    for k, (flight, part) in enumerate(waits.groupby("flight", sort=False)):
        n, _ = np.histogram(part["wait_min"], bins=edges)
        fig.add_bar(x=edges[:-1] + 0.5, y=n, name=flight, marker_color=SERIES[k % 5], width=0.92,
                    customdata=np.stack([edges[:-1], edges[1:]], axis=1),
                    hovertemplate="%{customdata[0]}–%{customdata[1]} min : %{y}<extra>" + str(flight) + "</extra>")
    fig.add_vline(x=mean, line=dict(color=INK_2, width=1.5, dash="dash"), annotation_text=mean_label,
                  annotation_position="top right", annotation_font_color=INK)
    style(fig, barmode="stack", bargap=0, showlegend=waits["flight"].nunique() > 1, xaxis_title=x, yaxis_title=y)
    return fig


def timeline(series: pd.DataFrame, titles: dict[str, str], x: str) -> go.Figure:
    """Three counts over time, one panel each (``series``: column t_min + one column per key of titles)."""
    fig = make_subplots(rows=len(titles), cols=1, shared_xaxes=True, vertical_spacing=0.09,
                        subplot_titles=list(titles.values()))
    for k, key in enumerate(titles):
        fig.add_scatter(x=series["t_min"], y=series[key], mode="lines", line=dict(color=SERIES[k], width=2),
                        fill="tozeroy", fillcolor=rgba(SERIES[k], 0.12), name=titles[key], row=k + 1, col=1,
                        hovertemplate="%{y}<extra>%{fullData.name}</extra>")
    fig.update_annotations(x=0, xanchor="left", font=dict(size=14, color=INK))
    style(fig, height=520, showlegend=False, hovermode="x unified")
    fig.update_xaxes(title_text=x, row=len(titles), col=1)
    fig.update_yaxes(rangemode="tozero")
    return fig


# ---------------------------------------------------------------- comparison --

def means_bar(df: pd.DataFrame, x: str, reference: str) -> go.Figure:
    """``df``: label, mean, half_width. The reference is grey; the value is written after the whisker."""
    fig = go.Figure(go.Bar(
        y=df["label"], x=df["mean"], orientation="h", width=0.55,
        marker_color=[GRAY if lab == reference else BLUE for lab in df["label"]],
        error_x=dict(type="data", array=df["half_width"], color=INK, thickness=1.5, width=4),
        hovertemplate="%{y}<br>%{x:.2f} ± %{error_x.array:.2f}<extra></extra>"))
    for row in df.itertuples():
        fig.add_annotation(y=row.label, x=row.mean + row.half_width, text=f"{row.text}", showarrow=False,
                           xanchor="left", xshift=8, font=dict(color=INK, size=13))
    style(fig, height=90 + 38 * len(df), showlegend=False, xaxis_title=x)
    fig.update_xaxes(rangemode="tozero", range=[0, float((df["mean"] + df["half_width"]).max() or 1) * 1.15])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def wait_boxes(df: pd.DataFrame, x: str, reference: str) -> go.Figure:
    """``df``: label, p5, q1, median, q3, p95 (computed over all passengers of all runs)."""
    fig = go.Figure()
    for row in df.itertuples():
        col = GRAY if row.label == reference else BLUE
        fig.add_box(y=[row.label], orientation="h", q1=[row.q1], median=[row.median], q3=[row.q3],
                    lowerfence=[row.p5], upperfence=[row.p95], fillcolor=rgba(col, 0.25),
                    line=dict(color=col, width=2), width=0.5, name=row.label)
    style(fig, height=90 + 38 * len(df), showlegend=False, xaxis_title=x)
    fig.update_xaxes(rangemode="tozero")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def paired_dots(df: pd.DataFrame, x: str, band: bool, band_label: str) -> go.Figure:
    """``df``: label, diff, low, high, verdict (text), tone in good / bad / neutral / imposed."""
    colors = {"good": GOOD, "bad": BAD, "neutral": GRAY, "imposed": INK}
    fig = go.Figure()
    if band:
        fig.add_vrect(x0=-NOTICEABLE_MIN, x1=NOTICEABLE_MIN, fillcolor="#f1f1f1", line_width=0, layer="below")
        fig.add_annotation(x=NOTICEABLE_MIN, y=0, yref="paper", text=band_label, showarrow=False, xanchor="left",
                           yanchor="bottom", font=dict(size=12, color=INK_2))
    fig.add_vline(x=0, line=dict(color=INK_2, width=1))
    for verdict, part in df.groupby("verdict", sort=False):
        fig.add_scatter(
            x=part["diff"], y=part["label"], mode="markers", name=verdict,
            marker=dict(size=11, color=colors[part["tone"].iloc[0]], line=dict(color="white", width=1.5)),
            error_x=dict(type="data", symmetric=False, array=part["high"] - part["diff"],
                         arrayminus=part["diff"] - part["low"], thickness=2, width=4),
            customdata=part[["low", "high"]],
            hovertemplate="%{y}<br>%{x:+.2f} [%{customdata[0]:+.2f} ; %{customdata[1]:+.2f}]<extra>%{fullData.name}</extra>")
    style(fig, height=120 + 40 * len(df), showlegend=True, xaxis_title=x)
    fig.update_yaxes(categoryorder="array", categoryarray=list(df["label"])[::-1], showgrid=False)
    return fig


# --------------------------------------------------------------- sensitivity --

def sweep_line(df: pd.DataFrame, x: str, y: str, color: str, current: float | None, current_label: str) -> go.Figure:
    """``df``: value, mean, ci_low, ci_high. Line of the mean with its CI band."""
    fig = go.Figure()
    fig.add_scatter(x=[*df["value"], *df["value"][::-1]], y=[*df["ci_high"], *df["ci_low"][::-1]], fill="toself",
                    mode="lines", fillcolor=rgba(color, 0.18), line_width=0, hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=df["value"], y=df["mean"], mode="lines+markers", line=dict(color=color, width=2),
                    marker=dict(size=9, line=dict(color="white", width=2)), showlegend=False,
                    customdata=df[["ci_low", "ci_high"]],
                    hovertemplate="%{x} : %{y:.2f} [%{customdata[0]:.2f} ; %{customdata[1]:.2f}]<extra></extra>")
    if current is not None and df["value"].min() <= current <= df["value"].max():
        fig.add_vline(x=current, line=dict(color=INK_2, width=1.5, dash="dash"), annotation_text=current_label,
                      annotation_position="top", annotation_font_color=INK)
    style(fig, xaxis_title=x, yaxis_title=y)
    if len(df) <= 9:
        fig.update_xaxes(tickvals=df["value"])
    return fig


# ---------------------------------------------------------------- validation --

def erlang(mmc: pd.DataFrame, names: dict[str, str], theory: str, sim: str,
           decimal: str = ".") -> go.Figure:
    """Theory vs simulation (95 % CI) by load rho, one panel per metric."""
    fig = make_subplots(rows=1, cols=len(names), subplot_titles=list(names.values()), horizontal_spacing=0.08)
    for k, m in enumerate(names):
        d = mmc[mmc["metric"] == m]
        x = [f"ρ = {r:g}".replace(".", decimal) for r in d["rho"]]
        fig.add_bar(x=x, y=d["theory"], name=theory, marker_color=rgba(BLUE, 0.35), width=0.5, row=1, col=k + 1,
                    showlegend=k == 0, hovertemplate="%{y:.4g}<extra>" + theory + "</extra>")
        fig.add_scatter(x=x, y=d["sim_mean"], name=sim, mode="markers", row=1, col=k + 1, showlegend=k == 0,
                        marker=dict(color=ORANGE, size=10, line=dict(color="white", width=1.5)),
                        error_y=dict(type="data", array=d["half_width"], thickness=2, width=6, color=ORANGE),
                        hovertemplate="%{y:.4g} ± %{error_y.array:.2g}<extra>" + sim + "</extra>")
    style(fig, height=380, margin=dict(l=10, r=20, t=80, b=10), legend_y=1.12)
    return fig


def little(df: pd.DataFrame, x: str, y: str, names: dict[str, str]) -> go.Figure:
    """L vs lambda x W, one point per run; every point must be on the diagonal."""
    top = float(max(df["L"].max(), df["lambda_W"].max())) * 1.05
    fig = go.Figure()
    fig.add_scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color=INK_2, width=1.5, dash="dash"),
                    name="L = λW", hoverinfo="skip")
    for k, (area, label) in enumerate(names.items()):
        d = df[df["area"] == area]
        fig.add_scatter(x=d["lambda_W"], y=d["L"], mode="markers", name=label,
                        marker=dict(color=SERIES[k], size=9, opacity=0.75, line=dict(color="white", width=1)),
                        customdata=d[["scenario", "seed"]],
                        hovertemplate="%{customdata[0]}, seed %{customdata[1]}<br>λW = %{x:.2f}, L = %{y:.2f}<extra></extra>")
    return style(fig, height=430, xaxis_title=x, yaxis_title=y)


def markov_pi(df: pd.DataFrame, x: str, y: str, theory: str, sim: str) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=df["k"], y=df["pi_closed_form_binned"], name=theory, marker_color=rgba(BLUE, 0.35), width=0.7,
                hovertemplate="k = %{x} : %{y:.4f}<extra>" + theory + "</extra>")
    fig.add_scatter(x=df["k"], y=df["sim_mean"], mode="markers", name=sim,
                    marker=dict(color=ORANGE, size=8, line=dict(color="white", width=1)),
                    error_y=dict(type="data", array=df["sim_half_width"], color=ORANGE, thickness=2, width=4),
                    hovertemplate="k = %{x} : %{y:.4f} ± %{error_y.array:.4f}<extra>" + sim + "</extra>")
    return style(fig, height=400, xaxis_title=x, yaxis_title=y)


def triples(u: np.ndarray, color: str, n_points: int = 4000) -> go.Figure:
    """Consecutive triples in the unit cube, first seen along RANDU's planes 9x - 6y + z = integer."""
    u = u[: 3 * n_points]
    fig = go.Figure(go.Scatter3d(x=u[:-2:3], y=u[1:-1:3], z=u[2::3], mode="markers", hoverinfo="skip",
                                 marker=dict(size=1.6, color=color, opacity=0.8)))
    axis = dict(showticklabels=False, showbackground=False, gridcolor=GRID, title_text="")
    along = np.array([2.0, 3.0, 0.0]) / np.hypot(2, 3) * 1.75      # (2, 3, 0) lies in the planes
    style(fig, height=430, margin=dict(l=0, r=0, t=0, b=0))
    fig.update_layout(scene=dict(xaxis={**axis, "title_text": "uₙ"}, yaxis={**axis, "title_text": "uₙ₊₁"},
                                 zaxis={**axis, "title_text": "uₙ₊₂"}, aspectmode="manual",
                                 aspectratio=dict(x=1.35, y=1.35, z=1.35),
                                 camera=dict(eye=dict(zip("xyz", along)), projection_type="orthographic")))
    return fig


# --------------------------------------------------------------------- gantt --

STAGES = ["hold", "cart", "transit", "hall", "belt"]       # in order; the colour follows the stage


def gantt_table(bags: pd.DataFrame, pax: pd.DataFrame) -> pd.DataFrame:
    """One row per bag, in minutes: start and length of each stage, from ``kpis`` tables."""
    b = bags.dropna(subset=["picked"])
    on_blocks = b["owner"].map(pax["on_blocks"])
    edges = {"hold": (on_blocks, b["unloaded"]), "cart": (b["unloaded"], b["cart_depart"]),
             "transit": (b["cart_depart"], b["arrive_hall"]), "hall": (b["arrive_hall"], b["on_belt"]),
             "belt": (b["on_belt"], b["picked"])}
    out = pd.DataFrame({"bag": b.index, "flight": b["flight"].to_numpy(), "owner": b["owner"].to_numpy(),
                        "priority": b["priority"].to_numpy(), "missed": b["missed"].to_numpy()})
    for s, (start, end) in edges.items():
        out[f"{s}_start"] = start.to_numpy(dtype=float) / 60
        out[s] = (end - start).to_numpy(dtype=float) / 60
    out["owner_arrives"] = b["owner"].map(pax["arrive_carousel"]).to_numpy(dtype=float) / 60
    out["picked"] = b["picked"].to_numpy(dtype=float) / 60
    return out


def gantt(df: pd.DataFrame, names: dict[str, str], x: str, y: str, owner: str, row_px: float = 5) -> go.Figure:
    rows = np.arange(len(df))
    fig = go.Figure()
    for k, s in enumerate(STAGES):
        fig.add_bar(y=rows, x=df[s], base=df[f"{s}_start"], orientation="h", name=names[s], marker_color=SERIES[k],
                    marker_line_width=0, width=0.82, customdata=df[["bag", "owner", "flight"]],
                    hovertemplate="%{customdata[0]} (%{customdata[1]}, %{customdata[2]})<br>" + names[s]
                                  + " : %{x:.1f} min<extra></extra>")
    fig.add_scatter(y=rows, x=df["owner_arrives"], mode="markers", name=owner,
                    marker=dict(symbol="line-ns", size=row_px * 1.3, line=dict(width=2.5, color=INK)),
                    customdata=df[["owner"]], hovertemplate="%{customdata[0]} : %{x:.1f} min<extra>" + owner + "</extra>")
    style(fig, height=int(max(360, 110 + row_px * len(df))), barmode="overlay", bargap=0, xaxis_title=x, yaxis_title=y,
          xaxis_side="bottom")
    fig.update_yaxes(autorange="reversed", showticklabels=False, showgrid=False)
    return fig


def stage_means(df: pd.DataFrame, names: dict[str, str], x: str, texts: list[str]) -> go.Figure:
    mean = [df[s].mean() for s in STAGES]
    fig = go.Figure(go.Bar(y=[names[s] for s in STAGES], x=mean, orientation="h", marker_color=SERIES, width=0.6,
                           text=texts, textposition="outside", textfont_color=INK, cliponaxis=False,
                           hovertemplate="%{y} : %{x:.2f} min<extra></extra>"))
    style(fig, height=270, showlegend=False, xaxis_title=x, margin=dict(l=10, r=50, t=10, b=10))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[0, max(mean) * 1.12])
    return fig
