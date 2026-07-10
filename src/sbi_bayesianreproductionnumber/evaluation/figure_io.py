"""Codified Plotly styling + vector export for thesis figures.

Every figure in the repo goes through :func:`apply_style` (which overrides all of
Plotly's defaults with the thesis print style) and :func:`save_vector` (which writes
PDF + SVG vector output via Kaleido plus a raster PNG preview). Keeping the style in
one place means the look is edited once here rather than re-declared per plot.

Text labels use **Unicode + HTML** ``<sub>/<sup>`` markup, e.g. ``"L<sub>t</sub>"`` or
``"τ²"`` -- NOT LaTeX/MathJax. Kaleido does not render MathJax reliably in static
export, so the Unicode convention is the reliable one.
"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go

# --- palette --------------------------------------------------------------------
# Pinned matplotlib/Plotly "tab10" colours, ordered. Black is reserved for
# ground-truth trajectories and changepoint markers, so it is kept out of the cycle.
PALETTE: dict[str, str] = {
    "blue": "#1F77B4",
    "red": "#D62728",
    "green": "#2CA02C",
    "orange": "#FF7F0E",
    "purple": "#9467BD",
    "brown": "#8C564B",
    "pink": "#E377C2",
    "gray": "#7F7F7F",
    "olive": "#BCBD22",
    "cyan": "#17BECF",
    "truth": "#111111",  # ground-truth / changepoint markers only
}
PALETTE_CYCLE: list[str] = [
    PALETTE["blue"], PALETTE["red"], PALETTE["green"], PALETTE["orange"],
    PALETTE["purple"], PALETTE["brown"], PALETTE["pink"], PALETTE["gray"],
    PALETTE["olive"], PALETTE["cyan"],
]

# --- style constants ------------------------------------------------------------
FONT_FAMILY = "Computer Modern, Latin Modern Roman, serif"
GRID_COLOR = "#E5E5E5"
AXIS_COLOR = "#111111"
LEGEND_BG = "rgba(255,255,255,0.7)"
DEFAULT_WIDTH = 700
DEFAULT_HEIGHT = 450

# Base font sizes (bumped by +2 when the figure is a subplot grid).
_BASE_FONT = 17
_AXIS_TITLE_FONT = 18
_TICK_FONT = 15
_LEGEND_FONT = 15


def color_for(i: int) -> str:
    """Cycle through the pinned palette (wraps around)."""
    return PALETTE_CYCLE[i % len(PALETTE_CYCLE)]


def apply_style(fig: go.Figure, *, subplots: bool = False, legend_inside: bool = True,
                width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT) -> go.Figure:
    """Apply the thesis print style to ``fig`` in place and return it.

    Overrides Plotly's defaults: white background, light-grey gridlines, boxed black
    axes with outside ticks, serif font, no title, no hover. ``subplots=True`` bumps
    every font size by +2 (denser grids need larger text). ``legend_inside=False``
    switches the legend to a horizontal strip above the plot.
    """
    bump = 2 if subplots else 0
    if legend_inside:
        legend = dict(
            x=0.02, y=0.98, xanchor="left", yanchor="top",
            bgcolor=LEGEND_BG, bordercolor=GRID_COLOR, borderwidth=1,
            font=dict(size=_LEGEND_FONT + bump),
        )
        top_margin = 40 if subplots else 30
    else:
        # Horizontal legend above the plot. Sit it clear of any subplot titles (which
        # anchor at the top of the row-1 panels) and give the top margin room for it.
        legend = dict(
            orientation="h", x=0.5, y=1.10, xanchor="center", yanchor="bottom",
            bgcolor=LEGEND_BG, bordercolor=GRID_COLOR, borderwidth=1,
            font=dict(size=_LEGEND_FONT + bump),
        )
        top_margin = 110 if subplots else 80

    fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        title=None,
        hovermode=False,
        width=width,
        height=height,
        font=dict(family=FONT_FAMILY, size=_BASE_FONT + bump, color=AXIS_COLOR),
        legend=legend,
        margin=dict(l=70, r=30, t=top_margin, b=60),
    )
    # update_xaxes/update_yaxes with no selector hits every axis in a subplot grid.
    axis_kw = dict(
        showline=True, mirror=True, linecolor=AXIS_COLOR, linewidth=1,
        ticks="outside", tickcolor=AXIS_COLOR, gridcolor=GRID_COLOR, zeroline=False,
        title_font=dict(size=_AXIS_TITLE_FONT + bump),
        tickfont=dict(size=_TICK_FONT + bump),
    )
    fig.update_xaxes(**axis_kw)
    fig.update_yaxes(**axis_kw)
    return fig


def save_vector(fig: go.Figure, path: str | Path, *, scale: float = 2.0) -> None:
    """Write ``fig`` as PDF + SVG (vector) plus a PNG preview next to each other.

    ``path`` may be a stem or carry a ``.pdf``/``.svg``/``.png`` suffix -- any known
    image suffix is stripped and all three formats are written. Each export is guarded
    so a missing Kaleido/Chromium runtime degrades to a warning instead of killing a
    long headless run.
    """
    p = Path(path)
    if p.suffix.lower() in {".pdf", ".svg", ".png"}:
        p = p.with_suffix("")
    p.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"scale": scale})):
        try:
            fig.write_image(str(p) + f".{ext}", **kw)
        except Exception as e:  # noqa: BLE001 -- export must never break a run
            print(f"WARNING: figure_io.save_vector could not write {p.name}.{ext} "
                  f"({type(e).__name__}: {e})")


def add_line(fig: go.Figure, x, y, *, color: str, name: str | None = None,
             dash: str | None = None, width: float = 2.0, markers: bool = False,
             row: int | None = None, col: int | None = None) -> go.Figure:
    """Add a styled line trace (works inside a make_subplots grid via row/col)."""
    fig.add_scatter(
        x=x, y=y, mode="lines+markers" if markers else "lines",
        line=dict(color=color, width=width, dash=dash),
        marker=dict(color=color, size=6),
        name=name, showlegend=name is not None,
        row=row, col=col,
    )
    return fig


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def add_credible_band(fig: go.Figure, x, lo, hi, *, color: str, name: str | None = None,
                      opacity: float = 0.25, row: int | None = None,
                      col: int | None = None) -> go.Figure:
    """Add a translucent [lo, hi] band as two scatter traces with fill-to-next-y."""
    x = list(x)
    fig.add_scatter(
        x=x, y=list(lo), mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip", row=row, col=col,
    )
    fig.add_scatter(
        x=x, y=list(hi), mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor=_hex_to_rgba(color, opacity),
        name=name, showlegend=name is not None, hoverinfo="skip",
        row=row, col=col,
    )
    return fig
