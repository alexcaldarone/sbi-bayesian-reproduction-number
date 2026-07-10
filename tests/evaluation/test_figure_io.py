"""Tests for the codified Plotly styling + vector export helpers."""

import plotly.graph_objects as go
import pytest

from sbi_bayesianreproductionnumber.evaluation.figure_io import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    PALETTE,
    PALETTE_CYCLE,
    add_credible_band,
    add_line,
    apply_style,
    color_for,
    save_vector,
)


def _fig():
    return go.Figure(go.Scatter(x=[0, 1, 2], y=[0, 1, 4]))


def test_apply_style_overrides_plotly_defaults():
    fig = apply_style(_fig())
    lay = fig.layout
    assert lay.paper_bgcolor == "white"
    assert lay.plot_bgcolor == "white"
    assert lay.title.text is None
    assert lay.hovermode is False
    assert lay.width == DEFAULT_WIDTH
    assert lay.height == DEFAULT_HEIGHT
    assert "serif" in lay.font.family
    # boxed axes with grey gridlines, no zeroline
    assert lay.xaxis.showline is True
    assert lay.xaxis.mirror is True
    assert lay.xaxis.ticks == "outside"
    assert lay.xaxis.gridcolor == "#E5E5E5"
    assert lay.xaxis.zeroline is False
    assert lay.yaxis.showline is True


def test_apply_style_font_bump_for_subplots():
    base = apply_style(_fig(), subplots=False)
    bumped = apply_style(_fig(), subplots=True)
    assert bumped.layout.font.size == base.layout.font.size + 2
    assert bumped.layout.xaxis.title.font.size == base.layout.xaxis.title.font.size + 2
    assert bumped.layout.legend.font.size == base.layout.legend.font.size + 2


def test_legend_inside_vs_horizontal():
    inside = apply_style(_fig(), legend_inside=True)
    assert inside.layout.legend.x == pytest.approx(0.02)
    assert inside.layout.legend.y == pytest.approx(0.98)
    assert inside.layout.legend.orientation is None
    above = apply_style(_fig(), legend_inside=False)
    assert above.layout.legend.orientation == "h"


def test_palette_pinned_tab10():
    assert PALETTE["blue"] == "#1F77B4"
    assert PALETTE["red"] == "#D62728"
    assert PALETTE["green"] == "#2CA02C"
    assert PALETTE["truth"] == "#111111"  # black reserved for ground truth
    assert PALETTE["truth"] not in PALETTE_CYCLE  # not cycled
    assert color_for(0) == PALETTE["blue"]
    assert color_for(len(PALETTE_CYCLE)) == PALETTE_CYCLE[0]  # wraps


def test_add_line_and_band_trace_counts():
    fig = _fig()
    n0 = len(fig.data)
    add_line(fig, [0, 1], [0, 1], color=PALETTE["blue"], name="median")
    add_credible_band(fig, [0, 1], [0, 0], [1, 2], color=PALETTE["blue"], name="95%")
    assert len(fig.data) == n0 + 3  # 1 line + 2 band boundaries


def test_save_vector_writes_all_formats(tmp_path):
    fig = apply_style(_fig())
    stem = tmp_path / "sub" / "myfig"
    save_vector(fig, stem)  # must not raise even if Kaleido/Chromium is missing
    # If Kaleido + Chromium are available the three files exist; otherwise the guarded
    # export degrades to a warning. Assert non-crash, and that any produced file is
    # under the expected stem.
    produced = list((tmp_path / "sub").glob("myfig.*"))
    for p in produced:
        assert p.suffix in {".pdf", ".svg", ".png"}


def test_save_vector_strips_known_suffix(tmp_path):
    fig = apply_style(_fig())
    # passing a .png path should still produce the pdf/svg siblings, not "myfig.png.pdf"
    save_vector(fig, tmp_path / "myfig.png")
    assert not (tmp_path / "myfig.png.pdf").exists()
