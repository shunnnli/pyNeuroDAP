"""Regression checks for the EP→LHb plotting conventions."""
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ep_lhb"))
import scatter_style as style


def test_line_and_standard_error():
    grid, line, se = style.mean_fit([-1, 0, 1, np.nan], [1, 1, 4, 50], np.array([-1, 0, 1]))
    np.testing.assert_allclose(line, [.5, 2, 3.5])
    np.testing.assert_allclose(se**2, [1.25, .5, 1.25])
    assert style.mean_fit([1, 1, 1], [0, 1, 2]) is None
    assert style.mean_fit([0, 1], [1, 1]) is None


def test_panel_colors():
    a, b, c = Figure().subplots(1, 3)
    before = a.get_facecolor()
    style.highlight(a, .05)
    style.highlight(b, .02, .08)
    style.highlight(c, .002, .01)
    assert a.get_facecolor() == before
    assert b.get_facecolor() == to_rgba(style.NOMINAL)
    assert c.get_facecolor() == to_rgba(style.ADJUSTED)


def test_grouped_lines_give_each_unit_equal_weight():
    import pandas as pd
    ax = Figure().subplots()
    frame = pd.DataFrame(dict(unit=[0]*3+[1]*6, x=[0, 1, 2]+[0, 1, 2]*2, y=[0]*3+[2]*6))
    style.grouped_trend(ax, frame, 'x', 'y', 'unit')
    np.testing.assert_allclose(ax.lines[0].get_ydata(), 1.)
    bounds = ax.collections[0].get_paths()[0].vertices[:, 1]
    np.testing.assert_allclose([bounds.min(), bounds.max()], [0, 2])
