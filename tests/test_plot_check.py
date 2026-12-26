import sys

import numpy as np
import pytest
import sympy as sp

from rejection_sampler import plot_check


def test_missing_matplotlib(monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match=r"rejection-sampler\[plot\]"):
        plot_check(lambda x: 1, (0, 1), lambda x: 1, (0, 1), 1)


def test_plot_check_shades_scaled_proposal():
    plt = pytest.importorskip("matplotlib.pyplot")
    x = sp.Symbol("x", real=True)
    ax = plot_check(6 * x * (1 - x), (0, 1), sp.Integer(1), (0, 1), 1.5)
    try:
        target, envelope = ax.lines
        grid = target.get_xdata()
        assert ax.get_xlim() == (0, 1)
        np.testing.assert_allclose(target.get_ydata(), 6 * grid * (1 - grid))
        np.testing.assert_allclose(envelope.get_ydata(), 1.5)
        assert len(ax.collections) == 1
    finally:
        plt.close(ax.figure)


def test_plot_check_finite_window():
    plt = pytest.importorskip("matplotlib.pyplot")

    def target(x):
        assert x >= 0
        return np.exp(-x)

    args = (target, (0, np.inf), lambda x: np.exp(-abs(x)) / 2, (-np.inf, np.inf), 2)
    with pytest.raises(ValueError, match="xlim"):
        plot_check(*args)
    ax = plot_check(*args, xlim=(-1, 3))
    try:
        assert ax.get_xlim() == (-1, 3)
        grid = ax.lines[0].get_xdata()
        expected = np.where(grid >= 0, np.exp(-grid), 0)
        np.testing.assert_allclose(ax.lines[0].get_ydata(), expected)
        np.testing.assert_allclose(ax.lines[1].get_ydata(), np.exp(-abs(grid)))
    finally:
        plt.close(ax.figure)
