"""Intensity-gated analog correction: y = y0 + g(y0) * (r - y0).

y0 is the direct estimate and r the analog-refined estimate. g is piecewise linear in y0 with fixed knots, each knot
value constrained to [0, 1], fitted by least squares on blend storms only.
"""
import numpy as np
from scipy.optimize import lsq_linear

KNOTS = np.array([25.0, 45.0, 65.0, 85.0, 105.0, 125.0])


def basis(y0, knots=KNOTS):
    """Hat-function basis (N, len(knots)) for linear interpolation between knot values, constant beyond the ends."""
    x = np.clip(y0, knots[0], knots[-1])
    B = np.zeros((len(x), len(knots)))
    j = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(knots) - 2)
    t = (x - knots[j]) / (knots[j + 1] - knots[j])
    B[np.arange(len(x)), j] = 1 - t
    B[np.arange(len(x)), j + 1] = t
    return B


def fit(y0, r, y, knots=KNOTS):
    """Knot values g_k in [0, 1] minimising sum (y0 + g(y0) (r - y0) - y)^2."""
    A = basis(y0, knots) * (r - y0)[:, None]
    return lsq_linear(A, y - y0, bounds=(0.0, 1.0)).x


def apply(g, y0, r, knots=KNOTS):
    return y0 + (basis(y0, knots) @ g) * (r - y0)
