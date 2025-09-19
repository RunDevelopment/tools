# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy",
#   "cvxpy",
# ]
# ///

"""
# Polynomial approximation

This script finds the best uniform polynomial approximation of a given degree
to a target function over a specified interval.

## Usage

Edit this script to change the target function, interval, polynomial degree,
and points where the approximation must be exact.

Then run the script using: `uv run polynomial_approx.py`

## Configuration

`f(x)`, the interval `[a, b]`, and `degree` define the approximation problem and
are self-explanatory.

`exact` is a list of points (not necessarily in `[a, b]`) where the polynomial
must match the target function exactly. So `p(x) - f(x) = 0` for each `x` in
`exact`. Each point in `exact` will make the max error worse, and more than
`degree` points will cause the solver to fail.

`output_range` is a tuple that optionally constrains the polynomial output range.
This is useful when extrema of the polynomial in the interval are outside the
range of the target function. Use `(None, None)` for no constraints, or set
either or both of the min and max values of `f`.

`num_samples` is the number of sample points in `[a, b]` used to approximate
the "for all x" condition. More samples means a slightly better approximation
but slower solving time.
"""

import numpy as np
import cvxpy as cp

from util.approximation import Approximation, format_polynomial


# Target function
def f(x: np.ndarray | float) -> np.ndarray:
    # ((c + 0.055) / 1.055) ^ 2.4
    return np.power((x + 0.055) / 1.055, 2.4)


a, b = 0.04045, 1  # interval [a, b]
degree: int = 4  # polynomial degree
exact = []  # points where approximation MUST be exact
output_range = (None, None)  # (min, max) for the bounds on the polynomial output
num_samples: int = 400  # number of uniform samples in [a, b]


# DO NOT EDIT BELOW THIS LINE


def solve():
    # Sample points to approximate the "for all x" condition
    xs = np.linspace(a, b, num_samples)
    fxs = f(xs)

    # Decision variables: polynomial coefficients c0 + c1*x + ... + cn*x^n
    coeffs = cp.Variable(degree + 1)
    E = cp.Variable(nonneg=True)

    # Polynomial evaluated at sample points
    powers = np.vstack([xs**k for k in range(degree + 1)])  # shape (deg+1, num_samples)
    pxs = coeffs @ powers

    # Constraints: uniform error bound
    constraints = [pxs - fxs <= E, fxs - pxs <= E]

    # Exact values constraints
    for x in exact:
        constraints.append(
            cp.sum([coeffs[k] * (x**k) for k in range(degree + 1)]) == f(x)
        )

    # Output range constraints
    if output_range[0] is not None:
        constraints.append(pxs >= output_range[0])
    if output_range[1] is not None:
        constraints.append(pxs <= output_range[1])

    # Objective: minimize maximum error
    prob = cp.Problem(cp.Minimize(E), constraints)
    prob.solve()

    if E.value is None or coeffs.value is None:
        print("No solution found.")
        return

    coeffs: np.ndarray = coeffs.value

    Approximation(
        data=None,
        f=f,
        approx=lambda x: sum(coeffs[k] * x**k for k in range(degree + 1)),
        interval=(a, b),
    ).print_error()

    print()
    print("Coefficients:", coeffs)
    print("Polynomial:  p(x) = " + format_polynomial(coeffs))


solve()
