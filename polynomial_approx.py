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

Then run the script using: `uv run fit_polynomial.py`
"""

import numpy as np
import cvxpy as cp


# Target function
def f(x: np.ndarray | float) -> np.ndarray:
    return np.cbrt(x)


a, b = 1.0, 2.0  # interval [a, b]
degree: int = 3  # polynomial degree
exact = [a, b]  # points where approximation MUST be exact

# DO NOT EDIT BELOW THIS LINE


def solve():
    # Sample points to approximate the "for all x" condition
    num_samples: int = 400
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

    # Extra constraints
    for x in exact:
        constraints.append(
            cp.sum([coeffs[k] * (x**k) for k in range(degree + 1)]) == f(x)
        )

    # Objective: minimize maximum error
    prob = cp.Problem(cp.Minimize(E), constraints)
    prob.solve()

    if E.value is None or coeffs.value is None:
        print("No solution found.")
        return

    print("Max error:   ", E.value)
    print("Coefficients:", coeffs.value)
    print("Polynomial:  ", format_polynomial(coeffs.value))


def format_polynomial(coeffs: np.ndarray) -> str:
    s = "p(x) = "
    first = True
    for k, c in enumerate(coeffs):
        if abs(c) < 1e-8:
            continue

        if first:
            s += f"{c:.8f}"
            first = False
        else:
            s += " + " if c >= 0 else " - "
            s += f"{abs(c):.8f}"

        if k > 0:
            s += " x"
            if k > 1:
                s += f"^{k}"
    return s


solve()
