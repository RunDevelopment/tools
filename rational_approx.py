# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy",
#   "scipy",
# ]
# ///

"""
# Rational approximation

This script finds a good rational polynomial approximation of a given degrees
to a target function over a specified interval.

## Usage

Edit this script to change the target function, interval, degrees,
and points where the approximation must be exact.

Then run the script using: `uv run rational_approx.py`

## Configuration

`f(x)`, the interval `[a, b]`, and `degrees` define the approximation problem and
are self-explanatory.

`anchors` is a list of points (in `[a, b]`) where the rational approximation
should be closer to the exact function. This is useful for ensuring good
accuracy at endpoints or other critical points. Set to `[]` for no anchors.

`anchor_strength` controls how much to weight the anchor points relative to
the uniform samples in `[a, b]`. A value of `1` means equal weighting

`num_samples` controls how many uniform samples to use in `[a, b]`.

If `anchor_strength` or `num_samples` or both are `None`, the script will try
to find a good value automatically. `optimize_for` defines what "good" means.
"""

from dataclasses import dataclass
from multiprocessing import Pool
from multiprocessing.pool import Pool as PoolTy
import numpy as np
import scipy.optimize as opt

from util.approximation import Approximation, format_polynomial


# Target function
def f(x):
    return 1.055 * np.power(x, 1 / 2.4) - 0.055


a, b = 0.0031308, 1  # interval [a, b]
degrees = (3, 3)  # degrees of numerator and denominator
anchors = [a, b]  # points where approximation should be close to exact
anchor_strength: float | None = 2  # how much to weight anchor points
num_samples: int | None = None  # number of uniform samples in [a, b]


def optimize_for(c: Approximation) -> float:
    return c.max_error


# DO NOT EDIT BELOW THIS LINE


# General rational function of degree (n, m)
def rational(x, *coeffs):
    n, m = degrees
    a = coeffs[: n + 1]
    b = coeffs[n + 1 :]
    num = sum(a[i] * x**i for i in range(n + 1))
    den = 1 + sum(b[j] * x ** (j + 1) for j in range(m))
    return num / den


def to_approximation(coefficients: np.ndarray) -> Approximation[np.ndarray]:
    return Approximation(
        data=coefficients,
        f=f,
        approx=lambda x: rational(x, *coefficients),
        interval=(a, b),
    )


@dataclass
class SolveArgs:
    num_samples: int
    anchor_strength: float


def solve(args: SolveArgs) -> Approximation[np.ndarray]:
    num_samples = args.num_samples
    anchor_strength = args.anchor_strength

    # Sample points in the interval
    x_data = np.linspace(a, b, num_samples).tolist()

    # Add extra samples around anchor points
    anchor_samples = int(anchor_strength * num_samples)
    for x0 in anchors:
        r = (b - a) / (num_samples * 2)  # small radius around anchors
        xs = np.linspace(max(a, x0 - r), min(b, x0 + r), anchor_samples)
        x_data.extend(xs)

    x_data = np.array(sorted(set(x_data)))  # sort & remove duplicates
    y_data = f(x_data)

    # Initial guess for coefficients
    n, m = degrees
    p0 = np.zeros(n + 1 + m)

    # Fit using nonlinear least squares
    params, _ = opt.curve_fit(rational, x_data, y_data, p0=p0)

    return to_approximation(params)


def solve_and_measure(args: SolveArgs) -> float | None:
    try:
        return optimize_for(solve(args))
    except Exception:
        return None


max_num_samples = 10_000


def find_best_num_samples(
    p: PoolTy, anchor_strength: float
) -> Approximation[np.ndarray]:
    global max_num_samples

    if num_samples is not None:
        return solve(SolveArgs(num_samples, anchor_strength))

    measure_cache = dict()
    max_num_samples = 10_000

    def measure_many(
        inputs: list[int],
    ) -> list[tuple[int, float]]:
        global max_num_samples
        uncached = list(
            {n for n in inputs if n not in measure_cache and n < max_num_samples}
        )
        measured = p.map(
            solve_and_measure, [SolveArgs(n, anchor_strength) for n in uncached]
        )
        for n, c in zip(uncached, measured):
            if c is None:
                max_num_samples = n
                # print(f"cap at {max_num_samples} samples")
                c = float("inf")
            measure_cache[n] = c

        return [
            (n, measure_cache[n]) if n < max_num_samples else (n, float("inf"))
            for n in inputs
        ]

    # Start with some reasonable numbers of samples
    initial = [
        20,
        40,
        60,
        80,
        100,
        140,
        200,
        300,
        420,
        *range(600, 2000 + 1, 200),
    ]
    top_k = 2
    candiates = measure_many(initial)
    search_radius = 200
    while search_radius > 2:
        candiates.sort(key=lambda x: x[1])
        top = candiates[:top_k]
        candiates.clear()

        step = max(2, search_radius // 10 * 2)

        ns = []
        for n, _ in top:
            start = max(8, n - search_radius)
            stop = n + search_radius
            ns.extend(range(start, stop + 1, step))
        candiates = measure_many(ns)

        search_radius = step
        candiates = list(set(candiates))

    candiates.sort(key=lambda x: x[1])
    best = candiates[0]
    # print(f"Best was {best[0]} samples with max error {best[1]:.12f}")

    return solve(SolveArgs(best[0], anchor_strength))


def find_best_anchor_strength(p: PoolTy) -> Approximation[np.ndarray]:
    if anchor_strength is not None or len(anchors) == 0:
        return find_best_num_samples(p, anchor_strength or 0)

    candidates: list[float] = [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 4, 10]
    best = None
    best_strength = 0
    for strength in candidates:
        print(f"Testing anchor strength {strength}    ", end="\r")
        c = find_best_num_samples(p, strength)
        if best is None or optimize_for(c) < optimize_for(best):
            best = c
            best_strength = strength

    print(f"Best anchor strength {best_strength}       ")
    assert best is not None
    return best


def print_solution(a: Approximation[np.ndarray]):
    a.print_error()
    a.print_error_at(anchors)

    n, m = degrees
    print()
    print("Numerator coefficients:", a.data[: n + 1])
    print(
        "Denominator coefficients: [1,",
        ", ".join(f"{c:.8f}" for c in a.data[n + 1 :]),
        "]",
    )
    print(
        f"r(x) = ({format_polynomial(a.data[: n + 1])}) / ({format_polynomial([1.0,*a.data[n + 1 :]])})",
    )


if __name__ == "__main__":
    with Pool(8) as p:
        best = find_best_anchor_strength(p)
        print_solution(best)
