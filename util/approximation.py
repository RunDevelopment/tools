from typing import Generic, Iterable, TypeVar, Callable
import numpy as np

T = TypeVar("T")


class Approximation(Generic[T]):
    def __init__(
        self, *, data: T, f: Callable, approx: Callable, interval: tuple[float, float]
    ):
        self.data = data
        self.f = f
        self.approx = approx
        self.interval = interval

        test_data = np.linspace(interval[0], interval[1], 10_000)
        self.error = self.approx(test_data) - self.f(test_data)
        self.max_error: float = np.max(np.abs(self.error))
        self.avg_error: float = np.mean(np.abs(self.error))
        self.bias: float = np.mean(self.error)

    def error_at(self, x: float) -> float:
        return self.approx(x) - self.f(x)

    def print_error(self):
        def sign_of(x):
            return "+" if x >= 0 else "-"

        print("Error:")
        print(f"    max:     {self.max_error:.12f}")
        print(f"    avg:     {self.avg_error:.12f}")
        print(f"    bias:   {sign_of(self.bias)}{abs(self.bias):.12f}")

    def print_error_at(self, points: list[float]):
        if len(points) == 0:
            return

        def sign_of(x):
            return "+" if x >= 0 else "-"

        print("Error at:")
        for x in points:
            x_error = self.error_at(x)
            print(f"    {x:.4f}: {sign_of(x_error)}{abs(x_error):.12f}")


def format_polynomial(coefficients: Iterable[float]) -> str:
    s = ""
    first = True
    for k, c in enumerate(coefficients):
        if abs(c) < 1e-8:
            continue

        if first:
            s += f"{c:.8}"
            first = False
        else:
            s += " + " if c >= 0 else " - "
            s += f"{abs(c):.8}"

        if k > 0:
            s += " x"
            if k > 1:
                s += f"^{k}"
    return s
