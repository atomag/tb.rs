from sympy import symbols, integrate

"""Compute π from its calculus integral definition."""

def calculate_pi_from_integral():
    x = symbols("x")
    return integrate(4 / (1 + x**2), (x, 0, 1))


if __name__ == "__main__":
    pi_exact = calculate_pi_from_integral()
    print(pi_exact)
    print(pi_exact.evalf(20))