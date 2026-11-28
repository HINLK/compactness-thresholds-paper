"""Reproduce the two first-order compactness shifts with the anisotropic TOV equation.

Run with Python 3 (standard library): python3 verify_response.py
Use x=(r/R)^2, u=2M/R, V=rho/(rho+p_r) and 8*pi*R^2*Delta=eps*x*q.
Then V(1)=1, the pressure pole has V(0)=0, and p_c=rho has V(0)=1/2.
The variable V stays regular through the first pressure pole.
"""

from fractions import Fraction
from math import sqrt


def integrate(u, eps, profile, steps, record=False):
    """Integrate the dimensionless TOV equation from the surface to the centre."""
    def rhs(x, v):
        gravity = u * (3 - 2 * v) / (4 * (1 - u * x))
        anisotropy = eps * profile(x) * v * v / (3 * u)
        return gravity - anisotropy

    v = 1.0
    h = -1.0 / steps
    samples = [(1.0, v)] if record else []
    for j in range(steps):
        x = (steps - j) / steps
        k1 = rhs(x, v)
        k2 = rhs(x + h / 2, v + h * k1 / 2)
        k3 = rhs(x + h / 2, v + h * k2 / 2)
        k4 = rhs(x + h, v + h * k3)
        v += (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        if record:
            samples.append(((steps - j - 1) / steps, v))
    return v, samples


def critical_u(eps, profile, steps, central_v):
    def residual(u):
        return integrate(u, eps, profile, steps)[0] - central_v

    lo, hi = (0.85, 0.92) if central_v == 0 else (0.71, 0.79)
    assert residual(lo) > 0 > residual(hi), "Threshold outside bracket"
    for _ in range(45):
        mid = (lo + hi) / 2
        if residual(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def check_dec(u, eps, profile, steps):
    """Check both principal pressures at and on either side of the DEC root."""
    for offset in (-1e-5, 0.0, 1e-5):
        trial = u + offset
        _, samples = integrate(trial, eps, profile, steps, record=True)
        largest = -1.0
        for x, v in samples:
            assert v > 0.0
            radial = 1 / v - 1
            tangential = radial + eps * x * profile(x) / (3 * trial)
            pressure = max(abs(radial), abs(tangential))
            if pressure > largest:
                largest, at_x = pressure, x
        assert at_x == 0.0, (trial, sqrt(at_x))
        if offset < 0:
            assert largest < 1
        elif offset > 0:
            assert largest > 1
        else:
            assert abs(largest - 1) < 1e-11


def main():
    cases = [
        ("1", lambda x: 1.0, Fraction(1, 36), Fraction(14, 81)),
        ("1-xi^2", lambda x: 1 - x, Fraction(7, 1440), Fraction(71, 1215)),
        ("1-4x/3", lambda x: 1 - 4 * x / 3, Fraction(-1, 360), Fraction(74, 3645)),
    ]
    print("q       root  steps      eps    backward      forward       centred     abs.error")
    for name, profile, pole_slope, dec_slope in cases:
        for label, target_v, slope in [("pole", 0.0, pole_slope), ("DEC", 0.5, dec_slope)]:
            for steps, eps in [(128, 0.004), (256, 0.002), (512, 0.001)]:
                baseline = critical_u(0.0, profile, steps, target_v)
                exact_baseline = 8 / 9 if label == "pole" else 3 / 4
                assert abs(baseline - exact_baseline) < 5e-8
                lower = critical_u(-eps, profile, steps, target_v)
                upper = critical_u(eps, profile, steps, target_v)
                backward = (baseline - lower) / eps
                forward = (upper - baseline) / eps
                centred = (upper - lower) / (2 * eps)
                error = abs(centred - float(slope))
                print(f"{name:7s} {label:4s} {steps:6d} {eps:8.4f} {backward:12.9f} "
                      f"{forward:12.9f} {centred:13.9f} {error:13.2e}")
                if label == "DEC":
                    check_dec(lower, -eps, profile, steps)
                    check_dec(upper, eps, profile, steps)
                if steps == 512:
                    assert error < 1e-7
    print("Both signs and both principal pressures passed all near-threshold DEC checks.")


if __name__ == "__main__":
    main()
