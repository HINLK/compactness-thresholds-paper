"""Independent high-precision check of the compactness response for Q(x)=1-c*x.

Dependency: mpmath. Run: python3 verify_series.py
The full threshold is found from the Taylor solution of the lapse equation.
Numerical integration of the response kernel is a separate check of its slope.
"""
import mpmath as mp


def isotropic_surface_lapse(kappa):
    if mp.isinf(kappa):
        return mp.mpf(1) / 3
    return (1 + kappa) / (1 + 3 * kappa)


def critical_u(kappa, c, eps, order):
    def residual(u):
        surface = mp.sqrt(1 - u)
        # w(z) = sum_n a[n]*(z-surface)^n. The first two
        # coefficients are fixed by Schwarzschild matching at the surface.
        coefficients = [surface, -mp.mpf('0.5')]
        for n in range(order - 1):
            effective = (1 - c) * coefficients[n]
            if n >= 1:
                effective += 2 * c * surface * coefficients[n - 1] / u
            if n >= 2:
                effective += c * coefficients[n - 2] / u
            coefficients.append(eps * effective / (u**2 * (n + 1) * (n + 2)))
        distance = 1 - surface
        lapse = mp.polyval(coefficients[::-1], distance)
        if mp.isinf(kappa):
            return lapse
        derivative_coefficients = [n * coefficients[n] for n in range(order, 0, -1)]
        derivative = mp.polyval(derivative_coefficients, distance)
        return (1 + 3 * kappa) * lapse + 2 * derivative

    isotropic_u = 1 - isotropic_surface_lapse(kappa)**2
    return mp.findroot(residual, (isotropic_u, isotropic_u + mp.mpf('0.0001')),
                       tol=mp.mpf('1e-65'))


def centered_slope(kappa, c, step, order):
    upper = critical_u(kappa, c, step, order)
    lower = critical_u(kappa, c, -step, order)
    return (upper - lower) / (2 * step)


def kernel_slope(kappa, c):
    surface = isotropic_surface_lapse(kappa)
    u = 1 - surface**2
    def integrand(z):
        x = (1 - z**2) / u
        return (3 * surface - z)**2 * (1 - c * x)
    return 2 * surface * mp.quad(integrand, [surface, 1]) / (3 * u**2)


def normalized_kernel_checks(kappa):
    surface = isotropic_surface_lapse(kappa)
    u = 1 - surface**2
    def density(x):
        z = mp.sqrt(1 - u * x)
        return (3 * surface - z)**2 / z
    norm = mp.quad(density, [0, 1])
    cumulative = mp.quad(density, [0, mp.mpf('0.5')]) / norm
    return norm, density(0) / norm, density(1) / norm, cumulative


def main():
    mp.mp.dps = 70
    step = mp.mpf('1e-10')
    worst = mp.mpf(0)
    print('kappa  c       Richardson slope          absolute kernel error')
    for kappa in map(mp.mpf, ['1', '2', '1000', 'inf']):
        for label, c in [('0', 0), ('1', 1), ('4/3', mp.mpf(4) / 3)]:
            coarse = centered_slope(kappa, c, step, 60)
            fine = centered_slope(kappa, c, step / 2, 60)
            truncated = centered_slope(kappa, c, step, 45)
            assert abs(truncated - coarse) < mp.mpf('1e-55')
            extrapolated = (4 * fine - coarse) / 3
            error = abs(extrapolated - kernel_slope(kappa, c))
            worst = max(worst, error)
            print(f'{mp.nstr(kappa, 5):6s} {label:6s} {mp.nstr(extrapolated, 19):25s} '
                  f'{mp.nstr(error, 3)}')
    print('Maximum absolute kernel error:', mp.nstr(worst, 4))
    assert worst < mp.mpf('2e-42')
    print('kappa    normalization    k(0)    k(1)    F(1/2)')
    for kappa in [mp.mpf(1), mp.inf]:
        values = normalized_kernel_checks(kappa)
        print(mp.nstr(kappa, 5), *(mp.nstr(value, 15) for value in values))


if __name__ == '__main__':
    main()
