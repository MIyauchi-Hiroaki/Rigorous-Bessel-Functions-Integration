#!/usr/bin/env python3

"""
Run with a Sage-enabled interpreter, e.g.:
    sage --python integrate_bessel_j0_interval.py [besselzeros.bin path]
"""

from __future__ import annotations

import struct
import sys
import time
from pathlib import Path
from typing import List, Tuple

from sage.all import AA, QQ, QQbar, PolynomialRing, RealBallField, ComplexBallField, factorial
from ore_algebra import OreAlgebra

# ============================================================
# Settings
# ============================================================

DEFAULT_ZEROS_PATH = Path("/home/miyauchi/project/data/besselzeros.bin")

BALL_PRECISION_BITS = 300          # RealBallField / ComplexBallField precision
ORE_ALGEBRA_EPS = 1e-25            # target accuracy for numerical_solution
ZERO_FINDER_BALL_PRECISION_BITS = 300
QUADRATURE_SUBINTERVALS = 1_000_000  # fallback quadrature for integral [6]
# QUADRATURE_SUBINTERVALS = 32

DOUBLE_PRECISION_BITS = 53         # IEEE double mantissa width, for integral [5]
DOUBLE_EPS = 2.0 ** -52             # matches the double precision used elsewhere

_RECORD_FORMAT = "<dd"  # kv::interval<double>: { double inf; double sup; }
_RECORD_SIZE = struct.calcsize(_RECORD_FORMAT)

Zero = Tuple[QQ, QQ]  # (lo, hi) rigorous enclosure


# ============================================================
# besselzeros.bin loading
# ============================================================

def read_all_zeros(path: Path) -> List[Zero]:
    """Reads every kv::interval<double> record as an exact rational pair."""
    data = path.read_bytes()
    if len(data) < _RECORD_SIZE or len(data) % _RECORD_SIZE != 0:
        raise ValueError(f"{path}: size is not a positive multiple of {_RECORD_SIZE} bytes")

    count = len(data) // _RECORD_SIZE
    zeros = []
    for i in range(count):
        lo, hi = struct.unpack_from(_RECORD_FORMAT, data, i * _RECORD_SIZE)
        zeros.append((QQ(lo), QQ(hi)))
    return zeros


# ============================================================
# Rigorous zero-finder for J_n, n not present in besselzeros.bin
# ============================================================

def find_first_positive_bessel_zero(n: int, ball_prec: int) -> Zero:
    """Isolates nu_{n,1} by sign-change bracketing followed by bisection on Arb balls."""
    complex_ball_field = ComplexBallField(ball_prec)

    def sign_at(point):
        value = complex_ball_field(point).bessel_J(n).real()
        if value.lower() > 0:
            return 1
        if value.upper() < 0:
            return -1
        raise RuntimeError(f"ambiguous sign for J_{n} at {point}; increase ball_prec")

    step = QQ(1) / 4
    x = QQ(1) / 10 if n == 0 else QQ(n) / 10
    sign_prev = sign_at(x)
    while True:
        x_next = x + step
        sign_next = sign_at(x_next)
        if sign_next != sign_prev:
            lo, hi = x, x_next
            break
        x, sign_prev = x_next, sign_next

    # Stop once the bracket is narrow enough that ball_prec-bit balls can
    # still resolve the sign at the midpoint.
    target_width = QQ(2) ** (-(ball_prec - 20))
    sign_lo = sign_at(lo)
    while hi - lo > target_width:
        mid = (lo + hi) / 2
        if sign_at(mid) == sign_lo:
            lo = mid
        else:
            hi = mid

    return lo, hi


# ============================================================
# D-finite (ore_algebra) machinery for r * prod_i J_{n_i}(c_i r)^{m_i}
# ============================================================

def bessel_order2_operator(n: int, c):
    """J_n(c r) satisfies r^2 y'' + r y' + (c^2 r^2 - n^2) y = 0."""
    R = PolynomialRing(QQ, 'x')
    x = R.gen()
    Dx = OreAlgebra(R, 'Dx').gen()
    return x ** 2 * Dx ** 2 + x * Dx + (c ** 2 * x ** 2 - QQ(n) ** 2)


def times_x_operator(op):
    """Given an operator annihilating y(r), returns one annihilating r*y(r)."""
    base_ring = op.base_ring().fraction_field()
    order = max(op.order(), 1)
    poly_ring = PolynomialRing(base_ring, [f'y{i}' for i in range(order)])
    y0 = poly_ring.gens()[0]
    return op.annihilator_of_polynomial(base_ring(op.parent().base_ring().gen()) * y0)


def build_product_operator(factor_specs):
    ops = [
        bessel_order2_operator(n, c).symmetric_power(m) if m > 1 else bessel_order2_operator(n, c)
        for n, c, m in factor_specs
    ]
    combined = ops[0]
    for op in ops[1:]:
        combined = combined.symmetric_product(op)
    return times_x_operator(combined)


def expected_exponent_and_leading_coefficient(factor_specs):
    exponent = 2 + sum(n * m for n, c, m in factor_specs)
    coefficient = QQ(1)
    for n, c, m in factor_specs:
        coefficient *= (c / 2) ** (n * m) / (factorial(n) ** m)
    return exponent, coefficient / exponent


def select_analytic_branch(basis, expected_exponent):
    matches = []
    for index, formal_sum in enumerate(basis):
        terms = list(formal_sum)
        if all(term.k == 0 for _, term in terms):
            powers = [term.expo + term.shift for _, term in terms]
            if min(powers) == expected_exponent:
                leading = next(c for c, t in terms if t.expo + t.shift == expected_exponent)
                matches.append((index, leading))

    if len(matches) != 1:
        raise RuntimeError(f"expected one log-free branch with exponent {expected_exponent}, found {matches}")
    return matches[0]


def find_path_vertices(op):
    leading_coefficient = op.leading_coefficient()
    numerator = getattr(leading_coefficient, "numerator", lambda: leading_coefficient)()
    inside = sorted(root for root in numerator.roots(AA, multiplicities=False) if 0 < root < 1)
    return [QQ(0)] + [QQbar(root) for root in inside] + [QQ(1)]


def integrate_bessel_product(factor_specs, eps: float, ball_precision_bits: int = BALL_PRECISION_BITS):
    t0 = time.perf_counter()

    midpoint_specs = [(n, (lo + hi) / 2, m) for n, lo, hi, m in factor_specs]
    op = build_product_operator(midpoint_specs).annihilator_of_integral()
    basis = op.local_basis_expansions(0)
    exponent, coeff = expected_exponent_and_leading_coefficient(midpoint_specs)
    index, leading = select_analytic_branch(basis, exponent)

    ini = [QQ(0)] * len(basis)
    ini[index] = coeff / leading
    path = find_path_vertices(op)

    raw = op.numerical_solution(ini, path, eps=eps)
    if hasattr(raw, "imag"):
        if not raw.imag().contains_zero():
            raise ArithmeticError("unexpected non-zero imaginary part")
        raw = raw.real()

    correction = sum((QQ(m) / 3) * (hi - lo) for _, lo, hi, m in factor_specs)
    ball_field = RealBallField(ball_precision_bits)
    result = ball_field(raw) + ball_field(0).add_error(ball_field(correction))

    return result, time.perf_counter() - t0


def integrate_bessel_product_quadrature(factor_specs, num_subintervals: int, ball_prec: int):
    t0 = time.perf_counter()

    real_ball_field = RealBallField(ball_prec)
    complex_ball_field = ComplexBallField(ball_prec)
    nu_balls = [(n, real_ball_field(lo).union(real_ball_field(hi)), m) for n, lo, hi, m in factor_specs]

    n_sub = real_ball_field(num_subintervals)
    piece_width = real_ball_field(1) / n_sub
    total = real_ball_field(0)

    for i in range(num_subintervals):
        a = real_ball_field(i) / n_sub
        b = real_ball_field(i + 1) / n_sub
        r_range = a.union(b)

        integrand = r_range
        for n, nu_ball, m in nu_balls:
            factor_value = complex_ball_field(nu_ball * r_range).bessel_J(n).real()
            for _ in range(m):
                integrand = integrand * factor_value
        total += integrand * piece_width

    return total, time.perf_counter() - t0

def _jet_mul(j1, j2):
    a0, a1, a2 = j1
    b0, b1, b2 = j2
    return (a0 * b0, a0 * b1 + a1 * b0, a0 * b2 + 2 * a1 * b1 + a2 * b0)


def _bessel_factor_jet(n: int, c, r, complex_ball_field):
    x = c * r
    Jn = complex_ball_field(x).bessel_J(n)
    Jn_minus = complex_ball_field(x).bessel_J(n - 1) if n >= 1 else -complex_ball_field(x).bessel_J(1)
    Jn_plus = complex_ball_field(x).bessel_J(n + 1)
    Jn_prime = (Jn_minus - Jn_plus) / 2

    f = Jn
    fp = c * Jn_prime
    fpp = c * c * (-(Jn_prime / x) - (1 - (n * n) / (x * x)) * Jn)
    return (f, fp, fpp)


def integrate_bessel_product_quadrature_order2(factor_specs, num_subintervals: int, ball_prec: int):
    t0 = time.perf_counter()

    real_ball_field = RealBallField(ball_prec)
    complex_ball_field = ComplexBallField(ball_prec)
    nu_balls = [(n, real_ball_field(lo).union(real_ball_field(hi)), m) for n, lo, hi, m in factor_specs]

    h = QQ(1) / num_subintervals
    total = real_ball_field(0).add_error(real_ball_field(h * h / 2))

    for i in range(1, num_subintervals):
        a = QQ(i) / num_subintervals
        b = QQ(i + 1) / num_subintervals
        mid = (a + b) / 2
        r_mid = real_ball_field(mid)
        r_range = real_ball_field(a).union(real_ball_field(b))

        product_jet_mid = (complex_ball_field(1), complex_ball_field(0), complex_ball_field(0))
        for n, nu_ball, m in nu_balls:
            factor_jet = _bessel_factor_jet(n, nu_ball, r_mid, complex_ball_field)
            for _ in range(m):
                product_jet_mid = _jet_mul(product_jet_mid, factor_jet)
        g_mid = mid * product_jet_mid[0]

        product_jet_range = (complex_ball_field(1), complex_ball_field(0), complex_ball_field(0))
        for n, nu_ball, m in nu_balls:
            factor_jet = _bessel_factor_jet(n, nu_ball, r_range, complex_ball_field)
            for _ in range(m):
                product_jet_range = _jet_mul(product_jet_range, factor_jet)
        # g = r * q  =>  g'' = 2*q' + r*q''
        g_second_bound = (2 * product_jet_range[1] + r_range * product_jet_range[2]).abs().upper()

        piece = real_ball_field(g_mid.real()) * h
        piece = piece.add_error(real_ball_field(g_second_bound) * h ** 3 / 24)
        total += piece

    return total, time.perf_counter() - t0


# ============================================================
# Main program
# ============================================================

def main() -> int:
    zeros_path = Path(sys.argv[1]) if len(sys.argv) >= 2 else DEFAULT_ZEROS_PATH
    if not zeros_path.is_file():
        print(f"Can't open {zeros_path} file", file=sys.stderr)
        return 1

    zeros = read_all_zeros(zeros_path)
    nu01, nu02, nu03 = zeros[0], zeros[1], zeros[2]

    zero_finding_start = time.perf_counter()
    computed = {n: find_first_positive_bessel_zero(n, ZERO_FINDER_BALL_PRECISION_BITS) for n in (1, 2, 3, 8, 9, 10)}
    zero_finding_time = time.perf_counter() - zero_finding_start
    nu11, nu21, nu31, nu81, nu91, nu101 = computed[1], computed[2], computed[3], computed[8], computed[9], computed[10]

    def fmt(zero: Zero) -> str:
        lo, hi = zero
        return f"[{lo}, {hi}]"

    print(f"nu_{{0,1}} = {fmt(nu01)}")
    print(f"nu_{{0,2}} = {fmt(nu02)}")
    print(f"nu_{{0,3}} = {fmt(nu03)}")
    print(f"nu_{{1,1}} = {fmt(nu11)}")
    print(f"nu_{{2,1}} = {fmt(nu21)}")
    print(f"nu_{{3,1}} = {fmt(nu31)}")
    print(f"nu_{{8,1}} = {fmt(nu81)}")
    print(f"nu_{{9,1}} = {fmt(nu91)}")
    print(f"nu_{{10,1}} = {fmt(nu101)}")
    print(f"zero-finding time = {zero_finding_time:.6f} [s]")
    print(f"ore_algebra params: eps={ORE_ALGEBRA_EPS}")

    def run(index: int, label: str, factor_specs, use_quadrature: bool = False,
            use_quadrature_order2: bool = False,
            eps: float = ORE_ALGEBRA_EPS, ball_precision_bits: int = BALL_PRECISION_BITS):
        if use_quadrature_order2:
            result, elapsed = integrate_bessel_product_quadrature_order2(
                factor_specs, QUADRATURE_SUBINTERVALS, ball_precision_bits
            )
        elif use_quadrature:
            result, elapsed = integrate_bessel_product_quadrature(
                factor_specs, QUADRATURE_SUBINTERVALS, ball_precision_bits
            )
        else:
            result, elapsed = integrate_bessel_product(factor_specs, eps, ball_precision_bits)
        print(f"[{index}] {label} = {result}")
        print(f"[{index}] time = {elapsed:.6f} [s]")

    run(1, "Integral of J0(nu_{0,1} r) * r on [0,1]", [(0, *nu01, 1)])

    run(2, "Integral of (J0(nu_{0,1} r))^3 * r on [0,1]", [(0, *nu01, 3)])

    run(3, "Integral of (J0(nu_{0,1} r))^10 * r on [0,1]", [(0, *nu01, 10)])

    run(
        4,
        "Integral of J0(nu_{0,1} r) * J1(nu_{1,1} r) * J2(nu_{2,1} r) * r on [0,1]",
        [(0, *nu01, 1), (1, *nu11, 1), (2, *nu21, 1)],
    )

    run(
        5,
        "Integral of J8(nu_{8,1} r) * J9(nu_{9,1} r) * J10(nu_{10,1} r) * r on [0,1]",
        [(8, *nu81, 1), (9, *nu91, 1), (10, *nu101, 1)],
        eps=DOUBLE_EPS,
        ball_precision_bits=DOUBLE_PRECISION_BITS,
    )

    run(
        6,
        "Integral of J0(nu_{0,1} r) * J1(nu_{1,1} r) * J2(nu_{2,1} r) * J3(nu_{3,1} r) * r on [0,1]",
        [(0, *nu01, 1), (1, *nu11, 1), (2, *nu21, 1), (3, *nu31, 1)],
        use_quadrature_order2=True,
    )

    run(
        7,
        "Integral of J1(nu_{0,1} r) * J1(nu_{0,2} r) * r on [0,1]",
        [(1, *nu01, 1), (1, *nu02, 1)],
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
