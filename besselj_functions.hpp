#ifndef BESSELJ_FUNCTIONS_HPP
#define BESSELJ_FUNCTIONS_HPP

#include <algorithm>
#include <cmath>
#include <iostream>
#include <type_traits>
#include <vector>

#include <kv/interval.hpp>
#include <kv/psa.hpp>

#include <mpfr.h>
#include <flint/flint.h>
#include <flint/arb.h>
#include <flint/arb_hypgeom.h>

namespace numerical_verify {

using itv = kv::interval<double>;

inline double itv_lower(const itv& x) { return x.lower(); }
inline double itv_upper(const itv& x) { return x.upper(); }

// B is the base type of kv::interval<B> (double for all existing callers;
// kv::mpfr<N> for multi-precision callers). Everything below is templated on
// B and deduced from the argument types, so existing call sites (which only
// ever pass kv::interval<double>) are unaffected and need no changes.

template <class B>
inline void kv_interval_to_arb(arb_t out, const kv::interval<B>& input, slong prec) {
    mpfr_t a, b;

    if constexpr (std::is_same<B, double>::value) {
        // Original path: a plain double only needs a 53-bit intermediate.
        mpfr_init2(a, 53);
        mpfr_init2(b, 53);
        mpfr_set_d(a, input.lower(), MPFR_RNDD);
        mpfr_set_d(b, input.upper(), MPFR_RNDU);
    } else {
        // B (e.g. kv::mpfr<N>) already carries its own mpfr_t at full
        // precision; copy it directly instead of routing through double,
        // which would silently throw away all but ~53 bits.
        mpfr_init2(a, mpfr_get_prec(input.lower().a));
        mpfr_init2(b, mpfr_get_prec(input.upper().a));
        mpfr_set(a, input.lower().a, MPFR_RNDD);
        mpfr_set(b, input.upper().a, MPFR_RNDU);
    }

    arb_set_interval_mpfr(out, a, b, prec);

    mpfr_clear(a);
    mpfr_clear(b);
}

template <class B>
inline kv::interval<B> arb_to_kv_interval(const arb_t input, slong prec) {
    mpfr_t tmp_lower, tmp_upper;
    mpfr_init2(tmp_lower, (mpfr_prec_t)prec);
    mpfr_init2(tmp_upper, (mpfr_prec_t)prec);

    arb_get_interval_mpfr(tmp_lower, tmp_upper, input);

    if constexpr (std::is_same<B, double>::value) {
        const double lower = mpfr_get_d(tmp_lower, MPFR_RNDD);
        const double upper = mpfr_get_d(tmp_upper, MPFR_RNDU);
        mpfr_clear(tmp_lower);
        mpfr_clear(tmp_upper);
        return kv::interval<B>(lower, upper);
    } else {
        B lower, upper;
        mpfr_set(lower.a, tmp_lower, MPFR_RNDD);
        mpfr_set(upper.a, tmp_upper, MPFR_RNDU);
        mpfr_clear(tmp_lower);
        mpfr_clear(tmp_upper);
        return kv::interval<B>(lower, upper);
    }
}

template <class B>
inline kv::interval<B> besselj_arb(int n, const kv::interval<B>& x, slong prec = 256) {
    arb_t nu, ball, bessel_result_ball;

    arb_init(nu);
    arb_init(ball);
    arb_init(bessel_result_ball);

    arb_set_si(nu, n);
    kv_interval_to_arb(ball, x, prec);
    arb_hypgeom_bessel_j(bessel_result_ball, nu, ball, prec);

    const kv::interval<B> bessel_result_itv = arb_to_kv_interval<B>(bessel_result_ball, prec);

    arb_clear(nu);
    arb_clear(ball);
    arb_clear(bessel_result_ball);

    return bessel_result_itv;
}

template <class B>
inline void besselj_arb_table(std::vector<kv::interval<B>>& out, int n_min, int n_max,
                               const kv::interval<B>& x, slong prec = 256) {
    out.clear();
    if (n_max < n_min) return;

    out.resize((size_t)(n_max - n_min + 1));

    arb_t nu, z, y;
    arb_init(nu);
    arb_init(z);
    arb_init(y);

    kv_interval_to_arb(z, x, prec);

    for (int n = n_min; n <= n_max; ++n) {
        arb_set_si(nu, n);
        arb_hypgeom_bessel_j(y, nu, z, prec);
        out[(size_t)(n - n_min)] = arb_to_kv_interval<B>(y, prec);
    }

    arb_clear(nu);
    arb_clear(z);
    arb_clear(y);
}

template <class B>
inline kv::interval<B> besselj(int n, kv::interval<B> x, slong prec = 256) {
    return besselj_arb(n, x, prec);
}

namespace detail {

template <class B>
inline kv::interval<B> binom(int n, int k) {
    if (k < 0 || k > n) return kv::interval<B>(0.);
    k = std::min(k, n - k);
    kv::interval<B> result = kv::interval<B>(1.);
    for (int i = 1; i <= k; ++i) {
        result *= (kv::interval<B>)(n - k + i) / (kv::interval<B>)(i);
    }
    return result;
}

}  // namespace detail

template <class B>
inline kv::interval<B> besselj_dv_from_table(int n, int k, const std::vector<kv::interval<B>>& J, int n_min) {
    kv::interval<B> sum = kv::interval<B>(0.);
    for (int r = 0; r <= k; ++r) {
        const int m = n - k + 2 * r;
        const int idx = m - n_min;
        if (idx < 0 || idx >= (int)J.size()) {
            continue;
        }
        const double sgn = (r % 2 == 0) ? 1.0 : -1.0;
        sum += sgn * detail::binom<B>(k, r) * J[(size_t)idx];
    }

    return std::ldexp(1.0, -k) * sum;
}

template <class B>
inline kv::psa<kv::interval<B>> besselj_power_series(int n, kv::psa<kv::interval<B>> x, slong prec = 256) {
    kv::interval<B> a, besselj_D;
    kv::psa<kv::interval<B>> h, hn, r;

    kv::interval<B> range;
    if (kv::psa<kv::interval<B>>::mode() == 2) {
        range = evalrange(x);
    } else {
        range = kv::interval<B>(0.);
    }

    const int k_max = (int)x.v.size() - 1;
    const int n_min = n - k_max;
    const int n_max = n + k_max;

    a = x.v(0);
    h = x;
    h.v(0) = 0.;

    std::vector<kv::interval<B>> J_a;
    besselj_arb_table(J_a, n_min, n_max, a, prec);

    std::vector<kv::interval<B>> J_range;
    const bool use_range = (kv::psa<kv::interval<B>>::mode() == 2);
    if (use_range) {
        besselj_arb_table(J_range, n_min, n_max, range, prec);
    }

    r = J_a[(size_t)(n - n_min)];

    // hn accumulates h^k/k! directly, one factor of h and one division by k
    // per step, instead of computing h^k and 1/k! separately and multiplying
    // them at the end. h's coefficient is the Bessel-argument scale factor
    // (can be a large zero, e.g. ~300), so h^k alone can overflow double for
    // high k even though h^k/k! itself stays small; scaling down at every
    // step keeps the running value near its true (bounded) magnitude.
    hn = 1.;
    for (int k = 1; k < (int)x.v.size(); ++k) {
        hn = (hn * h) * (1.0 / (double)k);

        if (use_range && k == k_max) {
            besselj_D = besselj_dv_from_table(n, k, J_range, n_min);
        } else {
            besselj_D = besselj_dv_from_table(n, k, J_a, n_min);
        }

        r += besselj_D * hn;
    }

    return r;
}

}  // namespace numerical_verify

#endif
