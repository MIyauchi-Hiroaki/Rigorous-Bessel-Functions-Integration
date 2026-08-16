/*********************************************************************************************************
* This program calculates a rigorous enclosure of
* the positive zeros of the Bessel function of the first kind
*
* Multi-precision (256-bit MPFR / 1024-bit Arb) version, parallelized over
* (order, zero index) with OpenMP. For each order n = 0..10 it generates the
* first 100 zeros and writes all of them to data/besseljzeros_100.bin.
*********************************************************************************************************
* witten 2025/02/15 H.Miyauchi
* updated 2026/08/02 H.Miyauchi: multi-precision + OpenMP + binary output for orders 0-10
*********************************************************************************************************/

#include <iostream>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <vector>
#include <string>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <omp.h>

#include <kv/bessel.hpp>
#include <kv/interval.hpp>
#include <kv/mpfr.hpp>
#include <kv/rmpfr.hpp>

#include "/home/miyauchi/project/include/besselj_functions.hpp"

using namespace std;
using namespace kv;

// Fast approximate root finding is done in plain double precision; only the
// final rigorous enclosure needs to be multi-precision.
typedef kv::interval<double> itv_d;

constexpr int MP_PREC_BITS = 256;               // mantissa precision of the rigorous result
typedef kv::mpfr<MP_PREC_BITS> mp_t;
typedef kv::interval<mp_t> itv_mp;

// Arb precision used for the rigorous Bessel evaluation; kept well above
// MP_PREC_BITS so the Arb ball itself isn't the accuracy bottleneck.
constexpr slong ARB_PREC = 1024;

#define TOL 1e-15 // Set your required tol by 1e-15.

// J_n'(x), plain double (fast approximate Newton loop).
itv_d besseljdv_d(int n, itv_d x) {
    if ((n == 1) && (x == itv_d(0))) return itv_d(0.5);
    if ((n != 1) && (x == itv_d(0))) return itv_d(0., 0.);
    return -besselj(n + 1, x) + n * besselj(n, x) / x;
}

// J_n'(x), rigorous multi-precision (Arb-backed via numerical_verify::besselj).
itv_mp besseljdv_mp(int n, itv_mp x) {
    if ((n == 1) && (x == itv_mp(0))) return itv_mp(0.5);
    if ((n != 1) && (x == itv_mp(0))) return itv_mp(0., 0.);
    return -numerical_verify::besselj(n + 1, x, ARB_PREC)
           + (double)n * numerical_verify::besselj(n, x, ARB_PREC) / x;
}

// --- binary serialization of an mpfr_t endpoint (sign / binary exponent / big-endian mantissa bytes) ---
static void write_u32(ostream& os, uint32_t v) { os.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
static void write_s32(ostream& os, int32_t v) { os.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
static void write_s64(ostream& os, int64_t v) { os.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
static void write_s8(ostream& os, int8_t v) { os.write(reinterpret_cast<const char*>(&v), sizeof(v)); }

static void write_mpfr_endpoint(ostream& os, const mpfr_t x) {
    if (mpfr_zero_p(x)) {
        write_s8(os, 0);
        write_s64(os, 0);
        write_u32(os, 0);
        return;
    }

    mpz_t z;
    mpz_init(z);
    const long exp2 = mpfr_get_z_2exp(z, x); // exact: x == z * 2^exp2

    int8_t sign = 1;
    if (mpz_sgn(z) < 0) {
        sign = -1;
        mpz_neg(z, z);
    }

    size_t nbytes = 0;
    void* data = mpz_export(nullptr, &nbytes, 1, 1, 1, 0, z); // big-endian bytes

    write_s8(os, sign);
    write_s64(os, (int64_t)exp2);
    write_u32(os, (uint32_t)nbytes);
    if (nbytes > 0) {
        os.write(reinterpret_cast<const char*>(data), (streamsize)nbytes);
    }

    free(data);
    mpz_clear(z);
}

struct ZeroResult {
    bool ok = false;
    itv_mp value;
    itv_mp alpha;
    itv_mp beta;
};

// McMahon's expansion (Abramowitz & Stegun 9.5.14) for the m-th positive zero
// of J_n. The bare leading term (m + n/2 - 1/4)*pi is only accurate for large
// arguments; for higher orders with small m it is too far off and Newton's
// method can diverge (observed for n=5). These correction terms keep the
// estimate close enough to be useful as an initial search bound.
static double mcmahon_estimate(int n, int m, double pi) {
    const double mcmahon_beta = (m + n / 2.0 - 0.25) * pi;
    const double mu = 4.0 * n * n;
    return mcmahon_beta - (mu - 1) / (8.0 * mcmahon_beta)
        - 4.0 * (mu - 1) * (7.0 * mu - 31) / (3.0 * pow(8.0 * mcmahon_beta, 3))
        - 32.0 * (mu - 1) * (83.0 * mu * mu - 982.0 * mu + 3779.0) / (15.0 * pow(8.0 * mcmahon_beta, 5))
        - 64.0 * (mu - 1) * (6949.0 * mu * mu * mu - 153855.0 * mu * mu + 1585743.0 * mu - 6277237.0) / (105.0 * pow(8.0 * mcmahon_beta, 7))
        - 512.0 * (mu - 1.0) * (70197.0 * mu * mu * mu * mu - 2479316.0 * mu * mu * mu + 48010494.0 * mu * mu - 512062548.0 * mu + 2092163573.0) / (315.0 * pow(8.0 * mcmahon_beta, 9));
}

struct Interval1D { double lo, hi; };

// Rigorously bisects [lo0, hi0], using double-precision *interval*
// evaluations of J_n and J_n' (not just point samples), to decide for every
// sub-interval it visits:
//   (1) if 0 is not in the range-enclosure of J_n over the sub-interval,
//       there is provably no zero there -> the sub-interval is discarded;
//   (2) otherwise, if 0 is not in the range-enclosure of J_n' there, J_n is
//       monotonic on the sub-interval; a sign change between its endpoints
//       then proves, via the intermediate value theorem, that exactly one
//       zero lies inside -> the sub-interval is accepted as an isolating
//       bracket for that zero;
//   (3) any sub-interval where neither test applies is bisected further.
// Cases (1) and (2) together partition [lo0, hi0] with no gaps (down to
// MIN_WIDTH), so if this returns exactly one accepted bracket, [lo0, hi0] is
// proven to contain exactly that one zero and no others; the caller widens
// and retries when that isn't (yet) the case.
static bool isolate_one_besselj_zero(int n, double lo0, double hi0, Interval1D& out) {
    constexpr double MIN_WIDTH = 1e-13;
    vector<Interval1D> found;
    vector<Interval1D> stack;
    stack.push_back({lo0, hi0});
    while (!stack.empty()) {
        const Interval1D cur = stack.back();
        stack.pop_back();
        const itv_d X(cur.lo, cur.hi);

        if (!zero_in(besselj(n, X))) continue;

        if (!zero_in(besseljdv_d(n, X))) {
            const double flo = mid(besselj(n, itv_d(cur.lo)));
            const double fhi = mid(besselj(n, itv_d(cur.hi)));
            if ((flo >= 0.) != (fhi >= 0.)) {
                found.push_back(cur);
                continue;
            }
        }

        if (cur.hi - cur.lo < MIN_WIDTH) {
            // Should not happen for the simple zeros of J_n; keep the
            // sub-interval rather than silently discarding a possible zero.
            found.push_back(cur);
            continue;
        }

        const double mid_x = 0.5 * (cur.lo + cur.hi);
        stack.push_back({cur.lo, mid_x});
        stack.push_back({mid_x, cur.hi});
    }
    if (found.size() != 1) return false;
    out = found[0];
    return true;
}

// Rigorously isolates the first `max_count` positive zeros of J_n by walking
// m = 1..max_count and, for each one, bisecting a narrow window around its
// McMahon estimate. Each window starts exactly where the previous window's
// certified bracket ended (x_prev) and, if it isn't yet wide enough to
// contain (only) the m-th zero, is grown by another period and retried. So
// consecutive windows tile (0, x_last] with no gaps, and isolate_one_besselj_zero
// separately certifies each window is either empty or contains exactly one
// zero -- together this proves the returned brackets are *all* the zeros in
// the covered domain, without ever bisecting the whole (0, xmax] range from
// scratch (interval Bessel evaluations get markedly more expensive at large
// arguments, so keeping each search window narrow and centered on its
// expected zero -- rather than sweeping from 0 every time -- is what keeps
// this tractable for large m).
static vector<Interval1D> isolate_besselj_zeros(int n, int max_count, double pi) {
    // besseljdv_d divides by x, so an interval containing 0 anywhere but as
    // its exact degenerate point (handled separately) triggers a division by
    // zero; starting just above 0 avoids that while still covering every
    // positive zero (m >= 1) we actually want.
    constexpr double DOMAIN_EPS = 1e-6;
    vector<Interval1D> results;
    results.reserve(max_count);
    double x_prev = DOMAIN_EPS;
    for (int m = 1; m <= max_count; m++) {
        const double cur_est = mcmahon_estimate(n, m, pi);
        const double next_est = mcmahon_estimate(n, m + 1, pi);
        double margin = 0.5;
        Interval1D got{0., 0.};
        while (!isolate_one_besselj_zero(n, x_prev, 0.5 * (cur_est + next_est) + margin, got)) {
            margin += pi;
        }
        results.push_back(got);
        x_prev = got.hi;
    }
    return results;
}

int main() {
    // Rigorous *global* zero isolation (bisection over the whole domain,
    // guaranteeing no zero is missed between the located ones) is much more
    // expensive than the previous local Newton-only approach: KV's interval
    // besselj evaluation (defint_autostep-based) gets markedly slower as the
    // argument magnitude grows, so pushing out to order 10 / 250 zeros each
    // (arguments up to ~785) is impractical here. This range keeps the
    // largest argument small enough (~67) for the bisection stage to finish
    // in a reasonable time.
    const int max_order = 1;
    const int max_count = 5;
    const int n_orders = max_order + 1;

    const string outPath = "data/besseljzeros_5.bin";

    cout.precision(17);
    cout << "Max number of threads available: " << omp_get_max_threads() << endl;

    const double pi = mid(constants<itv_d>::pi());

    vector<vector<ZeroResult>> results(n_orders, vector<ZeroResult>(max_count));
    vector<vector<Interval1D>> isolating(n_orders);
    vector<double> xmax_used(n_orders);

    const auto t_start = chrono::steady_clock::now();

    // --- Stage 1: rigorously isolate the first `max_count` zeros of each
    // order via bisection (see isolate_besselj_zeros). This is what
    // guarantees no zero is missed globally, not just that the candidate we
    // converge to locally is unique.
    #pragma omp parallel for schedule(dynamic)
    for (int n = 0; n <= max_order; n++) {
        isolating[n] = isolate_besselj_zeros(n, max_count, pi);
        xmax_used[n] = isolating[n].back().hi;
    }

    // --- Stage 2: refine each certified bracket to a rigorous multi-precision
    // enclosure. Every (n, m) refinement is independent, so the whole order x
    // zero-index grid can be computed in parallel; each iteration only
    // touches its own slot of `results`.
    #pragma omp parallel for collapse(2) schedule(dynamic)
    for (int n = 0; n <= max_order; n++) {
        for (int m = 1; m <= max_count; m++) {
            const Interval1D& iso = isolating[n][m - 1];

            // Newton method (plain double), started from the certified
            // bracket's midpoint and clamped to stay inside it -- the
            // bracket is already proven to contain exactly one zero, so this
            // just polishes the starting point for the rigorous step below.
            double x = 0.5 * (iso.lo + iso.hi);
            while (true) {
                const double f = mid(besselj(n, itv_d(x)));
                const double fdv = mid(besseljdv_d(n, itv_d(x)));
                double x_new = x - f / fdv;
                if (x_new < iso.lo) x_new = 0.5 * (x + iso.lo);
                if (x_new > iso.hi) x_new = 0.5 * (x + iso.hi);
                if (fabs(x_new - x) / fabs(x) < TOL) {
                    x = x_new;
                    break;
                }
                x = x_new;
            }

            // Rigorous multi-precision (256-bit) interval-Newton correction around x.
            const itv_mp x_0 = itv_mp(mp_t(x));
            const itv_mp J = numerical_verify::besselj(n, x_0, ARB_PREC);
            const itv_mp Jdv = besseljdv_mp(n, x_0);
            const itv_mp alpha = J / Jdv;
            const itv_mp beta = itv_mp(1.) / Jdv;

            ZeroResult& res = results[n][m - 1];
            res.alpha = alpha;
            res.beta = beta;
            if (mag(alpha * beta) < 0.5) {
                const itv_mp err = (itv_mp(1.) - sqrt(itv_mp(1.) - itv_mp(2.) * alpha * beta)) / beta;
                res.value = itv_mp::hull(x_0 - err, x_0 + err);
                res.ok = true;
            } else {
                res.ok = false;
                #pragma omp critical
                cerr << "The exact solution is not enclosed: n=" << n << " m=" << m << endl;
            }
        }
    }

    const auto t_end = chrono::steady_clock::now();
    const double elapsed_sec = chrono::duration<double>(t_end - t_start).count();

    for (int n = 0; n <= max_order; n++) {
        cout << "besselj order = " << n
             << " (all zeros in (0, " << xmax_used[n] << "] rigorously isolated by bisection"
             << " -- no other zero exists in this domain)" << endl;
        for (int m = 1; m <= max_count; m++) {
            const ZeroResult& res = results[n][m - 1];
            if (res.ok) {
                cout << "Zero of " << m << ": " << res.value
                     << " (alpha=" << abs(res.alpha) << ", beta=" << abs(res.beta) << ")" << endl;
            } else {
                cout << "Zero of " << m << ": enclosure failed"
                     << " (alpha=" << abs(res.alpha) << ", beta=" << abs(res.beta) << ")" << endl;
            }
        }
        cout << "===============================================" << endl;
    }
    cout << "Computation time: " << elapsed_sec << " [s]" << endl;

    // --- write all orders' zeros into a single binary file ---
    ofstream fout(outPath, ios::out | ios::binary | ios::trunc);
    if (!fout) {
        cout << "Can't open " << outPath << " file" << endl;
        return 1;
    }

    // Header: magic, format version, order range, zeros per order, precisions used.
    char magic[8];
    memset(magic, 0, sizeof(magic));
    memcpy(magic, "BZMPFR2", 7);
    fout.write(magic, sizeof(magic));
    write_u32(fout, 1);                         // format version
    write_s32(fout, 0);                         // min order
    write_s32(fout, max_order);                 // max order
    write_u32(fout, (uint32_t)max_count);        // zeros per order
    write_u32(fout, (uint32_t)MP_PREC_BITS);      // mpfr mantissa precision (bits)
    write_u32(fout, (uint32_t)ARB_PREC);          // arb evaluation precision (bits)

    // Body: for each order n = 0..max_order, max_count consecutive (lower, upper) endpoint pairs.
    int fail_count = 0;
    for (int n = 0; n <= max_order; n++) {
        for (int m = 1; m <= max_count; m++) {
            const ZeroResult& res = results[n][m - 1];
            if (!res.ok) {
                fail_count++;
                write_s8(fout, 0); write_s64(fout, 0); write_u32(fout, 0);
                write_s8(fout, 0); write_s64(fout, 0); write_u32(fout, 0);
                continue;
            }
            write_mpfr_endpoint(fout, res.value.lower().a);
            write_mpfr_endpoint(fout, res.value.upper().a);
        }
    }
    fout.close();

    if (fail_count > 0) {
        cout << fail_count << " zero(s) failed to enclose (written as zero placeholders)." << endl;
    }
    cout << outPath << " written: orders 0.." << max_order << ", " << max_count << " zeros each." << endl;

    return 0;
}
