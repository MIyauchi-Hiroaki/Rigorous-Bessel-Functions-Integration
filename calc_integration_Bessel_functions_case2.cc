/*********************************************************************************************************
* This program calculates rigorous enclosures of definite integrals of products of
* Bessel functions of the first kind, weighted by r, over the interval [0,1],
* comparing two sets of kv::defint parameters (subdivision count and Taylor order).
*********************************************************************************************************
* written 2026/02/08 H.Miyauchi
*********************************************************************************************************/
#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <chrono>
#include <cmath>
#include <algorithm>

#include <kv/bessel.hpp>
#include <kv/interval.hpp>
#include <kv/rdouble.hpp>
#include <kv/psa.hpp>
#include <kv/defint.hpp>

#include <mpfr.h>
#include <flint/flint.h>
#include <flint/arb.h>
#include <flint/arb_hypgeom.h>

using namespace std;
using namespace kv;

typedef kv::interval<double> itv;

// Precision controls
static constexpr slong ARB_PREC = 128;

static inline double itv_lower(const itv& x) { return x.lower(); }
static inline double itv_upper(const itv& x) { return x.upper(); }

static void kv_interval_to_arb(arb_t out, const itv& in, slong prec) {
    const double lower = itv_lower(in);
    const double upper = itv_upper(in);

    mpfr_t a, b;
    mpfr_init2(a, 53);
    mpfr_init2(b, 53);

    mpfr_set_d(a, lower, MPFR_RNDD);
    mpfr_set_d(b, upper, MPFR_RNDU);

    arb_set_interval_mpfr(out, a, b, prec);

    mpfr_clear(a);
    mpfr_clear(b);
}

static itv arb_to_kv_interval(const arb_t in, slong prec) {
    mpfr_t lower, upper;

    mpfr_init2(lower, (mpfr_prec_t)prec);
    mpfr_init2(upper, (mpfr_prec_t)prec);

    arb_get_interval_mpfr(lower, upper, in);

    const double lo = mpfr_get_d(lower, MPFR_RNDD);
    const double hi = mpfr_get_d(upper, MPFR_RNDU);

    mpfr_clear(lower);
    mpfr_clear(upper);

    return itv(lo, hi);
}

static void besselj_arb_many(vector<itv>& out, int n_min, int n_max, const itv& x, slong prec = 256) {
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
        out[(size_t)(n - n_min)] = arb_to_kv_interval(y, prec);
    }

    arb_clear(nu);
    arb_clear(z);
    arb_clear(y);
}

static itv binom_double(int n, int k) {
    if (k < 0 || k > n) return itv(0.0);
    k = std::min(k, n - k);
    itv r = itv(1.0);
    for (int i = 1; i <= k; ++i) {
        r *= itv(n - k + i) / itv(i);
    }
    return r;
}

// Definition of n-th derivatives of Bessel functions
static itv besselj_arb_single(int n, const itv& x, slong prec = ARB_PREC) {
    arb_t nu, z, y;
    arb_init(nu);
    arb_init(z);
    arb_init(y);

    arb_set_si(nu, n);
    kv_interval_to_arb(z, x, prec);
    arb_hypgeom_bessel_j(y, nu, z, prec);
    const itv r = arb_to_kv_interval(y, prec);

    arb_clear(nu);
    arb_clear(z);
    arb_clear(y);
    return r;
}

static itv BesselJ_dv(int n, int k, const itv& x, slong prec = ARB_PREC) {
    // J_n^{(k)}(x) = (1/2^k) * sum_{r=0..k} (-1)^{r} * C(k,r) * J_{n-k+2r}(x)
    itv sum = itv(0.);
    for (int r = 0; r <= k; ++r) {
        const int m = n - k + 2 * r;
        const double sgn = (r % 2 == 0) ? 1.0 : -1.0;
        sum += sgn * binom_double(k, r) * besselj_arb_single(m, x, prec);
    }
    return std::ldexp(1.0, -k) * sum;
}

// Power series expansion of Bessel functions
static psa<itv> PSA_BesselJ(int n, psa<itv> x) {
    itv a, fact_n, besselj_D;
    psa<itv> h, hn, r;
    int k = 0;

    itv range = (psa<itv>::mode() == 2) ? evalrange(x) : itv(0.);

    const int kmax = (int)x.v.size() - 1;
    const int n_min = n - kmax;
    const int n_max = n + kmax;

    // First term
    a = x.v(0);
    h = x;
    h.v(0) = 0.; // h = x - a

    // The k=0 term is J_n(a)
    r = besselj_arb_single(n, a, ARB_PREC);

    // Precompute 1/k!
    vector<itv> inv_factorials(x.v.size(), itv(1.));
    for (int i = 1; i < (int)x.v.size(); ++i) {
        inv_factorials[i] = inv_factorials[i - 1] / (double)i;
    }

    // Higher-order terms
    hn = 1.;
    for (k = 1; k < (int)x.v.size(); k++) {
        hn *= h;
        fact_n = inv_factorials[k];

        // For the last term only, evaluate with the wide interval range (to bound the remainder)
        if (psa<itv>::mode() == 2 && k == kmax) {
            besselj_D = BesselJ_dv(n, k, range, ARB_PREC);
        } else {
            besselj_D = BesselJ_dv(n, k, a, ARB_PREC);
        }

        r += fact_n * besselj_D * hn;
    }
    return r;
}

static inline bool itv_contains_zero(const itv& x) {
    return x.lower() <= 0.0 && x.upper() >= 0.0;
}

static inline bool is_bessel_zero_kv(int order, const itv& z) {
    return itv_contains_zero(besselj(order, z));
}

static size_t detect_zeros_per_order_order_major(const std::vector<itv>& linearZeros) {
    // Try to detect an order-major layout by counting how many leading entries are zeros of J0.
    // If the file contains only J0 zeros, this returns linearZeros.size().
    size_t count0 = 0;
    for (size_t i = 0; i < linearZeros.size(); ++i) {
        if (!is_bessel_zero_kv(0, linearZeros[i])) break;
        ++count0;
    }
    return count0;
}

static bool try_get_zero_from_order_major_file(const std::vector<itv>& linearZeros, int order, int k, itv& out) {
    if (k <= 0 || order < 0) return false;
    const size_t zerosPerOrder = detect_zeros_per_order_order_major(linearZeros);
    if (zerosPerOrder == 0) return false;

    const size_t idx = (size_t)order * zerosPerOrder + (size_t)(k - 1);
    if (idx >= linearZeros.size()) return false;

    const itv z = linearZeros[idx];
    if (!is_bessel_zero_kv(order, z)) return false;

    out = z;
    return true;
}

static itv besselj_derivative_kv(int n, itv x) {
    // J_n'(x) = -J_{n+1}(x) + n*J_n(x)/x, with the removable singularity at x=0.
    if (x == itv(0)) {
        if (n == 1) return itv(0.5);
        return itv(0.0, 0.0);
    }
    return -besselj(n + 1, x) + n * besselj(n, x) / x;
}

struct Integrand_J0_r {
    itv nu;
    explicit Integrand_J0_r(const itv& nu_) : nu(nu_) {}

    template <class T>
    T operator()(const T& r) {
        return r * PSA_BesselJ(0, r * nu);
    }
};

struct Integrand_J0_power_of_3_r {
    itv nu;
    explicit Integrand_J0_power_of_3_r(const itv& nu_) : nu(nu_) {}

    template <class T>
    T operator()(const T& r) {
        const T j0 = PSA_BesselJ(0, r * nu);
        return r * j0 * j0 * j0;
    }
};

int main(int argc, char** argv) {
    using clock = std::chrono::steady_clock;

    // kv::defint assumes PSA (Type-II) mode, so set domain=[0,1]
    kv::psa<itv>::mode() = 2;
    kv::psa<itv>::domain() = itv(0., 1.);

    const string zerosPath = (argc >= 2) ? string(argv[1]) : string("data/besselzeros.bin");
    ifstream fin(zerosPath, ios::in | ios::binary);
    if (!fin) {
        cerr << "Can't open " << zerosPath << " file" << std::endl;
        return 1;
    }

    fin.seekg(0, ios::end);
    const size_t size = (size_t)fin.tellg();
    fin.seekg(0, ios::beg);

    if (size < sizeof(itv) || size % sizeof(itv) != 0) {
        cerr << "besselzeros.bin size is invalid." << endl;
        return 1;
    }

    vector<itv> linearZeros(size / sizeof(itv));
    fin.read(reinterpret_cast<char*>(linearZeros.data()), (std::streamsize)size);
    fin.close();

    if (linearZeros.empty()) {
        cerr << "besselzeros.bin is empty." << endl;
        return 1;
    }

    const itv nu01 = linearZeros[0]; // \nu_{0,1}

    cout.setf(std::ios::scientific);
    cout.precision(17);
    cout << "nu_{0,1} = " << nu01 << "\n";

    struct DefintParams {
        int ndiv;
        int order;
    };
    const std::vector<DefintParams> cases = {
        {32, 128},
        {64, 256},
    };

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const int ndiv = cases[ci].ndiv;
        const int order = cases[ci].order;

        cout << "case=" << (ci + 1) << ": ndiv=" << ndiv << ", order=" << order << "\n";

        {
            const auto t0 = clock::now();
            const itv I1 = defint(Integrand_J0_r(nu01), (itv)0., (itv)1., order, ndiv);
            const auto t1 = clock::now();
            const double sec = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();
            cout << "  I1 = Integral of J0(nu_{0,1} r) * r on [0,1] = " << I1 << "\n";
            cout << "  time(I1) = " << sec << " [s]\n";
        }

        {
            const auto t0 = clock::now();
            const itv I2 = defint(Integrand_J0_power_of_3_r(nu01), (itv)0., (itv)1., order, ndiv);
            const auto t1 = clock::now();
            const double sec = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();
            cout << "  I2 = Integral of (J0(nu_{0,1} r))^3 * r on [0,1] = " << I2 << "\n";
            cout << "  time(I2) = " << sec << " [s]\n";
        }
    }

    return 0;
}
