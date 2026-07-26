/*********************************************************************************************************
* This program calculates rigorous enclosures of definite integrals of products of
* Bessel functions of the first kind, weighted by r, over the interval [0,1],
* using an interval Taylor (PSA) expansion of J_n combined with kv::defint.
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

static itv compute_bessel_zero_interval_newton(int order, int k, double tol = 1e-12) {
    // Rigorous enclosure of the k-th positive zero of J_order using interval Newton.
    const double pi = mid(constants<itv>::pi());
    const double beta = (k + order / 2.0 - 0.25) * pi;
    const int mu = 4 * order * order;

    itv x;
    x = beta - (mu - 1) / (8.0 * beta)
        - 4.0 * (mu - 1) * (7.0 * mu - 31) / (3.0 * pow(8.0 * beta, 3))
        - 32.0 * (mu - 1) * (83.0 * pow(mu, 2) - 982.0 * mu + 3779.0) / (15.0 * pow(8.0 * beta, 5))
        - 64.0 * (mu - 1) * (6949.0 * pow(mu, 3) - 153855.0 * pow(mu, 2) + 1585743.0 * mu - 6277237.0) / (105.0 * pow(8.0 * beta, 7))
        - 512.0 * (mu - 1.0) * (70197.0 * pow(mu, 4) - 2479316.0 * pow(mu, 3) + 48010494.0 * pow(mu, 2) - 512062548.0 * mu + 2092163573.0) / (315.0 * pow(8.0 * beta, 9));

    // Newton method (interval arithmetic)
    for (int it = 0; it < 200; ++it) {
        const itv f = besselj(order, x);
        const itv fdv = besselj_derivative_kv(order, x);
        const itv x_new = x - f / fdv;
        if (mag(x_new - x) / mag(x) < tol) {
            x = x_new;
            break;
        }
        x = x_new;
    }

    const double x0d = mid(x);
    const itv x0(x0d);
    const itv J = besselj(order, x0);
    const itv Jdv = besselj_derivative_kv(order, x0);
    const itv alpha = J / Jdv;
    const itv beta_iv = itv(1.0) / Jdv;

    if (!(mag(alpha * beta_iv) < 0.5)) {
        throw std::runtime_error("Failed to enclose Bessel zero: alpha*beta >= 0.5");
    }

    const itv err = (itv(1.0) - sqrt(itv(1.0) - itv(2.0) * alpha * beta_iv)) / beta_iv;
    return itv::hull(x0 - err, x0 + err);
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

struct Integrand_J0_power_of_10_r {
    itv nu;
    explicit Integrand_J0_power_of_10_r(const itv& nu_) : nu(nu_) {}

    template <class T>
    T operator()(const T& r) {
        const T j0 = PSA_BesselJ(0, r * nu);
        return r * pow(j0, 10);
    }
};

struct Integrand_J0_J1_J2_r {
    itv nu0;
    itv nu1;
    itv nu2;
    Integrand_J0_J1_J2_r(const itv& nu0_, const itv& nu1_, const itv& nu2_) : nu0(nu0_), nu1(nu1_), nu2(nu2_) {}

    template <class T>
    T operator()(const T& r) {
        const T j0 = PSA_BesselJ(0, r * nu0);
        const T j1 = PSA_BesselJ(1, r * nu1);
        const T j2 = PSA_BesselJ(2, r * nu2);
        return r * j0 * j1 * j2;
    }
};

struct Integrand_J8_J9_J10_r {
    itv nu8;
    itv nu9;
    itv nu10;
    Integrand_J8_J9_J10_r(const itv& nu8_, const itv& nu9_, const itv& nu10_) : nu8(nu8_), nu9(nu9_), nu10(nu10_) {}

    template <class T>
    T operator()(const T& r) {
        const T j8 = PSA_BesselJ(8, r * nu8);
        const T j9 = PSA_BesselJ(9, r * nu9);
        const T j10 = PSA_BesselJ(10, r * nu10);
        return r * j8 * j9 * j10;
    }
};

struct Integrand_J0_J1_J2_J3_r {
    itv nu0;
    itv nu1;
    itv nu2;
    itv nu3;
    Integrand_J0_J1_J2_J3_r(const itv& nu0_, const itv& nu1_, const itv& nu2_, const itv& nu3_) : nu0(nu0_), nu1(nu1_), nu2(nu2_), nu3(nu3_) {}

    template <class T>
    T operator()(const T& r) {
        const T j0 = PSA_BesselJ(0, r * nu0);
        const T j1 = PSA_BesselJ(1, r * nu1);
        const T j2 = PSA_BesselJ(2, r * nu2);
        const T j3 = PSA_BesselJ(3, r * nu3);
        return r * j0 * j1 * j2 * j3;
    }
};

struct Integrand_J1a_J1b_r {
    itv nu1;
    itv nu2;
    explicit Integrand_J1a_J1b_r(const itv& nu_) : nu1(nu_), nu2(nu_) {}
    Integrand_J1a_J1b_r(const itv& nu1_, const itv& nu2_) : nu1(nu1_), nu2(nu2_) {}

    template <class T>
    T operator()(const T& r) {
        const T j1a = PSA_BesselJ(1, r * nu1);
        const T j1b = PSA_BesselJ(1, r * nu2);
        return r * j1a * j1b;
    }
};

int main(int argc, char** argv) {
    using clock = std::chrono::steady_clock;

    // Condition 1: integration subdivision count 32, order 128
    // kv::defint(f, start, end, order, n): order=Taylor order, n=subdivision count
    static constexpr int DEFINT_NDIV = 32;
    static constexpr int DEFINT_ORDER = 128;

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

    const itv nu01 = linearZeros[0]; // \nu_{0,1}
    const itv nu02 = linearZeros[1]; // \nu_{0,2}
    const itv nu03 = linearZeros[2]; // \nu_{0,3}

    itv nu11;
    if (!try_get_zero_from_order_major_file(linearZeros, 1, 1, nu11)) {
        nu11 = compute_bessel_zero_interval_newton(1, 1);
    }

    itv nu21;
    if (!try_get_zero_from_order_major_file(linearZeros, 2, 1, nu21)) {
        nu21 = compute_bessel_zero_interval_newton(2, 1);
    }

    itv nu31;
    if (!try_get_zero_from_order_major_file(linearZeros, 3, 1, nu31)) {
        nu31 = compute_bessel_zero_interval_newton(3, 1);
    }

    itv nu81;
    if (!try_get_zero_from_order_major_file(linearZeros, 8, 1, nu81)) {
        nu81 = compute_bessel_zero_interval_newton(8, 1);
    }

    itv nu91;
    if (!try_get_zero_from_order_major_file(linearZeros, 9, 1, nu91)) {
        nu91 = compute_bessel_zero_interval_newton(9, 1);
    }

    itv nu101;
    if (!try_get_zero_from_order_major_file(linearZeros, 10, 1, nu101)) {
        nu101 = compute_bessel_zero_interval_newton(10, 1);
    }

    cout.setf(std::ios::scientific);
    cout.precision(17);
    cout << "nu_{0,1} = " << nu01 << "\n";
    cout << "nu_{0,2} = " << nu02 << "\n";
    cout << "nu_{0,3} = " << nu03 << "\n";
    cout << "nu_{1,1} = " << nu11 << "\n";
    cout << "nu_{2,1} = " << nu21 << "\n";
    cout << "nu_{3,1} = " << nu31 << "\n";
    cout << "nu_{8,1} = " << nu81 << "\n";
    cout << "nu_{9,1} = " << nu91 << "\n";
    cout << "nu_{10,1} = " << nu101 << "\n";
    cout << "defint params: ndiv=" << DEFINT_NDIV << ", order=" << DEFINT_ORDER << "\n";

    // Condition 2: Output computation times
    {
        const auto t0 = clock::now();
        const itv I1 = defint(Integrand_J0_r(nu01), (itv)0., (itv)1., DEFINT_ORDER, DEFINT_NDIV);
        const auto t1 = clock::now();
        const double sec = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();
        cout << "[1] Integral of J0(nu_{0,1} r) * r on [0,1] = " << I1 << "\n";
        cout << "[1] time = " << sec << " [s]\n";
    }

    {
        const auto t0 = clock::now();
        const itv I2 = defint(Integrand_J0_power_of_3_r(nu01), (itv)0., (itv)1., DEFINT_ORDER, DEFINT_NDIV);
        const auto t1 = clock::now();
        const double sec = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();
        cout << "[2] Integral of (J0(nu_{0,1} r))^3 * r on [0,1] = " << I2 << "\n";
        cout << "[2] time = " << sec << " [s]\n";
    }

    {
        const auto t0 = clock::now();
        const itv I3 = defint(Integrand_J0_power_of_10_r(nu01), (itv)0., (itv)1., DEFINT_ORDER, DEFINT_NDIV);
        const auto t1 = clock::now();
        const double sec = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();
        cout << "[3] Integral of (J0(nu_{0,1} r))^10 * r on [0,1] = " << I3 << "\n";
        cout << "[3] time = " << sec << " [s]\n";
    }

    {
        const auto t0 = clock::now();
        const itv I4 = defint(Integrand_J0_J1_J2_r(nu01, nu11, nu21), (itv)0., (itv)1., DEFINT_ORDER, DEFINT_NDIV);
        const auto t1 = clock::now();
        const double sec = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();
        cout << "[4] Integral of J0(nu_{0,1} r) * J1(nu_{1,1} r) * J2(nu_{2,1} r) * r on [0,1] = " << I4 << "\n";
        cout << "[4] time = " << sec << " [s]\n";
    }

    {
        const auto t0 = clock::now();
        const itv I5 = defint(Integrand_J8_J9_J10_r(nu81, nu91, nu101), (itv)0., (itv)1., DEFINT_ORDER, DEFINT_NDIV);
        const auto t1 = clock::now();
        const double sec = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();
        cout << "[5] Integral of J8(nu_{8,1} r) * J9(nu_{9,1} r) * J10(nu_{10,1} r) * r on [0,1] = " << I5 << "\n";
        cout << "[5] time = " << sec << " [s]\n";
    }

    {
        const auto t0 = clock::now();
        const itv I6 = defint(Integrand_J0_J1_J2_J3_r(nu01, nu11, nu21, nu31), (itv)0., (itv)1., DEFINT_ORDER, DEFINT_NDIV);
        const auto t1 = clock::now();
        const double sec = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();
        cout << "[6] Integral of r * J0(nu_{0,1} r) * J1(nu_{1,1} r) * J2(nu_{2,1} r) * J3(nu_{3,1} r) on [0,1] = " << I6 << "\n";
        cout << "[6] time = " << sec << " [s]\n";
    }

    {
        const auto t0 = clock::now();
        const itv I7 = defint(Integrand_J1a_J1b_r(nu01, nu02), (itv)0., (itv)1., DEFINT_ORDER, DEFINT_NDIV);
        const auto t1 = clock::now();
        const double sec = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();
        cout << "[7] Integral of J1(nu_{0,1} r) * J1(nu_{0,2} r) * r on [0,1] = " << I7 << "\n";
        cout << "[7] time = " << sec << " [s]\n";
    }

    return 0;
}
