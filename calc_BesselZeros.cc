/*********************************************************************************************************
* This program calculates a rigorous enclosure of
* the positive zeros of the Bessel function of the first kind
*********************************************************************************************************
* written 2026/02/08 H.Miyauchi
*********************************************************************************************************/
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>
#include <kv/interval.hpp>
#include <kv/rdouble.hpp>
#include <kv/bessel.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

typedef kv::interval<double> itv;

#define TOL 1e-14 // Set tol: 1e-14

using namespace kv;

itv j0_zero_newton_method(int k, double tol = TOL, int max_iter = 100, bool verbose = true) {
    if (verbose) {
        std::cout.precision(32);
    }

    if (k <= 0) throw std::invalid_argument("k must be positive");

    // Root finding on dds (bracketed Newton) to avoid interval sign ambiguities
    double pi = mid(constants<itv>::pi());
    auto J0 = [](double t) { return std::cyl_bessel_j(0.0, t); };
    auto J1 = [](double t) { return std::cyl_bessel_j(1.0, t); };

    double x = (k - 0.25) * pi;
    double width = 0.5 * pi;
    double a_d = x - width;
    double b_d = x + width;
    if (a_d < 0.0) a_d = 0.0;

    double fa = J0(a_d);
    double fb = J0(b_d);

    for (int t = 0; t < 50 && fa * fb > 0.0; ++t) {
        width *= 1.5;
        a_d = x - width;
        b_d = x + width;
        if (a_d < 0.0) a_d = 0.0;
        fa = J0(a_d);
        fb = J0(b_d);
    }
    if (fa * fb > 0.0) {
        throw std::runtime_error("Failed to bracket a root");
    }

    bool converged = false;
    for (int it = 0; it < max_iter; ++it) {
        double fx = J0(x);
        if (std::abs(fx) < tol) {
            converged = true;
            break;
        }

        double dfx = -J1(x);
        bool use_bisect = false;
        if (!std::isfinite(dfx) || std::abs(dfx) < 1e-300) {
            use_bisect = true;
        }

        double x_new = x;
        if (!use_bisect) {
            x_new = x - fx / dfx;
            if (!(x_new > a_d && x_new < b_d) || !std::isfinite(x_new)) {
                use_bisect = true;
            }
        }
        if (use_bisect) {
            x_new = 0.5 * (a_d + b_d);
        }

        double f_new = J0(x_new);
        if (fa * f_new <= 0.0) {
            b_d = x_new;
            fb = f_new;
        } else {
            a_d = x_new;
            fa = f_new;
        }

        double scale = std::abs(x_new);
        if (scale < 1.0) scale = 1.0;
        if (std::abs(b_d - a_d) < tol * scale) {
            x = 0.5 * (a_d + b_d);
            converged = true;
            break;
        }

        x = x_new;
    }

    if (!converged) {
        throw std::runtime_error("Newton method did not converge");
    }

    // Verification / rigorous enclosure
    itv x_0, J, dJv, alpha, beta_iv, err, zeroInterval;
    x_0 = itv(x);
    J = besselj(0, x_0);
    dJv = -besselj(1, x_0);
    alpha = J / dJv;
    beta_iv = 1 / dJv;

    if (verbose) {
        std::cout << "Zero of " << k << "th approx: " << mid(x_0) << std::endl;
        std::cout << "  alpha = " << mag(alpha)
                  << ", beta = " << mag(beta_iv)
                  << ", alpha * beta = " << mag(alpha * beta_iv) << std::endl;
    }

    if (mag(alpha * beta_iv) < 0.5) {
        err = (1 - sqrt(1 - 2 * alpha * beta_iv)) / beta_iv;
        zeroInterval = itv::hull(x_0 - err, x_0 + err);
        if (verbose) {
            std::cout << "The exact solution is enclosed in " << zeroInterval << std::endl;
        }
    } else {
        zeroInterval = itv::hull(itv(a_d), itv(b_d));
        if (verbose) {
            std::cout << "The exact solution is not enclosed; returning bracket " << zeroInterval << std::endl;
        }
    }

    return zeroInterval;
}

int main() {
    int N = 200;

    std::cout << std::setprecision(32);

    std::vector<itv> zeros(N);
    std::vector<int> ok(N, 1);
    std::vector<std::string> err(N);

    // Compute zeros in parallel; write output sequentially.
    // (Exceptions cannot safely propagate out of an OpenMP region.)
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int k = 1; k <= N; ++k) {
        try {
            bool verbose = false;
            zeros[k - 1] = j0_zero_newton_method(k, TOL, 100, verbose);
        } catch (const std::exception& e) {
            ok[k - 1] = 0;
            err[k - 1] = e.what();
        } catch (...) {
            ok[k - 1] = 0;
            err[k - 1] = "unknown exception";
        }
    }

    for (int k = 1; k <= N; ++k) {
        if (!ok[k - 1]) {
            throw std::runtime_error("k=" + std::to_string(k) + ": " + err[k - 1]);
        }
    }

    std::ofstream fout("data/besselzeros.bin", std::ios::out | std::ios::binary | std::ios::trunc);
    if (!fout) {
        throw std::runtime_error("Cannot open besselzeros.bin file");
    }

    for (int k = 1; k <= N; ++k) {
        fout.write(reinterpret_cast<char*>(&zeros[k - 1]), sizeof(itv));
    }

    return 0;
}
