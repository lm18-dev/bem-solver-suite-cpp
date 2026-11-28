#include "bem/quadrature.hpp"
#include "bem/types.hpp"

#include <cmath>
#include <map>
#include <stdexcept>

namespace bem {

const GaussRule& gauss_legendre(int n) {
    if (n <= 0) {
        throw std::invalid_argument("gauss_legendre: order n must be positive.");
    }

    // Cache rules by order so repeated element integrations incur zero setup cost.
    static std::map<int, GaussRule> cache;
    auto it = cache.find(n);
    if (it != cache.end()) {
        return it->second;
    }

    GaussRule rule;
    rule.nodes.resize(static_cast<std::size_t>(n));
    rule.weights.resize(static_cast<std::size_t>(n));

    // Because roots of P_n(x) are symmetric about 0, compute only the first (n+1)/2 roots.
    const int half = (n + 1) / 2;
    for (int i = 0; i < half; ++i) {
        // Initial Chebyshev-like asymptotic guess for the i-th root of P_n(x).
        double x = std::cos(kPi * (static_cast<double>(i) + 0.75) /
                            (static_cast<double>(n) + 0.5));
        double dp = 0.0;

        // Newton-Raphson refinement using the three-term Legendre recurrence:
        //   k * P_k(x) = (2k - 1) * x * P_{k-1}(x) - (k - 1) * P_{k-2}(x)
        // and derivative identity:
        //   P'_n(x) = n * (x * P_n(x) - P_{n-1}(x)) / (x^2 - 1).
        for (int iter = 0; iter < 50; ++iter) {
            double p0 = 1.0;  // P_0(x)
            double p1 = x;    // P_1(x)
            for (int k = 2; k <= n; ++k) {
                const double pk = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
                p0 = p1;
                p1 = pk;
            }
            // Now p1 = P_n(x), p0 = P_{n-1}(x).
            dp = static_cast<double>(n) * (x * p1 - p0) / (x * x - 1.0);
            const double dx = p1 / dp;
            x -= dx;
            if (std::abs(dx) < 1e-15) {
                break;
            }
        }

        // Quadrature weight: w_i = 2 / ((1 - x_i^2) * [P'_n(x_i)]^2).
        const double w = 2.0 / ((1.0 - x * x) * dp * dp);

        // Store symmetric pair (-x, +x) in ascending node order.
        const std::size_t left = static_cast<std::size_t>(i);
        const std::size_t right = static_cast<std::size_t>(n - 1 - i);
        rule.nodes[left] = -x;
        rule.nodes[right] = x;
        rule.weights[left] = w;
        rule.weights[right] = w;
    }

    auto inserted = cache.emplace(n, std::move(rule));
    return inserted.first->second;
}

double integrate_log_01(const std::function<double(double)>& g, int n_gl) {
    const double g0 = g(0.0);
    const GaussRule& rule = gauss_legendre(n_gl);

    // Map Gauss-Legendre nodes t in [-1, 1] to s in [0, 1]: s = 0.5*(t + 1), ds = 0.5*dt.
    double remainder = 0.0;
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double s = 0.5 * (rule.nodes[i] + 1.0);
        const double ws = 0.5 * rule.weights[i];
        const double u = s * s * s;  // u = s^3
        // Integrand: 9 * (g(s^3) - g(0)) * s^2 * ln(s)
        remainder += ws * 9.0 * (g(u) - g0) * (s * s) * std::log(s);
    }

    // Exact analytic integral of g(0) * ln(u) on [0, 1] is -g(0).
    return -g0 + remainder;
}

}  // namespace bem
