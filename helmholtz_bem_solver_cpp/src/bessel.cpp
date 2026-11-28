#include "bem/bessel.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bem {

namespace {

constexpr double kSeriesThreshold = 4.5;

/// Power series for J_0(z), J_1(z), and the entire analytic parts Y0_tilde(z), Y1_tilde(z)
/// defined by:
///   Y_0(z) = (2/pi) * (ln(z/2) + gamma) * J_0(z) + Y0_tilde(z)
///   Y_1(z) = -2/(pi*z) + (2/pi) * (ln(z/2) + gamma) * J_1(z) + Y1_tilde(z)
struct BesselSeriesParts {
    Complex J0;
    Complex J1;
    Complex Y0_tilde;
    Complex Y1_tilde;
    Complex J1_over_z;       ///< J_1(z) / z, exact limit 0.5 at z = 0
    Complex Y1_tilde_over_z; ///< Y1_tilde(z) / z, exact limit -1/(2*pi) at z = 0
};

BesselSeriesParts eval_series(Complex z) {
    const Complex neg_w = -0.25 * z * z;

    Complex term0(1.0, 0.0);  // (-z^2/4)^m / (m!)^2
    Complex J0 = term0;
    Complex Y0_sum(0.0, 0.0);

    Complex term1(1.0, 0.0);  // (-z^2/4)^m / (m! * (m+1)!)
    Complex J1_oz_sum = term1;
    Complex Y1_oz_sum = Complex(1.0, 0.0);  // m=0: H_0 + H_1 = 1

    double H_m = 0.0;
    for (int m = 1; m <= 60; ++m) {
        const double dm = static_cast<double>(m);
        H_m += 1.0 / dm;
        const double H_mp1 = H_m + 1.0 / (dm + 1.0);

        term0 *= neg_w / (dm * dm);
        J0 += term0;
        Y0_sum += term0 * H_m;

        term1 *= neg_w / (dm * (dm + 1.0));
        J1_oz_sum += term1;
        Y1_oz_sum += term1 * (H_m + H_mp1);

        if (std::abs(term0) < 1e-17 * std::max(1.0, std::abs(J0)) &&
            std::abs(term1) < 1e-17 * std::max(1.0, std::abs(J1_oz_sum))) {
            break;
        }
    }

    BesselSeriesParts out;
    out.J0 = J0;
    out.J1_over_z = 0.5 * J1_oz_sum;
    out.J1 = z * out.J1_over_z;
    out.Y0_tilde = (-2.0 / kPi) * Y0_sum;
    out.Y1_tilde_over_z = (-1.0 / kTwoPi) * Y1_oz_sum;
    out.Y1_tilde = z * out.Y1_tilde_over_z;
    return out;
}

/// Steepest-descent Gaussian quadrature for H_0^(1)(z) and H_1^(1)(z), valid to ~1e-15
/// for ALL |z| >= 4.5 in the entire upper half-plane Im(z) >= 0 (including real z > 0
/// and purely imaginary z = i * kappa)!
///
/// Formulas (Watson / DLMF 10.9.10 with t = u^2):
///   H_0^(1)(z) = sqrt(2 / (pi*z)) * exp(i*(z - pi/4))   * (2/sqrt(pi)) * int_0^inf e^{-u^2} / sqrt(1 + i*u^2/(2z)) du
///   H_1^(1)(z) = sqrt(2 / (pi*z)) * exp(i*(z - 3*pi/4)) * (4/sqrt(pi)) * int_0^inf e^{-u^2} * u^2 * sqrt(1 + i*u^2/(2z)) du
void eval_hankel_steepest_descent(Complex z, Complex& H0, Complex& H1) {
    constexpr int kSteps = 36;
    constexpr double kUmax = 6.6;
    constexpr double h = kUmax / static_cast<double>(kSteps);
    static const double kInvSqrtPi = 1.0 / std::sqrt(kPi);

    const Complex i_over_2z = Complex(0.0, 0.5) / z;

    // Even integrand in u -> trapezoidal rule on [0, inf) with weight 0.5 at u = 0.
    Complex sum0(0.5, 0.0);  // u = 0: e^0 / sqrt(1) = 1, weight 0.5
    Complex sum1(0.0, 0.0);  // u = 0: u^2 = 0

    for (int m = 1; m <= kSteps; ++m) {
        const double u = static_cast<double>(m) * h;
        const double u2 = u * u;
        const double w = std::exp(-u2);
        const Complex rad = std::sqrt(Complex(1.0, 0.0) + i_over_2z * u2);
        sum0 += w / rad;
        sum1 += (w * u2) * rad;
    }

    const Complex int0 = (2.0 * kInvSqrtPi * h) * sum0;
    const Complex int1 = (4.0 * kInvSqrtPi * h) * sum1;

    const Complex pre = std::sqrt(Complex(2.0 / kPi, 0.0) / z);
    const Complex phase0 = std::exp(Complex(0.0, 1.0) * (z - 0.25 * kPi));
    const Complex phase1 = phase0 * Complex(0.0, -1.0);  // exp(-i*pi/2) = -i

    H0 = pre * phase0 * int0;
    H1 = pre * phase1 * int1;
}

/// Super-exponentially convergent periodic trapezoidal rule on Bessel's integral for
/// general complex z with |z| > 4.5 and Re(z) != 0, Im(z) > 0:
///   J_0(z) = (1 / pi) * int_0^pi cos(z * sin(theta)) dtheta
///   J_1(z) = (1 / pi) * int_0^pi cos(theta - z * sin(theta)) dtheta
void eval_J_integral(Complex z, Complex& J0, Complex& J1) {
    const int N = std::max(36, static_cast<int>(std::ceil(3.0 * std::abs(z))) + 16);
    const double dth = kPi / static_cast<double>(N);
    Complex s0(0.0, 0.0);
    Complex s1(0.0, 0.0);
    // Midpoint rule on [0, pi] (equivalent to 2N-point periodic trapezoidal rule on [-pi, pi])
    for (int m = 0; m < N; ++m) {
        const double th = (static_cast<double>(m) + 0.5) * dth;
        const Complex z_sin = z * std::sin(th);
        s0 += std::cos(z_sin);
        s1 += std::cos(Complex(th, 0.0) - z_sin);
    }
    J0 = s0 / static_cast<double>(N);
    J1 = s1 / static_cast<double>(N);
}

/// Positive-term series for modified Bessel functions I_0(x) and I_1(x) (x >= 0, zero cancellation).
void eval_modified_I(double x, double& I0, double& I1) {
    const double w = 0.25 * x * x;
    double term0 = 1.0;
    double term1 = 1.0;
    I0 = 1.0;
    double s1 = 1.0;
    for (int m = 1; m <= 200; ++m) {
        const double dm = static_cast<double>(m);
        term0 *= w / (dm * dm);
        I0 += term0;
        term1 *= w / (dm * (dm + 1.0));
        s1 += term1;
        if (term0 < 1e-17 * I0 && term1 < 1e-17 * s1) {
            break;
        }
    }
    I1 = 0.5 * x * s1;
}

}  // namespace

Complex normalize_wavenumber(Complex k) {
    if (k.imag() < -1e-15) {
        return -k;
    }
    if (std::abs(k.imag()) <= 1e-15) {
        return Complex(std::abs(k.real()), 0.0);
    }
    return k;
}

Complex hankel_H0_1(Complex z) {
    const double az = std::abs(z);
    if (az < 1e-300) {
        throw std::domain_error("hankel_H0_1: logarithmic singularity at z = 0.");
    }
    if (az <= kSeriesThreshold) {
        const BesselSeriesParts sp = eval_series(z);
        const Complex Y0 = (2.0 / kPi) * (std::log(0.5 * z) + kEulerGamma) * sp.J0 + sp.Y0_tilde;
        return sp.J0 + Complex(0.0, 1.0) * Y0;
    }
    Complex H0, H1;
    eval_hankel_steepest_descent(z, H0, H1);
    return H0;
}

Complex hankel_H1_1(Complex z) {
    const double az = std::abs(z);
    if (az < 1e-300) {
        throw std::domain_error("hankel_H1_1: 1/z singularity at z = 0.");
    }
    if (az <= kSeriesThreshold) {
        const BesselSeriesParts sp = eval_series(z);
        const Complex Y1 = (-2.0 / (kPi * z)) +
                           (2.0 / kPi) * (std::log(0.5 * z) + kEulerGamma) * sp.J1 + sp.Y1_tilde;
        return sp.J1 + Complex(0.0, 1.0) * Y1;
    }
    Complex H0, H1;
    eval_hankel_steepest_descent(z, H0, H1);
    return H1;
}

Complex bessel_J0(Complex z) {
    const double az = std::abs(z);
    if (az <= kSeriesThreshold) {
        return eval_series(z).J0;
    }
    if (std::abs(z.imag()) <= 1e-15) {
        Complex H0, H1;
        eval_hankel_steepest_descent(Complex(std::abs(z.real()), 0.0), H0, H1);
        return Complex(H0.real(), 0.0);
    }
    if (std::abs(z.real()) <= 1e-15) {
        double I0, I1;
        eval_modified_I(std::abs(z.imag()), I0, I1);
        return Complex(I0, 0.0);
    }
    Complex J0, J1;
    eval_J_integral(z, J0, J1);
    return J0;
}

Complex bessel_J1(Complex z) {
    const double az = std::abs(z);
    if (az <= kSeriesThreshold) {
        return eval_series(z).J1;
    }
    if (std::abs(z.imag()) <= 1e-15) {
        const double sign = (z.real() < 0.0) ? -1.0 : 1.0;
        Complex H0, H1;
        eval_hankel_steepest_descent(Complex(std::abs(z.real()), 0.0), H0, H1);
        return Complex(sign * H1.real(), 0.0);
    }
    if (std::abs(z.real()) <= 1e-15) {
        const double sign = (z.imag() < 0.0) ? -1.0 : 1.0;
        double I0, I1;
        eval_modified_I(std::abs(z.imag()), I0, I1);
        return Complex(0.0, sign * I1);
    }
    Complex J0, J1;
    eval_J_integral(z, J0, J1);
    return J1;
}

Complex bessel_Y0(Complex z) {
    const double az = std::abs(z);
    if (az < 1e-300) {
        throw std::domain_error("bessel_Y0: logarithmic singularity at z = 0.");
    }
    if (az <= kSeriesThreshold) {
        const BesselSeriesParts sp = eval_series(z);
        return (2.0 / kPi) * (std::log(0.5 * z) + kEulerGamma) * sp.J0 + sp.Y0_tilde;
    }
    if (std::abs(z.imag()) <= 1e-15 && z.real() > 0.0) {
        Complex H0, H1;
        eval_hankel_steepest_descent(z, H0, H1);
        return Complex(H0.imag(), 0.0);
    }
    return Complex(0.0, -1.0) * (hankel_H0_1(z) - bessel_J0(z));
}

Complex bessel_Y1(Complex z) {
    const double az = std::abs(z);
    if (az < 1e-300) {
        throw std::domain_error("bessel_Y1: 1/z singularity at z = 0.");
    }
    if (az <= kSeriesThreshold) {
        const BesselSeriesParts sp = eval_series(z);
        return (-2.0 / (kPi * z)) +
               (2.0 / kPi) * (std::log(0.5 * z) + kEulerGamma) * sp.J1 + sp.Y1_tilde;
    }
    if (std::abs(z.imag()) <= 1e-15 && z.real() > 0.0) {
        Complex H0, H1;
        eval_hankel_steepest_descent(z, H0, H1);
        return Complex(H1.imag(), 0.0);
    }
    return Complex(0.0, -1.0) * (hankel_H1_1(z) - bessel_J1(z));
}

Complex bessel_J1_over_r(Complex k, double r) {
    const Complex z = k * r;
    if (std::abs(z) <= kSeriesThreshold) {
        return k * eval_series(z).J1_over_z;
    }
    return bessel_J1(z) / r;
}

Complex helmholtz_G_smooth(Complex k, double r) {
    // K_G^(k)(r) = -(i/4)*H_0^(1)(kr) = (1/2pi)*J_0(kr)*ln(r) + S_G(k, r)
    // Using Y_0(kr) = (2/pi)*(ln(k/2) + gamma + ln(r))*J_0(kr) + Y0_tilde(kr):
    //   S_G(k, r) = [(1/2pi)*(ln(k/2) + gamma) - i/4] * J_0(kr) + (1/4)*Y0_tilde(kr).
    const Complex z = k * r;
    if (std::abs(z) <= kSeriesThreshold) {
        const BesselSeriesParts sp = eval_series(z);
        const Complex c0 = (1.0 / kTwoPi) * (std::log(0.5 * k) + kEulerGamma) - Complex(0.0, 0.25);
        return c0 * sp.J0 + 0.25 * sp.Y0_tilde;
    }
    const Complex H0 = hankel_H0_1(z);
    const Complex J0 = bessel_J0(z);
    return Complex(0.0, -0.25) * H0 - (1.0 / kTwoPi) * J0 * std::log(r);
}

Complex helmholtz_H_smooth_factor(Complex k, double r) {
    // K_H^(k)(r, n) = (i*k/4) * H_1^(1)(kr) * (r.n)/r
    //               = (1/2pi)*(r.n)/r^2 - (k/2pi)*(J_1(kr)/r)*(r.n)*ln(r) + S_H_fac(k, r)*(r.n)
    // Using Y_1(kr) = -2/(pi*k*r) + (2/pi)*(ln(k/2)+gamma+ln(r))*J_1(kr) + Y1_tilde(kr):
    //   S_H_fac(k, r) = [i*k/4 - (k/2pi)*(ln(k/2)+gamma)] * (J_1(kr)/r)
    //                 - (k/4) * (Y1_tilde(kr) / r)
    //                 = k^2 * { [i/4 - (1/2pi)*(ln(k/2)+gamma)] * (J_1(z)/z) - (1/4)*(Y1_tilde(z)/z) }.
    const Complex z = k * r;
    if (std::abs(z) <= kSeriesThreshold) {
        const BesselSeriesParts sp = eval_series(z);
        const Complex c1 = Complex(0.0, 0.25) - (1.0 / kTwoPi) * (std::log(0.5 * k) + kEulerGamma);
        return (k * k) * (c1 * sp.J1_over_z - 0.25 * sp.Y1_tilde_over_z);
    }
    const Complex H1 = hankel_H1_1(z);
    const Complex J1 = bessel_J1(z);
    const double r2 = r * r;
    return (Complex(0.0, 0.25) * k * H1 / r) - (1.0 / (kTwoPi * r2)) +
           (k / kTwoPi) * (J1 / r) * std::log(r);
}

Complex helmholtz_V_smooth(Complex k, double r) {
    // K_V^(k)(r) = (i*r / 8k) * H_1^(1)(kr) = -(r / 4*pi*k) * J_1(kr) * ln(r) + S_V(k, r)
    // Using Y_1(kr) = -2/(pi*k*r) + (2/pi)*(ln(k/2)+gamma+ln(r))*J_1(kr) + Y1_tilde(kr):
    //   S_V(k, r) = 1/(4*pi*k^2) + (r^2 / 8) * { [i - (2/pi)*(ln(k/2)+gamma)] * (J_1(z)/z) - Y1_tilde(z)/z }.
    const Complex z = k * r;
    const Complex k2 = k * k;
    if (std::abs(z) <= kSeriesThreshold) {
        const BesselSeriesParts sp = eval_series(z);
        const Complex c1 = Complex(0.0, 1.0) - (2.0 / kPi) * (std::log(0.5 * k) + kEulerGamma);
        return (1.0 / (4.0 * kPi * k2)) + (0.125 * r * r) * (c1 * sp.J1_over_z - sp.Y1_tilde_over_z);
    }
    const Complex H1 = hankel_H1_1(z);
    const Complex J1 = bessel_J1(z);
    return (Complex(0.0, 0.125) * r / k) * H1 + (r / (4.0 * kPi * k)) * J1 * std::log(r);
}

}  // namespace bem
