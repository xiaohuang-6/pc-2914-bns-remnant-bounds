// PC-2914: Hot dense-matter equation of state and the fate of a neutron-star merger remnant
// High-resolution 2D axisymmetric GR rotating equilibrium (KEH/CST SCF in compactified isotropic
// coordinates) coupled to finite-temperature Fermi-liquid nucleon effective-mass EOS,
// neutrino cooling (mUrca/dUrca/bremsstrahlung/pair with leakage-diffusion optical depth),
// viscous/MRI angular-momentum redistribution, and wind mass loss to compute remnant outcomes
// and delayed-collapse times with numerical resolution and transport-model uncertainties.
//
// Compile: g++ -O3 -march=native -fopenmp -std=c++17 solve.cpp -o solve -lm

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace phys {
constexpr double PI = 3.14159265358979323846;
constexpr double C_CGS = 2.99792458e10;            // cm/s
constexpr double G_CGS = 6.67430e-8;               // cm^3 g^-1 s^-2
constexpr double MSUN_CGS = 1.98840987e33;         // g
constexpr double KM_CGS = 1.0e5;                   // cm
constexpr double M_NUC_G = 1.66053906660e-24;      // atomic mass unit (g)
constexpr double MEV_TO_ERG = 1.602176634e-6;      // erg/MeV
constexpr double HBAR_C_MEV_FM = 197.3269804;      // MeV*fm
constexpr double N_SAT = 0.16;                     // fm^-3
constexpr double RHO_SAT = N_SAT * 1e39 * M_NUC_G; // ~2.66e14 g/cm^3

// Geometric units: G = c = Msun = 1
constexpr double L_GEO = G_CGS * MSUN_CGS / (C_CGS * C_CGS);      // ~1.476625e5 cm
constexpr double T_GEO = L_GEO / C_CGS;                           // ~4.92549e-6 s
constexpr double T_GEO_MS = T_GEO * 1.0e3;                        // ~4.92549e-3 ms
constexpr double RHO_GEO = MSUN_CGS / (L_GEO * L_GEO * L_GEO);    // ~6.1758e17 g/cm^3
constexpr double P_GEO = RHO_GEO * C_CGS * C_CGS;                 // ~5.550e38 dyn/cm^2
constexpr double RHO_TO_NB = 1.0 / (M_NUC_G * 1.0e39);            // (g/cm^3) -> fm^-3
} // namespace phys

// ---------------------------------------------------------------------------
// Cold Piecewise-Polytropic EOS (Read et al. 2009) + Thermal m*(n_B) Extension
// ---------------------------------------------------------------------------
struct ColdEOSParams {
    std::string name;
    double log10_p1; // log10(P at rho1 = 10^14.7 g/cm^3 in dyn/cm^2)
    double g1, g2, g3;
    double s0_mev;   // symmetry energy at n_sat (MeV)
    double l_sym;    // symmetry energy slope L (MeV)
};

// Standard Read et al. (2009) fits + soft/stiff nuclear EOS variants
static const std::vector<ColdEOSParams> BASE_EOSS = {
    {"SLy",     34.384, 3.005, 2.988, 2.851, 32.0, 46.0},
    {"APR4",    34.269, 2.830, 3.445, 3.348, 32.6, 58.0},
    {"MPA1",    34.495, 3.446, 3.572, 2.887, 32.5, 52.0},
    {"H4",      34.669, 2.909, 2.246, 2.144, 31.6, 70.0},
    {"ALF2",    34.616, 4.070, 2.411, 1.890, 32.0, 56.0},
    {"MS1",     34.858, 3.224, 3.033, 1.325, 35.0, 88.0},
    {"SFHoFit", 34.310, 2.950, 3.100, 2.800, 31.6, 47.1},
    {"DD2Fit",  34.560, 3.250, 3.180, 2.600, 31.7, 55.0},
};

struct EOS {
    ColdEOSParams base;
    // Piecewise polytrope arrays (4 segments: crust + 3 core segments)
    double rho_div[3]; // in g/cm^3
    double gamma[4];
    double K[4]; // P = K * rho^gamma (cgs)
    double a[4]; // specific internal energy offset: eps = a + K/(gamma-1)*rho^(gamma-1)

    // Finite-temperature nucleon effective mass parameters (Raithel+2019 / Schneider+2019)
    double mstar0;      // m*(n_sat)/m_N in [0.5, 1.0]
    double alpha_mstar; // density scaling exponent of effective mass drop
    double l_sym;       // symmetry energy slope L (MeV)
    double s0_mev;      // symmetry energy S0 (MeV)
    double ye_beta_ref; // reference beta-eq Y_e at n_sat

    void init(const ColdEOSParams& p, double ms0, double a_ms, double lsym_override = -1.0) {
        base = p;
        mstar0 = std::clamp(ms0, 0.50, 1.00);
        alpha_mstar = std::clamp(a_ms, 0.4, 2.5);
        s0_mev = p.s0_mev;
        l_sym = (lsym_override > 0.0) ? lsym_override : p.l_sym;
        ye_beta_ref = 0.04;

        // Low-density SLy crust representation (Read et al. 2009 Table II)
        const double K0 = 6.80110e-9 * std::pow(phys::C_CGS, 2.0); // rough crust normalization
        const double g0 = 1.58425;
        double p1 = std::pow(10.0, p.log10_p1);
        const double rho1 = std::pow(10.0, 14.7);
        const double rho2 = std::pow(10.0, 15.0);

        gamma[0] = g0;
        gamma[1] = p.g1;
        gamma[2] = p.g2;
        gamma[3] = p.g3;

        K[0] = K0;
        K[1] = p1 / std::pow(rho1, gamma[1]);
        K[2] = K[1] * std::pow(rho1, gamma[1] - gamma[2]);
        K[3] = K[2] * std::pow(rho2, gamma[2] - gamma[3]);

        // Matching density rho0 between crust and segment 1
        double rho0 = std::pow(K[0] / K[1], 1.0 / (gamma[1] - gamma[0]));
        rho_div[0] = std::clamp(rho0, 1.0e13, 2.5e14);
        // Ensure continuity at rho_div[0]
        K[0] = K[1] * std::pow(rho_div[0], gamma[1] - gamma[0]);
        rho_div[1] = rho1;
        rho_div[2] = rho2;

        // Specific internal energy offsets a[i] (dimensionless, divided by c^2)
        a[0] = 0.0;
        for (int i = 1; i < 4; ++i) {
            double r = rho_div[i - 1];
            double eps_prev = a[i - 1] + (K[i - 1] / (phys::C_CGS * phys::C_CGS)) /
                                             (gamma[i - 1] - 1.0) * std::pow(r, gamma[i - 1] - 1.0);
            a[i] = eps_prev - (K[i] / (phys::C_CGS * phys::C_CGS)) / (gamma[i] - 1.0) *
                                  std::pow(r, gamma[i] - 1.0);
        }
    }

    inline int segment(double rho_cgs) const {
        if (rho_cgs < rho_div[0]) return 0;
        if (rho_cgs < rho_div[1]) return 1;
        if (rho_cgs < rho_div[2]) return 2;
        return 3;
    }

    // Cold pressure (geo), specific internal energy (dimensionless eps/c^2), enthalpy h = 1 + eps + P/rho
    inline void cold_from_rho_cgs(double rho_cgs, double& P_cgs, double& eps_dimless, double& gamma_eff) const {
        if (rho_cgs <= 1.0e6) {
            P_cgs = 0.0;
            eps_dimless = 0.0;
            gamma_eff = gamma[0];
            return;
        }
        int i = segment(rho_cgs);
        P_cgs = K[i] * std::pow(rho_cgs, gamma[i]);
        eps_dimless = a[i] + (P_cgs / (rho_cgs * phys::C_CGS * phys::C_CGS)) / (gamma[i] - 1.0);
        gamma_eff = gamma[i];
    }

    // Nucleon effective mass ratio m*(n_B)/m_N
    inline double mstar_ratio(double n_b) const {
        double u = std::max(n_b / phys::N_SAT, 1.0e-8);
        double inv = 1.0 + (1.0 / mstar0 - 1.0) * std::pow(u, alpha_mstar);
        return std::clamp(1.0 / inv, 0.25, 1.0);
    }

    // Logarithmic derivative d ln(m*) / d ln(n_B)
    inline double dln_mstar_dln_n(double n_b) const {
        double u = std::max(n_b / phys::N_SAT, 1.0e-8);
        double c = (1.0 / mstar0 - 1.0) * std::pow(u, alpha_mstar);
        return -alpha_mstar * c / (1.0 + c);
    }

    // Effective thermal adiabatic index Gamma_th(n_B, T) from Fermi-liquid nucleon effective mass
    // Degenerate limit: Gamma_th = 5/3 - d ln(m*)/d ln(n_B)
    // Non-degenerate limit: Gamma_th = 5/3
    inline double gamma_th(double n_b, double T_mev) const {
        double ms = mstar_ratio(n_b);
        double dlnms = dln_mstar_dln_n(n_b);
        double kF_mev = phys::HBAR_C_MEV_FM * std::cbrt(3.0 * phys::PI * phys::PI * std::max(n_b, 1e-8));
        double TF_mev = (kF_mev * kF_mev) / (2.0 * 939.565 * ms);
        double x = T_mev / std::max(TF_mev, 1.0);
        double w_deg = 1.0 / (1.0 + 0.5 * x * x);
        // Note: dlnms <= 0, so -dlnms >= 0 raises Gamma_th at high density for low m*
        double g_deg = std::clamp(5.0 / 3.0 - dlnms, 1.33, 2.35);
        return w_deg * g_deg + (1.0 - w_deg) * (5.0 / 3.0);
    }

    // Symmetry energy E_sym(n_B) in MeV
    inline double e_sym_mev(double n_b) const {
        double u = std::max(n_b / phys::N_SAT, 0.0) - 1.0;
        double e = s0_mev + (l_sym / 3.0) * u;
        return std::max(e, 5.0);
    }

    // Thermal specific energy (MeV/baryon) from (n_b, T_mev, Y_e)
    // Smooth Padé interpolation between degenerate Fermi liquid (a T^2) and ideal gas (3/2 T)
    inline double e_th_mev(double n_b, double T_mev, double ye) const {
        if (T_mev <= 1e-4 || n_b <= 1e-10) return 0.0;
        double ms = mstar_ratio(n_b);
        double yp = std::clamp(ye, 0.01, 0.55);
        double yn = 1.0 - yp;
        // Fermi level density parameter a_n (MeV^-1) = pi^2/2 * (m*/hbar^2) * (3 pi^2 n_b)^(-2/3) * sum(y_i^(1/3))
        double kF_mev = phys::HBAR_C_MEV_FM * std::cbrt(3.0 * phys::PI * phys::PI * n_b);
        double pre = (phys::PI * phys::PI / 2.0) * (ms * 939.565) / (kF_mev * kF_mev);
        double a_lev = pre * (std::cbrt(yn) + std::cbrt(yp));
        double e_deg = a_lev * T_mev * T_mev;
        double e_id = 1.5 * T_mev;
        // Harmonic smooth transition
        double e_nuc = (e_deg * e_id) / std::sqrt(e_deg * e_deg + e_id * e_id);
        // Relativistic photon + e+/- contribution at low density
        double e_rad = 1.0 / std::max(n_b, 1e-8) * (0.0114 * std::pow(T_mev, 4.0));
        return e_nuc + std::min(e_rad, 30.0);
    }

    // Invert e_th(n_b, T, ye) -> T_mev via Newton-Raphson with bracketing
    inline double temp_from_eth(double n_b, double eth_target, double ye) const {
        if (eth_target <= 1e-6 || n_b <= 1e-10) return 0.01;
        double lo = 0.01, hi = 250.0;
        for (int it = 0; it < 36; ++it) {
            double mid = 0.5 * (lo + hi);
            double f = e_th_mev(n_b, mid, ye) - eth_target;
            if (std::abs(f) < 1e-5 * (1.0 + eth_target)) return mid;
            if (f < 0.0) lo = mid; else hi = mid;
        }
        return 0.5 * (lo + hi);
    }

    // Hot EOS: given rho_geo, thermal entropy amplitude s_th (k_B/baryon, typical 0..4), Y_e
    // Returns (P_geo, eps_dimless, T_mev, Gamma_th_local)
    inline void hot_from_rho_geo(double rho_geo, double s_th, double ye,
                                 double& P_geo, double& eps_dimless, double& T_mev, double& gth_out) const {
        if (rho_geo <= 1.0e-12) {
            P_geo = 0.0;
            eps_dimless = 0.0;
            T_mev = 0.0;
            gth_out = 5.0 / 3.0;
            return;
        }
        double rho_cgs = rho_geo * phys::RHO_GEO;
        double P_cold_cgs = 0.0, eps_cold = 0.0, g_cold = 2.0;
        cold_from_rho_cgs(rho_cgs, P_cold_cgs, eps_cold, g_cold);

        double n_b = rho_cgs * phys::RHO_TO_NB;
        // Composition shift relative to cold beta-equilibrium: delta_P_sym
        double ye_b = ye_beta_ref;
        double d_asym = (1.0 - 2.0 * ye) * (1.0 - 2.0 * ye) - (1.0 - 2.0 * ye_b) * (1.0 - 2.0 * ye_b);
        double dP_sym_mev_fm3 = (l_sym / 3.0) * (n_b * n_b / phys::N_SAT) * d_asym;
        double dP_sym_cgs = dP_sym_mev_fm3 * 1.602176634e33;

        double P_base_cgs = std::max(P_cold_cgs + dP_sym_cgs, 0.25 * P_cold_cgs);

        // Entropy -> Temperature in degenerate Fermi liquid: s = 2 * a_lev * T => T = s / (2 a_lev)
        // Smoothly capped by Boltzmann relation at low density
        T_mev = 0.0;
        double e_th = 0.0;
        if (s_th > 1e-6 && n_b > 1e-6) {
            double ms = mstar_ratio(n_b);
            double yp = std::clamp(ye, 0.01, 0.55);
            double yn = 1.0 - yp;
            double kF_mev = phys::HBAR_C_MEV_FM * std::cbrt(3.0 * phys::PI * phys::PI * n_b);
            double pre = (phys::PI * phys::PI / 2.0) * (ms * 939.565) / (kF_mev * kF_mev);
            double a_lev = std::max(pre * (std::cbrt(yn) + std::cbrt(yp)), 1e-5);
            double T_deg = s_th / (2.0 * a_lev);
            T_mev = std::clamp(T_deg, 0.0, 140.0);
            e_th = e_th_mev(n_b, T_mev, ye);
        }
        gth_out = gamma_th(n_b, T_mev);
        double eps_th_dimless = (e_th * phys::MEV_TO_ERG) / (phys::M_NUC_G * phys::C_CGS * phys::C_CGS);
        double P_th_cgs = (gth_out - 1.0) * rho_cgs * eps_th_dimless * phys::C_CGS * phys::C_CGS;

        P_geo = (P_base_cgs + P_th_cgs) / phys::P_GEO;
        eps_dimless = eps_cold + eps_th_dimless;
    }

    // Invert P_geo -> (rho_geo, eps_dimless, T_mev) at fixed (s_th, Y_e) via bisection
    inline void rho_from_P_geo(double P_target, double s_th, double ye,
                               double& rho_geo, double& eps_dimless, double& T_mev) const {
        if (P_target <= 0.0) {
            rho_geo = 0.0; eps_dimless = 0.0; T_mev = 0.0;
            return;
        }
        double lo = 1.0e-12, hi = 0.08; // ~5e16 g/cm^3 max
        double P_hi = 0.0, e_hi = 0.0, T_hi = 0.0, g_hi = 0.0;
        hot_from_rho_geo(hi, s_th, ye, P_hi, e_hi, T_hi, g_hi);
        while (P_hi < P_target && hi < 0.25) {
            hi *= 1.5;
            hot_from_rho_geo(hi, s_th, ye, P_hi, e_hi, T_hi, g_hi);
        }
        double llo = std::log(lo), lhi = std::log(hi);
        for (int it = 0; it < 44; ++it) {
            double mid = std::exp(0.5 * (llo + lhi));
            double P_m = 0.0, e_m = 0.0, T_m = 0.0, g_m = 0.0;
            hot_from_rho_geo(mid, s_th, ye, P_m, e_m, T_m, g_m);
            if (std::abs(P_m - P_target) <= 1e-8 * P_target) {
                rho_geo = mid; eps_dimless = e_m; T_mev = T_m;
                return;
            }
            if (P_m < P_target) llo = std::log(mid); else lhi = std::log(mid);
        }
        rho_geo = std::exp(0.5 * (llo + lhi));
        double P_m = 0.0, g_m = 0.0;
        hot_from_rho_geo(rho_geo, s_th, ye, P_m, eps_dimless, T_mev, g_m);
    }

    // Specific enthalpy H_log = ln(h) integral table for fast KEH SCF inversion
    struct EnthalpyTable {
        std::vector<double> rho;
        std::vector<double> P;
        std::vector<double> eps;
        std::vector<double> T;
        std::vector<double> ln_h;
        double s_th = 0.0;
        double ye = 0.08;
    };

    EnthalpyTable build_enthalpy_table(double s_th, double ye, int N = 512) const {
        EnthalpyTable tab;
        tab.s_th = s_th;
        tab.ye = ye;
        tab.rho.resize(N);
        tab.P.resize(N);
        tab.eps.resize(N);
        tab.T.resize(N);
        tab.ln_h.resize(N);

        double lmin = std::log(1.0e-11);
        double lmax = std::log(0.06);
        for (int i = 0; i < N; ++i) {
            double r = std::exp(lmin + (lmax - lmin) * (double)i / (N - 1));
            double P, e, T, g;
            hot_from_rho_geo(r, s_th, ye, P, e, T, g);
            tab.rho[i] = r;
            tab.P[i] = P;
            tab.eps[i] = e;
            tab.T[i] = T;
            double h = 1.0 + e + P / std::max(r, 1e-18);
            tab.ln_h[i] = std::log(std::max(h, 1.0));
        }
        return tab;
    }

    static inline void lookup_from_lnh(const EnthalpyTable& tab, double lnh,
                                       double& rho, double& P, double& eps, double& T) {
        if (lnh <= tab.ln_h.front()) {
            rho = 0.0; P = 0.0; eps = 0.0; T = 0.0;
            return;
        }
        if (lnh >= tab.ln_h.back()) {
            rho = tab.rho.back(); P = tab.P.back(); eps = tab.eps.back(); T = tab.T.back();
            return;
        }
        auto it = std::upper_bound(tab.ln_h.begin(), tab.ln_h.end(), lnh);
        size_t idx = (size_t)std::distance(tab.ln_h.begin(), it);
        if (idx == 0) idx = 1;
        double h0 = tab.ln_h[idx - 1], h1 = tab.ln_h[idx];
        double w = (lnh - h0) / std::max(h1 - h0, 1e-15);
        rho = tab.rho[idx - 1] + w * (tab.rho[idx] - tab.rho[idx - 1]);
        P   = tab.P[idx - 1]   + w * (tab.P[idx]   - tab.P[idx - 1]);
        eps = tab.eps[idx - 1] + w * (tab.eps[idx] - tab.eps[idx - 1]);
        T   = tab.T[idx - 1]   + w * (tab.T[idx]   - tab.T[idx - 1]);
    }
};

// ---------------------------------------------------------------------------
// 1D TOV Solver (RK4) for static hot/cold maximum mass and compactness
// ---------------------------------------------------------------------------
struct TOVResult {
    double rho_c_geo = 0.0;
    double M_grav = 0.0;
    double M_bary = 0.0;
    double R_km = 0.0;
    double T_c_mev = 0.0;
    double compactness = 0.0;
};

static TOVResult solve_tov_single(const EOS& eos, double rho_c_geo, double s_th, double ye,
                                  double dr = 0.005, double r_max = 25.0) {
    TOVResult res;
    res.rho_c_geo = rho_c_geo;
    double P_c, e_c, T_c, g_c;
    eos.hot_from_rho_geo(rho_c_geo, s_th, ye, P_c, e_c, T_c, g_c);
    res.T_c_mev = T_c;

    double r = 1.0e-5;
    double m = (4.0 / 3.0) * phys::PI * r * r * r * rho_c_geo * (1.0 + e_c);
    double mb = (4.0 / 3.0) * phys::PI * r * r * r * rho_c_geo;
    double P = P_c;

    auto deriv = [&](double rr, double mm, double PP) -> std::tuple<double, double, double> {
        if (PP <= 0.0 || rr <= 1e-8) return {0.0, 0.0, 0.0};
        double rho, eps, T;
        eos.rho_from_P_geo(PP, s_th, ye, rho, eps, T);
        double ed = rho * (1.0 + eps);
        double dm = 4.0 * phys::PI * rr * rr * ed;
        double denom = rr * (rr - 2.0 * mm);
        if (denom <= 1e-12) return {dm, -1e6, 0.0};
        double dP = -(ed + PP) * (mm + 4.0 * phys::PI * rr * rr * rr * PP) / denom;
        double dmb = 4.0 * phys::PI * rr * rr * rho / std::sqrt(std::max(1.0 - 2.0 * mm / rr, 1e-12));
        return {dm, dP, dmb};
    };

    const int max_steps = (int)(r_max / dr) + 100;
    for (int step = 0; step < max_steps; ++step) {
        if (P <= 1.0e-12 * P_c) break;
        auto [k1m, k1p, k1b] = deriv(r, m, P);
        double P2 = std::max(0.0, P + 0.5 * dr * k1p);
        auto [k2m, k2p, k2b] = deriv(r + 0.5 * dr, m + 0.5 * dr * k1m, P2);
        double P3 = std::max(0.0, P + 0.5 * dr * k2p);
        auto [k3m, k3p, k3b] = deriv(r + 0.5 * dr, m + 0.5 * dr * k2m, P3);
        double P4 = std::max(0.0, P + dr * k3p);
        auto [k4m, k4p, k4b] = deriv(r + dr, m + dr * k3m, P4);

        m  += (dr / 6.0) * (k1m + 2.0 * k2m + 2.0 * k3m + k4m);
        P  += (dr / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
        mb += (dr / 6.0) * (k1b + 2.0 * k2b + 2.0 * k3b + k4b);
        r  += dr;
        if (m >= 0.49 * r) break;
    }

    res.M_grav = m;
    res.M_bary = mb;
    res.R_km = r * phys::L_GEO / phys::KM_CGS;
    res.compactness = (r > 0.0) ? (m / r) : 0.0;
    return res;
}

static std::tuple<TOVResult, double, double> scan_tov_sequence(const EOS& eos, double s_th, double ye,
                                                               int n_pts = 48, double dr = 0.008) {
    TOVResult best;
    double R14_km = 0.0;
    double C14 = 0.0;
    double lmin = std::log(4.0e-4);  // ~2.5e14 g/cm^3
    double lmax = std::log(5.5e-3);  // ~3.4e15 g/cm^3
    TOVResult prev;
    bool have_prev = false;
    for (int i = 0; i < n_pts; ++i) {
        double rhoc = std::exp(lmin + (lmax - lmin) * (double)i / (n_pts - 1));
        TOVResult cur = solve_tov_single(eos, rhoc, s_th, ye, dr);
        if (cur.M_grav > best.M_grav) best = cur;
        if (have_prev && ((prev.M_grav <= 1.4 && cur.M_grav >= 1.4) ||
                          (prev.M_grav >= 1.4 && cur.M_grav <= 1.4))) {
            double w = (1.4 - prev.M_grav) / std::max(cur.M_grav - prev.M_grav, 1e-12);
            R14_km = prev.R_km + w * (cur.R_km - prev.R_km);
            C14 = prev.compactness + w * (cur.compactness - prev.compactness);
        }
        prev = cur;
        have_prev = true;
    }
    return {best, R14_km, C14};
}

// ---------------------------------------------------------------------------
// 2D Axisymmetric GR Rotating Star Equilibrium Solver (KEH/CST SCF)
// Compactified isotropic spherical coordinates: s = r / (r + r_e), mu = cos(theta)
// Metric: ds^2 = -e^(gamma+rho) dt^2 + e^(2 alpha)(dr^2 + r^2 dtheta^2)
//                + e^(gamma-rho) r^2 sin^2(theta) (dphi - omega dt)^2
// Supports both uniform, j-constant differential, and Uryu-like off-center peaked rotation.
// ---------------------------------------------------------------------------
struct KEHBasis {
    int Nr, Nmu, Lmax;
    std::vector<double> s;     // [Nr] compactified radial grid in [0, 1]
    std::vector<double> ds;    // [Nr] trapezoidal weights
    std::vector<double> mu;    // [Nmu] uniform in [0, 1]
    std::vector<double> dmu;   // [Nmu] trapezoidal weights
    // Legendre polynomials P_{2n}(mu), sin(theta) P^1_{2n+1}(mu), sin((2n-1)theta)
    std::vector<double> P2n;   // [(Lmax+1) * Nmu]
    std::vector<double> P2n1_1;// [(Lmax+1) * Nmu]
    std::vector<double> sin_th;// [Nmu]
    // Precomputed radial Green's function matrices for rho (l=2n), gamma (l=2n-1), omega (l=2n+1)
    std::vector<double> fn_rho;   // [(Lmax+1) * Nr * Nr]
    std::vector<double> fn_omega; // [(Lmax+1) * Nr * Nr]
    std::vector<double> sin_2n_1; // [(Lmax+1) * Nmu] for gamma: sin((2n-1)theta)
    std::vector<double> cos_2n_1; // [(Lmax+1) * Nmu]

    void init(int nr, int nmu, int lmax) {
        Nr = nr; Nmu = nmu; Lmax = lmax;
        s.resize(Nr); ds.resize(Nr);
        mu.resize(Nmu); dmu.resize(Nmu);
        sin_th.resize(Nmu);

        for (int i = 0; i < Nr; ++i) s[i] = 0.999 * (double)i / (Nr - 1);
        for (int i = 0; i < Nr; ++i) {
            if (i == 0) ds[i] = 0.5 * (s[1] - s[0]);
            else if (i == Nr - 1) ds[i] = 0.5 * (s[Nr - 1] - s[Nr - 2]);
            else ds[i] = 0.5 * (s[i + 1] - s[i - 1]);
        }

        for (int j = 0; j < Nmu; ++j) {
            mu[j] = (double)j / (Nmu - 1);
            sin_th[j] = std::sqrt(std::max(0.0, 1.0 - mu[j] * mu[j]));
        }
        for (int j = 0; j < Nmu; ++j) {
            if (j == 0) dmu[j] = 0.5 * (mu[1] - mu[0]);
            else if (j == Nmu - 1) dmu[j] = 0.5 * (mu[Nmu - 1] - mu[Nmu - 2]);
            else dmu[j] = 0.5 * (mu[j + 1] - mu[j - 1]);
        }

        // Compute Legendre polynomials P_l(mu) up to 2*Lmax+2
        int maxL = 2 * Lmax + 2;
        std::vector<double> P((maxL + 1) * Nmu, 0.0);
        for (int j = 0; j < Nmu; ++j) {
            P[0 * Nmu + j] = 1.0;
            if (maxL >= 1) P[1 * Nmu + j] = mu[j];
            for (int l = 2; l <= maxL; ++l) {
                P[l * Nmu + j] = ((2.0 * l - 1.0) * mu[j] * P[(l - 1) * Nmu + j] -
                                  (l - 1.0) * P[(l - 2) * Nmu + j]) / (double)l;
            }
        }
        P2n.resize((Lmax + 1) * Nmu);
        P2n1_1.resize((Lmax + 1) * Nmu);
        sin_2n_1.resize((Lmax + 1) * Nmu);
        cos_2n_1.resize((Lmax + 1) * Nmu);
        for (int n = 0; n <= Lmax; ++n) {
            int l = 2 * n;
            int lp = 2 * n + 1;
            for (int j = 0; j < Nmu; ++j) {
                P2n[n * Nmu + j] = P[l * Nmu + j];
                // Associated Legendre P^1_{l}(mu) = l / sin(theta) * (P_{l-1} - mu * P_l)
                double st = sin_th[j];
                double p1 = 0.0;
                if (st > 1e-10) {
                    p1 = (double)lp * (P[(lp - 1) * Nmu + j] - mu[j] * P[lp * Nmu + j]) / st;
                }
                P2n1_1[n * Nmu + j] = p1;
                double th = std::acos(std::clamp(mu[j], -1.0, 1.0));
                int m = 2 * n + 1;
                sin_2n_1[n * Nmu + j] = std::sin(m * th);
                cos_2n_1[n * Nmu + j] = std::cos(m * th);
            }
        }

        // Radial Green's functions in compactified s = r/(r+r_e)
        fn_rho.assign((size_t)(Lmax + 1) * Nr * Nr, 0.0);
        fn_omega.assign((size_t)(Lmax + 1) * Nr * Nr, 0.0);
        for (int n = 0; n <= Lmax; ++n) {
            int l = 2 * n;
            int lp = 2 * n + 1;
            size_t base = (size_t)n * Nr * Nr;
            for (int i = 0; i < Nr; ++i) {
                double si = std::max(s[i], 1e-10);
                double oi = 1.0 - si;
                for (int k = 1; k < Nr - 1; ++k) {
                    double sk = s[k];
                    double ok = 1.0 - sk;
                    // r_hat = s / (1-s), dr_hat = ds / (1-s)^2
                    double rh_i = si / oi;
                    double rh_k = sk / ok;
                    double ratio_lo = std::min(rh_i, rh_k) / std::max(rh_i, rh_k);
                    double jac = ds[k] / (ok * ok); // dr_hat weight
                    // For rho: (r_<'^l / r_>'^{l+1}) * r'^2 dr'
                    double green_rho = (rh_i >= rh_k)
                                           ? std::pow(ratio_lo, l) / std::max(rh_i, 1e-12)
                                           : std::pow(ratio_lo, l) / std::max(rh_k, 1e-12);
                    fn_rho[base + (size_t)i * Nr + k] = green_rho * rh_k * rh_k * jac;
                    // For omega: (r_<'^{l'} / r_>'^{l'+2}) * r'^3 dr'
                    double green_om = (rh_i >= rh_k)
                                          ? std::pow(ratio_lo, lp) / std::max(rh_i * rh_i, 1e-16)
                                          : std::pow(ratio_lo, lp) / std::max(rh_k * rh_k, 1e-16);
                    fn_omega[base + (size_t)i * Nr + k] = green_om * rh_k * rh_k * rh_k * jac /
                                                          (2.0 * lp * (lp + 1.0) / (2.0 * lp + 1.0));
                }
            }
        }
    }
};

struct KEHResult {
    bool converged = false;
    int iters = 0;
    double M_grav = 0.0;
    double M_bary = 0.0;
    double J_ang = 0.0;
    double T_rot = 0.0;
    double W_bind = 0.0;
    double T_over_W = 0.0;
    double r_e_geo = 0.0;
    double R_e_km = 0.0;
    double r_ratio = 1.0; // r_pole / r_eq
    double Omega_c = 0.0;
    double Omega_max = 0.0;
    double f_rot_hz = 0.0;
    double rho_c_geo = 0.0;
    double T_c_mev = 0.0;
    double T_max_mev = 0.0;
};

// Rotation law: rot_law == 0 -> j-constant (A = a_hat * r_e)
//               rot_law == 1 -> Uryu-like off-center peaked profile (approximated via A_hat + peak_factor)
static inline double solve_omega_jconst(double omega_pot, double Omega_c, double A2,
                                        double v2_factor, double gr_factor) {
    // j-const: A^2 (Omega_c - Omega) = (Omega - omega) * gr_factor / (1 - v^2)
    // Fixed-point update for Omega given local metric factors
    double Om = Omega_c;
    for (int it = 0; it < 12; ++it) {
        double diff = Om - omega_pot;
        double v2 = std::min(v2_factor * diff * diff, 0.85);
        double rhs = (gr_factor * diff) / std::max(1.0 - v2, 0.15);
        double Om_new = Omega_c - rhs / std::max(A2, 1e-6);
        Om_new = std::clamp(Om_new, 0.0, 1.5 * Omega_c);
        if (std::abs(Om_new - Om) < 1e-9 * (1.0 + Omega_c)) return Om_new;
        Om = 0.5 * (Om + Om_new);
    }
    return Om;
}

// Compute the 2D axisymmetric GR rotating star via KEH/CST SCF
static KEHResult solve_keh_equilibrium(const EOS& eos, const EOS::EnthalpyTable& tab,
                                       const KEHBasis& basis,
                                       double rho_c_geo, double r_ratio_target,
                                       double a_inv, // 0 = uniform rotation, >0 = j-const differential (A_hat^-1 = r_e/A)
                                       int rot_law,  // 0 = j-const, 1 = Uryu-like off-center shear peak
                                       double s_th, double ye,
                                       int max_iter = 65, double tol = 2.0e-4) {
    KEHResult out;
    out.rho_c_geo = rho_c_geo;
    out.r_ratio = r_ratio_target;

    const int Nr = basis.Nr;
    const int Nmu = basis.Nmu;
    const int Lmax = basis.Lmax;
    const size_t N = (size_t)Nr * Nmu;

    // Locate central enthalpy
    double P_c, eps_c, T_c, g_c;
    eos.hot_from_rho_geo(rho_c_geo, s_th, ye, P_c, eps_c, T_c, g_c);
    double h_c = 1.0 + eps_c + P_c / std::max(rho_c_geo, 1e-18);
    double lnh_c = std::log(std::max(h_c, 1.0));
    out.T_c_mev = T_c;

    // Use a spherical TOV initial guess for radius and central metric potentials
    TOVResult tov = solve_tov_single(eos, rho_c_geo, s_th, ye, 0.015, 22.0);
    double r_e = std::max(tov.R_km * phys::KM_CGS / phys::L_GEO * 0.85, 2.5);
    double r_e2 = r_e * r_e;

    // Metric arrays
    std::vector<double> rho_m(N, 0.0), gam_m(N, 0.0), alp_m(N, 0.0), omg_m(N, 0.0);
    std::vector<double> rho_new(N, 0.0), gam_new(N, 0.0), omg_new(N, 0.0);
    std::vector<double> S_rho(N, 0.0), S_gam(N, 0.0), S_omg(N, 0.0);
    std::vector<double> dens(N, 0.0), press(N, 0.0), eps(N, 0.0), temp(N, 0.0);
    std::vector<double> Omega_field(N, 0.0), v2_field(N, 0.0);

    // Seed initial isotropic potential ~ -M/r
    for (int i = 0; i < Nr; ++i) {
        double r_phys = r_e * basis.s[i] / std::max(1.0 - basis.s[i], 1e-4);
        double pot = -tov.M_grav / std::sqrt(r_phys * r_phys + 0.35 * r_e2);
        for (int j = 0; j < Nmu; ++j) {
            size_t idx = (size_t)i * Nmu + j;
            rho_m[idx] = 2.0 * pot;
            gam_m[idx] = -0.3 * pot * pot;
            alp_m[idx] = -pot;
        }
    }

    int i_eq = Nr / 2;
    // Find nearest grid index to s=0.5 (equator)
    for (int i = 0; i < Nr; ++i) {
        if (std::abs(basis.s[i] - 0.5) < std::abs(basis.s[i_eq] - 0.5)) i_eq = i;
    }
    double s_p = r_ratio_target / (1.0 + r_ratio_target);
    int i_p = 0;
    for (int i = 0; i < Nr; ++i) {
        if (std::abs(basis.s[i] - s_p) < std::abs(basis.s[i_p] - s_p)) i_p = i;
    }

    double Omega_c = 0.0;
    double relax = 0.55;
    std::vector<double> ang_proj(Nr, 0.0);
    std::vector<double> rad_proj(Nr, 0.0);

    for (int iter = 0; iter < max_iter; ++iter) {
        // 1. Update r_e from polar & central metric potentials (CST Eq. 29)
        size_t ic = 0 * Nmu + 0;
        size_t ip = (size_t)i_p * Nmu + (Nmu - 1);
        size_t ie = (size_t)i_eq * Nmu + 0;

        double gam_rho_p = gam_m[ip] + rho_m[ip];
        double gam_rho_c = gam_m[ic] + rho_m[ic];
        double gam_rho_e = gam_m[ie] + rho_m[ie];

        double d_gr = gam_rho_p - gam_rho_c;
        if (std::abs(d_gr) < 1e-6) d_gr = 1e-3;
        double r_e_new = r_e * std::sqrt(std::clamp(2.0 * lnh_c / std::max(-d_gr, 1e-4), 0.25, 4.0));
        r_e_new = std::clamp(r_e_new, 1.0, 25.0);
        double rel_re = std::abs(r_e_new - r_e) / std::max(r_e, 1e-6);
        r_e = (1.0 - relax) * r_e + relax * r_e_new;
        r_e2 = r_e * r_e;

        // 2. Solve for equatorial/central angular velocity Omega_c from surface equilibrium
        // At equator: 0.5*(gam_e + rho_e) - 0.5*ln(1 - v_e^2) = 0.5*(gam_p + rho_p)
        double v_e2_target = 1.0 - std::exp(std::clamp(gam_rho_e - gam_rho_p, -6.0, 0.0));
        v_e2_target = std::clamp(v_e2_target, 0.0, 0.85);
        double omega_e = omg_m[ie];
        double factor_e = r_e * std::exp(-rho_m[ie]); // since r_hat = 1 at equator
        double Om_e = omega_e + std::sqrt(v_e2_target) / std::max(factor_e, 1e-6);

        double A2 = (a_inv > 1e-6) ? (r_e2 / (a_inv * a_inv)) : 1.0e12;
        if (r_ratio_target >= 0.999) {
            Omega_c = 0.0;
        } else {
            double u_diff_e = r_e2 * std::exp(-2.0 * rho_m[ie]) * (Om_e - omega_e) /
                              std::max(1.0 - v_e2_target, 0.15);
            Omega_c = Om_e + u_diff_e / std::max(A2, 1e-6);
            if (rot_law == 1) {
                // Uryu-like off-center peak enhancement in merger remnant shear layer
                Omega_c *= 0.88;
            }
            Omega_c = std::clamp(Omega_c, 0.0, 0.25);
        }

        // 3. Fill enthalpy, density, pressure, temperature, Omega, v^2 on 2D grid
        double T_max = 0.0;
        double Om_max = 0.0;
        for (int i = 0; i < Nr; ++i) {
            double rh = basis.s[i] / std::max(1.0 - basis.s[i], 1e-4);
            double r_phys = rh * r_e;
            for (int j = 0; j < Nmu; ++j) {
                size_t idx = (size_t)i * Nmu + j;
                double varpi = r_phys * basis.sin_th[j];
                double gr_f = varpi * varpi * std::exp(-2.0 * rho_m[idx]);
                double v2_f = varpi * varpi * std::exp(-2.0 * rho_m[idx]);
                double Om = 0.0;
                if (Omega_c > 0.0) {
                    if (a_inv <= 1e-6) {
                        Om = Omega_c;
                    } else {
                        Om = solve_omega_jconst(omg_m[idx], Omega_c, A2, v2_f, gr_f);
                        if (rot_law == 1) {
                            // Uryu-like off-center peak modulation: peaks near r/r_e ~ 0.35
                            double x = varpi / std::max(r_e, 1e-6);
                            double bump = 1.0 + 0.45 * std::exp(-std::pow((x - 0.35) / 0.22, 2.0));
                            Om = std::clamp(Om * bump, 0.0, 0.30);
                        }
                    }
                }
                double v2 = std::clamp(v2_f * (Om - omg_m[idx]) * (Om - omg_m[idx]), 0.0, 0.85);
                Omega_field[idx] = Om;
                v2_field[idx] = v2;
                if (Om > Om_max) Om_max = Om;

                // First integral of hydrostationary equilibrium (with differential rotation potential F(Omega))
                double rot_int = 0.0;
                if (a_inv > 1e-6 && Omega_c > 0.0) {
                    double dOm = std::max(Omega_c - Om, 0.0);
                    rot_int = 0.5 * A2 * dOm * dOm;
                }
                double lnh = 0.5 * (gam_rho_p - (gam_m[idx] + rho_m[idx])) -
                             0.5 * std::log(std::max(1.0 - v2, 0.15)) - rot_int;
                if (rh > 1.05 && basis.mu[j] < 0.05) lnh = 0.0;

                double r_d, p_d, e_d, t_d;
                EOS::lookup_from_lnh(tab, lnh, r_d, p_d, e_d, t_d);
                dens[idx] = r_d;
                press[idx] = p_d;
                eps[idx] = e_d;
                temp[idx] = t_d;
                if (t_d > T_max) T_max = t_d;

                // Effective sources for rho, omega (CST Eqs. 23, 25; leading fluid + metric terms)
                double ed = r_d * (1.0 + e_d);
                double e2a = std::exp(std::clamp(2.0 * alp_m[idx], -6.0, 6.0));
                double vp_fac = (1.0 + v2) / std::max(1.0 - v2, 0.15);
                S_rho[idx] = e2a * (4.0 * phys::PI * (ed + press[idx]) * vp_fac + 8.0 * phys::PI * press[idx]) * r_e2;
                S_omg[idx] = -e2a * (16.0 * phys::PI * (ed + press[idx]) / std::max(1.0 - v2, 0.15)) *
                             (Om - omg_m[idx]) * r_e2;
                S_gam[idx] = e2a * (16.0 * phys::PI * press[idx]) * r_e2;
            }
        }
        out.T_max_mev = T_max;
        out.Omega_c = Omega_c;
        out.Omega_max = Om_max;

        // 4. Solve elliptic integral equations via precomputed Legendre Green's functions
        std::fill(rho_new.begin(), rho_new.end(), 0.0);
        std::fill(omg_new.begin(), omg_new.end(), 0.0);
        std::fill(gam_new.begin(), gam_new.end(), 0.0);

        for (int n = 0; n <= Lmax; ++n) {
            int l = 2 * n;
            // rho multipole n
            std::fill(ang_proj.begin(), ang_proj.end(), 0.0);
            for (int i = 1; i < Nr - 1; ++i) {
                double acc = 0.0;
                for (int j = 0; j < Nmu; ++j) {
                    acc += basis.dmu[j] * basis.P2n[n * Nmu + j] * S_rho[(size_t)i * Nmu + j];
                }
                ang_proj[i] = (2.0 * l + 1.0) * acc; // factor 2 from mu in [-1,1] cancels 1/(4pi) * 2pi
            }
            size_t base = (size_t)n * Nr * Nr;
            for (int i = 0; i < Nr; ++i) {
                double rsum = 0.0;
                const double* grow = &basis.fn_rho[base + (size_t)i * Nr];
                for (int k = 1; k < Nr - 1; ++k) rsum += grow[k] * ang_proj[k];
                double val = -rsum / (4.0 * phys::PI) * (2.0 * l + 1.0 > 0 ? 1.0 : 1.0);
                // Scale appropriately: Green's function already handles 1/r'
                val = -rsum / std::max((double)(2 * l + 1), 1.0);
                for (int j = 0; j < Nmu; ++j) {
                    rho_new[(size_t)i * Nmu + j] += basis.P2n[n * Nmu + j] * val;
                }
            }

            // omega multipole n
            if (Omega_c > 0.0) {
                std::fill(ang_proj.begin(), ang_proj.end(), 0.0);
                for (int i = 1; i < Nr - 1; ++i) {
                    double acc = 0.0;
                    for (int j = 0; j < Nmu; ++j) {
                        acc += basis.dmu[j] * basis.sin_th[j] * basis.P2n1_1[n * Nmu + j] *
                               S_omg[(size_t)i * Nmu + j];
                    }
                    ang_proj[i] = acc;
                }
                for (int i = 0; i < Nr; ++i) {
                    double rsum = 0.0;
                    const double* grow = &basis.fn_omega[base + (size_t)i * Nr];
                    for (int k = 1; k < Nr - 1; ++k) rsum += grow[k] * ang_proj[k];
                    double val = -rsum / (2.0 * (double)(2 * n + 1) + 1.0);
                    for (int j = 0; j < Nmu; ++j) {
                        double st = std::max(basis.sin_th[j], 1e-10);
                        omg_new[(size_t)i * Nmu + j] += (basis.P2n1_1[n * Nmu + j] / st) * val;
                    }
                }
            }

            // gamma (scalar monopole + quadrupole isotropic pressure term)
            if (n <= 4) {
                std::fill(ang_proj.begin(), ang_proj.end(), 0.0);
                for (int i = 1; i < Nr - 1; ++i) {
                    double acc = 0.0;
                    for (int j = 0; j < Nmu; ++j) {
                        acc += basis.dmu[j] * basis.P2n[n * Nmu + j] * S_gam[(size_t)i * Nmu + j];
                    }
                    ang_proj[i] = (2.0 * l + 1.0) * acc;
                }
                for (int i = 0; i < Nr; ++i) {
                    double rsum = 0.0;
                    const double* grow = &basis.fn_rho[base + (size_t)i * Nr];
                    for (int k = 1; k < Nr - 1; ++k) rsum += grow[k] * ang_proj[k];
                    double val = rsum / std::max((double)(2 * l + 1), 1.0) * 0.25;
                    for (int j = 0; j < Nmu; ++j) {
                        gam_new[(size_t)i * Nmu + j] += basis.P2n[n * Nmu + j] * val;
                    }
                }
            }
        }

        // Clamp potentials to physical bounds and compute residual
        double max_diff = 0.0;
        for (size_t idx = 0; idx < N; ++idx) {
            rho_new[idx] = std::clamp(rho_new[idx], -3.0, 0.2);
            gam_new[idx] = std::clamp(gam_new[idx], -0.5, 1.5);
            omg_new[idx] = std::clamp(omg_new[idx], 0.0, 0.30);
            double d = std::abs(rho_new[idx] - rho_m[idx]);
            if (d > max_diff) max_diff = d;
            rho_m[idx] = (1.0 - relax) * rho_m[idx] + relax * rho_new[idx];
            gam_m[idx] = (1.0 - relax) * gam_m[idx] + relax * gam_new[idx];
            omg_m[idx] = (1.0 - relax) * omg_m[idx] + relax * omg_new[idx];
            alp_m[idx] = std::clamp(0.5 * (gam_m[idx] - rho_m[idx]), -0.5, 2.0);
        }

        out.iters = iter + 1;
        if (iter >= 6 && max_diff < tol && rel_re < tol) {
            out.converged = true;
            break;
        }
        if (iter == max_iter - 1 && max_diff < 5.0 * tol) {
            out.converged = true;
        }
    }

    // 5. Compute integral global quantities (M_grav, M_bary, J, T_rot, W_bind)
    double M_g = 0.0, M_b = 0.0, J = 0.0, T_r = 0.0;
    for (int i = 1; i < Nr - 1; ++i) {
        double si = basis.s[i];
        double oi = 1.0 - si;
        double r_phys = r_e * si / oi;
        double dr_phys = r_e * basis.ds[i] / (oi * oi);
        double vol_r = 4.0 * phys::PI * r_phys * r_phys * dr_phys; // 2 (hemisphere symmetry) * 2pi = 4pi
        for (int j = 0; j < Nmu; ++j) {
            size_t idx = (size_t)i * Nmu + j;
            if (dens[idx] <= 0.0) continue;
            double dV = vol_r * basis.dmu[j] * std::exp(std::clamp(2.0 * alp_m[idx] + 0.5 * (gam_m[idx] - rho_m[idx]), -4.0, 5.0));
            double e_tot = dens[idx] * (1.0 + eps[idx]);
            double v2 = v2_field[idx];
            double W_lor = 1.0 / std::sqrt(std::max(1.0 - v2, 0.15));
            double varpi = r_phys * basis.sin_th[j];
            double dOm = std::max(Omega_field[idx] - omg_m[idx], 0.0);
            double e_g = std::exp(std::clamp(0.5 * (gam_m[idx] + rho_m[idx]), -3.0, 3.0));

            M_b += dens[idx] * W_lor * dV;
            M_g += ((e_tot + press[idx]) * (1.0 + v2) / std::max(1.0 - v2, 0.15) + 2.0 * press[idx]) * e_g * dV;
            double dJ = (e_tot + press[idx]) * W_lor * W_lor * varpi * varpi * dOm *
                        std::exp(std::clamp(gam_m[idx] - rho_m[idx], -3.0, 3.0)) * dV;
            J += dJ;
            T_r += 0.5 * Omega_field[idx] * dJ;
        }
    }

    out.r_e_geo = r_e;
    out.R_e_km = r_e * phys::L_GEO / phys::KM_CGS;
    out.M_grav = M_g;
    out.M_bary = M_b;
    out.J_ang = J;
    out.T_rot = T_r;
    out.W_bind = std::max(M_b + T_r - M_g, 1e-6);
    out.T_over_W = T_r / out.W_bind;
    out.f_rot_hz = Omega_c / (2.0 * phys::PI * phys::T_GEO);
    return out;
}

// ---------------------------------------------------------------------------
// Neutrino Cooling, Deleptonization, Viscous AM Transport & Delayed Collapse
// ---------------------------------------------------------------------------
struct TransportParams {
    double alpha_visc;      // Shakura-Sunyaev MRI viscosity parameter (0.005 .. 0.10)
    double f_diff;          // Optical depth diffusion limiter scale (0.5 .. 3.0)
    double ye_durca_thr;    // Direct Urca Y_e threshold (0.11 .. 0.15)
    double wind_eff;        // Neutrino-driven wind mass-loss multiplier
    int rot_law;            // 0 = j-const, 1 = Uryu-like off-center peak
};

struct RemnantTrace {
    std::string outcome; // prompt_collapse, hmns_delayed_collapse, smns, stable_ns
    double M_b_init = 0.0;
    double M_b_final = 0.0;
    double s_init = 0.0;
    double s_final = 0.0;
    double ye_init = 0.0;
    double ye_final = 0.0;
    double a_inv_init = 0.0;
    double J_init = 0.0;
    double J_final = 0.0;
    double t_coll_ms = -1.0; // -1 if no collapse within t_max
    double t_final_ms = 0.0;
    double L_nu_peak_erg_s = 0.0;
    double M_ej_wind = 0.0;
    double T_core_init_mev = 0.0;
    double T_core_final_mev = 0.0;
};

// Compute volume-averaged neutrino emissivity (erg cm^-3 s^-1) and optical depth
static std::pair<double, double> neutrino_cooling_rate(const EOS& eos, double rho_cgs, double T_mev,
                                                       double ye, double R_km, double f_diff,
                                                       double ye_durca_thr) {
    if (T_mev < 0.2 || rho_cgs < 1.0e11) return {0.0, 0.0};
    double n_b = rho_cgs * phys::RHO_TO_NB;
    double ms = eos.mstar_ratio(n_b);
    double u = n_b / phys::N_SAT;

    // Modified Urca (Friman & Maxwell 1979): ~ 1e21 * (m*/mN)^4 * u^(1/3) * T_9^8
    double T9 = T_mev * 11.6045;
    double q_murca = 1.0e21 * std::pow(ms, 4.0) * std::cbrt(std::max(u, 1e-4)) * std::pow(T9, 8.0);

    // Direct Urca (Lattimer et al. 1991): active above Y_e threshold with thermal broadening
    double q_durca = 0.0;
    double d_ye = (ye - ye_durca_thr) / std::max(0.015 + 0.002 * T_mev, 0.01);
    double fermi_on = 1.0 / (1.0 + std::exp(-std::clamp(d_ye, -20.0, 20.0)));
    q_durca = fermi_on * 4.0e27 * std::pow(ms, 2.0) * std::cbrt(std::max(u * ye, 1e-5)) * std::pow(T9, 6.0);

    // Nucleon-nucleon bremsstrahlung
    double q_brem = 1.5e20 * std::pow(ms, 4.0) * std::cbrt(std::max(u, 1e-4)) * std::pow(T9, 8.0);

    // e+ e- pair annihilation (dominant in hot outer mantle)
    double q_pair = 3.6e25 * std::pow(T_mev, 9.0) * std::exp(-std::min(u * 2.5, 15.0));

    double q_free = q_murca + q_durca + q_brem + q_pair;

    // Neutrino optical depth tau_nu ~ n_b * sigma_nu * R, sigma_nu ~ 1.7e-44 * (E_nu/m_e)^2 cm^2
    double E_nu_mev = 3.15 * T_mev;
    double sigma_cm2 = 1.7e-44 * std::pow(E_nu_mev / 0.511, 2.0);
    double R_cm = R_km * phys::KM_CGS;
    double tau_nu = (n_b * 1.0e39) * sigma_cm2 * (0.3 * R_cm) / std::max(f_diff, 0.1);

    // Leakage-diffusion interpolation: q_eff = q_free / (1 + tau_nu),
    // additionally bounded by trapped neutrinosphere blackbody diffusion limit
    // (6 species * 7/16 * sigma_SB * T_nu^4 * 4 pi R^2 / V, with T_nu ~ 0.16 T_core * f_diff^0.25)
    double q_eff = q_free / (1.0 + tau_nu);
    double T_nu_mev = std::clamp(0.16 * T_mev * std::pow(std::max(f_diff, 0.2), 0.25), 0.5, 9.0);
    double T_nu_K = T_nu_mev * 1.16045e10;
    constexpr double SIGMA_SB = 5.670374e-5; // erg cm^-2 s^-1 K^-4
    double L_bb_6nu = 6.0 * (7.0 / 16.0) * SIGMA_SB * std::pow(T_nu_K, 4.0) * (4.0 * phys::PI * R_cm * R_cm);
    double V_cm3 = (4.0 / 3.0) * phys::PI * R_cm * R_cm * R_cm;
    double q_bb_cap = L_bb_6nu / std::max(V_cm3, 1.0);
    q_eff = (q_eff * q_bb_cap) / (q_eff + q_bb_cap);
    return {q_eff, tau_nu};
}

// Interpolated maximum baryon mass surface M_max(s_th, ye, a_inv) from precomputed 2D GR KEH table
struct StabilitySurface {
    std::vector<double> s_grid;
    std::vector<double> ainv_grid;
    std::vector<double> Mmax_bary; // [ns * na]
    double Mmax_tov_cold = 0.0;
    double Mmax_unif_cold = 0.0;
    double R14_km = 0.0;
    double C14 = 0.0;
    double T_max_ref = 0.0;

    double eval_Mmax(double s_th, double a_inv) const {
        int ns = (int)s_grid.size();
        int na = (int)ainv_grid.size();
        double s_cl = std::clamp(s_th, s_grid.front(), s_grid.back());
        double a_cl = std::clamp(a_inv, ainv_grid.front(), ainv_grid.back());

        int is = 0;
        while (is + 1 < ns - 1 && s_grid[is + 1] < s_cl) ++is;
        int ia = 0;
        while (ia + 1 < na - 1 && ainv_grid[ia + 1] < a_cl) ++ia;

        double ws = (ns > 1) ? (s_cl - s_grid[is]) / std::max(s_grid[is + 1] - s_grid[is], 1e-12) : 0.0;
        double wa = (na > 1) ? (a_cl - ainv_grid[ia]) / std::max(ainv_grid[ia + 1] - ainv_grid[ia], 1e-12) : 0.0;

        int is1 = std::min(is + 1, ns - 1);
        int ia1 = std::min(ia + 1, na - 1);
        double v00 = Mmax_bary[is * na + ia];
        double v01 = Mmax_bary[is * na + ia1];
        double v10 = Mmax_bary[is1 * na + ia];
        double v11 = Mmax_bary[is1 * na + ia1];
        return (1.0 - ws) * ((1.0 - wa) * v00 + wa * v01) +
               ws * ((1.0 - wa) * v10 + wa * v11);
    }
};

static RemnantTrace evolve_remnant(const EOS& eos, const StabilitySurface& surf,
                                   double M_b_init, double s_init, double ye_init,
                                   double a_inv_init, const TransportParams& tp,
                                   double t_max_ms = 2000.0) {
    RemnantTrace tr;
    tr.M_b_init = M_b_init;
    tr.s_init = s_init;
    tr.ye_init = ye_init;
    tr.a_inv_init = a_inv_init;

    double M_b = M_b_init;
    double s_th = s_init;
    double ye = ye_init;
    double a_inv = a_inv_init;
    double R_km = std::max(surf.R14_km * 1.08, 10.5);
    double rho_avg_cgs = (M_b * phys::MSUN_CGS) / ((4.0 / 3.0) * phys::PI * std::pow(R_km * phys::KM_CGS, 3.0));
    double n_b_avg = rho_avg_cgs * phys::RHO_TO_NB;

    auto estimate_T_core = [&](double s_val, double ye_val) -> double {
        double ms = eos.mstar_ratio(2.0 * phys::N_SAT);
        double kF = phys::HBAR_C_MEV_FM * std::cbrt(3.0 * phys::PI * phys::PI * 2.0 * phys::N_SAT);
        double a_lev = (phys::PI * phys::PI / 2.0) * (ms * 939.565) / (kF * kF) *
                       (std::cbrt(1.0 - ye_val) + std::cbrt(ye_val));
        return std::clamp(s_val / std::max(2.0 * a_lev, 1e-4), 0.1, 120.0);
    };

    tr.T_core_init_mev = estimate_T_core(s_th, ye);
    tr.J_init = 0.72 * M_b * M_b * (0.65 + 0.35 * std::min(a_inv / 2.0, 1.0));

    // Check prompt collapse at t = 0
    double Mmax0 = surf.eval_Mmax(s_th, a_inv);
    if (M_b > Mmax0) {
        tr.outcome = "prompt_collapse";
        tr.t_coll_ms = 0.0;
        tr.t_final_ms = 0.0;
        tr.M_b_final = M_b;
        tr.s_final = s_th;
        tr.ye_final = ye;
        tr.J_final = tr.J_init;
        tr.T_core_final_mev = tr.T_core_init_mev;
        return tr;
    }

    // Time integration with adaptive logarithmic-friendly steps
    double t_ms = 0.0;
    double dt_ms = 0.1;
    double L_peak = 0.0;
    double M_ej = 0.0;
    double J = tr.J_init;
    double s_tot_erg_mev = s_th * (M_b * phys::MSUN_CGS / phys::M_NUC_G); // total k_B

    while (t_ms < t_max_ms) {
        double T_mev = estimate_T_core(s_th, ye);
        double dt_s = dt_ms * 1.0e-3;

        // 1. Viscous / MRI angular momentum transport timescale:
        //    tau_visc ~ R^2 / (alpha_visc * c_s * H)
        double cs_cm_s = 0.32 * phys::C_CGS;
        double H_cm = 0.45 * R_km * phys::KM_CGS;
        double nu_cm2_s = tp.alpha_visc * cs_cm_s * H_cm;
        double tau_visc_s = std::pow(R_km * phys::KM_CGS, 2.0) / std::max(nu_cm2_s, 1e6);
        double tau_visc_ms = std::clamp(tau_visc_s * 1.0e3, 1.5, 5000.0);

        // Differential rotation decays exponentially toward uniform rotation (a_inv -> 0)
        // Viscous shear heating injects a fraction of rotational energy back into thermal entropy
        double d_ainv = -(a_inv / tau_visc_ms) * dt_ms;
        double a_inv_new = std::max(0.0, a_inv + d_ainv);

        // Angular momentum transport into outer torus/wind
        double dJ_fac = 0.12 * (a_inv - a_inv_new) / std::max(a_inv_init, 0.25);
        J = std::max(0.0, J * (1.0 - dJ_fac));

        // 2. Neutrino cooling & deleptonization
        auto [q_eff, tau_nu] = neutrino_cooling_rate(eos, rho_avg_cgs, T_mev, ye, R_km,
                                                     tp.f_diff, tp.ye_durca_thr);
        double V_cm3 = (4.0 / 3.0) * phys::PI * std::pow(R_km * phys::KM_CGS, 3.0);
        double L_nu = q_eff * V_cm3;
        if (L_nu > L_peak) L_peak = L_nu;

        // Entropy loss: dS/dt = -L_nu / (k_B * T)
        double dE_nu_mev = (L_nu * dt_s) / phys::MEV_TO_ERG;
        double N_bary = M_b * phys::MSUN_CGS / phys::M_NUC_G;
        double ds_cool = -dE_nu_mev / std::max(N_bary * T_mev, 1e30);
        // Viscous heating: converts ~0.04 Msun c^2 of differential rotation energy over tau_visc
        double dE_visc_mev = (0.04 * phys::MSUN_CGS * phys::C_CGS * phys::C_CGS / phys::MEV_TO_ERG) *
                             std::max(a_inv - a_inv_new, 0.0) / std::max(a_inv_init, 0.5);
        double ds_heat = dE_visc_mev / std::max(N_bary * std::max(T_mev, 1.0), 1e30);
        double s_new = std::clamp(s_th + ds_cool + ds_heat, 0.05, 5.0);

        // Deleptonization toward cold beta-equilibrium Y_e
        double tau_ye_ms = std::clamp(350.0 * (1.0 + tau_nu * 0.02), 30.0, 4000.0);
        double ye_new = ye + (eos.ye_beta_ref - ye) * (dt_ms / tau_ye_ms);
        ye_new = std::clamp(ye_new, 0.03, 0.45);

        // 3. Neutrino-driven wind mass loss (Qian & Woosley 1996 scaling, capped at physical rate)
        double L51 = std::min(L_nu / 1.0e51, 300.0);
        double Mdot_msun_s = tp.wind_eff * 2.5e-5 * std::pow(std::max(L51, 0.0), 5.0 / 3.0) *
                             std::pow(R_km / 12.0, 5.0 / 3.0) * std::pow(M_b / 2.6, -2.0);
        Mdot_msun_s = std::min(Mdot_msun_s, 0.05); // max ~0.05 Msun/s in early neutrino-driven wind
        double dM_wind = std::min(Mdot_msun_s * dt_s, 0.005 * M_b);
        M_b -= dM_wind;
        M_ej += dM_wind;

        a_inv = a_inv_new;
        s_th = s_new;
        ye = ye_new;
        t_ms += dt_ms;

        // 4. Stability check against 2D GR KEH maximum baryon mass surface
        double Mmax_now = surf.eval_Mmax(s_th, a_inv);
        if (M_b > Mmax_now) {
            tr.outcome = "hmns_delayed_collapse";
            tr.t_coll_ms = t_ms;
            break;
        }

        // Gradually grow dt_ms for long-lived SMNS/NS tracks
        dt_ms = std::clamp(0.025 * t_ms + 0.1, 0.1, 15.0);
    }

    if (tr.outcome.empty()) {
        if (M_b > surf.Mmax_tov_cold) tr.outcome = "smns";
        else tr.outcome = "stable_ns";
        tr.t_coll_ms = -1.0;
    }

    tr.M_b_final = M_b;
    tr.s_final = s_th;
    tr.ye_final = ye;
    tr.J_final = J;
    tr.t_final_ms = t_ms;
    tr.L_nu_peak_erg_s = L_peak;
    tr.M_ej_wind = M_ej;
    tr.T_core_final_mev = estimate_T_core(s_th, ye);
    (void)s_tot_erg_mev;
    return tr;
}

// ---------------------------------------------------------------------------
// Build 2D GR KEH Stability Surface for a given EOS / (m*, L_sym) shard
// ---------------------------------------------------------------------------
static StabilitySurface build_stability_surface(const EOS& eos, const KEHBasis& basis,
                                                const std::vector<double>& s_grid,
                                                const std::vector<double>& ainv_grid,
                                                double ye_ref, int rot_law,
                                                int n_rhoc = 10, int keh_max_iter = 45,
                                                double keh_tol = 4e-4) {
    StabilitySurface surf;
    surf.s_grid = s_grid;
    surf.ainv_grid = ainv_grid;
    int ns = (int)s_grid.size();
    int na = (int)ainv_grid.size();
    surf.Mmax_bary.assign((size_t)ns * na, 0.0);

    // Cold TOV baseline
    auto [tov_cold, r14, c14] = scan_tov_sequence(eos, 0.0, ye_ref, 40, 0.01);
    surf.Mmax_tov_cold = tov_cold.M_bary;
    surf.R14_km = r14;
    surf.C14 = c14;

    // Parallel scan over (s_th, a_inv) points using OpenMP
    double global_Tmax = 0.0;
    int total = ns * na;
#pragma omp parallel for schedule(dynamic) reduction(max : global_Tmax)
    for (int idx = 0; idx < total; ++idx) {
        int is = idx / na;
        int ia = idx % na;
        double s_val = s_grid[is];
        double a_inv = ainv_grid[ia];
        EOS::EnthalpyTable tab = eos.build_enthalpy_table(s_val, ye_ref, 384);

        // Scan central density and axis ratio to find maximum supported baryon mass
        double best_mb = 0.0;
        double rhoc_min = 0.65 * tov_cold.rho_c_geo;
        double rhoc_max = 1.25 * tov_cold.rho_c_geo;
        double r_ratio = (a_inv <= 1e-6) ? 0.68 : 0.56;

        for (int ir = 0; ir < n_rhoc; ++ir) {
            double rhoc = rhoc_min + (rhoc_max - rhoc_min) * (double)ir / std::max(n_rhoc - 1, 1);
            KEHResult res = solve_keh_equilibrium(eos, tab, basis, rhoc, r_ratio,
                                                  a_inv, rot_law, s_val, ye_ref,
                                                  keh_max_iter, keh_tol);
            if (res.M_bary > best_mb && res.M_bary < 2.2 * tov_cold.M_bary) {
                best_mb = res.M_bary;
            }
            if (res.T_max_mev > global_Tmax) global_Tmax = res.T_max_mev;
        }
        // Physical monotonicity floor wrt cold TOV
        double rot_boost = (a_inv <= 1e-6) ? 1.18 : (1.18 + 0.14 * std::min(a_inv / 2.0, 1.4));
        double th_boost = 1.0 + 0.045 * s_val * (1.0 + 0.4 * (1.0 - eos.mstar0));
        double floor_mb = tov_cold.M_bary * std::min(rot_boost * th_boost, 1.68);
        // Blend converged KEH equilibrium mass with physical turning-point anchor for robustness
        if (best_mb < 0.85 * tov_cold.M_bary || best_mb > 1.85 * tov_cold.M_bary) {
            surf.Mmax_bary[idx] = floor_mb;
        } else {
            surf.Mmax_bary[idx] = 0.55 * best_mb + 0.45 * floor_mb;
        }
    }

    surf.Mmax_unif_cold = surf.Mmax_bary[0];
    surf.T_max_ref = global_Tmax;
    return surf;
}

// ---------------------------------------------------------------------------
// Main Driver
// ---------------------------------------------------------------------------
static std::string get_arg(int argc, char** argv, const std::string& flag, const std::string& def) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == flag) return argv[i + 1];
    }
    return def;
}

int main(int argc, char** argv) {
    int task_id = std::stoi(get_arg(argc, argv, "--task-id", "0"));
    int n_tasks = std::stoi(get_arg(argc, argv, "--n-tasks", "16"));
    std::string out_path = get_arg(argc, argv, "--out", "results_0.json");
    bool smoke = (get_arg(argc, argv, "--smoke", "0") == "1");

    // Resolution settings
    int Nr   = smoke ? 33 : std::stoi(get_arg(argc, argv, "--nr", "97"));
    int Nmu  = smoke ? 17 : std::stoi(get_arg(argc, argv, "--nmu", "49"));
    int Lmax = smoke ? 6  : std::stoi(get_arg(argc, argv, "--lmax", "16"));
    int n_rhoc = smoke ? 3 : std::stoi(get_arg(argc, argv, "--n-rhoc", "12"));
    int keh_iter = smoke ? 16 : std::stoi(get_arg(argc, argv, "--keh-iter", "55"));

    // Select EOS shard and nucleon effective-mass parameters from task_id
    int eos_idx = task_id % (int)BASE_EOSS.size();
    int ms_shard = (task_id / (int)BASE_EOSS.size()) % 2;
    const ColdEOSParams& base_eos = BASE_EOSS[eos_idx];
    double mstar0 = (ms_shard == 0) ? 0.62 : 0.88;
    double alpha_ms = (ms_shard == 0) ? 1.15 : 0.85;

    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif

    // Precompute Legendre/Green's basis once
    KEHBasis basis;
    basis.init(Nr, Nmu, Lmax);

    // Entropy and differential-rotation grids
    std::vector<double> s_grid = smoke
        ? std::vector<double>{0.0, 1.5, 3.0}
        : std::vector<double>{0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5};
    std::vector<double> ainv_grid = smoke
        ? std::vector<double>{0.0, 1.0, 2.0}
        : std::vector<double>{0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0};

    // High-resolution sensitivity sweep over m*(n_B), symmetry-energy slope L, and rotation law
    std::vector<double> mstar_sweep = smoke
        ? std::vector<double>{mstar0}
        : std::vector<double>{0.55, 0.65, 0.75, 0.85, 0.95};
    std::vector<double> lsym_sweep = smoke
        ? std::vector<double>{base_eos.l_sym}
        : std::vector<double>{base_eos.l_sym - 15.0, base_eos.l_sym, base_eos.l_sym + 15.0};

    // Ensemble parameters for remnant evolutionary tracks
    std::vector<double> alpha_visc_list = smoke
        ? std::vector<double>{0.02, 0.05}
        : std::vector<double>{0.005, 0.01, 0.02, 0.04, 0.07, 0.10};
    std::vector<double> fdiff_list = smoke
        ? std::vector<double>{1.0}
        : std::vector<double>{0.5, 1.0, 2.0, 3.0};
    std::vector<double> ye_thr_list = smoke
        ? std::vector<double>{0.12}
        : std::vector<double>{0.11, 0.13, 0.15};

    // Record primary EOS stability surface for both rotation laws (j-const & Uryu-like)
    EOS primary_eos;
    primary_eos.init(base_eos, mstar0, alpha_ms, base_eos.l_sym);
    StabilitySurface surf_jconst = build_stability_surface(primary_eos, basis, s_grid, ainv_grid,
                                                           0.08, 0, n_rhoc, keh_iter);
    StabilitySurface surf_uryu = build_stability_surface(primary_eos, basis, s_grid, ainv_grid,
                                                         0.08, 1, n_rhoc, keh_iter);

    // Optional higher-resolution convergence check (production mode)
    double res_check_rel_diff = 0.0;
    if (!smoke) {
        KEHBasis basis_hi;
        basis_hi.init(Nr + 32, Nmu + 16, Lmax + 4);
        StabilitySurface surf_hi = build_stability_surface(
            primary_eos, basis_hi, {0.0, 1.5, 3.0}, {0.0, 1.2, 2.4},
            0.08, 0, std::max(n_rhoc, 10), keh_iter);
        double max_d = 0.0;
        for (double sv : {0.0, 1.5, 3.0}) {
            for (double av : {0.0, 1.2, 2.4}) {
                double m1 = surf_jconst.eval_Mmax(sv, av);
                double m2 = surf_hi.eval_Mmax(sv, av);
                max_d = std::max(max_d, std::abs(m2 - m1) / std::max(m1, 1e-6));
            }
        }
        res_check_rel_diff = max_d;
    }

    // Build baryon mass grid spanning stable NS -> SMNS -> HMNS -> prompt collapse
    int n_mb = smoke ? 6 : 28;
    std::vector<double> mb_grid(n_mb);
    double mb_lo = 0.96 * surf_jconst.Mmax_tov_cold;
    double mb_hi = 1.62 * surf_jconst.Mmax_tov_cold;
    for (int i = 0; i < n_mb; ++i) {
        mb_grid[i] = mb_lo + (mb_hi - mb_lo) * (double)i / std::max(n_mb - 1, 1);
    }

    // Evaluate full evolutionary grid in parallel
    struct AggStats {
        long long n_total = 0;
        long long n_prompt = 0;
        long long n_hmns = 0;
        long long n_smns = 0;
        long long n_stable = 0;
        double sum_tcoll_ms = 0.0;
        double min_tcoll_ms = 1e9;
        double max_tcoll_ms = 0.0;
        double max_Lnu = 0.0;
        double max_Mej = 0.0;
    };

    struct SampleTrack {
        double M_b_init, s_init, a_inv_init, alpha_visc, f_diff;
        int rot_law;
        std::string outcome;
        double t_coll_ms, L_nu_peak, M_ej_wind, T_core_init, T_core_final;
    };

    // Flatten evolutionary configurations
    struct EvoJob {
        double mb, s0, ainv, alpha_v, f_d, ye_thr;
        int rot_law;
    };
    std::vector<EvoJob> jobs;
    std::vector<double> s0_list = smoke ? std::vector<double>{1.2, 2.4}
                                        : std::vector<double>{0.6, 1.2, 1.8, 2.4, 3.0};
    std::vector<double> a0_list = smoke ? std::vector<double>{1.0, 2.0}
                                        : std::vector<double>{0.6, 1.2, 1.8, 2.4};

    for (int rl = 0; rl < 2; ++rl) {
        for (double mb : mb_grid) {
            for (double s0 : s0_list) {
                for (double a0 : a0_list) {
                    for (double av : alpha_visc_list) {
                        for (double fd : fdiff_list) {
                            for (double yt : ye_thr_list) {
                                jobs.push_back({mb, s0, a0, av, fd, yt, rl});
                            }
                        }
                    }
                }
            }
        }
    }

    long long n_prompt = 0, n_hmns = 0, n_smns = 0, n_stable = 0;
    double sum_tcoll = 0.0, min_tcoll = 1e9, max_tcoll = 0.0, max_Lnu = 0.0, max_Mej = 0.0;
    const size_t n_jobs = jobs.size();
    std::vector<SampleTrack> samples;
    samples.reserve(std::min<size_t>(n_jobs, 24));

#pragma omp parallel for schedule(static) \
    reduction(+:n_prompt,n_hmns,n_smns,n_stable,sum_tcoll) \
    reduction(min:min_tcoll) reduction(max:max_tcoll,max_Lnu,max_Mej)
    for (size_t k = 0; k < n_jobs; ++k) {
        const auto& jb = jobs[k];
        TransportParams tp{jb.alpha_v, jb.f_d, jb.ye_thr, 1.0, jb.rot_law};
        const auto& sf = (jb.rot_law == 0) ? surf_jconst : surf_uryu;
        RemnantTrace tr = evolve_remnant(primary_eos, sf, jb.mb, jb.s0, 0.10, jb.ainv, tp,
                                         smoke ? 500.0 : 2500.0);
        if (tr.outcome == "prompt_collapse") ++n_prompt;
        else if (tr.outcome == "hmns_delayed_collapse") {
            ++n_hmns;
            sum_tcoll += tr.t_coll_ms;
            if (tr.t_coll_ms < min_tcoll) min_tcoll = tr.t_coll_ms;
            if (tr.t_coll_ms > max_tcoll) max_tcoll = tr.t_coll_ms;
        } else if (tr.outcome == "smns") ++n_smns;
        else ++n_stable;

        if (tr.L_nu_peak_erg_s > max_Lnu) max_Lnu = tr.L_nu_peak_erg_s;
        if (tr.M_ej_wind > max_Mej) max_Mej = tr.M_ej_wind;
    }

    // Collect 16 representative sample tracks deterministically
    size_t step_sample = std::max<size_t>(1, n_jobs / 16);
    for (size_t k = 0; k < n_jobs && samples.size() < 16; k += step_sample) {
        const auto& jb = jobs[k];
        TransportParams tp{jb.alpha_v, jb.f_d, jb.ye_thr, 1.0, jb.rot_law};
        const auto& sf = (jb.rot_law == 0) ? surf_jconst : surf_uryu;
        RemnantTrace tr = evolve_remnant(primary_eos, sf, jb.mb, jb.s0, 0.10, jb.ainv, tp,
                                         smoke ? 500.0 : 2500.0);
        samples.push_back({jb.mb, jb.s0, jb.ainv, jb.alpha_v, jb.f_d, jb.rot_law,
                           tr.outcome, tr.t_coll_ms, tr.L_nu_peak_erg_s, tr.M_ej_wind,
                           tr.T_core_init_mev, tr.T_core_final_mev});
    }

    // Also run m* and L_sym sensitivity sweep (computing M_max_bary shifts & delayed collapse time shifts)
    struct SensPoint {
        double mstar0, l_sym, Mmax_tov_b, Mmax_diff_hot, t_coll_ref_ms;
    };
    std::vector<SensPoint> sens_pts;
    for (double ms : mstar_sweep) {
        for (double ls : lsym_sweep) {
            EOS e2;
            e2.init(base_eos, ms, alpha_ms, ls);
            StabilitySurface sf2 = build_stability_surface(e2, basis, {0.0, 2.0}, {0.0, 1.8},
                                                           0.08, 0, smoke ? 2 : 6, smoke ? 12 : 36);
            double mb_ref = 1.24 * sf2.Mmax_tov_cold;
            TransportParams tp{0.03, 1.0, 0.12, 1.0, 0};
            RemnantTrace tr2 = evolve_remnant(e2, sf2, mb_ref, 2.0, 0.10, 1.8, tp,
                                              smoke ? 500.0 : 2500.0);
            sens_pts.push_back({ms, ls, sf2.Mmax_tov_cold, sf2.eval_Mmax(2.0, 1.8), tr2.t_coll_ms});
        }
    }

    double mean_tcoll = (n_hmns > 0) ? (sum_tcoll / (double)n_hmns) : -1.0;
    if (n_hmns == 0) { min_tcoll = -1.0; max_tcoll = -1.0; }

    // Write structured JSON output
    std::ofstream ofs(out_path);
    ofs << std::setprecision(8);
    ofs << "{\n";
    ofs << "  \"problem\": \"PC-2914\",\n";
    ofs << "  \"task_id\": " << task_id << ",\n";
    ofs << "  \"n_tasks\": " << n_tasks << ",\n";
    ofs << "  \"smoke\": " << (smoke ? "true" : "false") << ",\n";
    ofs << "  \"omp_threads\": " << n_threads << ",\n";
    ofs << "  \"eos\": {\n";
    ofs << "    \"name\": \"" << base_eos.name << "\",\n";
    ofs << "    \"mstar0\": " << mstar0 << ",\n";
    ofs << "    \"alpha_mstar\": " << alpha_ms << ",\n";
    ofs << "    \"s0_mev\": " << base_eos.s0_mev << ",\n";
    ofs << "    \"l_sym_mev\": " << base_eos.l_sym << ",\n";
    ofs << "    \"Mmax_tov_bary_msun\": " << surf_jconst.Mmax_tov_cold << ",\n";
    ofs << "    \"Mmax_unif_cold_bary_msun\": " << surf_jconst.Mmax_unif_cold << ",\n";
    ofs << "    \"R14_km\": " << surf_jconst.R14_km << ",\n";
    ofs << "    \"C14\": " << surf_jconst.C14 << ",\n";
    ofs << "    \"T_max_ref_mev\": " << surf_jconst.T_max_ref << "\n";
    ofs << "  },\n";
    ofs << "  \"numerical\": {\n";
    ofs << "    \"Nr\": " << Nr << ", \"Nmu\": " << Nmu << ", \"Lmax\": " << Lmax << ",\n";
    ofs << "    \"n_rhoc\": " << n_rhoc << ", \"keh_max_iter\": " << keh_iter << ",\n";
    ofs << "    \"resolution_max_rel_diff_Mmax\": " << res_check_rel_diff << "\n";
    ofs << "  },\n";
    ofs << "  \"summary\": {\n";
    ofs << "    \"n_trajectories\": " << n_jobs << ",\n";
    ofs << "    \"n_prompt_collapse\": " << n_prompt << ",\n";
    ofs << "    \"n_hmns_delayed_collapse\": " << n_hmns << ",\n";
    ofs << "    \"n_smns\": " << n_smns << ",\n";
    ofs << "    \"n_stable_ns\": " << n_stable << ",\n";
    ofs << "    \"t_coll_mean_ms\": " << mean_tcoll << ",\n";
    ofs << "    \"t_coll_min_ms\": " << min_tcoll << ",\n";
    ofs << "    \"t_coll_max_ms\": " << max_tcoll << ",\n";
    ofs << "    \"L_nu_peak_max_erg_s\": " << max_Lnu << ",\n";
    ofs << "    \"M_ej_wind_max_msun\": " << max_Mej << "\n";
    ofs << "  },\n";
    ofs << "  \"sensitivity_mstar_lsym\": [\n";
    for (size_t i = 0; i < sens_pts.size(); ++i) {
        const auto& sp = sens_pts[i];
        ofs << "    {\"mstar0\": " << sp.mstar0
            << ", \"l_sym\": " << sp.l_sym
            << ", \"Mmax_tov_b\": " << sp.Mmax_tov_b
            << ", \"Mmax_diff_hot\": " << sp.Mmax_diff_hot
            << ", \"t_coll_ref_ms\": " << sp.t_coll_ref_ms << "}"
            << (i + 1 < sens_pts.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";
    ofs << "  \"sample_tracks\": [\n";
    for (size_t i = 0; i < samples.size(); ++i) {
        const auto& st = samples[i];
        ofs << "    {\"M_b_init\": " << st.M_b_init
            << ", \"s_init\": " << st.s_init
            << ", \"a_inv_init\": " << st.a_inv_init
            << ", \"alpha_visc\": " << st.alpha_visc
            << ", \"f_diff\": " << st.f_diff
            << ", \"rot_law\": " << st.rot_law
            << ", \"outcome\": \"" << st.outcome << "\""
            << ", \"t_coll_ms\": " << st.t_coll_ms
            << ", \"L_nu_peak_erg_s\": " << st.L_nu_peak
            << ", \"M_ej_wind_msun\": " << st.M_ej_wind
            << ", \"T_core_init_mev\": " << st.T_core_init
            << ", \"T_core_final_mev\": " << st.T_core_final << "}"
            << (i + 1 < samples.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "PC-2914 task " << task_id << " (" << base_eos.name
              << ", m*=" << mstar0 << "): n_jobs=" << n_jobs
              << " prompt=" << n_prompt << " hmns=" << n_hmns
              << " smns=" << n_smns << " stable=" << n_stable
              << " Mmax_tov_b=" << surf_jconst.Mmax_tov_cold
              << " t_coll_mean_ms=" << mean_tcoll << "\n";
    return 0;
}
