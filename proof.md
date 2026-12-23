# PC-2914: Hot Dense-Matter Equation of State and the Fate of a Neutron-Star Merger Remnant

## 1. Status, Scope, and Honest Framing

This document presents a **partial result** toward `PC-002914` (`PC-2914`, *research_frontier*, `astrophysics` / `compact-objects-and-transients`):

> For binary neutron-star merger remnants that avoid prompt collapse, how do the finite-temperature, neutron-rich equation of state at supranuclear densities (thermal pressure, composition, nucleon effective mass), neutrino cooling, angular-momentum redistribution, and mass loss determine whether the remnant collapses after a short hypermassive phase, survives as a long-lived supramassive star, or remains stable, and when does delayed collapse occur?

**What is proved and verified here:**

1. **Theorem 1 (Exact Finite-Temperature Fermi-Liquid Thermodynamics, Acoustic Stiffness, and Causality):** Exact Sommerfeld–Maxwell identities for two-species nuclear matter with density-dependent nucleon effective mass $m^*(n_B)$, exact monotonicity with respect to $m^*$ and $Y_e$ (explaining the sign of temperature and compactness shifts reported by Fields et al., 2023), the extra $\mathrm{d}\ln(\Gamma_{\rm th}^{\rm deg}-1)/\mathrm{d}\ln n_B$ acoustic term affecting causal sound speeds, an exact GR adiabatic causality ceiling on $\Gamma_{\rm th}$, and a certified `44.54%` Maxwell-relation violation in the bundled `solve.cpp` Padé/clamped thermal extension.
2. **Theorem 2 (Static GR Compactness, Rhoades–Ruffini Causal Ceiling, and Corrected Read et al. 2009 TOV Benchmark):** Exact Buchdahl $4/9$ singularity, direct RK4 integration of the maximally stiff causal EOS $P = \varepsilon - \varepsilon_m$ ($\mathcal{C}_{\max} \approx 0.35395$, $M_{\max}(\varepsilon_m) \approx 3.12\,M_\odot$ at $4.6 \times 10^{14}\,\mathrm{g\,cm^{-3}}$), exact reproduction of `solve.cpp`'s buggy crust/`Y_e = 0.08` TOV baseline across all 8 EOSs, and a corrected 4-segment SLy crust benchmark matching Read et al. (2009) Table III residuals to $\le 0.0074\,\mathrm{km}$ on $R_{1.4}$, mapped onto GW170817, Breu & Rezzolla (2016), Bauswein, Baumgarte & Janka (2013), Margalit & Metzger (2017), and Sneppen et al. (2026).
3. **Theorem 3 (Exact Trapped-Neutrino Cooling-Time Lower Bounds and Closed-Form Cooling ODEs):** Exact single-helicity Fermi–Dirac flux factor $21/8\,\sigma_{\rm SB} T_\nu^4$, exact closed-form solutions for degenerate blackbody ($T^4$), direct-Urca ($T^6$), and modified-Urca ($T^8$) cooling, 80-digit outward-rounded `arb` lower bounds on $t_{\rm cool}$ and the $30\,\mathrm{ms}$ radiated energy budget $E_{\rm rad}$, and the cooling-to-viscous timescale ratio $\Pi = t_{\rm cool}^{\rm BB}/\tau_{\rm visc}$ demonstrating why a $20\text{--}30\,\mathrm{ms}$ GW170817 collapse cannot be driven by neutrino cooling of a $40\,\mathrm{MeV}$ core alone under standard neutrinosphere temperatures.
4. **Theorem 4 & Full 16-Shard Forensic Audit (`data/results_0.json.gz`–`data/results_15.json.gz`):** Root-cause proof of why `solve.cpp`'s 2D axisymmetric KEH/CST SCF solver failed across the production sweep (a sign flip in Cook–Shapiro–Teukolsky 1994 Eq. 29), exact audit of all `1,290,240` trajectories, `240` sensitivity rows, and `256` sample tracks, and documentation of eight concrete defects/limitations.

**What remains open:**

- No full 3D GRMHD + multi-group neutrino transport (e.g., M1/Monte Carlo) delayed-collapse prediction $t_{\rm coll}(m_1, m_2, \chi_1, \chi_2, \text{EOS})$ is obtained here.
- Post-merger turbulent angular-momentum transport ($\alpha_{\rm visc}$ vs resolved MRI dynamo), phase transitions (deconfined quarks, hyperons), out-of-equilibrium weak reactions (bulk viscosity), and neutrino flavor oscillations (fast flavor conversion) remain unmodeled in Theorems 1–3.
- The bundled `solve.cpp` 16-shard sweep is **not** valid physical evidence for delayed-collapse lifetimes because its 2D GR equilibrium surface collapsed to an analytic fallback (`floor_mb`) except for rogue non-physical potholes (verified explicitly on `task_id = 0`).

---

## 2. Theorem 1 — Finite-Temperature Fermi-Liquid Thermodynamics, Composition Shifts, and Causality

### Statement

Consider two-species (neutron $n$, proton $p$) non-relativistic Landau Fermi-liquid nuclear matter with baryon number density $n_B > 0$, proton fraction $Y_e \in (0, 1)$, $y_p = Y_e$, $y_n = 1 - Y_e$, Fermi wavenumber $k_F(n_B) = \hbar c (3\pi^2 n_B)^{1/3}$, and common density-dependent nucleon effective mass $m^*(n_B) > 0$ (assuming $m_n^* = m_p^* = m^*(n_B)$). Define the Sommerfeld level-density parameter per baryon

$$a_{\rm lev}(n_B, Y_e) = \frac{\pi^2 m^*(n_B)}{2 k_F(n_B)^2}\bigl(y_n^{1/3} + y_p^{1/3}\bigr).$$

To leading degenerate order in temperature $T$ ($k_B = 1$), the thermal Helmholtz free energy per baryon is $f_{\rm th}(n_B, T, Y_e) = -a_{\rm lev}(n_B, Y_e) T^2$. Then:

1. **Exact Sommerfeld–Maxwell relations.** Writing $e_{\rm th}$ in terms of entropy per baryon $s = -(\partial f_{\rm th}/\partial T)_{n_B, Y_e} = 2 a_{\rm lev} T$ yields

   $$e_{\rm th}(n_B, s, Y_e) = \frac{s^2}{4 a_{\rm lev}(n_B, Y_e)}, \qquad T = \left.\frac{\partial e_{\rm th}}{\partial s}\right|_{n_B, Y_e} = \frac{s}{2 a_{\rm lev}},$$

   $$P_{\rm th}(n_B, s, Y_e) = n_B^2 \left.\frac{\partial e_{\rm th}}{\partial n_B}\right|_{s, Y_e} = \bigl(\Gamma_{\rm th}^{\rm deg}(n_B) - 1\bigr) n_B e_{\rm th}, \qquad \Gamma_{\rm th}^{\rm deg}(n_B) = \frac{5}{3} - \frac{\mathrm{d}\ln m^*}{\mathrm{d}\ln n_B}.$$

   In particular, $\Gamma_{\rm th}^{\rm deg}$ is independent of $Y_e$, and the Maxwell identity $(\partial P_{\rm th}/\partial s)_{n_B, Y_e} = n_B^2(\partial T/\partial n_B)_{s, Y_e}$ holds identically.

2. **Exact Raithel–Schneider effective-mass law and monotonicity.** For the parameterization

   $$\frac{m^*(n_B)}{m_N} = \left[1 + \left(\frac{1}{m_0^*} - 1\right)\left(\frac{n_B}{n_{\rm sat}}\right)^\alpha\right]^{-1}, \qquad m_0^* \in (0, 1),\; \alpha > 0,$$

   we have exact identities

   $$-\frac{\mathrm{d}\ln m^*}{\mathrm{d}\ln n_B} = \alpha\left(1 - \frac{m^*(n_B)}{m_N}\right) \in (0, \alpha), \qquad -\frac{\mathrm{d}^2\ln m^*}{\mathrm{d}(\ln n_B)^2} = \alpha^2 \frac{m^*(n_B)}{m_N}\left(1 - \frac{m^*(n_B)}{m_N}\right) > 0.$$

   Hence $\Gamma_{\rm th}^{\rm deg}(n_B)$ increases strictly with $n_B$ from $\frac{5}{3}$ as $n_B \to 0$, through $\frac{5}{3} + \alpha(1 - m_0^*)$ at $n_{\rm sat}$, to $\frac{5}{3} + \alpha$ as $n_B \to \infty$. At fixed $e_{\rm th}$, $T \propto (m^*)^{-1/2}$ strictly decreases with increasing $m^*$; at fixed $s$, both $T \propto (m^*)^{-1}$ and $e_{\rm th} \propto (m^*)^{-1}$ strictly decrease with increasing $m^*$, directly reflecting the qualitative cooling and compactification trend observed in merger simulations when $m^*$ (and hence specific heat) is raised (Fields et al., 2023).

3. **Extra acoustic stiffness and adiabatic causality ceiling.** Differentiating $P_{\rm th}$ at fixed $(s, Y_e)$ gives

   $$\left.\frac{\partial \ln P_{\rm th}}{\partial \ln n_B}\right|_{s, Y_e} = \Gamma_{\rm th}^{\rm deg}(n_B) + \frac{\mathrm{d}\ln(\Gamma_{\rm th}^{\rm deg} - 1)}{\mathrm{d}\ln n_B} = \Gamma_{\rm th}^{\rm deg}(n_B) + \frac{-\,\mathrm{d}^2\ln m^*/\mathrm{d}(\ln n_B)^2}{\frac{2}{3} - \mathrm{d}\ln m^*/\mathrm{d}\ln n_B}.$$

   For the parameterization in (2), the extra term is strictly positive at every density. For a fluid with total energy density $\varepsilon = \varepsilon_{\rm cold} + n_B e_{\rm th}$, pressure $P = P_{\rm cold} + P_{\rm th}$, and constant local $\Gamma_{\rm th}$ (neglecting the extra positive derivative term for a conservative ceiling), causality $c_s^2 = (\partial P/\partial \varepsilon)_{s, Y_e} \le 1$ requires

   $$\Gamma_{\rm th} \le 1 + \frac{\varepsilon + P_{\rm cold} - \Gamma_{\rm cold} P_{\rm cold}}{P_{\rm th}},$$

   and when $\mathrm{d}\Gamma_{\rm th}^{\rm deg}/\mathrm{d}\ln n_B > 0$ the true causal upper bound on $\Gamma_{\rm th}^{\rm deg}$ is strictly tighter by the extra term above.

4. **Opposing deleptonization effect at fixed entropy.** For $Y_e \in (0, 1/2]$, $g(Y_e) = (1 - Y_e)^{1/3} + Y_e^{1/3}$ is strictly increasing (since $g'(Y_e) = \frac{1}{3}[Y_e^{-2/3} - (1-Y_e)^{-2/3}] > 0$ for $Y_e < 1/2$). Therefore, neutrino deleptonization lowering $Y_e$ from $Y_{e,0}$ to $Y_{e,\beta} < Y_{e,0}$ at fixed $(n_B, s)$ strictly **increases** $e_{\rm th}$ and $P_{\rm th}$ by the exact factor $g(Y_{e,0})/g(Y_{e,\beta}) > 1$.

### Proof

For each spin-1/2 species $i \in \{n, p\}$, the Sommerfeld specific heat per unit volume is $c_{V,i} = \frac{m_i^* k_{F,i}}{3\hbar^2} T$, with $k_{F,i} = y_i^{1/3} k_F$ and $n_B = k_F^3/(3\pi^2)$. Summing over $n, p$ and dividing by $n_B$ gives $c_V = \frac{\pi^2 m^*}{k_F^2}(y_n^{1/3}+y_p^{1/3})T = 2 a_{\rm lev} T$. Integrating $c_V = T(\partial s/\partial T)_{n_B, Y_e}$ from $T=0$ gives $s = 2 a_{\rm lev} T$ and $e_{\rm th} = a_{\rm lev} T^2 = s^2/(4 a_{\rm lev})$. Since $a_{\rm lev} \propto m^*(n_B) n_B^{-2/3}$,

$$-\frac{\mathrm{d}\ln a_{\rm lev}}{\mathrm{d}\ln n_B} = \frac{2}{3} - \frac{\mathrm{d}\ln m^*}{\mathrm{d}\ln n_B},$$

yielding $P_{\rm th} = n_B^2 (\partial e_{\rm th}/\partial n_B)_{s, Y_e} = (\frac{2}{3} - \frac{\mathrm{d}\ln m^*}{\mathrm{d}\ln n_B}) n_B e_{\rm th}$. Equality of mixed partial derivatives of $e_{\rm th}(n_B, s, Y_e)$ immediately gives the Maxwell identity (verified symbolically in `verify.py` with residual `0`). Setting $c(n_B) = (1/m_0^* - 1)(n_B/n_{\rm sat})^\alpha$ gives $m^*/m_N = (1+c)^{-1}$, $c/(1+c) = 1 - m^*/m_N$, and $\mathrm{d}\ln c/\mathrm{d}\ln n_B = \alpha$, so $-\mathrm{d}\ln m^*/\mathrm{d}\ln n_B = \alpha(1 - m^*/m_N)$ and differentiating once more gives $-\mathrm{d}^2\ln m^*/\mathrm{d}(\ln n_B)^2 = \alpha^2 (m^*/m_N)(1 - m^*/m_N) > 0$. Applying $\mathrm{d}\ln(\cdot)/\mathrm{d}\ln n_B$ to $P_{\rm th} = (\Gamma_{\rm th}^{\rm deg} - 1) n_B e_{\rm th}$ using $(\partial\ln(n_B e_{\rm th})/\partial\ln n_B)_s = 1 + (\Gamma_{\rm th}^{\rm deg} - 1) = \Gamma_{\rm th}^{\rm deg}$ yields part (3). The causality bound follows from $(\partial \varepsilon/\partial \ln n_B)_s = \varepsilon + P$ (first law at fixed $s$). Part (4) follows from direct differentiation of $g(Y_e)$. $\square$

### Certified 80-dps `arb` Values and `solve.cpp` Maxwell Violation

| Quantity | Regime | Certified outward-rounded `arb` interval |
| --- | --- | --- |
| $\Gamma_{\rm th}^{\rm deg}(n_{\rm sat})$ | $m_0^* = 0.62,\; \alpha = 1.15$ | `[2.103666, 2.103667]` |
| $\Gamma_{\rm th}^{\rm deg}(n_{\rm sat})$ | $m_0^* = 0.88,\; \alpha = 0.85$ | `[1.768666, 1.768667]` |
| $\Gamma_{\rm th}^{\rm deg}(2 n_{\rm sat})$ | $m_0^* = 0.62,\; \alpha = 1.15$ | `[2.329402, 2.329403]` |
| $\Gamma_{\rm th}^{\rm deg}(2 n_{\rm sat})$ | $m_0^* = 0.88,\; \alpha = 0.85$ | `[1.834371, 1.834372]` |
| $\mathrm{d}\ln(\Gamma_{\rm th}^{\rm deg}-1)/\mathrm{d}\ln n_B\big|_{2 n_{\rm sat}}$ | $m_0^* = 0.62,\; \alpha = 1.15$ | `[0.242911, 0.242912]` |
| $P_{\rm th}(Y_e = 0.04) / P_{\rm th}(Y_e = 0.10)$ at fixed $(n_B, s)$ | any $m^*(n_B)$ | `[1.076153, 1.076154]` (`+7.62%`) |
| `solve.cpp` normalized Maxwell error $\frac{|\partial_s P_{\rm th} - n_B^2 \partial_{n_B} T|}{n_B T}$ | $2n_{\rm sat}, s=2, Y_e=0.08, m_0^*=0.62$ | `[0.445391, 0.445392]` (`44.54%`) |

*Caveat:* Real nuclear matter has $m_n^* \neq m_p^*$ (isovector splitting), relativistic kinematics at $n_B \gtrsim 3n_{\rm sat}$, non-Fermi-liquid pairing/collective modes, and $\mu$/hyperon/quark degrees of freedom. The exact formula holds strictly for the stated two-species non-relativistic Sommerfeld model, which is also the exact physical basis invoked by Raithel, Özel & Psaltis (2019), Schneider et al. (2019), and `solve.cpp` itself. Notice the `44.54%` Maxwell inconsistency in `solve.cpp` arises because its `P_th` applies a Padé harmonic interpolation, `e_rad`, and a temperature-weighted clamped `Gamma_th`, while computing `T = s/(2 a_lev)` strictly from the degenerate Sommerfeld relation (and clamping `g_deg` at `2.35`).

---

## 3. Theorem 2 — Static GR Compactness, Rhoades–Ruffini Causal Ceiling, and Corrected Read et al. (2009) TOV Benchmark

### Statement & Verification

1. **Buchdahl (1959) compactness ceiling.** Any static, spherically symmetric isotropic fluid sphere with non-increasing energy density $\mathrm{d}\varepsilon/\mathrm{d}r \le 0$ satisfies $\mathcal{C} = GM/(Rc^2) < 4/9$. In the constant-density Schwarzschild interior solution, central pressure diverges when $3\sqrt{1 - 2\mathcal{C}} - 1 = 0$, whose unique root is $\mathcal{C} = 4/9$ (verified symbolically via `sympy`).
2. **Causal maximum-mass limit (Rhoades & Ruffini, 1974).** For the maximally stiff causal EOS $P(\varepsilon) = \varepsilon - \varepsilon_m$ ($c_s^2 = 1$, $P_m = 0$ at matching energy density $\varepsilon_m$), dimensionless RK4 TOV integration (`G = c = \varepsilon_m = 1`) peaks at $\varepsilon_c/\varepsilon_m \approx 3.028$, giving maximal compactness $\mathcal{C}_{\max} \approx 0.35395$ (matching the causal compactness limit of Koranda, Stergioulas & Friedman, 1997, to $\sim 10^{-4}$ and safely below $4/9$) and certified 80-dps `arb` scaling bounds:
   - $\varepsilon_m = 2.7 \times 10^{14}\,\mathrm{g\,cm^{-3}}$: $M_{\rm RR} \in [4.0713, 4.0714]\,M_\odot$,
   - $\varepsilon_m = 4.6 \times 10^{14}\,\mathrm{g\,cm^{-3}}$: $M_{\rm RR} \in [3.1191, 3.1192]\,M_\odot$,
   - $\varepsilon_m = 5.0 \times 10^{14}\,\mathrm{g\,cm^{-3}}$: $M_{\rm RR} \in [2.9918, 2.9919]\,M_\odot$.
   (Finite matching pressure $P_m > 0$ from a sub-$\varepsilon_m$ nuclear EOS shifts these limits slightly upward, e.g. to $\sim 3.2\,M_\odot$ at $4.6 \times 10^{14}\,\mathrm{g\,cm^{-3}}$ in Rhoades & Ruffini, 1974.)
3. **Corrected Read et al. (2009) 1D TOV benchmark vs `solve.cpp` crust & $Y_e$ bugs.** `solve.cpp` contains two cold-TOV defects: (i) lines 98–118 use Read et al. (2009) Table II's **outer** crust segment (`K_0 = 6.80110e-9 * c^2`, `Gamma_0 = 1.58425`, valid only below $2.44034 \times 10^7\,\mathrm{g\,cm^{-3}}$), producing raw matching densities $1.94 \times 10^{15}\text{--}1.41 \times 10^{16}\,\mathrm{g\,cm^{-3}}$ that are silently clamped to $2.5 \times 10^{14}\,\mathrm{g\,cm^{-3}}$ and overwritten; (ii) line 1173 integrates the "cold" TOV baseline at $Y_e = 0.08$ instead of $Y_{e,\beta} = 0.04$, softening $P$ via $\Delta P_{\rm sym} < 0$. Reproducing both bugs matches all 8 shard EOSs to `max_rel(M_max,b) = 1.52e-4` and `max |ΔR_1.4| = 0.0005 km`. Replacing the crust with Read et al. (2009) Table II's full 4-segment SLy crust (with $K_i$ multiplied by $c^2$ for $P$ in $\mathrm{dyn\,cm^{-2}}$, matching continuity to $\le 1.2 \times 10^{-4}$) and setting cold $\beta$-equilibrium restores Read et al. (2009) Table III piecewise-polytrope residuals to $\le 0.0074\,\mathrm{km}$ on $R_{1.4}$ across all six overlapping EOSs:

| EOS | $M_{\max,g}$ ($M_\odot$) | Read+09 tab. $M_{\max,g}$ | $M_{\max,b}$ ($M_\odot$) | $R_{1.4}$ corr. (km) | $R_{1.4}$ buggy (km) | Read+09 tab. $R_{1.4}$ | $M_{\rm thres}^{\rm BBJ13}$ ($M_\odot$) | $M_{\max,\rm unif}^{\rm BR16}$ ($M_\odot$) | GW170817 fate ($M_{\rm tot} = 2.73^{+0.04}_{-0.01}\,M_\odot$) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `SLy` | `2.048` | `2.049` | `2.428` | `11.710` | `11.322` | `11.736` | `2.939` | `2.464` | HMNS (near $M_{\rm thres} \lesssim 2.93\,M_\odot$) |
| `APR4` | `2.188` | `2.213` | `2.658` | `11.318` | `10.825` | `11.428` | `2.944` | `2.632` | HMNS (near $M_{\rm thres} \lesssim 2.93\,M_\odot$) |
| `MPA1` | `2.456` | `2.461` | `2.995` | `12.436` | `12.028` | `12.473` | `3.268` | `2.955` | Long-lived SMNS (disfavored by MM17 $M_{\max} \lesssim 2.17\,M_\odot$) |
| `H4` | `2.014` | `2.032` | `2.298` | `13.954` | `14.347` | `13.774` | `3.221` | `2.422` | HMNS ($M_{\rm thres} > 2.93\,M_\odot$ in tension with Sneppen+26) |
| `ALF2` | `1.976` | `2.086` | `2.284` | `12.699` | `12.156` | `13.188` | `3.058` | `2.377` | HMNS (note Read+09 PP fit residual `-5.26%` $M_{\max}$, `-3.66%` $R_{1.4}$) |
| `MS1` | `2.753` | `2.767` | `3.303` | `14.924` | `16.329` | `14.918` | `3.854` | `3.312` | SMNS (strongly disfavored by GW170817, MM17, Sneppen+26) |

Columns $M_{\rm thres}^{\rm BBJ13}$ and $M_{\max,\rm unif}^{\rm BR16}$ apply the published universal relations $M_{\rm thres} = (-3.606\,C_{1.6}^* + 2.380) M_{\max}$ with $C_{1.6}^* = GM_{\max}/(c^2 R_{1.6})$ (Bauswein, Baumgarte & Janka, 2013, max residual `0.025` in $k$) and $M_{\max,\rm unif} = (1.203 \pm 0.022) M_{\rm TOV}$ (Breu & Rezzolla, 2016) to **gravitational** masses (whereas `solve.cpp` applies a hard-coded `1.18` directly to **baryon** mass). Comparing against Abbott et al. (2019) GW170817 low-spin $M_{\rm tot} = 2.73^{+0.04}_{-0.01}\,M_\odot$, Margalit & Metzger (2017) $M_{\max} \lesssim 2.17\,M_\odot$ (90%), and Sneppen et al. (2026) $M_{\rm thres} \lesssim 2.93\,M_\odot$ cleanly separates HMNS-compatible soft/intermediate EOSs (`SLy`, `APR4`) from SMNS/overly-stiff EOSs (`MPA1`, `MS1`) and illustrates the `1.41 km` bias introduced by `solve.cpp`'s `MS1` crust error. Note that `SFHoFit` and `DD2Fit` in `solve.cpp` are heuristic fits not present in Read et al. (2009) Table III and are therefore omitted from the Table III error claim.

---

## 4. Theorem 3 — Exact Trapped-Neutrino Cooling-Time Lower Bounds and Closed-Form Cooling ODEs

### Statement

1. **Exact 6-species neutrino blackbody ceiling.** Photons carry $g_\gamma = 2$ polarizations with blackbody flux $\sigma_{\rm SB} T^4$. Each single-helicity ultrarelativistic neutrino species ($\nu_e, \bar\nu_e, \nu_\mu, \bar\nu_\mu, \nu_\tau, \bar\nu_\tau$) has $g_i = 1$ and Fermi–Dirac/Bose–Einstein integral ratio $\frac{\int_0^\infty x^3/(e^x+1)\,\mathrm{d}x}{\int_0^\infty x^3/(e^x-1)\,\mathrm{d}x} = \frac{7}{8}$, yielding flux $\frac{7}{16}\sigma_{\rm SB} T_\nu^4$ per species and total luminosity cap

   $$L_{\nu,\rm BB}(R_\nu, T_\nu) = 6 \cdot \frac{7}{16}\sigma_{\rm SB} T_\nu^4 \cdot 4\pi R_\nu^2 = \frac{21}{8}\sigma_{\rm SB} T_\nu^4 (4\pi R_\nu^2).$$

2. **Exact closed-form degenerate cooling trajectories.** For a degenerate core with fixed effective level-density parameter $a_{\rm eff}$ and total thermal energy $E_{\rm th}(T) = N_B a_{\rm eff} T^2$ evolving under a power-law cooling law $\mathrm{d}(a_{\rm eff} T^2)/\mathrm{d}t = -C_p T^p$ ($p > 2$, covering blackbody $p=4$, direct Urca $p=6$, and modified Urca $p=8$), the unique solution with $T(0) = T_0$ is

   $$T(t) = T_0 \left(1 + \frac{t}{\tau_p}\right)^{-1/(p-2)}, \qquad \tau_p = \frac{2 a_{\rm eff}}{(p-2) C_p T_0^{p-2}}$$

   (verified symbolically via `sympy` for $p \in \{4, 6, 8\}$ with zero residual).

3. **Model-independent neutrino-cooling lower bound.** Suppose a remnant of baryon number $N_B$ cools from core temperature $T_0$ to a collapse temperature $T_{\rm coll} < T_0$ at fixed $(M_B, J)$ with neutrino luminosity bounded everywhere by $L_\nu(t) \le L_{\nu,\max} = L_{\nu,\rm BB}(R_\nu, T_{\nu,\max})$ and non-negative internal heating $\dot{Q}_{\rm heat}(t) \ge 0$ (e.g. viscous/MRI shear heating). Integrating $\mathrm{d}E_{\rm th}/\mathrm{d}t = \dot{Q}_{\rm heat} - L_\nu \ge -L_{\nu,\max}$ gives the exact lower bound

   $$t_{\rm cool} \ge \frac{N_B a_{\rm eff}(T_0^2 - T_{\rm coll}^2)}{L_{\nu,\rm BB}(R_\nu, T_{\nu,\max})},$$

   and over any lifetime window $\Delta t$, neutrino cooling removes at most $\Delta E_{\rm rad} \le L_{\nu,\rm BB}(R_\nu, T_{\nu,\max})\,\Delta t$. Requiring cooling alone to trigger collapse within $\Delta t$ imposes the necessary neutrinosphere-temperature floor

   $$T_{\nu,\max} \ge \left(\frac{N_B a_{\rm eff}(T_0^2 - T_{\rm coll}^2)}{\frac{21}{2}\pi R_\nu^2 \sigma_{\rm SB}\,\Delta t}\right)^{1/4}.$$

### Certified 80-dps `arb` Consequences for a GW170817-like Remnant

Taking a canonical benchmark $M_B = 3.0\,M_\odot$, $n_B = 2 n_{\rm sat} = 0.32\,\mathrm{fm^{-3}}$, $Y_e = 0.08$, $R_\nu = 13\,\mathrm{km}$, $T_0 = 40\,\mathrm{MeV} \to T_{\rm coll} = 20\,\mathrm{MeV}$ (with $\dot{Q}_{\rm heat} \ge 0$):

- At $T_\nu = 9\,\mathrm{MeV}$: $L_{\nu,\rm BB} \in [3.7611, 3.7612] \times 10^{53}\,\mathrm{erg\,s^{-1}}$, removing at most $E_{\rm rad}(30\,\mathrm{ms}) \in [0.00631, 0.00632]\,M_\odot c^2$ within the `20–30 ms` AT2017gfo window of Sneppen et al. (2026).
- Core thermal energy $E_{\rm th}(40\,\mathrm{MeV})$ is $[0.0807, 0.0808]\,M_\odot c^2$ ($m_0^*=0.62, \alpha=1.15$, where $m^*(2n_{\rm sat}) \approx 0.424$) and $[0.1530, 0.1531]\,M_\odot c^2$ ($m_0^*=0.88, \alpha=0.85$, where $m^*(2n_{\rm sat}) \approx 0.803$).
- Certified lower bounds $t_{\rm cool}(40 \to 20\,\mathrm{MeV})$ (ms):
  - $m_0^* = 0.62,\; \alpha = 1.15$: `[1457.53, 1457.54]` ($T_\nu=6\,\mathrm{MeV}$), `[287.90, 287.91]` ($9\,\mathrm{MeV}$), `[91.09, 91.10]` ($12\,\mathrm{MeV}$).
  - $m_0^* = 0.88,\; \alpha = 0.85$: `[2761.25, 2761.26]` ($6\,\mathrm{MeV}$), `[545.43, 545.44]` ($9\,\mathrm{MeV}$), `[172.57, 172.58]` ($12\,\mathrm{MeV}$).
- Cooling $40 \to 20\,\mathrm{MeV}$ in `30 ms` by neutrino radiation alone would require $T_{\nu,\max} \in [15.84, 15.85]\,\mathrm{MeV}$ ($m_0^*=0.62$) or $[18.58, 18.59]\,\mathrm{MeV}$ ($m_0^*=0.88$).
- By comparison, a Shakura–Sunyaev/MRI viscous redistribution timescale at $\alpha_{\rm visc} = 0.02$ ($c_s = 0.32c$, $H = 0.45 R$) is $\tau_{\rm visc} \in [15.05, 15.06]\,\mathrm{ms}$, giving dimensionless competition ratio $\Pi = t_{\rm cool}^{\rm BB}/\tau_{\rm visc} \in [19.12, 19.13] \gg 1$.

*Physical takeaway & caveat:* Under these canonical assumptions (uniform-density isothermal core, neglecting partial non-degeneracy, shock-heated low-density mantle cooling, rapid core contraction/compression work, and large $T_\nu$ excursions from turbulent advection or fast flavor conversion), **angular-momentum redistribution ($\tau_{\rm visc}$), not core neutrino cooling, governs a `20–30 ms` collapse window**, while neutrino cooling governs long-lived (`~100 ms–1 s`) thermally supported HMNSs whose angular-momentum deficit is small. Conversely, smaller $m^*$ lowers $a_{\rm eff}$ and accelerates cooling at fixed $(T_0, T_\nu)$ — an effect that competes against the larger $\Gamma_{\rm th}^{\rm deg}$ thermal pressure support from Theorem 1.

---

## 5. Theorem 4 & Forensic Audit of `solve.cpp` and All 16 Shards

All 16 raw shards (`data/results_0.json.gz`–`data/results_15.json.gz`, `111,130` B raw / `17,364` B deterministic `gzip -9 -n`, `1,290,240` trajectories total, `240` sensitivity points, `256` sample tracks) are archived losslessly with SHA-256 hashes in `data/manifest.json`. Every shard passes internal trajectory-sum conservation (`n_prompt + n_hmns + n_smns + n_stable == 80,640`).

### Root Cause of 2D KEH/CST Failure (Theorem 4)

In Cook, Shapiro & Teukolsky (1994) Eq. (29), the equatorial coordinate radius update satisfies

$$r_e^2 = \frac{2\ln h_c}{(\gamma + \rho)_p - (\gamma + \rho)_c}.$$

In the weak-field Newtonian limit ($\gamma \approx 0$, $\rho \approx 2\Phi$ with $\Phi_c < \Phi_p < 0$), the denominator is $2(\Phi_p - \Phi_c) > 0$. For a uniform-density unit sphere ($\Phi_c = -\frac{3}{2}\mathcal{C}$, $\Phi_p = -\mathcal{C}$, $\ln h_c = \frac{1}{2}\mathcal{C}$), `verify.py` verifies $r_e = 1.000000$ with `+d_gr`. However, `solve.cpp` lines 675–677 compute:

```cpp
double d_gr = gam_rho_p - gam_rho_c;
double r_e_new = r_e * std::sqrt(std::clamp(2.0 * lnh_c / std::max(-d_gr, 1e-4), 0.25, 4.0));
```

The flipped sign `-d_gr < 0` clamps to `1e-4`, saturates the `sqrt(..., 4.0)` factor, and drives `r_e` to the upper clamp `25.0`, collapsing stellar density to vacuum. In addition, `solve.cpp`'s uniform-`s` trapezoidal monopole Green's function (`Nr = 97, Nmu = 49`) exhibits `3.80%` error at $r=0$ (`-0.519012` vs `-0.5`) and `5.95%` error at $r=1$ (`-0.353163` vs `-1/3`) even for a constant unit-sphere source, due to the discontinuous edge and compactified Jacobian singularity.

### Eight Documented Bugs / Limitations in `solve.cpp`

1. **KEH/CST Eq. (29) sign flip → `98.4–100%` silent analytic fallback:** Because `best_mb` collapses below `0.85 * M_max,TOV_b` (measured in a production-resolution replay of `task_id = 0` to be `0` to `0.053 * M_max,TOV_b` on `126/128` grid points), `solve.cpp` line 1210 silently substitutes `floor_mb = M_max,TOV_b * min(rot_boost * th_boost, 1.68)`. All 16 shards report `Mmax_unif_cold / Mmax_tov_cold == 1.1800000` (`max_rel = 2.87e-8`, rounding precision).
2. **Rogue non-physical pothole on `task_id = 0` (`SLy, m_0^* = 0.62`):** Production-resolution replay of `task_id = 0` (`Nr=97, Nmu=49, Lmax=16, n_rhoc=12, keh_iter=55`) shows that **15/16 shards** (`1,209,600 / 1,290,240` trajectories) match pure `floor_mb` identically (`0` outcome diffs, exact `t_coll_mean_ms`), while `task_id = 0` had **exactly one** rogue grid point per rotation law — `(s = 0.5, A^{-1} = 0)` — returning `best_mb = 2.25636 = 0.9445 * M_max,TOV_b` (hot and rotating yet *below* cold static `M_max,TOV_b = 2.38906`). Blending `0.55 * 2.25636 + 0.45 * 2.89216 = 2.54247` created a pothole that added **`+6,000` artificial delayed collapses** (`hmns: 16,272 → 22,272`, `smns: 28,080 → 22,080`) and inflated `t_coll_mean_ms` from `318.44 ms` to `630.24 ms` (`1.98×`).
3. **Fake machine-epsilon resolution check:** `res_check_rel_diff` (`max = 2.19e-16` across all 16 shards) compares only `{0.0, 1.5, 3.0} × {0.0, 1.2, 2.4}` — missing the `s = 0.5` pothole on `task_id = 0` and measuring pure floating-point rounding of bilinear interpolation on identical `floor_mb` surfaces.
4. **EOS-blind prompt-collapse counts & identical `rot_law = 0` / `rot_law = 1` tracks:** Because `mb_grid` scales linearly with `M_max,TOV_b`, `M_max,TOV_b` cancels in the fallback prompt-collapse inequality, giving identical counts across all 8 EOSs: **`26,784`** (`186/560 × 144`) for every `m_0^* = 0.62` shard and **`28,224`** (`196/560 × 144`) for every `m_0^* = 0.88` shard. Moreover, `rot_law = 0` (j-constant) and `rot_law = 1` (Uryu-like) sample tracks are **100% identical** in all 16 shards (`max_track_rel = 2.45e-7` vs pure fallback replay).
5. **Uninformative sensitivity matrix:** All `240/240` rows of `sensitivity_mstar_lsym` have `t_coll_ref_ms == -1` (no collapsing remnant probed) and match `floor_mb` to `max_rel = 3.19e-8`.
6. **Vacuum `T_max_ref_mev` & outer-crust / `Y_e = 0.08` cold-TOV bugs:** Five shards (`H4 m*=0.62`, `MS1 m*=0.62`, `DD2Fit m*=0.62`, `H4 m*=0.88`, `MS1 m*=0.88`) report `T_max_ref_mev < 0.012 MeV` despite `s_th` reaching `3.5 k_B/baryon`. As quantified in Theorem 2, the outer-crust + `Y_e = 0.08` bug biases `R_1.4` by up to `+1.41 km` (`MS1`).
7. **Maxwell-inconsistent thermal extension & constant-rate heating artifact:** Theorem 1 certifies a `44.54%` normalized Maxwell violation in `solve.cpp`'s Padé/clamped thermal pressure. In `evolve_remnant`, line 1102 injects a hard-coded `0.04 M_sun c^2` of viscous shear heating regardless of `a_inv_init` (weighted by `1/max(a_inv_init, 0.5)`), causing **`122/160` (`76.25%`)** of non-prompt-collapse sample tracks to **end hotter than they started**.
8. **Hard neutrino-blackbody & wind caps plus time-step overshoot:** All 16 shards saturate `L_bb(T_nu = 9.0 MeV)` (`max |L_peak / L_bb(9 MeV) - 1| = 8.45e-5`), and `5/16` shards overshoot `t_max = 2500 ms` (`t_coll_max_ms = 2502.18 ms`).

### Complete 16-Shard Comparison vs Pure Analytic Fallback

| `tid` | EOS | $m_0^*$ | `Mmax_tov_b` | `R14` (km) | `Tmax` (MeV) | `res_diff` | `prompt` | `hmns` (shard) | `Δhmns` vs fb | `tmean` fb (ms) | `tmean` shard (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `SLy` | `0.62` | `2.3891` | `11.322` | `70.26` | `1.38e-16` | `26784` | `22272` | **`+6000`** | `318.44` | **`630.24`** |
| 1 | `APR4` | `0.62` | `2.6304` | `10.825` | `63.09` | `0.00e+00` | `26784` | `15840` | `0` | `303.31` | `303.31` |
| 2 | `MPA1` | `0.62` | `2.9680` | `12.028` | `55.92` | `1.92e-16` | `26784` | `16992` | `0` | `366.21` | `366.21` |
| 3 | `H4` | `0.62` | `2.1402` | `14.347` | `0.01` | `1.54e-16` | `26784` | `17712` | `0` | `282.87` | `282.87` |
| 4 | `ALF2` | `0.62` | `2.2262` | `12.156` | `95.59` | `1.28e-16` | `26784` | `16704` | `0` | `306.18` | `306.18` |
| 5 | `MS1` | `0.62` | `3.0937` | `16.328` | `0.00` | `1.98e-16` | `26784` | `18984` | `0` | `347.96` | `347.96` |
| 6 | `SFHoFit` | `0.62` | `2.3218` | `10.854` | `73.72` | `0.00e+00` | `26784` | `15984` | `0` | `315.71` | `315.71` |
| 7 | `DD2Fit` | `0.62` | `2.7433` | `12.654` | `0.01` | `2.08e-16` | `26784` | `17424` | `0` | `370.04` | `370.04` |
| 8 | `SLy` | `0.88` | `2.3891` | `11.322` | `32.77` | `1.38e-16` | `28224` | `13248` | `0` | `253.25` | `253.25` |
| 9 | `APR4` | `0.88` | `2.6304` | `10.825` | `54.55` | `2.19e-16` | `28224` | `13104` | `0` | `180.16` | `180.16` |
| 10 | `MPA1` | `0.88` | `2.9680` | `12.028` | `45.53` | `0.00e+00` | `28224` | `13248` | `0` | `162.41` | `162.41` |
| 11 | `H4` | `0.88` | `2.1402` | `14.347` | `0.01` | `1.54e-16` | `28224` | `13320` | `0` | `251.62` | `251.62` |
| 12 | `ALF2` | `0.88` | `2.2262` | `12.156` | `55.18` | `1.30e-16` | `28224` | `12864` | `0` | `200.86` | `200.86` |
| 13 | `MS1` | `0.88` | `3.0937` | `16.328` | `0.00` | `1.99e-16` | `28224` | `14256` | `0` | `223.22` | `223.22` |
| 14 | `SFHoFit` | `0.88` | `2.3218` | `10.854` | `35.40` | `1.24e-16` | `28224` | `13056` | `0` | `249.48` | `249.48` |
| 15 | `DD2Fit` | `0.88` | `2.7433` | `12.654` | `26.12` | `2.10e-16` | `28224` | `13392` | `0` | `188.77` | `188.77` |

Totals across 16 shards: `prompt = 440,064`, `hmns = 248,400` (`242,400` pure fallback + `6,000` pothole on `tid=0`), `smns = 462,216` (`468,216` pure fallback − `6,000`), `stable = 139,560`, total = `1,290,240`. Note honestly that only `tid=0` was replayed directly in C++ at production resolution to isolate the exact `(0.5, 0)` pothole; for `tid=1..15`, exact agreement across all `80,640` trajectories rules out any trajectory-intersected KEH deviation, though we do not assert zero unhit potholes off the trajectory set.

---

## 6. Relation to Recent Literature (Regime Map)

- **Prompt collapse:** Bauswein, Baumgarte & Janka (2013) establish the quasi-universal relation $M_{\rm thres}(M_{\max}, C_{1.6}^*)$, and Raithel & Paschalidis (2026, `arXiv:2508.09333`) show equal-mass prompt-collapse thresholds are insensitive to realistic finite-$T$ prescriptions at sub-percent level.
- **Post-merger equilibria with fixed profiles:** Barman & Chatterjee (2026, `arXiv:2611.35701`) scan nucleonic and hyperonic EOS families holding rotation and thermal profiles fixed.
- **Finite-$T$ effective mass in 3D NR:** Fields et al. (2023, `arXiv:2302.11359`) vary $m^*$ in controlled microphysical EOSs with M1 neutrino transport, finding colder, more compact remnants at larger specific heat (consistent with Theorem 1(2)).
- **Observational lifetime constraint:** Sneppen et al. (2026, `arXiv:2411.03427`) constrain GW170817's remnant lifetime to `20–30 ms` and $M_{\rm thres} \lesssim 2.93\,M_\odot$ via AT2017gfo's possible He I feature; Theorem 3 shows why core neutrino cooling alone cannot drive that window under canonical $T_\nu \approx 9\,\mathrm{MeV}$ assumptions.
- **Comprehensive review:** Sedrakian (2026, `arXiv:2605.26308`) and Cowan et al. (2021, `arXiv:1901.01410`) frame the still-open end-to-end problem uniting microphysics, neutrino transport, and MRI angular-momentum transport.

---

## 7. Verified References

1. J. J. Cowan, C. Sneden, J. E. Lawler, A. Aprahamian, M. Wiescher, K. Langanke, G. Martínez-Pinedo, and F.-K. Thielemann, *Origin of the heaviest elements: The rapid neutron-capture process*, *Rev. Mod. Phys.* **93**, 015002 (2021), [`doi:10.1103/RevModPhys.93.015002`](https://doi.org/10.1103/RevModPhys.93.015002), [`arXiv:1901.01410`](https://arxiv.org/abs/1901.01410).
2. C. A. Raithel and V. Paschalidis, *Impact of thermal effects on prompt-collapse binary neutron star mergers*, *Phys. Rev. D* **113**, 043060 (2026), [`doi:10.1103/rs9d-dhkm`](https://doi.org/10.1103/rs9d-dhkm), [`arXiv:2508.09333`](https://arxiv.org/abs/2508.09333).
3. A. Sedrakian, *Nuclear Physics of Binary Neutron Star Mergers*, [`arXiv:2605.26308`](https://arxiv.org/abs/2605.26308) (2026).
4. A. Sneppen, O. Just, A. Bauswein, R. Damgaard, D. Watson, L. J. Shingles, C. E. Collins, S. A. Sim, Z. Xiong, G. Martínez-Pinedo, et al., *Helium as an indicator of the neutron-star merger remnant lifetime and its potential for equation of state constraints*, *Phys. Rev. D* **113**, 063038 (2026), [`doi:10.1103/5j43-l6xr`](https://doi.org/10.1103/5j43-l6xr), [`arXiv:2411.03427`](https://arxiv.org/abs/2411.03427).
5. N. Barman and D. Chatterjee, *Investigating the stability of Binary Neutron Star Post-Merger Remnants with Realistic Equations of State*, [`arXiv:2611.35701`](https://arxiv.org/abs/2611.35701) (2026).
6. J. Fields, A. Prakash, M. Breschi, D. Radice, S. Bernuzzi, and A. da Silva Schneider, *Thermal Effects in Binary Neutron Star Mergers*, *ApJL* **952**, L36 (2023), [`doi:10.3847/2041-8213/ace5b2`](https://doi.org/10.3847/2041-8213/ace5b2), [`arXiv:2302.11359`](https://arxiv.org/abs/2302.11359).
7. J. S. Read, B. D. Lackey, B. J. Owen, and J. L. Friedman, *Constraints on a phenomenologically parametrized neutron-star equation of state*, *Phys. Rev. D* **79**, 124032 (2009), [`doi:10.1103/PhysRevD.79.124032`](https://doi.org/10.1103/PhysRevD.79.124032), [`arXiv:0812.2163`](https://arxiv.org/abs/0812.2163).
8. C. Breu and L. Rezzolla, *Maximum mass, moment of inertia and compactness of relativistic stars*, *Mon. Not. R. Astron. Soc.* **459**, 646–656 (2016), [`doi:10.1093/mnras/stw575`](https://doi.org/10.1093/mnras/stw575), [`arXiv:1601.06083`](https://arxiv.org/abs/1601.06083).
9. A. Bauswein, T. W. Baumgarte, and H.-T. Janka, *Prompt Merger Collapse and the Maximum Mass of Neutron Stars*, *Phys. Rev. Lett.* **111**, 131101 (2013), [`doi:10.1103/PhysRevLett.111.131101`](https://doi.org/10.1103/PhysRevLett.111.131101), [`arXiv:1307.5191`](https://arxiv.org/abs/1307.5191).
10. B. P. Abbott et al. (LIGO Scientific Collaboration and Virgo Collaboration), *Properties of the Binary Neutron Star Merger GW170817*, *Phys. Rev. X* **9**, 011001 (2019), [`doi:10.1103/PhysRevX.9.011001`](https://doi.org/10.1103/PhysRevX.9.011001), [`arXiv:1805.11579`](https://arxiv.org/abs/1805.11579).
11. B. Margalit and B. D. Metzger, *Constraining the Maximum Mass of Neutron Stars from Multi-messenger Observations of GW170817*, *ApJL* **850**, L19 (2017), [`doi:10.3847/2041-8213/aa991c`](https://doi.org/10.3847/2041-8213/aa991c), [`arXiv:1710.05938`](https://arxiv.org/abs/1710.05938).
12. C. A. Raithel, F. Özel, and D. Psaltis, *Finite-temperature Extension for Cold Neutron Star Equations of State*, *ApJ* **875**, 12 (2019), [`doi:10.3847/1538-4357/ab08ea`](https://doi.org/10.3847/1538-4357/ab08ea), [`arXiv:1902.10735`](https://arxiv.org/abs/1902.10735).
13. A. S. Schneider, L. F. Roberts, C. D. Ott, and E. O'Connor, *Equation of state effects in the core collapse of a $20\text{--}M_\odot$ star*, *Phys. Rev. C* **100**, 055802 (2019), [`doi:10.1103/PhysRevC.100.055802`](https://doi.org/10.1103/PhysRevC.100.055802), [`arXiv:1906.02009`](https://arxiv.org/abs/1906.02009).
14. H. A. Buchdahl, *General Relativistic Fluid Spheres*, *Phys. Rev.* **116**, 1027–1034 (1959), [`doi:10.1103/PhysRev.116.1027`](https://doi.org/10.1103/PhysRev.116.1027).
15. C. E. Rhoades and R. Ruffini, *Maximum Mass of a Neutron Star*, *Phys. Rev. Lett.* **32**, 324–327 (1974), [`doi:10.1103/PhysRevLett.32.324`](https://doi.org/10.1103/PhysRevLett.32.324).
16. S. Koranda, N. Stergioulas, and J. L. Friedman, *Upper Limits Set by Causality on the Rotation and Mass of Uniformly Rotating Relativistic Stars*, *ApJ* **488**, 799–806 (1997), [`doi:10.1086/304714`](https://doi.org/10.1086/304714).
17. B. L. Friman and O. V. Maxwell, *Neutrino emissivities of neutron stars*, *ApJ* **232**, 541 (1979), [`doi:10.1086/157313`](https://doi.org/10.1086/157313).
18. J. M. Lattimer, C. J. Pethick, M. Prakash, and P. Haensel, *Direct URCA process in neutron stars*, *Phys. Rev. Lett.* **66**, 2701–2704 (1991), [`doi:10.1103/PhysRevLett.66.2701`](https://doi.org/10.1103/PhysRevLett.66.2701).
19. Y.-Z. Qian and S. E. Woosley, *Nucleosynthesis in Neutrino-driven Winds. I. The Physical Conditions*, *ApJ* **471**, 331–351 (1996), [`doi:10.1086/177973`](https://doi.org/10.1086/177973).
20. F. Galeazzi, W. Kastaun, L. Rezzolla, and J. A. Font, *Implementation of a simplified approach to radiative transfer in general relativity*, *Phys. Rev. D* **88**, 064009 (2013), [`doi:10.1103/PhysRevD.88.064009`](https://doi.org/10.1103/PhysRevD.88.064009), [`arXiv:1306.4953`](https://arxiv.org/abs/1306.4953).
21. H. Komatsu, Y. Eriguchi, and I. Hachisu, *Rapidly rotating general relativistic stars - I. Numerical method and its application*, *Mon. Not. R. Astron. Soc.* **237**, 355–379 (1989), [`doi:10.1093/mnras/237.2.355`](https://doi.org/10.1093/mnras/237.2.355).
22. G. B. Cook, S. L. Shapiro, and S. A. Teukolsky, *Rapidly rotating neutron stars in general relativity: Realistic equations of state*, *ApJ* **424**, 823 (1994), [`doi:10.1086/173934`](https://doi.org/10.1086/173934).
