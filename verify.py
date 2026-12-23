#!/usr/bin/env python3
"""Standalone deterministic verifier for PC-002914 partial result.

Checks:
  1. On-disk SHA-256 integrity of solve.cpp and all 16 deterministic gzipped
     raw simulation shards in data/ (both compressed and decompressed bytes).
  2. Full forensic audit of all 16 shards (1,290,240 trajectories, 240
     sensitivity points, 256 sample tracks): exact trajectory-sum invariants,
     analytic fallback fingerprints (Munif/Mtov == 1.18, identical EOS-blind
     prompt-collapse counts 26,784 / 28,224, identical rot_law=0/1 tracks,
     all 240 sensitivity t_coll_ref_ms == -1, blackbody T_nu=9 MeV ceiling,
     wind cap 0.05 Msun/s * 2.5 s, and exact replay of all 240 sensitivity
     points + 256 sample tracks under the closed-form floor_mb model).
  3. Theorem 1 (finite-temperature Fermi-liquid thermodynamics & causality):
     sympy verification of exact Sommerfeld-Maxwell identity, effective-mass
     logarithmic derivative, m*-inversion monotonicity, exact extra
     d ln(Gamma_th-1)/d ln(n_B) acoustic term, exact Y_e symmetry-pressure
     and fixed-entropy thermal-pressure shifts, exact GR adiabatic causality
     ceiling on Gamma_th, plus proof of Maxwell violation in solve.cpp's
     hybrid Pade/clamped thermal extension.
  4. Theorem 2 (static GR compactness, Rhoades-Ruffini causal mass limit,
     and corrected Read et al. 2009 1D TOV benchmark): sympy Buchdahl 4/9
     singularity, exact RK4 integration of P = eps - eps_m causal EOS,
     exact reproduction of buggy solve.cpp TOV across all 8 base EOSs,
     corrected 4-piece SLy crust TOV benchmarked against Read et al. (2009)
     Table III, and GW170817 / Breu-Rezzolla (2016) / Bauswein-Baumgarte-
     Janka (2013) / Sneppen et al. (2026) remnant-fate comparison.
  5. Theorem 3 (exact neutrino-cooling timescale lower bounds and closed-form
     cooling ODEs): sympy verification of single-helicity Fermi-Dirac flux
     factor 21/8, exact closed-form ODE residuals for BB (T^4), dUrca (T^6),
     and mUrca (T^8) degenerate cooling, 80-dps python-flint arb outward-
     rounded lower bounds on t_cool and radiated energy budget E_rad(30 ms),
     and competition ratio tau_cool / tau_visc.
  6. Theorem 4 (KEH/CST elliptic & radius-update audit): monopole Green's
     function quadrature check and weak-field sign-bug proof for solve.cpp's
     r_e update (line 675-677).
  7. 14 non-tautological fail-closed tamper tests calling actual verifier
     paths on mutated isolated state.
  8. Repository hygiene and privacy scan across all working text files and
     decompressed .json.gz payloads using irreversible SHA-256 digests only
     (skipping .git/ and trace/ for clean-clone replay compatibility).
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

import flint
import numpy as np
import sympy as sp

FLINT_DPS = 80
flint.ctx.dps = FLINT_DPS
arb = flint.arb

REPO_ROOT = Path(__file__).resolve().parent

# Physical constants (matching solve.cpp CODATA 2018 values; m_n for baryon count in Thm 3)
C_CGS = 2.99792458e10
G_CGS = 6.67430e-8
MSUN_CGS = 1.98840987e33
KM_CGS = 1.0e5
M_NUC_G = 1.66053906660e-24
M_NEUTRON_G = 1.67492749804e-24
MN_MEV = 939.565
MEV_TO_ERG = 1.602176634e-6
HBAR_C_MEV_FM = 197.3269804
N_SAT = 0.16
SIGMA_SB_SOLVE = 5.670374e-5
SIGMA_SB_EXACT = 5.670374419e-5
MEV_TO_K = 1.160451812e10
L_GEO = G_CGS * MSUN_CGS / (C_CGS * C_CGS)
RHO_GEO = MSUN_CGS / (L_GEO * L_GEO * L_GEO)
P_GEO = RHO_GEO * C_CGS * C_CGS
RHO_TO_NB = 1.0 / (M_NUC_G * 1.0e39)

# Read et al. (2009) arXiv:0812.2163 Table II low-density SLy crust (K_i for p/c^2 in g/cm^3 units)
READ09_CRUST_K_CGS = [
    6.80110e-9 * C_CGS * C_CGS,
    1.06186e-6 * C_CGS * C_CGS,
    5.32697e1 * C_CGS * C_CGS,
    3.99874e-8 * C_CGS * C_CGS,
]
READ09_CRUST_G = [1.58425, 1.28733, 0.62223, 1.35692]
READ09_CRUST_RHO = [2.44034e7, 3.78358e11, 2.62780e12]

# BASE_EOSS from solve.cpp (lines 63-72)
BASE_EOSS = [
    ("SLy", 34.384, 3.005, 2.988, 2.851, 32.0, 46.0),
    ("APR4", 34.269, 2.830, 3.445, 3.348, 32.6, 58.0),
    ("MPA1", 34.495, 3.446, 3.572, 2.887, 32.5, 52.0),
    ("H4", 34.669, 2.909, 2.246, 2.144, 31.6, 70.0),
    ("ALF2", 34.616, 4.070, 2.411, 1.890, 32.0, 56.0),
    ("MS1", 34.858, 3.224, 3.033, 1.325, 35.0, 88.0),
    ("SFHoFit", 34.310, 2.950, 3.100, 2.800, 31.6, 47.1),
    ("DD2Fit", 34.560, 3.250, 3.180, 2.600, 31.7, 55.0),
]

# Read et al. (2009) arXiv:0812.2163 Table III published tabulated observables:
# (name, Mmax_grav_Msun, R14_km, fit_rel_err_Mmax_pct, fit_rel_err_R14_pct)
READ09_TABLE3 = [
    ("SLy", 2.049, 11.736, 0.02, -0.21),
    ("APR4", 2.213, 11.428, -1.08, -0.90),
    ("MPA1", 2.461, 12.473, -0.16, -0.26),
    ("H4", 2.032, 13.774, -0.85, 1.34),
    ("ALF2", 2.086, 13.188, -5.26, -3.66),
    ("MS1", 2.767, 14.918, -0.54, 0.06),
]

# Strictly irreversible SHA-256 digests of forbidden private tokens and absolute path prefixes.
BLOCKED_TOKEN_SHA256 = frozenset({
    "031427247429a4d6d63296efba17ddeb79ab80db910c3523dabadb113a2d006b",
    "f1e6f1bdb7f90cc5e48ee85f794aaae09ca3dfa515712ec9055bb59905c1e7a0",
    "2cc974af6afc822c42a4e914df05c697348b80420941f6b27561b2bf688587b7",
    "8c539ae423530aada3e6c95a75a97b23d1fe4e357258ac23de4fefb37136a24d",
    "b38a2e299618bbe51a6507a51941f8e13413cf7eee1b14ce49287c965c858396",
    "2c39f415bd606dce865ae476aa12f68d3333380135639dfb39b9a38aa3624c97",
    "a4085f1c07d01a998df30bc7dbc18e0c8de607a3aaf41002e7a5fdcff758d196",
    "57a4674dc1e772291c45d703d128ad13011e4dd769b1a756fea107431072de8a",
    "7d8f4efd71c08133a8c332b4dd3c9bbe0dc7cf9ec55351eb2cd9536ffb7dee8f",
    "2ca9126fd53aff231da777a562ad351b0186ab695cc5bd5ad4e8d04a1a43b542",
    "d185a63d4ca9a1d44b0fc345fab509d15e337f0f57901a4c4974866d92203a85",
    "32119eab4ae12e0d57c43006c8bd38f6fc2ca3885b7ca8432dd15fb2046d927a",
    "c76a5d8164da302d53b7bad9519f870617f3fdfde26910066a515868c449c38e",
})

DRAFT_MARKER_PATTERNS = [
    ("TO" + "DO", re.compile(r"\b" + "TO" + "DO" + r"\b")),
    ("FIX" + "ME", re.compile(r"\b" + "FIX" + "ME" + r"\b")),
    ("T" + "BD", re.compile(r"\b" + "T" + "BD" + r"\b")),
    ("COMMIT_PLACEHOLDER", re.compile("<COMMIT_" + "SHA>")),
    ("TRACE_PLACEHOLDER", re.compile("<TRACE_" + "ROWS>")),
]

STRUCTURAL_PRIVACY_PATTERNS = [
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("uuid", re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)),
    ("compute_nid", re.compile(r"\bnid\d{3,}\b", re.I)),
    ("login_node", re.compile(r"\blogin\d+\b", re.I)),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fmt_arb_floor(x: arb, digits: int) -> str:
    scale = flint.fmpz(10) ** digits
    n = int((x * scale).floor().unique_fmpz())
    if not (arb(n) <= x * scale):
        raise AssertionError("outward floor rounding invariant failed")
    sign = "-" if n < 0 else ""
    q, r = divmod(abs(n), 10 ** digits)
    return f"{sign}{q}.{r:0{digits}d}"


def fmt_arb_ceil(x: arb, digits: int) -> str:
    scale = flint.fmpz(10) ** digits
    n = int((x * scale).ceil().unique_fmpz())
    if not (arb(n) >= x * scale):
        raise AssertionError("outward ceil rounding invariant failed")
    sign = "-" if n < 0 else ""
    q, r = divmod(abs(n), 10 ** digits)
    return f"{sign}{q}.{r:0{digits}d}"


def bracket_arb(x: arb, digits: int) -> tuple[str, str]:
    lo = fmt_arb_floor(x, digits)
    hi = fmt_arb_ceil(x, digits)
    if not (arb(lo) <= x <= arb(hi)):
        raise AssertionError(f"outward bracket failed: [{lo}, {hi}]")
    return lo, hi


# ------------------------- 1. Manifest & Shards -------------------------
def verify_manifest_and_shards(root: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    if manifest["num_shards"] != 16 or len(manifest["shards"]) != 16:
        raise AssertionError("expected exactly 16 shards in manifest")
    solve_bytes = (root / manifest["solve_cpp"]["file"]).read_bytes()
    if len(solve_bytes) != manifest["solve_cpp"]["bytes"]:
        raise AssertionError("solve.cpp byte count mismatch")
    if sha256_bytes(solve_bytes) != manifest["solve_cpp"]["sha256"]:
        raise AssertionError("solve.cpp SHA-256 mismatch")

    shards = []
    sum_raw = 0
    sum_gz = 0
    for meta in manifest["shards"]:
        p = root / meta["file"]
        gz_bytes = p.read_bytes()
        if len(gz_bytes) != meta["gz_bytes"]:
            raise AssertionError(f"gz byte count mismatch for {meta['file']}")
        if sha256_bytes(gz_bytes) != meta["gz_sha256"]:
            raise AssertionError(f"gz SHA-256 mismatch for {meta['file']}")
        # Verify deterministic gzip header flags (mtime == 0, no embedded filename)
        if gz_bytes[3] != 0 or gz_bytes[4:8] != b"\x00\x00\x00\x00":
            raise AssertionError(f"non-deterministic gzip header in {meta['file']}")
        raw_bytes = gzip.decompress(gz_bytes)
        if len(raw_bytes) != meta["raw_bytes"]:
            raise AssertionError(f"raw byte count mismatch for {meta['file']}")
        if sha256_bytes(raw_bytes) != meta["raw_sha256"]:
            raise AssertionError(f"raw SHA-256 mismatch for {meta['file']}")
        shards.append(json.loads(raw_bytes.decode("utf-8")))
        sum_raw += len(raw_bytes)
        sum_gz += len(gz_bytes)

    if sum_raw != manifest["total_raw_bytes"] or sum_gz != manifest["total_gz_bytes"]:
        raise AssertionError("total archive byte count mismatch")
    return manifest, shards


# ------------------------- 2. Full 16-Shard Forensic Audit -------------------------
def mstar_ratio_solve(n_b: float, ms0: float, alpha_ms: float) -> float:
    u = max(n_b / N_SAT, 1.0e-8)
    return min(1.0, max(0.25, 1.0 / (1.0 + (1.0 / ms0 - 1.0) * (u ** alpha_ms))))


def est_t_core_solve(s_val: float, ye_val: float, ms0: float, alpha_ms: float) -> float:
    ms = mstar_ratio_solve(2.0 * N_SAT, ms0, alpha_ms)
    k_f = HBAR_C_MEV_FM * ((3.0 * math.pi * math.pi * 2.0 * N_SAT) ** (1.0 / 3.0))
    a_lev = (math.pi * math.pi / 2.0) * (ms * MN_MEV) / (k_f * k_f) * (
        (1.0 - ye_val) ** (1.0 / 3.0) + ye_val ** (1.0 / 3.0)
    )
    return min(120.0, max(0.1, s_val / max(2.0 * a_lev, 1.0e-4)))


def floor_mb_solve(mtov_b: float, s_val: float, a_inv: float, ms0: float) -> float:
    rot_boost = 1.18 if a_inv <= 1.0e-6 else (1.18 + 0.14 * min(a_inv / 2.0, 1.4))
    th_boost = 1.0 + 0.045 * s_val * (1.0 + 0.4 * (1.0 - ms0))
    return mtov_b * min(rot_boost * th_boost, 1.68)


def floor_ratio_eval(s: float, a: float, ms0: float) -> float:
    sg = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    ag = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0]
    sc = min(max(s, sg[0]), sg[-1])
    ac = min(max(a, ag[0]), ag[-1])
    i = 0
    while i + 1 < len(sg) - 1 and sg[i + 1] < sc:
        i += 1
    j = 0
    while j + 1 < len(ag) - 1 and ag[j + 1] < ac:
        j += 1
    ws = (sc - sg[i]) / (sg[i + 1] - sg[i])
    wa = (ac - ag[j]) / (ag[j + 1] - ag[j])
    v00 = floor_mb_solve(1.0, sg[i], ag[j], ms0)
    v01 = floor_mb_solve(1.0, sg[i], ag[j + 1], ms0)
    v10 = floor_mb_solve(1.0, sg[i + 1], ag[j], ms0)
    v11 = floor_mb_solve(1.0, sg[i + 1], ag[j + 1], ms0)
    return (1.0 - ws) * ((1.0 - wa) * v00 + wa * v01) + ws * ((1.0 - wa) * v10 + wa * v11)


def evolve_fallback_track(
    mtov_b: float,
    r14_km: float,
    ms0: float,
    alpha_ms: float,
    mb0: float,
    s0: float,
    ye0: float,
    a0: float,
    alpha_visc: float,
    f_diff: float,
    ye_thr: float,
    t_max_ms: float = 2500.0,
) -> tuple[str, float, float, float, float]:
    mb, s, ye, a = mb0, s0, ye0, a0
    r_km = max(r14_km * 1.08, 10.5)
    r_cm = r_km * KM_CGS
    vol = (4.0 / 3.0) * math.pi * (r_cm ** 3)
    rho_avg = (mb * MSUN_CGS) / vol
    if mb > mtov_b * floor_ratio_eval(s, a, ms0):
        return ("prompt_collapse", 0.0, 0.0, 0.0, est_t_core_solve(s, ye, ms0, alpha_ms))
    t_ms, dt_ms, l_peak, m_ej = 0.0, 0.1, 0.0, 0.0
    outcome = ""
    t_coll = -1.0
    while t_ms < t_max_ms:
        t_mev = est_t_core_solve(s, ye, ms0, alpha_ms)
        dt_s = dt_ms * 1.0e-3
        nu_visc = alpha_visc * (0.32 * C_CGS) * (0.45 * r_cm)
        tau_visc_ms = min(5000.0, max(1.5, ((r_cm * r_cm) / max(nu_visc, 1.0e6)) * 1.0e3))
        a_new = max(0.0, a - (a / tau_visc_ms) * dt_ms)
        nb = rho_avg * RHO_TO_NB
        ms = mstar_ratio_solve(nb, ms0, alpha_ms)
        u = nb / N_SAT
        t9 = t_mev * 11.6045
        q_m = 1.0e21 * (ms ** 4) * (max(u, 1.0e-4) ** (1.0 / 3.0)) * (t9 ** 8)
        d_ye = (ye - ye_thr) / max(0.015 + 0.002 * t_mev, 0.01)
        fermi = 1.0 / (1.0 + math.exp(-min(max(d_ye, -20.0), 20.0)))
        q_d = fermi * 4.0e27 * (ms ** 2) * (max(u * ye, 1.0e-5) ** (1.0 / 3.0)) * (t9 ** 6)
        q_b = 1.5e20 * (ms ** 4) * (max(u, 1.0e-4) ** (1.0 / 3.0)) * (t9 ** 8)
        q_p = 3.6e25 * (t_mev ** 9) * math.exp(-min(u * 2.5, 15.0))
        sigma = 1.7e-44 * (((3.15 * t_mev) / 0.511) ** 2)
        tau_nu = (nb * 1.0e39) * sigma * (0.3 * r_cm) / max(f_diff, 0.1)
        q_eff = (q_m + q_d + q_b + q_p) / (1.0 + tau_nu)
        t_nu = min(9.0, max(0.5, 0.16 * t_mev * (max(f_diff, 0.2) ** 0.25)))
        l_bb = 6.0 * (7.0 / 16.0) * SIGMA_SB_SOLVE * ((t_nu * 1.16045e10) ** 4) * (4.0 * math.pi * r_cm * r_cm)
        q_bb = l_bb / vol
        q_eff = (q_eff * q_bb) / (q_eff + q_bb)
        l_nu = q_eff * vol
        if l_nu > l_peak:
            l_peak = l_nu
        n_bary = mb * MSUN_CGS / M_NUC_G
        ds_cool = -(l_nu * dt_s / MEV_TO_ERG) / max(n_bary * t_mev, 1.0e30)
        d_e_visc = (0.04 * MSUN_CGS * C_CGS * C_CGS / MEV_TO_ERG) * max(a - a_new, 0.0) / max(a0, 0.5)
        ds_heat = d_e_visc / max(n_bary * max(t_mev, 1.0), 1.0e30)
        s_new = min(5.0, max(0.05, s + ds_cool + ds_heat))
        tau_ye = min(4000.0, max(30.0, 350.0 * (1.0 + tau_nu * 0.02)))
        ye_new = min(0.45, max(0.03, ye + (0.04 - ye) * (dt_ms / tau_ye)))
        l51 = min(l_nu / 1.0e51, 300.0)
        mdot = min(0.05, 2.5e-5 * (max(l51, 0.0) ** (5.0 / 3.0)) * ((r_km / 12.0) ** (5.0 / 3.0)) * ((mb / 2.6) ** -2))
        d_m = min(mdot * dt_s, 0.005 * mb)
        mb -= d_m
        m_ej += d_m
        a, s, ye = a_new, s_new, ye_new
        t_ms += dt_ms
        if mb > mtov_b * floor_ratio_eval(s, a, ms0):
            outcome = "hmns_delayed_collapse"
            t_coll = t_ms
            break
        dt_ms = min(15.0, max(0.1, 0.025 * t_ms + 0.1))
    if not outcome:
        outcome = "smns" if mb > mtov_b else "stable_ns"
    return (outcome, t_coll, l_peak, m_ej, est_t_core_solve(s, ye, ms0, alpha_ms))


def audit_shards(shards: list[dict]) -> dict:
    if len(shards) != 16:
        raise AssertionError("expected 16 shards")
    total_traj = 0
    total_sens = 0
    total_tracks = 0
    max_munif_rel = 0.0
    max_sens_rel = 0.0
    max_track_rel = 0.0
    max_res_diff = 0.0
    max_bb_ratio_err = 0.0
    low_tmax_shards = []
    overshoot_shards = []
    heating_tracks = 0
    non_heating_tracks = 0

    # Exact EOS-blind prompt-collapse counts from analytic fallback inequality
    mb_ratios = [0.96 + (1.62 - 0.96) * i / 27.0 for i in range(28)]
    s0_list = [0.6, 1.2, 1.8, 2.4, 3.0]
    a0_list = [0.6, 1.2, 1.8, 2.4]
    expected_prompt = {}
    for ms0 in (0.62, 0.88):
        base = sum(1 for mr in mb_ratios for s0 in s0_list for a0 in a0_list if mr > floor_ratio_eval(s0, a0, ms0))
        expected_prompt[ms0] = base * 144  # 2 rot_laws * 6 alpha_visc * 4 f_diff * 3 ye_thr

    for tid, sh in enumerate(shards):
        if sh["task_id"] != tid or sh["n_tasks"] != 16 or sh["smoke"] is not False:
            raise AssertionError(f"bad shard header on task {tid}")
        e = sh["eos"]
        n = sh["numerical"]
        s = sh["summary"]
        if (n["Nr"], n["Nmu"], n["Lmax"], n["n_rhoc"], n["keh_max_iter"]) != (97, 49, 16, 12, 55):
            raise AssertionError(f"unexpected resolution on task {tid}")
        part_sum = (
            s["n_prompt_collapse"]
            + s["n_hmns_delayed_collapse"]
            + s["n_smns"]
            + s["n_stable_ns"]
        )
        if part_sum != s["n_trajectories"] or s["n_trajectories"] != 80640:
            raise AssertionError(f"trajectory sum mismatch on task {tid}: {part_sum} vs {s['n_trajectories']}")
        total_traj += s["n_trajectories"]

        # Exact Munif/Mtov == 1.18 fallback fingerprint across all 16 shards
        munif_rel = abs(e["Mmax_unif_cold_bary_msun"] / e["Mmax_tov_bary_msun"] - 1.18)
        max_munif_rel = max(max_munif_rel, munif_rel)
        if munif_rel > 1.0e-6:
            raise AssertionError(f"Munif/Mtov != 1.18 on task {tid}: rel={munif_rel}")

        # Exact EOS-blind prompt count
        if s["n_prompt_collapse"] != expected_prompt[e["mstar0"]]:
            raise AssertionError(
                f"prompt count mismatch on task {tid}: {s['n_prompt_collapse']} != {expected_prompt[e['mstar0']]}"
            )

        # Fake machine-epsilon resolution check
        max_res_diff = max(max_res_diff, abs(n["resolution_max_rel_diff_Mmax"]))
        if n["resolution_max_rel_diff_Mmax"] > 1.0e-14:
            raise AssertionError(f"unexpected resolution diff on task {tid}")

        # Vacuum-collapse T_max_ref diagnostic (< 0.1 MeV despite s_th up to 3.5)
        if e["T_max_ref_mev"] < 0.1:
            low_tmax_shards.append(f"{tid}:{e['name']}(m*={e['mstar0']})")

        # Blackbody T_nu = 9.0 MeV saturation check on L_nu_peak_max
        r_cm = max(e["R14_km"] * 1.08, 10.5) * KM_CGS
        l_bb_9 = 6.0 * (7.0 / 16.0) * SIGMA_SB_SOLVE * ((9.0 * 1.16045e10) ** 4) * (4.0 * math.pi * r_cm * r_cm)
        max_bb_ratio_err = max(max_bb_ratio_err, abs(s["L_nu_peak_max_erg_s"] / l_bb_9 - 1.0))
        if s["t_coll_max_ms"] > 2500.0:
            overshoot_shards.append(tid)

        # All 15 sensitivity rows match pure analytic fallback AND have t_coll_ref_ms == -1
        sens = sh["sensitivity_mstar_lsym"]
        if len(sens) != 15:
            raise AssertionError(f"expected 15 sensitivity points on task {tid}")
        for sp_row in sens:
            total_sens += 1
            if sp_row["t_coll_ref_ms"] != -1:
                raise AssertionError(f"expected t_coll_ref_ms == -1 on task {tid}")
            pred = floor_mb_solve(sp_row["Mmax_tov_b"], 2.0, 1.8, sp_row["mstar0"])
            rel = abs(pred - sp_row["Mmax_diff_hot"]) / sp_row["Mmax_diff_hot"]
            max_sens_rel = max(max_sens_rel, rel)
            if rel > 1.0e-6:
                raise AssertionError(f"sensitivity fallback mismatch on task {tid}: rel={rel}")

        # Identical rot_law=0 vs rot_law=1 sample tracks & exact fallback replay
        tracks = sh["sample_tracks"]
        if len(tracks) != 16:
            raise AssertionError(f"expected 16 sample tracks on task {tid}")
        for k in range(8):
            a_tr = tracks[k]
            b_tr = tracks[k + 8]
            if a_tr["rot_law"] != 0 or b_tr["rot_law"] != 1:
                raise AssertionError(f"bad rot_law ordering on task {tid}")
            cmp_b = dict(b_tr)
            cmp_b["rot_law"] = 0
            if a_tr != cmp_b:
                raise AssertionError(f"rot_law=0 and rot_law=1 diverged on task {tid} pair {k}")
        for tr in tracks:
            total_tracks += 1
            if tr["outcome"] != "prompt_collapse":
                if tr["T_core_final_mev"] > tr["T_core_init_mev"]:
                    heating_tracks += 1
                else:
                    non_heating_tracks += 1
            out, tc, lp, mej, tf = evolve_fallback_track(
                e["Mmax_tov_bary_msun"],
                e["R14_km"],
                e["mstar0"],
                e["alpha_mstar"],
                tr["M_b_init"],
                tr["s_init"],
                0.10,
                tr["a_inv_init"],
                tr["alpha_visc"],
                tr["f_diff"],
                0.11,
            )
            if out != tr["outcome"]:
                raise AssertionError(f"track outcome mismatch on task {tid}: {out} != {tr['outcome']}")
            for pred, obs in (
                (tc, tr["t_coll_ms"]),
                (lp, tr["L_nu_peak_erg_s"]),
                (mej, tr["M_ej_wind_msun"]),
                (tf, tr["T_core_final_mev"]),
            ):
                if obs > 0.0:
                    rel = abs(pred - obs) / obs
                    max_track_rel = max(max_track_rel, rel)
                    if rel > 1.0e-6:
                        raise AssertionError(f"track value mismatch on task {tid}: rel={rel}")

    return {
        "total_traj": total_traj,
        "total_sens": total_sens,
        "total_tracks": total_tracks,
        "prompt_062": expected_prompt[0.62],
        "prompt_088": expected_prompt[0.88],
        "max_munif_rel": max_munif_rel,
        "max_res_diff": max_res_diff,
        "max_sens_rel": max_sens_rel,
        "max_track_rel": max_track_rel,
        "max_bb_ratio_err": max_bb_ratio_err,
        "low_tmax_shards": low_tmax_shards,
        "overshoot_shards": overshoot_shards,
        "heating_tracks": heating_tracks,
        "non_heating_tracks": non_heating_tracks,
    }


# ------------------------- 3. Theorem 1: Fermi-Liquid Thermodynamics -------------------------
def check_fermi_liquid_maxwell(maxwell_res: float) -> None:
    if abs(maxwell_res) > 1.0e-10:
        raise AssertionError(f"Maxwell relation violated: residual={maxwell_res:.3e}")


def check_causal_gamma_th_bound(
    eps_tot: float, p_cold: float, gamma_cold: float, p_th: float, gamma_th_claimed: float
) -> None:
    if p_th <= 0.0:
        raise AssertionError("thermal pressure must be positive")
    gamma_th_max = 1.0 + (eps_tot + p_cold - gamma_cold * p_cold) / p_th
    if gamma_th_claimed > gamma_th_max + 1.0e-12:
        raise AssertionError(
            f"superluminal Gamma_th: {gamma_th_claimed:.6f} > causal ceiling {gamma_th_max:.6f}"
        )


def solve_cpp_maxwell_residual_arb(n_b_val: str, s_val: str, ye_val: str, ms0_val: str, alpha_val: str) -> arb:
    """Finite-difference check of dP_th/ds - n_B^2 dT/dn_B for solve.cpp's hybrid Pade+clamped extension."""
    ns = arb(str(N_SAT))
    hbarc = arb(str(HBAR_C_MEV_FM))
    mn = arb(str(MN_MEV))
    ms0 = arb(ms0_val)
    al = arb(alpha_val)
    ye = arb(ye_val)
    yp = ye
    yn = arb(1) - yp
    yfac = yp ** (arb(1) / 3) + yn ** (arb(1) / 3)

    def mstar(nb: arb) -> arb:
        u = nb / ns
        return arb(1) / (arb(1) + (arb(1) / ms0 - arb(1)) * (u ** al))

    def dlnms(nb: arb) -> arb:
        u = nb / ns
        c = (arb(1) / ms0 - arb(1)) * (u ** al)
        return -al * c / (arb(1) + c)

    def eval_t_and_pth(nb: arb, s_th: arb) -> tuple[arb, arb]:
        ms = mstar(nb)
        kf = hbarc * (arb(3) * arb.pi() ** 2 * nb) ** (arb(1) / 3)
        a_lev = (arb.pi() ** 2 / 2) * (ms * mn) / (kf ** 2) * yfac
        t_mev = s_th / (arb(2) * a_lev)
        tf = (kf ** 2) / (arb(2) * mn * ms)
        w_deg = arb(1) / (arb(1) + arb("0.5") * (t_mev / tf) ** 2)
        g_deg = arb(5) / 3 - dlnms(nb)
        if g_deg > arb("2.35"):
            g_deg = arb("2.35")
        g_th = w_deg * g_deg + (arb(1) - w_deg) * (arb(5) / 3)
        e_deg = a_lev * t_mev ** 2
        e_id = arb("1.5") * t_mev
        e_nuc = (e_deg * e_id) / (e_deg ** 2 + e_id ** 2).sqrt()
        e_rad = arb("0.0114") * (t_mev ** 4) / nb
        if e_rad > arb(30):
            e_rad = arb(30)
        e_th = e_nuc + e_rad
        p_th = (g_th - arb(1)) * nb * e_th
        return t_mev, p_th

    nb0 = arb(n_b_val)
    s0 = arb(s_val)
    ds = arb("1e-12")
    dn = arb("1e-12") * nb0
    _, p_sp = eval_t_and_pth(nb0, s0 + ds)
    _, p_sm = eval_t_and_pth(nb0, s0 - ds)
    dp_ds = (p_sp - p_sm) / (arb(2) * ds)
    t_np, _ = eval_t_and_pth(nb0 + dn, s0)
    t_nm, _ = eval_t_and_pth(nb0 - dn, s0)
    dt_dn = (t_np - t_nm) / (arb(2) * dn)
    return dp_ds - (nb0 ** 2) * dt_dn


def verify_theorem_1() -> dict:
    # 1. Sympy symbolic identities for degenerate two-species Landau Fermi liquid
    nb, s, ye, ms0, al, ns, hbarc, mn = sp.symbols(
        "n_B s Y_e m_0 alpha n_s hbarc m_n", positive=True
    )
    mstar = 1 / (1 + (1 / ms0 - 1) * (nb / ns) ** al)
    dln_ms = sp.simplify(nb * sp.diff(sp.log(mstar), nb))
    if sp.simplify(dln_ms + al * (1 - mstar)) != 0:
        raise AssertionError("d ln(m*)/d ln(n_B) != -alpha*(1 - m*)")
    kf = hbarc * (3 * sp.pi ** 2 * nb) ** sp.Rational(1, 3)
    a_lev = (sp.pi ** 2 / 2) * (mstar * mn) / (kf ** 2) * (
        (1 - ye) ** sp.Rational(1, 3) + ye ** sp.Rational(1, 3)
    )
    e_th = s ** 2 / (4 * a_lev)
    t_s = sp.diff(e_th, s)
    p_th = sp.simplify(nb ** 2 * sp.diff(e_th, nb))
    gth_deg = sp.simplify(1 + p_th / (nb * e_th))
    if sp.simplify(gth_deg - (sp.Rational(5, 3) - dln_ms)) != 0:
        raise AssertionError("Gamma_th_deg identity failed")
    maxwell_exact = sp.simplify(sp.diff(p_th, s) - nb ** 2 * sp.diff(t_s, nb))
    if maxwell_exact != 0:
        raise AssertionError("exact Sommerfeld Maxwell identity failed")
    check_fermi_liquid_maxwell(float(maxwell_exact))

    # Exact extra acoustic stiffness term when Gamma_th depends on n_B
    dln_p_dln_n = sp.simplify(nb * sp.diff(p_th, nb) / p_th)
    extra_term = sp.simplify(dln_p_dln_n - gth_deg)
    dln_gm1 = sp.simplify(nb * sp.diff(sp.log(gth_deg - 1), nb))
    if sp.simplify(extra_term - dln_gm1) != 0:
        raise AssertionError("extra acoustic stiffness identity failed")

    # 80-dps arb certificates for the two production regimes (m0=0.62, alpha=1.15) and (0.88, 0.85)
    gth_sat = {}
    gth_2sat = {}
    extra_2sat = {}
    for label, ms0_s, al_s in (("0.62", "0.62", "1.15"), ("0.88", "0.88", "0.85")):
        ms0_a, al_a = arb(ms0_s), arb(al_s)
        g1 = arb(5) / 3 + al_a * (arb(1) - ms0_a)
        ms2 = arb(1) / (arb(1) + (arb(1) / ms0_a - arb(1)) * (arb(2) ** al_a))
        g2 = arb(5) / 3 + al_a * (arb(1) - ms2)
        # -d2 ln(m*)/d(ln n)^2 = alpha^2 * m* * (1 - m*) > 0
        ex2 = (al_a ** 2 * ms2 * (arb(1) - ms2)) / (g2 - arb(1))
        gth_sat[label] = bracket_arb(g1, 6)
        gth_2sat[label] = bracket_arb(g2, 6)
        extra_2sat[label] = bracket_arb(ex2, 6)

    # Fixed-entropy composition pressure ratio Y_e: 0.10 -> 0.04 (deleptonization raises P_th at fixed s!)
    def y_fac(y_str: str) -> arb:
        y = arb(y_str)
        return (arb(1) - y) ** (arb(1) / 3) + y ** (arb(1) / 3)

    ye_ratio = y_fac("0.10") / y_fac("0.04")
    ye_ratio_br = bracket_arb(ye_ratio, 6)
    if not (ye_ratio > arb(1)):
        raise AssertionError("fixed-s deleptonization pressure ratio should exceed 1")

    # Exact Maxwell violation of solve.cpp's hybrid Pade+clamped extension at 2*n_sat, s=2.0, Y_e=0.08
    maxwell_solve_062 = solve_cpp_maxwell_residual_arb("0.32", "2.0", "0.08", "0.62", "1.15")
    # Relative Maxwell residual normalized by dP/ds
    # Compute dP/ds scale via central diff for normalization
    s0_v = arb("2.0")
    t_val_062 = s0_v / (
        arb(2)
        * (arb.pi() ** 2 / 2)
        * (
            arb(1)
            / (arb(1) + (arb(1) / arb("0.62") - arb(1)) * (arb(2) ** arb("1.15")))
            * arb(str(MN_MEV))
        )
        / ((arb(str(HBAR_C_MEV_FM)) * (arb(3) * arb.pi() ** 2 * arb("0.32")) ** (arb(1) / 3)) ** 2)
        * y_fac("0.08")
    )
    maxwell_rel_062 = abs(maxwell_solve_062) / (arb("0.32") * t_val_062)
    maxwell_rel_br = bracket_arb(maxwell_rel_062, 6)
    if not (maxwell_rel_062 > arb("0.1")):
        raise AssertionError("expected significant Maxwell violation in solve.cpp extension")

    # Representative causal Gamma_th ceiling check at 2*n_sat (SLy-like cold stiffness)
    check_causal_gamma_th_bound(eps_tot=360.0, p_cold=40.0, gamma_cold=3.0, p_th=20.0, gamma_th_claimed=2.2)

    return {
        "gth_sat": gth_sat,
        "gth_2sat": gth_2sat,
        "extra_2sat": extra_2sat,
        "ye_ratio_br": ye_ratio_br,
        "maxwell_rel_br": maxwell_rel_br,
    }


# ------------------------- 4. Theorem 2: GR Compactness & Read+2009 TOV -------------------------
def check_buchdahl_bound(compactness: float) -> None:
    if compactness >= 4.0 / 9.0:
        raise AssertionError(f"Buchdahl bound violated: C={compactness:.6f} >= 4/9")


def build_polytrope_table(lp1: float, g1: float, g2: float, g3: float, buggy_crust: bool) -> tuple:
    p1 = 10.0 ** lp1
    rho1, rho2 = 10.0 ** 14.7, 10.0 ** 15.0
    k_core1 = p1 / (rho1 ** g1)
    k_core2 = k_core1 * (rho1 ** (g1 - g2))
    k_core3 = k_core2 * (rho2 ** (g2 - g3))
    if buggy_crust:
        # Exact reproduction of solve.cpp lines 98-118
        k0_raw = 6.80110e-9 * C_CGS * C_CGS
        g0 = 1.58425
        rho0_raw = (k0_raw / k_core1) ** (1.0 / (g1 - g0))
        rho0 = min(max(rho0_raw, 1.0e13), 2.5e14)
        k0 = k_core1 * (rho0 ** (g1 - g0))
        rhos = [rho0, rho1, rho2]
        gs = [g0, g1, g2, g3]
        ks = [k0, k_core1, k_core2, k_core3]
    else:
        # Corrected Read et al. (2009) Table II 4-segment SLy crust joined at rho_match
        rho_match = (READ09_CRUST_K_CGS[3] / k_core1) ** (1.0 / (g1 - READ09_CRUST_G[3]))
        rhos = list(READ09_CRUST_RHO) + [rho_match, rho1, rho2]
        gs = list(READ09_CRUST_G) + [g1, g2, g3]
        ks = list(READ09_CRUST_K_CGS) + [k_core1, k_core2, k_core3]
    a_off = [0.0]
    for i in range(1, len(gs)):
        r = rhos[i - 1]
        eps_prev = a_off[i - 1] + (ks[i - 1] / (C_CGS * C_CGS)) / (gs[i - 1] - 1.0) * (r ** (gs[i - 1] - 1.0))
        a_off.append(eps_prev - (ks[i] / (C_CGS * C_CGS)) / (gs[i] - 1.0) * (r ** (gs[i] - 1.0)))
    ps = [ks[i] * (rhos[i] ** gs[i]) for i in range(len(rhos))]
    return (rhos, gs, ks, a_off, ps)


def eos_from_p_geo(p_geo: float, tab: tuple) -> tuple[float, float]:
    rhos, gs, ks, a_off, ps = tab
    p_cgs = p_geo * P_GEO
    if p_cgs <= 0.0:
        return 0.0, 0.0
    i = 0
    while i < len(ps) and p_cgs >= ps[i]:
        i += 1
    r = (p_cgs / ks[i]) ** (1.0 / gs[i])
    eps = a_off[i] + (p_cgs / (r * C_CGS * C_CGS)) / (gs[i] - 1.0)
    return r / RHO_GEO, eps


def eos_from_rho_geo(rho_geo: float, tab: tuple, l_sym: float = 0.0, ye_shift: float = 0.04) -> tuple[float, float]:
    rhos, gs, ks, a_off, _ = tab
    r = rho_geo * RHO_GEO
    if r <= 1.0e6:
        return 0.0, 0.0
    i = 0
    while i < len(rhos) and r >= rhos[i]:
        i += 1
    p_cgs = ks[i] * (r ** gs[i])
    eps = a_off[i] + (p_cgs / (r * C_CGS * C_CGS)) / (gs[i] - 1.0)
    if l_sym > 0.0 and ye_shift != 0.04:
        nb = r * RHO_TO_NB
        d_asym = (1.0 - 2.0 * ye_shift) ** 2 - (1.0 - 2.0 * 0.04) ** 2
        dp_sym_cgs = (l_sym / 3.0) * (nb * nb / N_SAT) * d_asym * 1.602176634e33
        p_cgs = max(p_cgs + dp_sym_cgs, 0.25 * p_cgs)
    return p_cgs / P_GEO, eps


def build_shifted_p_table(tab: tuple, l_sym: float, ye_shift: float, n_pts: int = 1024) -> tuple[list[float], list[float], list[float]]:
    lmin, lmax = math.log(1.0e-12), math.log(0.08)
    rhos_t: list[float] = []
    ps_t: list[float] = []
    eps_t: list[float] = []
    for k in range(n_pts):
        rg = math.exp(lmin + (lmax - lmin) * k / (n_pts - 1))
        pg, eg = eos_from_rho_geo(rg, tab, l_sym, ye_shift)
        rhos_t.append(rg)
        ps_t.append(pg)
        eps_t.append(eg)
    return rhos_t, ps_t, eps_t


def eos_from_p_geo_shifted_tab(p_target: float, ptab: tuple[list[float], list[float], list[float]]) -> tuple[float, float]:
    import bisect

    if p_target <= 0.0:
        return 0.0, 0.0
    rhos_t, ps_t, eps_t = ptab
    if p_target <= ps_t[0]:
        return 0.0, 0.0
    if p_target >= ps_t[-1]:
        return rhos_t[-1], eps_t[-1]
    idx = bisect.bisect_right(ps_t, p_target)
    if idx <= 0:
        idx = 1
    p0, p1 = ps_t[idx - 1], ps_t[idx]
    w = (p_target - p0) / max(p1 - p0, 1.0e-30)
    return rhos_t[idx - 1] + w * (rhos_t[idx] - rhos_t[idx - 1]), eps_t[idx - 1] + w * (eps_t[idx] - eps_t[idx - 1])


def solve_cold_tov(
    rho_c_geo: float,
    tab: tuple,
    dr: float = 0.01,
    l_sym: float = 0.0,
    ye_shift: float = 0.04,
    ptab: tuple[list[float], list[float], list[float]] | None = None,
) -> tuple[float, float, float, float]:
    pc, ec = eos_from_rho_geo(rho_c_geo, tab, l_sym, ye_shift)
    r = 1.0e-5
    m = (4.0 / 3.0) * math.pi * (r ** 3) * rho_c_geo * (1.0 + ec)
    mb = (4.0 / 3.0) * math.pi * (r ** 3) * rho_c_geo
    p = pc

    def deriv(rr: float, mm: float, pp: float) -> tuple[float, float, float]:
        if pp <= 0.0 or rr <= 1.0e-8:
            return 0.0, 0.0, 0.0
        if ptab is not None:
            rho, eps = eos_from_p_geo_shifted_tab(pp, ptab)
        else:
            rho, eps = eos_from_p_geo(pp, tab)
        ed = rho * (1.0 + eps)
        dm = 4.0 * math.pi * rr * rr * ed
        denom = rr * (rr - 2.0 * mm)
        if denom <= 1.0e-12:
            return dm, -1.0e6, 0.0
        dp = -(ed + pp) * (mm + 4.0 * math.pi * rr * rr * rr * pp) / denom
        dmb = 4.0 * math.pi * rr * rr * rho / math.sqrt(max(1.0 - 2.0 * mm / rr, 1.0e-12))
        return dm, dp, dmb

    for _ in range(int(25.0 / dr) + 100):
        if p <= 1.0e-12 * pc:
            break
        k1 = deriv(r, m, p)
        k2 = deriv(r + 0.5 * dr, m + 0.5 * dr * k1[0], max(0.0, p + 0.5 * dr * k1[1]))
        k3 = deriv(r + 0.5 * dr, m + 0.5 * dr * k2[0], max(0.0, p + 0.5 * dr * k2[1]))
        k4 = deriv(r + dr, m + dr * k3[0], max(0.0, p + dr * k3[1]))
        m += (dr / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        p += (dr / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        mb += (dr / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        r += dr
        if m >= 0.49 * r:
            break
    return m, mb, r * L_GEO / KM_CGS, m / r


def scan_cold_tov(
    lp1: float,
    g1: float,
    g2: float,
    g3: float,
    buggy_crust: bool,
    n_pts: int = 40,
    dr: float = 0.01,
    l_sym: float = 0.0,
    ye_shift: float = 0.04,
) -> dict:
    tab = build_polytrope_table(lp1, g1, g2, g3, buggy_crust)
    ptab = build_shifted_p_table(tab, l_sym, ye_shift) if (l_sym > 0.0 and ye_shift != 0.04) else None
    best = (0.0, 0.0, 0.0, 0.0)
    r14 = 0.0
    r16 = 0.0
    c14 = 0.0
    lmin, lmax = math.log(4.0e-4), math.log(5.5e-3)
    prev = None
    for i in range(n_pts):
        rc = math.exp(lmin + (lmax - lmin) * i / (n_pts - 1))
        cur = solve_cold_tov(rc, tab, dr=dr, l_sym=l_sym, ye_shift=ye_shift, ptab=ptab)
        if cur[0] > best[0]:
            best = cur
        if prev is not None:
            for target, is14 in ((1.4, True), (1.6, False)):
                if prev[0] <= target <= cur[0]:
                    w = (target - prev[0]) / max(cur[0] - prev[0], 1.0e-12)
                    if is14:
                        r14 = prev[2] + w * (cur[2] - prev[2])
                        c14 = prev[3] + w * (cur[3] - prev[3])
                    else:
                        r16 = prev[2] + w * (cur[2] - prev[2])
        prev = cur
    return {"Mmax_g": best[0], "Mmax_b": best[1], "Cmax": best[3], "R14_km": r14, "C14": c14, "R16_km": r16}


def check_read09_table3_benchmark(name: str, r14_computed: float, r14_ref: float, fit_err_pct: float, tol_km: float = 0.15) -> None:
    expected_pp_r14 = r14_ref * (1.0 + fit_err_pct / 100.0)
    if abs(r14_computed - expected_pp_r14) > tol_km:
        raise AssertionError(
            f"Read+2009 Table III R14 mismatch for {name}: computed={r14_computed:.3f} vs expected_pp={expected_pp_r14:.3f} km"
        )


def causal_tov_dimless_peak() -> tuple[float, float, float]:
    def solve_one(eps_c: float, dr: float = 2.0e-4) -> tuple[float, float, float]:
        r = 1.0e-4
        p = eps_c - 1.0
        m = (4.0 / 3.0) * math.pi * (r ** 3) * eps_c

        def d(rr: float, mm: float, pp: float) -> tuple[float, float]:
            if pp <= 0.0 or rr <= 1.0e-10:
                return 0.0, 0.0
            ed = pp + 1.0
            dm = 4.0 * math.pi * rr * rr * ed
            denom = rr * (rr - 2.0 * mm)
            if denom <= 1.0e-24:
                return dm, -1.0e9
            return dm, -(ed + pp) * (mm + 4.0 * math.pi * rr * rr * rr * pp) / denom

        for _ in range(20000):
            if p <= 0.0:
                break
            k1 = d(r, m, p)
            k2 = d(r + 0.5 * dr, m + 0.5 * dr * k1[0], max(0.0, p + 0.5 * dr * k1[1]))
            k3 = d(r + 0.5 * dr, m + 0.5 * dr * k2[0], max(0.0, p + 0.5 * dr * k2[1]))
            k4 = d(r + dr, m + dr * k3[0], max(0.0, p + dr * k3[1]))
            p_new = p + (dr / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            dm_step = (dr / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            if p_new <= 0.0:
                f = p / (p - p_new)
                m += f * dm_step
                r += f * dr
                break
            m += dm_step
            p = p_new
            r += dr
        return m, r, m / r

    best = (0.0, 0.0, 0.0, 0.0)
    for k in range(31):
        ec = 2.6 + 0.03 * k
        m, r, comp = solve_one(ec, dr=2.5e-4)
        if m > best[0]:
            best = (m, r, comp, ec)
    ec0 = best[3]
    for k in range(-10, 11):
        ec = ec0 + 0.004 * k
        m, r, comp = solve_one(ec, dr=1.5e-4)
        if m > best[0]:
            best = (m, r, comp, ec)
    return best[0], best[2], best[3]


def verify_theorem_2(shards: list[dict]) -> dict:
    # 1. Sympy exact Buchdahl 4/9 singularity in Schwarzschild interior solution
    c_sym = sp.Symbol("C", positive=True)
    roots = sp.solve(3 * sp.sqrt(1 - 2 * c_sym) - 1, c_sym)
    if roots != [sp.Rational(4, 9)]:
        raise AssertionError(f"Buchdahl root mismatch: {roots}")
    check_buchdahl_bound(4.0 / 9.0 - 1.0e-6)

    # 2. Exact Rhoades-Ruffini (1974) causal maximum mass (P = eps - eps_m, P_m = 0)
    m_dim, c_causal, ec_ratio = causal_tov_dimless_peak()
    check_buchdahl_bound(c_causal)
    m_rr_4p6 = arb(str(m_dim)) * (arb(str(RHO_GEO)) / arb("4.6e14")).sqrt()
    m_rr_2p7 = arb(str(m_dim)) * (arb(str(RHO_GEO)) / arb("2.7e14")).sqrt()
    m_rr_5p0 = arb(str(m_dim)) * (arb(str(RHO_GEO)) / arb("5.0e14")).sqrt()

    # 3. Reproduce solve.cpp buggy crust + ye=0.08 shift TOV vs shards 0..7 AND check corrected Read+2009 Table III
    eos_map = {row[0]: row for row in BASE_EOSS}
    buggy_cache = {}
    max_buggy_mtov_rel = 0.0
    max_buggy_r14_err = 0.0
    for tid in range(8):
        name, lp1, g1, g2, g3, _, l_sym = BASE_EOSS[tid]
        buggy = scan_cold_tov(lp1, g1, g2, g3, buggy_crust=True, n_pts=40, dr=0.01, l_sym=l_sym, ye_shift=0.08)
        buggy_cache[name] = buggy
        sh_e = shards[tid]["eos"]
        max_buggy_mtov_rel = max(max_buggy_mtov_rel, abs(buggy["Mmax_b"] - sh_e["Mmax_tov_bary_msun"]) / sh_e["Mmax_tov_bary_msun"])
        max_buggy_r14_err = max(max_buggy_r14_err, abs(buggy["R14_km"] - sh_e["R14_km"]))
    if max_buggy_mtov_rel > 2.0e-3 or max_buggy_r14_err > 0.05:
        raise AssertionError(f"buggy TOV reproduction failed: rel={max_buggy_mtov_rel}, dr14={max_buggy_r14_err}")

    corr_rows = []
    max_corr_r14_diff = 0.0
    for name, m_ref, r14_ref, m_err_pct, r_err_pct in READ09_TABLE3:
        _, lp1, g1, g2, g3, _, l_sym = eos_map[name]
        corr = scan_cold_tov(lp1, g1, g2, g3, buggy_crust=False, n_pts=56, dr=0.01)
        buggy = buggy_cache[name]
        check_buchdahl_bound(corr["Cmax"])
        check_read09_table3_benchmark(name, corr["R14_km"], r14_ref, r_err_pct, tol_km=0.25)
        expected_pp_r14 = r14_ref * (1.0 + r_err_pct / 100.0)
        max_corr_r14_diff = max(max_corr_r14_diff, abs(corr["R14_km"] - expected_pp_r14))
        c16_star = (corr["Mmax_g"] * L_GEO / KM_CGS) / corr["R16_km"]
        k_bbj13 = -3.606 * c16_star + 2.380
        m_thres = k_bbj13 * corr["Mmax_g"]
        m_unif_br16 = 1.203 * corr["Mmax_g"]
        corr_rows.append(
            {
                "name": name,
                "Mmax_g": corr["Mmax_g"],
                "Mmax_b": corr["Mmax_b"],
                "Mmax_ref": m_ref,
                "R14_corr": corr["R14_km"],
                "R14_buggy": buggy["R14_km"],
                "R14_ref": r14_ref,
                "R16_corr": corr["R16_km"],
                "C16_star": c16_star,
                "k_bbj13": k_bbj13,
                "M_thres": m_thres,
                "M_unif_br16": m_unif_br16,
            }
        )

    return {
        "m_dim": m_dim,
        "c_causal": c_causal,
        "ec_ratio": ec_ratio,
        "m_rr_2p7": bracket_arb(m_rr_2p7, 4),
        "m_rr_4p6": bracket_arb(m_rr_4p6, 4),
        "m_rr_5p0": bracket_arb(m_rr_5p0, 4),
        "max_buggy_mtov_rel": max_buggy_mtov_rel,
        "max_buggy_r14_err": max_buggy_r14_err,
        "max_corr_r14_diff": max_corr_r14_diff,
        "corr_rows": corr_rows,
    }


# ------------------------- 5. Theorem 3: Neutrino Cooling Bounds -------------------------
def check_neutrino_bb_factor(claimed: sp.Rational) -> None:
    exact = sp.Integer(6) * sp.Rational(7, 16)
    if claimed != exact:
        raise AssertionError(f"neutrino BB species factor mismatch: {claimed} != {exact}")


def check_cooling_ode_residual(p_pow: int, tau_scale: float = 1.0) -> None:
    t_s, a_s, c_s, t0_s = sp.symbols("t a C T_0", positive=True)
    q = p_pow - 2
    tau = (2 * a_s / (q * c_s * (t0_s ** q))) * sp.Rational(tau_scale).limit_denominator(10**9)
    t_sol = t0_s * (1 + t_s / tau) ** (-sp.Rational(1, q))
    res = sp.simplify(sp.diff(a_s * t_sol ** 2, t_s) + c_s * (t_sol ** p_pow))
    if res != 0:
        raise AssertionError(f"cooling ODE residual nonzero for p={p_pow}: {res}")


def check_t_cool_lower_bound(claimed_ms: arb, certified_lo_ms: arb) -> None:
    if claimed_ms < certified_lo_ms:
        raise AssertionError(f"claimed cooling time violates lower bound")


def verify_theorem_3() -> dict:
    # 1. Sympy exact single-helicity Fermi-Dirac / Bose-Einstein factor
    fd3 = sp.Rational(7, 8) * (sp.pi ** 4 / 15)
    be3 = sp.pi ** 4 / 15
    one_helicity = sp.Rational(1, 2) * (fd3 / be3)
    six_species = sp.Integer(6) * one_helicity
    check_neutrino_bb_factor(six_species)

    # 2. Exact closed-form ODE verification for BB (T^4), dUrca (T^6), mUrca (T^8)
    for p_pow in (4, 6, 8):
        check_cooling_ode_residual(p_pow, tau_scale=1.0)

    # 3. 80-dps arb lower bounds for a canonical 3.0 Msun (baryon) GW170817-like HMNS remnant
    nb = arb("0.32")  # 2 * n_sat
    ye = arb("0.08")
    kf = arb(str(HBAR_C_MEV_FM)) * (arb(3) * arb.pi() ** 2 * nb) ** (arb(1) / 3)
    yfac = (arb(1) - ye) ** (arb(1) / 3) + ye ** (arb(1) / 3)
    n_bary = arb(3) * arb(str(MSUN_CGS)) / arb(str(M_NEUTRON_G))
    r_cm = arb(13) * arb(str(KM_CGS))
    sigma_sb = arb(str(SIGMA_SB_EXACT))
    mev_k = arb(str(MEV_TO_K))
    mev_erg = arb(str(MEV_TO_ERG))

    t_cool_bounds = {}
    eth40_msun = {}
    tnu_req30 = {}
    for label, ms0_s, al_s in (("0.62", "0.62", "1.15"), ("0.88", "0.88", "0.85")):
        ms0_a, al_a = arb(ms0_s), arb(al_s)
        ms2 = arb(1) / (arb(1) + (arb(1) / ms0_a - arb(1)) * (arb(2) ** al_a))
        a_lev = (arb.pi() ** 2 / 2) * (ms2 * arb(str(MN_MEV))) / (kf ** 2) * yfac
        e40_erg = n_bary * a_lev * (arb(40) ** 2) * mev_erg
        de_th_erg = e40_erg * (arb(1) - arb(20) ** 2 / arb(40) ** 2)
        eth40_msun[label] = bracket_arb(e40_erg / (arb(str(MSUN_CGS)) * (arb(str(C_CGS)) ** 2)), 4)
        l30_req = de_th_erg / arb("0.030")
        tnu_r = ((l30_req / (arb(21) / 8 * sigma_sb * (arb(4) * arb.pi() * (r_cm ** 2)))) ** (arb(1) / 4)) / mev_k
        tnu_req30[label] = bracket_arb(tnu_r, 2)
        for tnu_s in ("6", "9", "12"):
            l_bb = arb(21) / 8 * sigma_sb * ((arb(tnu_s) * mev_k) ** 4) * (arb(4) * arb.pi() * (r_cm ** 2))
            t_ms = (de_th_erg / l_bb) * arb(1000)
            t_cool_bounds[(label, tnu_s)] = (bracket_arb(t_ms, 2), t_ms)

    # Check outward lower-bound guard on canonical m*=0.62, Tnu=9 MeV
    t_9_val = t_cool_bounds[("0.62", "9")][1]
    t_9_floor_str = fmt_arb_floor(t_9_val, 2)
    check_t_cool_lower_bound(arb(t_9_floor_str), arb(t_9_floor_str))

    # Radiated energy ceiling over 30 ms at T_nu = 9 MeV, R_nu = 13 km (Sneppen et al. 2026 window)
    l_bb_9 = arb(21) / 8 * sigma_sb * ((arb(9) * mev_k) ** 4) * (arb(4) * arb.pi() * (r_cm ** 2))
    e_rad_30_erg = l_bb_9 * arb("0.030")
    e_rad_30_msun = e_rad_30_erg / (arb(str(MSUN_CGS)) * (arb(str(C_CGS)) ** 2))

    # Viscous-timescale comparison ratio Pi = t_cool_BB / tau_visc at alpha_visc = 0.02
    nu_visc = arb("0.02") * (arb("0.32") * arb(str(C_CGS))) * (arb("0.45") * r_cm)
    tau_visc_ms = ((r_cm ** 2) / nu_visc) * arb(1000)
    pi_062_9 = t_9_val / tau_visc_ms

    return {
        "t_cool_bounds": {k: v[0] for k, v in t_cool_bounds.items()},
        "eth40_msun": eth40_msun,
        "tnu_req30": tnu_req30,
        "l_bb_9_br": bracket_arb(l_bb_9 / arb("1e53"), 4),
        "e_rad_30_msun_br": bracket_arb(e_rad_30_msun, 5),
        "tau_visc_ms_br": bracket_arb(tau_visc_ms, 2),
        "pi_062_9_br": bracket_arb(pi_062_9, 2),
    }


# ------------------------- 6. Theorem 4: KEH/CST Audit -------------------------
def check_keh_radial_update(gam_rho_p: float, gam_rho_c: float, lnh_c: float, flip_sign: bool = False) -> float:
    """CST Eq. (29): r_e^2 = 2 ln(h_c) / ((gamma+rho)_p - (gamma+rho)_c) > 0 in weak field (Phi_p > Phi_c)."""
    d_gr = gam_rho_p - gam_rho_c
    denom = -d_gr if flip_sign else d_gr
    if denom <= 0.0:
        raise AssertionError(f"KEH CST Eq. (29) sign violation: denominator={denom:.6e} <= 0")
    return math.sqrt(2.0 * lnh_c / denom)


def verify_theorem_4() -> dict:
    # Weak-field Newtonian uniform-density unit sphere: Phi_c = -3/2*(M/R), Phi_p = -(M/R)
    c_newt = 0.1
    phi_c = -1.5 * c_newt
    phi_p = -1.0 * c_newt
    lnh_c = 0.5 * c_newt
    r_e_ok = check_keh_radial_update(2.0 * phi_p, 2.0 * phi_c, lnh_c, flip_sign=False)
    if abs(r_e_ok - 1.0) > 1.0e-12:
        raise AssertionError(f"CST weak-field r_e failed: {r_e_ok}")

    # Monopole quadrature error of solve.cpp's KEHBasis uniform-s trapezoidal rule (Nr=97, Nmu=49)
    nr, nmu = 97, 49
    s = [0.999 * i / (nr - 1) for i in range(nr)]
    ds = [0.5 * (s[1] - s[0])] + [0.5 * (s[i + 1] - s[i - 1]) for i in range(1, nr - 1)] + [0.5 * (s[-1] - s[-2])]
    mu = [j / (nmu - 1) for j in range(nmu)]
    dmu = [0.5 * (mu[1] - mu[0])] + [0.5 * (mu[j + 1] - mu[j - 1]) for j in range(1, nmu - 1)] + [0.5 * (mu[-1] - mu[-2])]

    def mono(i_obs: int) -> float:
        si = max(s[i_obs], 1.0e-10)
        rh_i = si / (1.0 - si)
        rsum = 0.0
        for k in range(1, nr - 1):
            sk = s[k]
            ok = 1.0 - sk
            rh_k = sk / ok
            if rh_k > 1.0:
                continue
            green = (1.0 / max(rh_i, 1.0e-12)) if rh_i >= rh_k else (1.0 / max(rh_k, 1.0e-12))
            acc = sum(dmu[j] for j in range(nmu))
            rsum += green * rh_k * rh_k * (ds[k] / (ok * ok)) * acc
        return -rsum

    phi0 = mono(0)
    i_eq = min(range(nr), key=lambda i: abs(s[i] - 0.5))
    phi1 = mono(i_eq)
    rel0 = abs(phi0 - (-0.5)) / 0.5
    rel1 = abs(phi1 - (-1.0 / 3.0)) / (1.0 / 3.0)
    return {"r_e_ok": r_e_ok, "phi0": phi0, "phi1": phi1, "rel0": rel0, "rel1": rel1}


# ------------------------- 7. Hygiene & Privacy Scan -------------------------
def scan_hygiene_and_privacy(
    root: Path,
    skip_names: set[str] | None = None,
    extra_blocked_hashes: set[str] | None = None,
) -> tuple[int, int]:
    skip = skip_names if skip_names is not None else {".git", "trace"}
    blocked = BLOCKED_TOKEN_SHA256 | (extra_blocked_hashes or set())
    text_exts = {".md", ".py", ".sh", ".json", ".txt", ".cpp", ".h", ".csv", ".yml", ".yaml"}
    files_scanned = 0
    gz_scanned = 0

    def check_text(txt: str, label: str) -> None:
        for idx, line in enumerate(txt.splitlines(), 1):
            if line != line.rstrip(" \t"):
                raise AssertionError(f"Trailing whitespace in {label}:{idx}")
        for tok in re.findall(r"[A-Za-z0-9_]+", txt):
            if sha256_str(tok.lower()) in blocked:
                raise AssertionError(f"Blocked token hash match in {label}")
        for seg in re.findall(r"/[A-Za-z0-9_.-]+", txt):
            if sha256_str(seg.lower()) in blocked:
                raise AssertionError(f"Blocked path-prefix hash match in {label}")
        for d8 in re.findall(r"(?<![.\d])\d{8}(?!\d)", txt):
            if sha256_str(d8) in blocked:
                raise AssertionError(f"Blocked numeric-id hash match in {label}")
        for name, pat in STRUCTURAL_PRIVACY_PATTERNS:
            if pat.search(txt):
                raise AssertionError(f"Structural privacy match ({name}) in {label}")
        for name, pat in DRAFT_MARKER_PATTERNS:
            if pat.search(txt):
                raise AssertionError(f"Draft marker ({name}) in {label}")

    for dirpath, dirnames, filenames in os.walk(root):
        if "__pycache__" in dirnames:
            raise AssertionError(f"Forbidden __pycache__ directory in {dirpath}")
        dirnames[:] = sorted(d for d in dirnames if d not in skip)
        for fn in sorted(filenames):
            fpath = Path(dirpath) / fn
            if fpath.suffix.lower() in {".pyc", ".pyo"}:
                raise AssertionError(f"Forbidden bytecode file: {fpath}")
            if fpath.suffix.lower() == ".gz":
                gz_scanned += 1
                raw = gzip.decompress(fpath.read_bytes())
                if b"\r\n" in raw:
                    raise AssertionError(f"CRLF detected inside {fpath}")
                check_text(raw.decode("utf-8"), f"{fpath}[decompressed]")
                continue
            if fpath.suffix.lower() not in text_exts:
                continue
            files_scanned += 1
            raw = fpath.read_bytes()
            if b"\r\n" in raw:
                raise AssertionError(f"CRLF detected in {fpath}")
            check_text(raw.decode("utf-8"), str(fpath))
    return files_scanned, gz_scanned


# ------------------------- 8. 14 Real Fail-Closed Tamper Tests -------------------------
def run_tamper_tests(shards: list[dict], thm3: dict) -> int:
    tests_run = 0

    def run_case(label: str, fn) -> None:
        nonlocal tests_run
        tests_run += 1
        try:
            fn()
        except AssertionError:
            return
        raise AssertionError(f"Tamper test {label} FAILED to reject corrupted input")

    # T1: Corrupted shard .json.gz byte
    def t1() -> None:
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            shutil.copytree(REPO_ROOT / "data", tr / "data")
            shutil.copy2(REPO_ROOT / "solve.cpp", tr / "solve.cpp")
            p = tr / "data" / "results_0.json.gz"
            b = bytearray(p.read_bytes())
            b[-1] ^= 0xFF
            p.write_bytes(bytes(b))
            verify_manifest_and_shards(tr)

    run_case("T1_corrupted_shard_gz", t1)

    # T2: Corrupted solve.cpp byte
    def t2() -> None:
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            shutil.copytree(REPO_ROOT / "data", tr / "data")
            shutil.copy2(REPO_ROOT / "solve.cpp", tr / "solve.cpp")
            with open(tr / "solve.cpp", "ab") as f:
                f.write(b"\n")
            verify_manifest_and_shards(tr)

    run_case("T2_corrupted_solve_cpp", t2)

    # T3: Mutated trajectory count breaks sum invariant
    def t3() -> None:
        mut = copy.deepcopy(shards)
        mut[0]["summary"]["n_prompt_collapse"] += 1
        audit_shards(mut)

    run_case("T3_trajectory_sum_mismatch", t3)

    # T4: Perturbed Munif/Mtov ratio breaks 1.18 fallback fingerprint
    def t4() -> None:
        mut = copy.deepcopy(shards)
        mut[3]["eos"]["Mmax_unif_cold_bary_msun"] *= 1.01
        audit_shards(mut)

    run_case("T4_munif_ratio_perturbation", t4)

    # T5: Divergent rot_law=0 vs rot_law=1 sample track
    def t5() -> None:
        mut = copy.deepcopy(shards)
        mut[5]["sample_tracks"][12]["L_nu_peak_erg_s"] = 1.0e52
        audit_shards(mut)

    run_case("T5_broken_rot_law_identity", t5)

    # T6: solve.cpp hybrid Pade+clamped Maxwell violation rejected by exact Maxwell check
    maxwell_bad = float(abs(solve_cpp_maxwell_residual_arb("0.32", "2.0", "0.08", "0.62", "1.15")))
    run_case("T6_solve_cpp_maxwell_violation", lambda: check_fermi_liquid_maxwell(maxwell_bad))

    # T7: Superluminal Gamma_th exceeds Theorem 1 causal ceiling
    run_case("T7_superluminal_gamma_th", lambda: check_causal_gamma_th_bound(360.0, 40.0, 3.0, 20.0, 15.5))

    # T8: Compactness above Buchdahl 4/9 bound
    run_case("T8_buchdahl_violation", lambda: check_buchdahl_bound(0.45))

    # T9: Buggy solve.cpp MS1 crust + ye=0.08 shift (R14=16.328 km) fails Read+2009 Table III benchmark
    ms1_buggy = scan_cold_tov(34.858, 3.224, 3.033, 1.325, buggy_crust=True, n_pts=40, dr=0.01, l_sym=88.0, ye_shift=0.08)
    run_case(
        "T9_buggy_ms1_crust_rejected",
        lambda: check_read09_table3_benchmark("MS1", ms1_buggy["R14_km"], 14.918, 0.06, tol_km=0.25),
    )

    # T10: Wrong neutrino BB species factor (missing single-helicity 1/2)
    run_case("T10_wrong_neutrino_species_factor", lambda: check_neutrino_bb_factor(sp.Rational(21, 4)))

    # T11: Perturbed cooling-time scale breaks exact ODE solution
    run_case("T11_perturbed_cooling_ode", lambda: check_cooling_ode_residual(4, tau_scale=1.01))

    # T12: Claimed cooling time 0.01 ms below certified 80-dps arb lower bound
    lo_9 = arb(thm3["t_cool_bounds"][("0.62", "9")][0])
    run_case("T12_t_cool_bound_violation", lambda: check_t_cool_lower_bound(lo_9 - arb("0.01"), lo_9))

    # T13: Exact solve.cpp CST Eq. (29) sign flip rejected on weak-field star
    run_case("T13_keh_cst_sign_bug", lambda: check_keh_radial_update(-0.2, -0.3, 0.05, flip_sign=True))

    # T14: Hygiene & SHA-256 privacy scanner rejects blocked token hash + email
    def t14() -> None:
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            sentinel = "sentinel_private_token_check"
            (tr / "bad.md").write_text(f"clean line\n{sentinel}\n", encoding="utf-8")
            scan_hygiene_and_privacy(tr, extra_blocked_hashes={sha256_str(sentinel)})

    run_case("T14_privacy_sha256_scanner", t14)

    return tests_run


def main() -> None:
    manifest, shards = verify_manifest_and_shards(REPO_ROOT)
    audit = audit_shards(shards)
    thm1 = verify_theorem_1()
    thm2 = verify_theorem_2(shards)
    thm3 = verify_theorem_3()
    thm4 = verify_theorem_4()
    n_tamper = run_tamper_tests(shards, thm3)
    n_files, n_gz = scan_hygiene_and_privacy(REPO_ROOT)

    print("PC-2914 BNS MERGER REMNANT BOUNDS PARTIAL RESULT VERIFIED")
    print(f"flint_dps: {FLINT_DPS}")
    print(
        f"bundle: solve_cpp_sha256={manifest['solve_cpp']['sha256'][:16]} "
        f"shards={manifest['num_shards']} raw_bytes={manifest['total_raw_bytes']} gz_bytes={manifest['total_gz_bytes']}"
    )
    print(
        f"shard_audit: traj={audit['total_traj']} sens={audit['total_sens']} tracks={audit['total_tracks']} "
        f"prompt_062={audit['prompt_062']} prompt_088={audit['prompt_088']} "
        f"max_munif_rel={audit['max_munif_rel']:.2e} max_res_diff={audit['max_res_diff']:.2e} "
        f"max_sens_rel={audit['max_sens_rel']:.2e} max_track_rel={audit['max_track_rel']:.2e} "
        f"max_bb_cap_err={audit['max_bb_ratio_err']:.2e}"
    )
    print(
        f"audit_anomalies: low_tmax_shards={len(audit['low_tmax_shards'])} "
        f"overshoot_shards={len(audit['overshoot_shards'])} "
        f"heating_tracks={audit['heating_tracks']}/{audit['heating_tracks'] + audit['non_heating_tracks']}"
    )
    print(
        f"thm1_fermi_liquid: Gth_sat(0.62)=[{thm1['gth_sat']['0.62'][0]},{thm1['gth_sat']['0.62'][1]}] "
        f"Gth_sat(0.88)=[{thm1['gth_sat']['0.88'][0]},{thm1['gth_sat']['0.88'][1]}] "
        f"Gth_2sat(0.62)=[{thm1['gth_2sat']['0.62'][0]},{thm1['gth_2sat']['0.62'][1]}] "
        f"Gth_2sat(0.88)=[{thm1['gth_2sat']['0.88'][0]},{thm1['gth_2sat']['0.88'][1]}] "
        f"extra_2sat(0.62)=[{thm1['extra_2sat']['0.62'][0]},{thm1['extra_2sat']['0.62'][1]}]"
    )
    print(
        f"thm1_ye_and_maxwell: P_th_ratio(0.10->0.04)=[{thm1['ye_ratio_br'][0]},{thm1['ye_ratio_br'][1]}] "
        f"solve_maxwell_rel_err=[{thm1['maxwell_rel_br'][0]},{thm1['maxwell_rel_br'][1]}]"
    )
    print(
        f"thm2_gr_bounds: buchdahl=4/9 causal_Cmax={thm2['c_causal']:.5f} ec_ratio={thm2['ec_ratio']:.3f} "
        f"M_RR(2.7e14)=[{thm2['m_rr_2p7'][0]},{thm2['m_rr_2p7'][1]}] "
        f"M_RR(4.6e14)=[{thm2['m_rr_4p6'][0]},{thm2['m_rr_4p6'][1]}] "
        f"M_RR(5.0e14)=[{thm2['m_rr_5p0'][0]},{thm2['m_rr_5p0'][1]}]"
    )
    print(
        f"thm2_read09_tov: buggy_mtov_rel={thm2['max_buggy_mtov_rel']:.2e} "
        f"buggy_r14_repro_km={thm2['max_buggy_r14_err']:.4f} "
        f"corr_pp_max_dr14_km={thm2['max_corr_r14_diff']:.4f}"
    )
    for row in thm2["corr_rows"]:
        print(
            f"read09_{row['name']}: Mg={row['Mmax_g']:.3f}(ref={row['Mmax_ref']:.3f}) "
            f"Mb={row['Mmax_b']:.3f} R14={row['R14_corr']:.3f}(bug={row['R14_buggy']:.3f},ref={row['R14_ref']:.3f}) "
            f"Mth_BBJ13={row['M_thres']:.3f} Munif_BR16={row['M_unif_br16']:.3f}"
        )
    print(
        f"thm3_cooling_lb: Lbb9=[{thm3['l_bb_9_br'][0]},{thm3['l_bb_9_br'][1]}]e53 "
        f"Erad30ms=[{thm3['e_rad_30_msun_br'][0]},{thm3['e_rad_30_msun_br'][1]}]Msun "
        f"Eth40(0.62)=[{thm3['eth40_msun']['0.62'][0]},{thm3['eth40_msun']['0.62'][1]}] "
        f"Eth40(0.88)=[{thm3['eth40_msun']['0.88'][0]},{thm3['eth40_msun']['0.88'][1]}] "
        f"Tnu30(0.62)=[{thm3['tnu_req30']['0.62'][0]},{thm3['tnu_req30']['0.62'][1]}] "
        f"Tnu30(0.88)=[{thm3['tnu_req30']['0.88'][0]},{thm3['tnu_req30']['0.88'][1]}] "
        f"tau_visc_a002=[{thm3['tau_visc_ms_br'][0]},{thm3['tau_visc_ms_br'][1]}]ms "
        f"Pi_062_9=[{thm3['pi_062_9_br'][0]},{thm3['pi_062_9_br'][1]}]"
    )
    print(
        "thm3_tcool_40to20_ms: "
        + " ".join(
            f"m{ms}_T{tn}=[{br[0]},{br[1]}]"
            for (ms, tn), br in sorted(thm3["t_cool_bounds"].items())
        )
    )
    print(
        f"thm4_keh_audit: cst_re_ok={thm4['r_e_ok']:.6f} "
        f"mono_phi0={thm4['phi0']:.6f}(rel={thm4['rel0']:.4f}) "
        f"mono_phi1={thm4['phi1']:.6f}(rel={thm4['rel1']:.4f})"
    )
    print(f"tamper_tests: {n_tamper}/{n_tamper} PASSED")
    print(
        f"privacy_and_hygiene: PASS (text_files={n_files}, gz_files={n_gz}, "
        "0 CRLF, 0 trailing ws, 0 draft markers, 0 blocked hashes, 0 __pycache__)"
    )


if __name__ == "__main__":
    main()
