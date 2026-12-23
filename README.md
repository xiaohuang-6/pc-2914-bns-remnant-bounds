# PC-2914: Hot Dense-Matter Equation of State and the Fate of a Neutron-Star Merger Remnant (Partial Result)

This repository holds a self-contained **partial result** for [PC-002914 (`PC-2914`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-002914): *Hot dense-matter equation of state and the fate of a neutron-star merger remnant*.

`PC-2914` itself remains **open**. This package does **not** claim a full 3D numerical-relativity radiation-magnetohydrodynamics solution predicting delayed-collapse times across binary parameters. Instead, it contributes:

1. **Four rigorous, problem-directed theorems and bounds** (`proof.md`) on the underlying physical equations of hot dense nuclear matter, static general-relativistic equilibrium, trapped-neutrino cooling lifetimes, and axisymmetric KEH/CST elliptic iteration — verified symbolically with `sympy`, numerically via RK4 TOV integration, and with 80-digit outward-rounded `python-flint` `arb` intervals.
2. **A corrected piecewise-polytropic 1D TOV benchmark against Read et al. (2009) Table III** (`SLy`, `APR4`, `MPA1`, `H4`, `ALF2`, `MS1`), matching published fit residuals to at most `0.0074 km` on $R_{1.4}$, coupled with GW170817 ($M_{\rm tot} = 2.73^{+0.04}_{-0.01}\,M_\odot$), Breu & Rezzolla (2016), Bauswein, Baumgarte & Janka (2013), Margalit & Metzger (2017), and Sneppen et al. (2026) remnant-fate benchmarks.
3. **A complete, transparent forensic audit of the bundled `solve.cpp` solver and all 16 raw simulation shards** (`data/results_0.json.gz`–`data/results_15.json.gz`, `111,130` B raw / `17,364` B deterministic `gzip -9 -n`, `1,290,240` trajectories), documenting eight concrete bugs/limitations — most critically a Cook–Shapiro–Teukolsky (1994) Eq. (29) sign flip in the equatorial-radius update that caused `solve_keh_equilibrium` to collapse to vacuum and silently fall back to an analytic formula `floor_mb` across all 15 non-`tid=0` shards (`1,209,600` trajectories) and `126/128` grid points of `task_id = 0`, where a single rogue non-physical pothole at `(s = 0.5, A^{-1} = 0)` injected exactly `+6,000` artificial delayed collapses.

## Repository Contents

| Path | Description |
| --- | --- |
| `proof.md` | Complete proofs of Theorems 1–4, literature benchmarks, forensic audit of all 16 shards, caveats, open questions, and verified references. |
| `solve.cpp` | Verbatim scrubbed C++17/OpenMP source used to generate the 16 raw shards (included for reproducibility and audit transparency; SHA-256 in `data/manifest.json`). |
| `data/results_0.json.gz`–`data/results_15.json.gz` | All 16 raw production shards compressed losslessly with deterministic `gzip -9 -n` (`mtime = 0`, empty filename header). |
| `data/manifest.json` | File sizes and SHA-256 digests for `solve.cpp` and both compressed and decompressed bytes of all 16 shards. |
| `verify.py` | Standalone Python 3 verifier (`numpy`, `sympy`, 80-dps `python-flint`) with `14/14` non-tautological fail-closed tamper tests and SHA-256-only privacy/hygiene scanning. |
| `verify.sh` | Reproducible verification entrypoint (`PYTHONDONTWRITEBYTECODE=1 python3 verify.py`). |
| `check_output.txt` | Exact captured stdout from consecutive verified runs of `PYTHONDONTWRITEBYTECODE=1 sh verify.sh`. |
| `candidate.json` | Machine-readable summary of theorems, certified intervals, benchmarks, audit metrics, and open questions. |
| `log.md` | Concise chronological research and verification log. |

## Reproducing Verification

Requires Python 3 with `numpy`, `sympy`, and `python-flint` (no C++ compiler required to run verification):

```sh
PYTHONDONTWRITEBYTECODE=1 sh verify.sh
```

The verifier exits `0` in ~5–6 seconds and prints deterministic output matching `check_output.txt` byte-for-byte. Its hygiene scanner skips `.git/` and `trace/` so clean-clone replay succeeds with repository metadata present, while failing on any `__pycache__/`, `.pyc`, CRLF, trailing whitespace, draft marker, structural private identifier, or blocked SHA-256 token hash across all working text files and decompressed `.json.gz` payloads.
