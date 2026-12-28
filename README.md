# Touring Polygons Problem

Exact algorithms and experiments for two shortest-route problems that visit
regions in the plane:

- **Touring Polygons Problem (TPP):** given a start point, an end point and
  polygonal regions, find the shortest Euclidean path that touches all of them,
  in a fixed or a free order;
- **TSPN** (*Traveling Salesman Problem with Neighborhoods*): the shortest
  closed tour that touches every region, in free order and with no fixed point.

Regions may be non-convex, touch each other or overlap; the TSPN also accepts
points and segments. The search is a branch and bound whose lower and upper
bounds are proved. "Solved" means a closed numerical gap (for example,
`UB ≤ 1.001·LB`). Algebraic optimality, with zero gap, uses the exact
rational-arithmetic path.

Some internal notes, experiment logs and reports are in Portuguese; links to
them are marked below.

## Core

The maintained core is C++ and follows this dependency chain:

```text
tpp_geometry -> tpp_convex -> optimal_convex_partition -> tpp_nonconvex
```

- `tpp_geometry`: shared geometric primitives;
- `tpp_convex`: fixed-order paths and cycles through convex polygons, built on
  the last-step maps of Dror et al. and extended to intersecting polygons. The
  oracle builds the solution in `double`, proves `L ≤ OPT ≤ U` with interval
  arithmetic, falls back to an interior-point polish when the proof does not
  close, and keeps the exact rational path with a KKT certificate as a last
  resort;
- `optimal_convex_partition`: optimal convex decomposition of simple polygons
  (our own implementation, without CGAL, of CGAL's
  `optimal_convex_partition_2`); the piece count is minimal when no three
  vertices are collinear, and may exceed it otherwise;
- `tpp_nonconvex`: fixed order with convex decomposition, and the free-order
  branch and bound for the TPP and the TSPN.

`packages/tspn-verifier` is a small standalone program, without any code of the
solvers, that checks a proof of `L <= OPT <= U` for a TSPN instance in exact
arithmetic
([`docs/algorithms/tspn-proof-verifier.md`](docs/algorithms/tspn-proof-verifier.md)).

`packages/steiner-convex-partition` is a standalone research package, linked
by no solver: Chazelle and Dobkin's minimum convex decomposition with Steiner
points
([`docs/algorithms/steiner-convex-partition.md`](docs/algorithms/steiner-convex-partition.md)).

The maintained dashboard is `apps/benchmark-dashboard`. `apps/siicusp34` is the
static, self-contained page of the 34th SIICUSP (in Portuguese).

## Main results

Each item summarizes a section of
[`benchmarks/results-saved/README.md`](benchmarks/results-saved/README.md) (in
Portuguese), which records the formulation, tolerances and limitations.

- **TSPN, the 558 instances of Fekete et al., against their original code.**
  Same machine, 0.1% gap, 300 s per run, 3 repetitions, each solver by its own
  stopping criterion. Their unmodified code in the paper's configuration (CHR
  root, 16 threads) solves 542/558 in 300 s and 549 with 900 s, the 97.13% and
  98.39% their paper reports: the same instances as their published runs with
  24 threads, about 1.2× faster. Ours, with one thread, solves 557/558 in 300 s and
  the last one, which theirs leaves at a 4.7% gap after 900 s, in 1 h 29 min.
  Ours is faster on every instance both solve (times use the 900 s runs for
  instances open at 300 s). With the same 16 threads, the geometric mean is 23×
  (549 instances); one thread each, 73× (541); ours with one thread against
  theirs with 16, 21×
  ([`fekete-reference-armijo-2026-10-17`](benchmarks/results-saved/README.md#fekete-reference-armijo-2026-10-17)).
  The ratios depend on the machine. These numbers come from an AMD Ryzen 7
  9700X. On an Intel i9-12900K their solver runs faster and ours slower. There
  their 16-thread run again solves the same 549 with 900 s, and ours with one
  thread is 16.5× faster than it (21.0× on the AMD machine). With one thread
  each and 300 s, the ratio is 45×, against 67×. Ours is again faster on every
  instance both solve
  ([`fekete-reference-dantzig-2026-10-20`](benchmarks/results-saved/README.md#fekete-reference-dantzig-2026-10-20)).
- **Free-order TPP with fixed endpoints, same instances.** 558/558 solved,
  against 553/558. On the 553 common cases, the geometric mean is 65× (from
  8.7× to 2,302×). Their times come from another campaign on the same machine,
  not side by side ([`float-recovery-dantzig-2026-10-08`](benchmarks/results-saved/README.md#float-recovery-dantzig-2026-10-08)).
- **Paula's TSPN collection (235 instances).** 229 certified with a relative gap
  of 10⁻⁶: on them, Paula's best tour is optimal within that tolerance. The data
  is local, without permission to redistribute
  ([`tspn-paula-long-armijo-2026-10-14`](benchmarks/results-saved/README.md#tspn-paula-long-armijo-2026-10-14)).

## Layout

```text
apps/                       maintained dashboard and the SIICUSP page
benchmarks/
├── tpp.py                  the only public benchmark CLI
├── _internal/              importable implementation of the CLI
├── suites/                 canonical input sets
├── results-saved/          result summaries and small fixtures
└── workspace/              generated local data (ignored; see benchmarks/README.md)
docs/
├── algorithms/             contracts, algorithms and correctness arguments
└── reports/                project reports
packages/                   maintained libraries and solvers
scripts/                    installation and verification
third_party/tspn-socg/      fork of the Fekete et al. solver, pinned as a submodule
```

See [`docs/architecture.md`](docs/architecture.md) for component
responsibilities and lifecycle, and [`docs/third-party.md`](docs/third-party.md)
for provenance, licenses and external data.

## Installation and verification

Clone with the external solver:

```bash
git clone --recurse-submodules https://github.com/YushiPy/TouringPolygons.git
cd TouringPolygons
./scripts/install_dependencies.sh
./scripts/sanity_check.sh
```

The installer is idempotent and never uses `sudo`. Whatever is missing and can
be obtained without an administrator is downloaded into the home directory or
the repository: uv, Python 3.12, the benchmarks' Python environment, C++
headers, and the original Fekete et al. solver with its packages. What needs an
administrator (compiler, `git`, `make`) is only listed, and the script stops.
On macOS it uses Homebrew when present; without it, our solver is skipped,
because it needs `libomp`. When Node.js is present, it also sets up the
dashboard and the Chromium used by the browser tests.

`sanity_check` builds the solvers and runs the tests in about 7 minutes once
the build exists (most of it in the cycle solver tests). To check an already prepared checkout without trying to install
packages, or to include the generated stress suites (about 25 more minutes):

```bash
./scripts/sanity_check.sh --no-install
./scripts/sanity_check.sh --full
```

## Benchmarks

`benchmarks/tpp.py` is the public interface. To set up only its Python
environment, run `python3 benchmarks/tpp.py setup`. The CLI uses
`benchmarks/.venv` automatically, with dependencies pinned in `uv.lock`.
Example synthetic campaign:

```bash
python3 benchmarks/tpp.py create smoke \
  --vertices 8 --polygons 20 --instances 100 --shape star
python3 benchmarks/tpp.py run smoke \
  --threads 8 --max-calls 1000000 --max-seconds 30
python3 benchmarks/tpp.py status smoke
```

`bench --problem` assembles a fixed-order TPP, free-order TPP or TSPN run from
the same options. `free-compare` prepares and runs the free-order comparison
with the Fekete et al. solver, and `paula-campaign` runs the long TSPN campaign
on Paula's collection. Use `python3 benchmarks/tpp.py --help` for the other
commands. New results and raw data are local by default;
`benchmarks/results-saved/` keeps concise summaries and minimal fixtures, and
`fekete-comparison` is the exception with a full corpus, because the SIICUSP
material uses its files.

## Reproducing the CTPP paper

The paper *Polynomial-time ε-optimal and exact methods for the closed touring
polygons problem* (Birgin and Ushijima) reports experiments from a single run
of revision `a41ca11`, tagged `ctpp-paper-3`. Every number of Section 4, and of
the appendix of the extended version of the paper that compares three
implementations for the TPP, comes from that run, and its compact outputs are in
[`benchmarks/results-saved/paper1-dantzig-a41ca11-2026-12-27`](benchmarks/results-saved/paper1-dantzig-a41ca11-2026-12-27).
Two earlier versions of the paper used the revisions `25d0bdf`, tagged
`ctpp-paper-2` ([results](benchmarks/results-saved/paper1-dantzig-25d0bdf-2026-12-26)),
and `9d8a4d5`, tagged `ctpp-paper`
([results](benchmarks/results-saved/paper1-dantzig-9d8a4d5-2026-12-11)). The first
one searched the boundaries in the given order when no polygon is eligible. The
second one also had other rings of intersecting polygons and called Gurobi only
once per run.

**Requirements.** Linux on x86-64 (macOS also works, but its times are not
comparable); GCC 13 or later in C++23 mode (the paper used GCC 14.2 in C++26
mode); CMake; and, for the comparison with Gurobi and the paths of the
extended version, Gurobi 13 with a license for the user who runs it, found through
`GUROBI_HOME` or a standard install under `/opt`. GMP, the Boost headers and
the Python environment are installed without administrator rights by
`./scripts/install_dependencies.sh`. The 558 instances of the first set come
from the archive of Fekete et al. in the submodule `third_party/tspn-socg`,
checked against its SHA-256.

The tag `ctpp-paper-3` is the code of the run. The main branch has later changes
of the method, so use the tag to reproduce the numbers.

**Run.**

```bash
git clone --recurse-submodules https://github.com/YushiPy/TouringPolygons.git
cd TouringPolygons
git checkout ctpp-paper-3
./scripts/install_dependencies.sh
python3 benchmarks/tpp.py paper1-experiments --profile ctpp --workers 8 --plan
python3 benchmarks/tpp.py paper1-experiments --profile ctpp --workers 8
python3 benchmarks/tpp.py jobs log paper1-experiments --follow
```

`--plan` lists the steps, the output folder and the expected time of each step,
without running anything; `--smoke` runs every step on small sizes in under a
minute. The profile `ctpp` has the steps of Section 4. After it ends, the steps
of the extended version run in the same folder with `--only`:

```bash
python3 benchmarks/tpp.py paper1-experiments --workers 8 --only build --only check --only paths-fine \
  --only paths-rational --only paths-proposals --only paths-anchored --only cycles-constructions --only summary
```

Without Gurobi, the steps of our method alone still run:

```bash
python3 benchmarks/tpp.py paper1-experiments --only build --only check --only components \
  --only components-large --only arithmetic --only cycles-constructions --only summary
```

The run is a detached job that survives the end of an SSH session; running the command again
resumes it, skipping the steps already done. Timing steps use one process per
physical core, pinned to it on Linux, so `--workers` should not exceed the
number of performance cores. The output is written to
`benchmarks/workspace/experiments/paper1/<host>-<commit>/`: one folder per step
with the raw results, `summary.json` and `summary.md`, the compact `saved/`
folder (what `results-saved` keeps), and a `.tar.gz` of the outputs.

**Time.** With 8 workers on an Intel Core i9-12900K (the machine of the paper),
1 h 05 min for the profile `ctpp` and 35 min for the steps of the extended
version.

**What to expect.** The exact results of our method (states, bounds, lengths,
certificates and every counter) are deterministic. The run of
`ctpp-paper` on a second machine, an AMD Ryzen 7 9700X with GCC 13.3 in C++23 mode and Gurobi 13.0.2, reproduced them
bit for bit. Gurobi's objectives changed by up to 6.5e-6 in relative terms
between the two machines, and so did the shares of its solutions below our
proved lower bound or with points outside the polygons (49.1% and 76.3% on the
paper's machine, 48.0% and 76.6% on the other). Times, and therefore the time
ratios, change from machine to machine; they changed by up to about 40%, with
the same conclusions. On macOS, with Apple's Clang, the bounds and lengths are
the same, but a diagnostic counter can differ: the number of boundary pieces
(`pieces`) of one cycle of the smoke run differs from the Linux build.

**Where each result comes from.** Files of `saved/`, one row per instance (the
times are medians of three repetitions):

| Paper | Step | File | Columns |
|---|---|---|---|
| Section 4.2, rational against mixed arithmetic | `arithmetic` | `arithmetic-per-instance.csv` | `rule` (`eligible` or `eligible-rational`), `ms`, `exact` |
| Section 4.3, Table 1 (cuts and closed-form steps) | `components`, `components-large` | `components-per-instance.csv`, `components-large-per-instance.csv` | `rule` (`eligible`, `eligible-nocuts`, `eligible-noclosed`), `ms`, `anchored`, `pieces`, `pieces_cut`, `pieces_searched`, `probes`, `closed_form`, `rational_*` |
| Section 4.4, Table 2 (Gurobi), exact mode | `cycles`, `cycles-large` | `cycles-per-instance.csv`, `cycles-large-per-instance.csv` | `ours_ms`, `gurobi_ms`, `gurobi_build_ms`, `gurobi_minus_L_rel` (below), `gurobi_outside`, `gurobi_outside_rel` (outside, distance), `certified_status`, `certify_ms` (with certification) |
| Section 4.4, tolerant mode | `cycles-tolerant`, `cycles-large-tolerant` | `cycles-tolerant-per-instance.csv`, `cycles-large-tolerant-per-instance.csv` | `ours_ms`, `gurobi_ms`, `ours_upper`, `ours_exact_upper` |
| Extended version, appendix on the implementations for the TPP, maps alone | `paths-fine`, `paths-rational` | `summary.json` (`paths_fine`, `paths_rational`), `paths-fine-per-instance.csv` | `lazy_ms`, `eager_ms`, `tan_jiang_ms`, `lazy_cones` |
| Extended version, same appendix, Table 3 | `paths-proposals`, `paths-anchored`, `cycles-constructions` | `summary.json` (`paths_proposals`, `paths_anchored`), `cycles-constructions-per-instance.csv` | `rule` (`eligible`, `eligible-eager`, `eligible-tanjiang`, `eligible-tjint`), `ms` |

In the per-instance files of the CTPP, the column `eligible` says whether the
instance has an eligible polygon.

To run the paper's method on other instances, `tpp-convex-cycle-sequences
INPUT.json REPETITIONS SECONDS solo` (built by the `build` step) reads
`{"instances": [{"name": "a", "polygons": [[[x, y], ...], ...]}]}`, convex
polygons in the order of the tour, and prints one JSON line per instance with
the status, the bounds and the counters. From C++, `tpp::tpp_convex_cycle_paper_options(tolerance)`
in `packages/convex-tpp/cpp/include/tpp/convex/cycle.h` gives the options of
`tpp_convex_solve_cycle_double` that the experiments use (tolerance 0 for the
exact mode).

Two definitions are needed to read these files:

- `gurobi_minus_L_rel` is (Gurobi's objective − L) / max(1, L), where L is our
  lower bound: exact when the call returned exact contacts, rounded outward
  otherwise. A negative value means that Gurobi's objective is below the proved
  optimum.
- `status` is the state of our method (in the cycle CSVs, `certified_status`
  uses the same states as numbers: 2 `Optimal`, 3 `FloatingPointLimit`,
  4 `OracleFailure`). `Optimal` means that the binary64 rounding of the exact
  optimal tour passes the exact check. `FloatingPointLimit` with `exact` true
  means that the method found and certified the exact optimal tour, but its
  binary64 rounding does not pass that check; the exact tour and its bounds are
  still reported. `certified_status` is the state of the certified baseline
  that starts from Gurobi's visit points; `OracleFailure` means that it could
  not certify them. `gurobi_status` is Gurobi's own code (2 is `OPTIMAL`).

## Documentation

- [`DEVELOPMENT.md`](DEVELOPMENT.md) (in Portuguese): setup, development
  commands, directory boundaries and validation;
- [`docs/architecture.md`](docs/architecture.md): maintained architecture and
  lifecycle decisions;
- [`docs/algorithms/`](docs/algorithms): specifications and correctness
  arguments, among them the
  [certified convex oracle](docs/algorithms/certified-convex-oracle.md) (in
  Portuguese), [convex cycles](docs/algorithms/convex-cycle.md), the
  [fixed-order non-convex TPP](docs/algorithms/fixed-order-nonconvex.md) and the
  [TSPN](docs/algorithms/tspn.md);
- [`docs/reports/oraculo-convexo/`](docs/reports/oraculo-convexo) (in
  Portuguese): technical report on the convex oracle (construction, interval
  proof, polish and correctness of the bounds);
- [`docs/third-party.md`](docs/third-party.md): external repositories and data;
- [`benchmarks/README.md`](benchmarks/README.md) (in Portuguese): benchmark
  protocols.

## References

- Dror, M., Efrat, A., Lubiw, A., Mitchell, J. S. B. (2003). *Touring a
  sequence of polygons*. STOC 2003, pp. 473–482.
  https://doi.org/10.1145/780542.780612
- Tan, X., Jiang, B. (2017). *Efficient algorithms for touring a sequence of
  convex polygons and related problems*. TAMC 2017, LNCS, pp. 614–627.
  https://doi.org/10.1007/978-3-319-55911-7_44
- Fekete, S. P., Kniep, R., Krupke, D., Perk, M. (2026). *A Branch-and-Bound
  Algorithm for the Traveling Salesman Problem with Difficult Neighborhoods*.
  SoCG 2026, LIPIcs 367, pp. 46:1–46:20.
  https://doi.org/10.4230/LIPIcs.SoCG.2026.46 (code:
  https://github.com/tubs-alg/TSPN-SoCG-2026)
- Arkin, E. M., Hassin, R. (1994). *Approximation algorithms for the geometric
  covering salesman problem*. Discrete Applied Mathematics 55(3), pp. 197–218.
  https://doi.org/10.1016/0166-218X(94)90008-6
- Greene, D. H. (1983). *The decomposition of polygons into convex parts*. In
  F. P. Preparata (ed.), *Computational Geometry*, Advances in Computing
  Research 1, pp. 235–259. JAI Press.

## License

Copyright (c) 2025–2026 Gabriel Freire Ushijima.

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. It is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License in [`LICENSE`](LICENSE)
for more details.

Third-party code and data keep their own terms; see
[`docs/third-party.md`](docs/third-party.md).

