# Repository architecture

This is a research monorepo with one maintained solver path and a frozen
event publication.

## Maintained solver hierarchy

```text
packages/common-geometry
        |
packages/convex-tpp  --->  packages/optimal-convex-partition
        |                                  |
        +------------------------------> packages/nonconvex-tpp
```

The convex package provides the fixed-order convex TPP primitives and the
certified interfaces used by higher-level search. The non-convex package owns
both variants that matter to the project:

- fixed visit order, using convex decomposition and branch-and-bound;
- free visit order, using insertion/decomposition branching and the certified
  convex oracle.

The C++ targets are the only solver implementations. The former Python
prototypes under `packages/convex-tpp/python` and `packages/nonconvex-tpp/python`
were removed in October 2026; they remain available in Git history. Python is
used only for benchmark tooling, independent validation and the dashboard.
`packages/tspn-verifier` (Python and C++) is part of that validation: it checks
TSPN bounds from a proof file and must never include or import solver code. The
proofs come from `tpp-tspn-proof` in the non-convex package
([`tspn-proof-verifier.md`](algorithms/tspn-proof-verifier.md)).
The unused fenced-TPP Python prototype was also retired; its source remains
available in Git history.

The public benchmark CLI owns `benchmarks/.venv`, synchronized from its
`pyproject.toml` and `uv.lock` by `python3 benchmarks/tpp.py setup`. CLI execution
selects that interpreter; importing the internal modules from apps retains the
app's environment. External Fekete workers and native bindings use the external
repository's Python environment to preserve its dependencies and extension ABI.

## Application lifecycle

`apps/benchmark-dashboard` is the maintained local application. It owns the
campaign workbench, editor, native solver integration, optional
browser WASM build, and browser regression tests. Its `/editor/offline` route
is the migration target for the old standalone editor: it now provides a
browser-local library, legacy/dashboard JSON compatibility, library export,
local convex decomposition, optional WASM solving, and the WASM-backed
last-step map for fixed-order convex pairwise-disjoint instances.

The former standalone visualizers were retired after their maintained
capabilities moved to the dashboard. The `/editor/offline` route owns the
current local editing workflow, while
`apps/siicusp34` contains its own frozen fixed-order JavaScript solver copy so
the public event can be published independently. The former
`apps/visualizer-server` was retired because its
solver/WASM path was subsumed by the dashboard. Its account and saved-drawing
features were product experiments with no current caller; their code remains
available in Git history, but is not part of the active architecture.

`apps/siicusp34` is frozen event material. It should change only when a new
reviewed event export is intentionally produced.
Its publication tooling also lives in that app. The earlier dashboard event
pages (`/evento`), phone-preview server, and duplicated frozen snapshots were
retired once the standalone publication covered that role. The dashboard is
for building/editing instances and inspecting local solver runs, not for
hosting public research presentations. Its path visualization helpers remain
in `static/path-geometry.js`, independent of any event data.

## Generated and local boundaries

- `.build*/`, virtual environments, caches, node modules, WASM binaries, and
  the benchmark workspace (`benchmarks/workspace/`: campaigns, runs,
  experiments, jobs, OSM regions) are local/generated. Native tools are built
  as named targets in `.build/tools` by `benchmarks/_internal/native_build.py`.
- `benchmarks/suites/` contains only small or canonical tracked inputs.
- `apps/siicusp34/data/` contains reviewed publication snapshots;
  regeneration commands and provenance belong beside that app's exporters,
  not in the dashboard or an ad hoc result directory.
- Durable correctness arguments and algorithm contracts belong in
  `docs/algorithms/`. `benchmarks/results-saved/` contains compact result
  summaries and indispensable small fixtures; full experimental data stays in
  ignored local campaigns and does not override current contracts.

## Refactoring rules

1. Add shared geometry or solver behavior to its upstream C++ package.
2. Keep application adapters thin and do not copy solver implementations into
   JavaScript or Python merely for convenience. The SIICUSP copy is an explicit
   exception: it is a frozen publication artifact, tested against its embedded
   teaching instances, and intentionally isolated from production code.
3. Promote a campaign case to a tracked suite only with a stable name,
   provenance, and regeneration/validation instructions.
4. Keep external repositories under `third_party/` only after their
   redistribution terms and integration mechanism have been reviewed; never
   commit a vendor snapshot by accident.
5. When a maintained path replaces an app or experiment, remove the active
   source after migrating its unique capabilities and record the decision here.
