"""Paper 1 (the CTPP): every experiment in one resumable command.

    python3 benchmarks/tpp.py paper1-experiments            # starts a detached job
    python3 benchmarks/tpp.py paper1-experiments --plan     # steps, sizes and output, nothing run
    python3 benchmarks/tpp.py paper1-experiments --smoke    # small sizes, a few minutes
    python3 benchmarks/tpp.py paper1-experiments --foreground --only paths-random
    python3 benchmarks/tpp.py paper1-experiments --profile ctpp    # what the submitted paper reports

Steps, in order (each writes STEP/done.json and is skipped when run again; a
step killed midway resumes case by case where it writes one file per case):

  build            tpp-unordered (as configuration C) and the Gurobi tools
  check            the corpus archive, and a one-instance Gurobi solve
  paths-random     supplement, Section S5: generated paths (disjoint and intersecting,
                   growing k and vertices per polygon): our certified oracle,
                   the lazy and eager constructions with the cones they build,
                   and Gurobi's SOCP (tpp-convex-path-benchmark)
  bnb-cycle        draft of 2026-11-05 only: our TSPN B&B in configuration C on the 558
                   corpus cases, with how each oracle call closed
  capture-cycle    cycle oracle calls captured from that B&B on 40 cases
  replay-cycle     the captured calls: ours against Gurobi's SOCP
  capture-path     fixed-endpoint calls from the B&B in path mode, same cases
  replay-path      those calls: ours against Gurobi's SOCP
  vertex-scaling   one cycle call as the vertices per region grow, against Gurobi
  anchor-probes    the exact path on captured calls: anchored solves and probes
  no-polish        the B&B with and without the interior-point polish (60 s)
  paths-fine       paths on a finer grid (2^-30), so polygons keep up to
                   32768 vertices: the certified oracle against Gurobi, and the
                   constructions alone, Tan and Jiang's included: through the
                   entry points on disjoint polygons (added 2026-11-04), and in
                   binary64 on the split maps of intersecting polygons (added
                   2026-11-18)
  vertex-scaling-fine  vertex-scaling on the finer grid, up to 131072 points
                   per region (added 2026-11-04)
  paths-rational   the 400 paths of paths-random: the binary64 construction
                   of Step 1 against the complete rational construction of
                   Step 3, both alone (added 2026-11-06), and on intersecting
                   polygons the eager and Tan and Jiang constructions of the
                   exact split maps (added 2026-11-18)
  paths-targets    the 125 disjoint paths of paths-fine with 1000 targets
                   drawn around them: the lazy, eager and Tan and Jiang
                   constructions answering r in {1, 10, 100, 1000} targets on
                   one set of maps (added 2026-11-06)
  paths-anchored   the certified flow with each construction (ours, eager,
                   Tan and Jiang's, and ours on disjoint with Tan and Jiang's
                   on intersecting polygons) on TPPs with s = t: k + 1 ring
                   polygons, s = t on the first (added 2026-12-09)
  cycles-scaled    the corpus cycles scaled by a power of two into [-1, 1]^2,
                   ours and Gurobi once (added 2026-12-09)
  cycles-factors   rings with m in {4, 8, 16, 64, 512}, in ring order and
                   shuffled, ours and Gurobi once (added 2026-12-09)
  cycles-constructions  the method for the CTPP with each construction of
                   its anchored TPPs, corpus and rings m <= 4096 (2026-12-09)
  paths-proposals  the certified flow with the eager and Tan and Jiang
                   constructions proposing at Step 1: the 125 disjoint paths
                   of paths-fine and the 200 intersecting paths of
                   paths-random (added 2026-11-06; Tan and Jiang's on
                   intersecting polygons since 2026-11-18)
  cycles           paper1-cycles (Section 4.4): 1638 cycles through random
                   sequences of the corpus, Algorithm S4.2 against Gurobi
                   (added 2026-11-09; see paper1_cycles.py)
  cycles-tolerant  the same cycles with a gap of 1e-6 times the cycle's
                   perimeter, Gurobi's default scale, instead of zero:
                   Algorithm S4.2 in binary64 first (boundary_search_gap, no
                   sweeps), bounds proved in interval arithmetic, the exact path
                   only when that ends open (added 2026-11-10)
  paths-scaling    k congruent regular m-gons in two placements that bracket
                   the work of the last-step maps: on a line (every vertex in
                   the crossing cell of every earlier map, Dror et al.'s worst
                   case) and in a zigzag around s (every vertex in a bending
                   cell of the previous map). m grows for k in {8, 64}, and k
                   grows to 512 for m in {8, 128, 2048}. The certified method,
                   the three constructions without their O(k^2) disjointness
                   check (timed apart), with cones and point locations, and
                   Gurobi; one task per instance (added 2026-11-10)
  summary          summary.json, summary.md, saved/ (the compact files for
                   benchmarks/results-saved, in the formats the paper's
                   figure script reads) and a tarball of the outputs

--profile ctpp runs every step that the paper reports, so that all of its
numbers come from one revision on one machine: build, check, components,
components-large, arithmetic, cycles, cycles-tolerant, cycles-large,
cycles-large-tolerant and summary. The appendix of the extended version also
reports paths-fine, paths-rational, paths-proposals, paths-anchored and
cycles-constructions, run with --only. The older --profile paper ran the steps of
the draft of 2026-11-18: build, check,
paths-random, paths-fine, vertex-scaling-fine, paths-rational, paths-targets,
paths-proposals, cycles, cycles-tolerant, paths-scaling and summary.
--profile scaling runs build, check, paths-scaling and summary; --profile
cycles runs build, check, cycles, cycles-tolerant and summary. The build step
builds only the tools of the selected steps, none of which includes <print>,
so GCC 13 builds them.

Steps added later run on an earlier output directory with
    python3 benchmarks/tpp.py paper1-experiments --output DIR --redo build
which rebuilds the tools, skips the steps already done and redoes the summary.

Gurobi's time: the tools time building the model (through model.update(),
since 2026-11-20, so that Gurobi's lazy model update counts there) and
optimize() apart, and the total around both as before. The saved CSVs keep
the total (gurobi_ms or gurobi_s) and add gurobi_build_* and gurobi_optimize_*
(medians over the repetitions; they need not add up to the total's median),
and the summaries add the matching medians (since 2026-11-20).

Output: benchmarks/workspace/experiments/paper1/<host>-<commit>[-smoke]/.
Timing steps run one process per physical core, pinned on Linux.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import platform
import queue
import random
import statistics
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import native_build  # noqa: E402
import workspace  # noqa: E402

CORPUS_SEED = 20261021
CAPTURE_CASES = 40
CAPTURE_MIN_CALLS = 1000
CAPTURE_MAX_CALLS = 200_000
CAPTURE_TARGET = 2000  # captured calls per case before reduction
REPLAY_CALLS = 400
GUROBI_TOOLS = ["tpp-convex-path-benchmark", "tpp-convex-vertex-scaling", "tpp-convex-anchor-probes"]
# Steps that run without Gurobi: only our method, with the cycle tool built
# without it when no Gurobi installation is found (GUROBI_HOME or /opt, /Library).
GUROBI_FREE_STEPS = {"build", "check", "summary", "components", "components-large", "arithmetic",
	"cycles-constructions"}


# --------------------------------------------------------------------------- context

class Context:
	def __init__(self, args: argparse.Namespace):
		self.smoke = args.smoke
		self.args = args
		git = workspace.git_state()
		commit = (git.get("revision") or "unknown")[:7] + ("-dirty" if git.get("dirty") else "")
		label = f"{platform.node().split('.')[0]}-{commit}" + ("-smoke" if self.smoke else "")
		self.out = Path(args.output) if args.output else workspace.experiments_dir() / "paper1" / label
		self.cores = physical_cores()
		self.workers = args.workers or max(1, len(self.cores) if self.cores else (os.cpu_count() or 2) // 2)
		self.tools: dict[str, Path] = {}
		self.gurobi = True  # main() sets it from the Gurobi installation found
		self._cases = None

	def log(self, message: str) -> None:
		line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
		print(line, flush=True)
		self.out.mkdir(parents=True, exist_ok=True)
		with (self.out / "log.txt").open("a") as file:
			file.write(line + "\n")

	def step_dir(self, step: str) -> Path:
		path = self.out / step
		path.mkdir(parents=True, exist_ok=True)
		return path

	def cases(self) -> dict:
		"""Corpus case name -> converted case (polygons; start and target for the path mode)."""
		if self._cases is None:
			import fekete_reference
			from convert_instances import convert_json_case
			if self.args.archive:
				fekete_reference.ARCHIVE_OVERRIDE = Path(self.args.archive)
				archive = fekete_reference.instance_archive()
			else:
				archive = corpus_archive()
			if not archive.is_file():
				raise SystemExit(f"The 558-case archive is missing ({archive}). Run "
					"'git submodule update --init third_party/tspn-socg' once, or pass --archive PATH.")
			cases = {}
			with zipfile.ZipFile(archive) as file:
				for member in sorted(file.namelist()):
					if member.endswith(".json"):
						cases[Path(member).stem] = convert_json_case(member, file.read(member))
			if self.smoke:
				# Six quick cases that still need many oracle calls (the 5-polygon ones need one).
				chosen = sorted((name for name in cases if len(cases[name].polygons) >= 15),
					key=lambda name: (len(cases[name].polygons), name))[:6]
				cases = {name: cases[name] for name in chosen}
			self._cases = cases
		return self._cases


# Seconds of each step in the run of the paper (dantzig-a41ca11, 27/12/2026,
# 8 workers); --plan prints them as the expected time. The step paths-random is
# not in that run, and its time is the one of dantzig-9d8a4d5 (11/12/2026).
PAPER_STEP_SECONDS = {"build": 25, "check": 0, "paths-random": 702, "paths-fine": 819, "paths-rational": 734,
	"paths-proposals": 96, "paths-anchored": 203, "cycles": 102, "cycles-tolerant": 70, "cycles-large": 476,
	"cycles-large-tolerant": 437, "components": 1844, "components-large": 744, "arithmetic": 82,
	"cycles-constructions": 185, "summary": 2}


def format_minutes(seconds: float) -> str:
	return "< 1 min" if seconds < 60 else f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"


def corpus_archive() -> Path:
	"""The 558-case archive of Fekete et al.: the copy in the submodule
	third_party/tspn-socg, which a clone with --recurse-submodules already has,
	when it is byte for byte the archive of their evaluation; otherwise the one
	in the upstream checkout of fekete-setup."""
	import fekete_reference
	import hashlib
	bundled = Path(__file__).resolve().parents[2] / "third_party/tspn-socg" / fekete_reference.INSTANCE_ARCHIVE
	if bundled.is_file() and hashlib.sha256(bundled.read_bytes()).hexdigest() == fekete_reference.INSTANCE_ARCHIVE_SHA256:
		return bundled
	return fekete_reference.instance_archive()


def physical_cores() -> list[tuple[int, ...]]:
	"""Logical CPUs of each physical core (Linux), empty where pinning is unavailable."""
	if not hasattr(os, "sched_setaffinity"):
		return []
	try:
		from cpu_affinity import detect_cores
		return [core.cpus for core in detect_cores()]
	except Exception:
		return []


def run_parallel(context: Context, tasks: Sequence[dict], label: str) -> list[dict]:
	"""Run {command, stdout, stdin?, timeout?} tasks, one per core, pinned on Linux.
	A task whose stdout file exists and is complete (done marker) is skipped."""
	pending = [task for task in tasks if not Path(str(task["stdout"]) + ".done").exists()]
	if not pending:
		return []
	cores: queue.Queue = queue.Queue()
	for index in range(context.workers):
		cores.put(context.cores[index % len(context.cores)] if context.cores else None)
	failures: list[dict] = []
	finished = 0
	started = time.monotonic()

	def run(task: dict) -> dict | None:
		cpus = cores.get()
		try:
			out = Path(task["stdout"])
			out.parent.mkdir(parents=True, exist_ok=True)
			stdin = open(task["stdin"], "rb") if task.get("stdin") else subprocess.DEVNULL
			with open(out, "wb") as stdout, open(str(out) + ".log", "wb") as stderr:
				process = subprocess.Popen(task["command"], stdin=stdin, stdout=stdout, stderr=stderr,
					preexec_fn=(lambda: os.sched_setaffinity(0, set(cpus))) if cpus else None)
				try:
					code = process.wait(timeout=task.get("timeout"))
				except subprocess.TimeoutExpired:
					process.kill()
					process.wait()
					code = "killed"
			if stdin is not subprocess.DEVNULL:
				stdin.close()
			if code == 0 or task.get("accept_nonzero"):
				Path(str(out) + ".done").write_text(json.dumps({"exit": code}) + "\n")
				return None
			return {"task": str(out), "exit": code}
		finally:
			cores.put(cpus)

	with concurrent.futures.ThreadPoolExecutor(max_workers=context.workers) as pool:
		for result in pool.map(run, pending):
			finished += 1
			if result:
				failures.append(result)
				context.log(f"  {label}: failed {result['task']} (exit {result['exit']})")
			if finished % max(1, len(pending) // 20) == 0 or finished == len(pending):
				context.log(f"  {label}: {finished}/{len(pending)} in {time.monotonic() - started:.0f} s")
	return failures


# --------------------------------------------------------------------------- generators

def exact_hull(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
	"""Counterclockwise convex hull of integer points (monotone chain, exact)."""
	points = sorted(set(points))
	if len(points) < 3:
		return points

	def cross(o, a, b):
		return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

	lower: list = []
	for p in points:
		while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
			lower.pop()
		lower.append(p)
	upper: list = []
	for p in reversed(points):
		while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
			upper.pop()
		upper.append(p)
	return lower[:-1] + upper[:-1]


SCALE = 2 ** 13
# The finer grid of the later steps: 2^-13 keeps at most about 1000 hull
# vertices on a unit circle; 2^-30 keeps nearly all of 131072 points, and the
# coordinates (below 2^8) still have at most 38 significant bits.
FINE_SCALE = 2 ** 30


def convex_polygon(rng: random.Random, center: tuple[float, float], radius: float, m: int,
		aspect: float = 1.0, scale: int = SCALE) -> list[list[float]]:
	"""The exact hull of m integer points (coordinates times `scale`) on an ellipse:
	convex by construction, with about m vertices; binary64-exact coordinates."""
	rotation = rng.uniform(0, math.pi)
	points = []
	for _ in range(m):
		angle = rng.uniform(0, 2 * math.pi)
		x, y = radius * math.cos(angle), radius * aspect * math.sin(angle)
		x, y = x * math.cos(rotation) - y * math.sin(rotation), x * math.sin(rotation) + y * math.cos(rotation)
		points.append((round((center[0] + x) * scale), round((center[1] + y) * scale)))
	return [[px / scale, py / scale] for px, py in exact_hull(points)]


FAMILIES = {"disjoint": (2.4, 1.5), "intersecting": (1.1, 0.3)}


def path_instance(family: str, k: int, m: int, seed: int, scale: int = SCALE) -> dict:
	"""k polygons between s and t. Disjoint: centers 2.4 apart in x (radii at
	most 1). Intersecting: 1.1 apart, so consecutive polygons overlap."""
	spacing, wobble = FAMILIES[family]
	rng = random.Random(f"{family}-{k}-{m}-{seed}")
	polygons = [convex_polygon(rng, (i * spacing, rng.uniform(-wobble, wobble)), rng.uniform(0.6, 1.0), m,
		rng.uniform(0.5, 1.0), scale) for i in range(k)]
	return {"name": f"{family}-k{k}-m{m}-s{seed}", "family": family, "k": k, "m": m,
		"start": [-2.0, rng.uniform(-1, 1)], "target": [(k - 1) * spacing + 2.0, rng.uniform(-1, 1)],
		"polygons": polygons}


def path_instances(smoke: bool) -> list[dict]:
	"""Supplement, Section S5 (Table 1 of the 2026-11-05 draft)."""
	ks, ms, seeds = ((4, 8), (8, 64), 1) if smoke else ((4, 8, 16, 32, 64), (8, 64, 512, 4096), 10)
	return [path_instance(family, k, m, seed) for family in FAMILIES for k in ks for m in ms for seed in range(seeds)]


def fine_path_plan(smoke: bool) -> list[tuple[str, int, int, int, list[str]]]:
	"""(family, k, m, seed, runs) of paths-fine. Disjoint: every construction,
	Tan and Jiang's included, over the whole range. Intersecting: the certified
	oracle, Gurobi and the three binary64 constructions of the split maps on
	large polygons (the exact constructions alone are in paths-rational, and
	take minutes here)."""
	if smoke:
		disjoint, intersecting, seeds = ((4, 8), (8, 512)), ((4,), (512,)), 1
	else:
		disjoint, intersecting, seeds = ((4, 8, 16, 32, 64), (8, 64, 512, 4096, 32768)), ((4, 16, 64), (512, 4096, 32768)), 5
	plan = [("disjoint", k, m, seed, ["certified", "tolerant", "lazy", "eager", "tan_jiang", "gurobi"])
		for k in disjoint[0] for m in disjoint[1] for seed in range(seeds)]
	plan += [("intersecting", k, m, seed, ["certified", "tolerant", "lazy_core", "eager_core", "tan_jiang_core", "gurobi"])
		for k in intersecting[0] for m in intersecting[1] for seed in range(seeds)]
	return plan


def regular_polygon(center: tuple[float, float], radius: float, m: int, scale: int = FINE_SCALE) -> list[list[float]]:
	"""The regular m-gon with a vertex at angle pi/2, rounded to the grid (exact
	hull, counterclockwise). For m divisible by 4 it also has vertices at angles
	0, pi and 3 pi / 2. Below 32768 vertices on the fine grid the rounding moves
	each vertex far less than its distance to the chord of its neighbors, so the
	hull keeps all m."""
	points = [(round((center[0] + radius * math.cos(math.pi / 2 + 2 * math.pi * j / m)) * scale),
		round((center[1] + radius * math.sin(math.pi / 2 + 2 * math.pi * j / m)) * scale)) for j in range(m)]
	return [[x / scale, y / scale] for x, y in exact_hull(points)]


SCALING_FAMILIES = ("line", "zigzag")
LINE_SPACING = 3.0  # centers 3 apart, unit radius: gaps of 1


def zigzag_spacing(m: int) -> float:
	"""Center spacing D of the zigzag family, unit radius. P_{i+1} lies at
	distance at least 3D - 1 from the vertex u_i of P_i that faces s, and the
	path bends at u_i towards every point within 2 pi / m of the axis (the
	reflections of the axis on the two edges at u_i). D makes the angular radius
	of P_{i+1} seen from u_i two thirds of that, and keeps the polygons apart."""
	return max(2.0, (1.5 / math.sin(2 * math.pi / m) + 1.0) / 3.0)


def scaling_instance(family: str, k: int, m: int) -> dict:
	"""Two placements of k congruent regular m-gons (unit radius) that bracket
	the work of the last-step maps (paper 1, scaling experiment).

	line: centers (3j, 0), j = 1..k, with a vertex up and one down; s = (0, 0.3)
	  and t = (3(k+1), -0.2). A segment from s to any vertex of P_{i+1} crosses
	  the vertical chord through the center of every earlier polygon, so every
	  vertex lies in the crossing cell of every earlier map: locating it visits
	  all i maps (Dror et al.'s worst case, O(k^2 m) locations).
	zigzag: centers alternate sides of s = (0, 0), P_j at ((-1)^(j+1) j D, 0), with
	  D from zigzag_spacing; t is where P_{k+1} would be. The shortest path runs
	  along the axis, bending at the vertex of each polygon that faces s, and
	  every vertex of P_{i+1} lies in the bending cell of that vertex: locating
	  it visits one map (O(k m) locations)."""
	if family == "line":
		polygons = [regular_polygon((LINE_SPACING * j, 0.0), 1.0, m) for j in range(1, k + 1)]
		start, target = [0.0, 0.3], [LINE_SPACING * (k + 1), -0.2]
	elif family == "zigzag":
		spacing = zigzag_spacing(m)
		side = lambda j: 1 if j % 2 else -1  # noqa: E731
		polygons = [regular_polygon((side(j) * j * spacing, 0.0), 1.0, m) for j in range(1, k + 1)]
		start, target = [0.0, 0.0], [side(k + 1) * (k + 1) * spacing, 0.0]
	else:
		raise ValueError(family)
	return {"name": f"{family}-k{k}-m{m}-s0", "family": family, "k": k, "m": m, "start": start, "target": target,
		"polygons": polygons}


SCALING_RUNS = ["certified", "lazy_core", "eager_core", "tan_jiang_core", "input_check", "gurobi"]


def scaling_plan(smoke: bool) -> list[tuple[str, int, int]]:
	"""(family, k, m): k fixed and m growing, and m fixed and k growing, the
	union for both families."""
	if smoke:
		m_sweep, k_sweep = ((4,), (8, 32, 128)), ((8,), (2, 4, 8))
	else:
		m_sweep = ((8, 64), (8, 32, 128, 512, 2048, 8192, 32768))
		k_sweep = ((8, 128, 2048), (2, 4, 8, 16, 32, 64, 128, 256, 512))
	cells = {(k, m) for k in m_sweep[0] for m in m_sweep[1]} | {(k, m) for m in k_sweep[0] for k in k_sweep[1]}
	return [(family, k, m) for family in SCALING_FAMILIES for k, m in sorted(cells)]


def cycle_instances(smoke: bool, fine: bool = False) -> list[dict]:
	"""Draft of 2026-11-05, Section 7.2, as oracle-vertex-scaling-2026-10-21: k disjoint regions on a
	circle, each the hull of m points on a disk or an ellipse."""
	ks, ms, samples = ((3,), (8, 128), 1) if smoke else ((3, 5, 10), (8, 32, 128, 512, 2048, 8192, 32768), 2)
	if fine:
		ms = (8, 2048) if smoke else (8, 32, 128, 512, 2048, 8192, 32768, 131072)
	scale = FINE_SCALE if fine else SCALE
	instances = []
	for k in ks:
		for m in ms:
			for shape in ("disk", "ellipse"):
				for sample in range(samples):
					rng = random.Random(f"cycle-{k}-{m}-{shape}-{sample}")
					ring = 3.0 * k / math.pi
					polygons = [convex_polygon(rng, (ring * math.cos(2 * math.pi * i / k), ring * math.sin(2 * math.pi * i / k)),
						1.0, m, 1.0 if shape == "disk" else 0.4, scale) for i in range(k)]
					instances.append({"name": f"cycle-k{k}-m{m}-{shape}-{sample}", "polygons": polygons})
	return instances


# --------------------------------------------------------------------------- steps

def unordered_arguments(cycle: bool) -> list[str]:
	import fekete_reference
	if cycle:
		return list(fekete_reference.OUR_ARGUMENTS)
	eps = fekete_reference.EPS
	return ["--absolute-gap", "0", "--relative-gap", repr(eps / (1 + eps)), "--feasibility-tolerance", "1e-08"]


def write_input(path: Path, start, target, polygons, max_calls: int, seconds: float) -> Path:
	from unordered_runner import encode_instance
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(encode_instance(tuple(start), tuple(target), polygons, max_calls, seconds))
	return path


CYCLE_TOOL = "tpp-convex-cycle-sequences"
# The native tools each step runs (the check step probes Gurobi with the path benchmark).
STEP_TOOLS = {
	"check": ["tpp-convex-path-benchmark"],
	"paths-random": ["tpp-convex-path-benchmark"], "paths-fine": ["tpp-convex-path-benchmark"],
	"paths-rational": ["tpp-convex-path-benchmark"], "paths-targets": ["tpp-convex-path-benchmark"],
	"paths-proposals": ["tpp-convex-path-benchmark"], "replay-path": ["tpp-convex-path-benchmark"],
	"bnb-cycle": ["tpp-unordered"], "capture-cycle": ["tpp-unordered"], "capture-path": ["tpp-unordered"],
	"no-polish": ["tpp-unordered"], "replay-cycle": ["tpp-convex-vertex-scaling"],
	"vertex-scaling": ["tpp-convex-vertex-scaling"], "vertex-scaling-fine": ["tpp-convex-vertex-scaling"],
	"anchor-probes": ["tpp-convex-anchor-probes"], "cycles": [CYCLE_TOOL],
	"paths-scaling": ["tpp-convex-path-benchmark"], "cycles-tolerant": [CYCLE_TOOL],
	"cycles-large": [CYCLE_TOOL], "cycles-large-tolerant": [CYCLE_TOOL],
	"components": [CYCLE_TOOL], "components-large": [CYCLE_TOOL], "arithmetic": [CYCLE_TOOL], "scaling": [CYCLE_TOOL],
	"scaling-limit": [CYCLE_TOOL], "components-noclosed": [CYCLE_TOOL], "bound-grid": [CYCLE_TOOL],
	"cycles-scaled": [CYCLE_TOOL], "cycles-constructions": [CYCLE_TOOL], "cycles-factors": [CYCLE_TOOL],
	"paths-anchored": ["tpp-convex-path-benchmark"],
}
PROFILES = {"paper": ["build", "check", "paths-random", "paths-fine", "vertex-scaling-fine", "paths-rational",
	"paths-targets", "paths-proposals", "cycles", "cycles-tolerant", "cycles-large", "cycles-large-tolerant",
	"paths-scaling", "summary"],
	"scaling": ["build", "check", "paths-scaling", "summary"],
	"cycles": ["build", "check", "cycles", "cycles-tolerant", "cycles-large", "cycles-large-tolerant", "summary"],
	# Section 4 as restructured on 06/12 (the review plan of 05/12).
	"section4": ["build", "check", "components", "arithmetic", "cycles", "cycles-tolerant", "scaling", "summary"],
	# What Section 4 still needed after the run of c3d25ba (06/12): the rings of
	# Table tab:large on the same revision, and the grid past 2^21 points.
	"section4-extra": ["build", "check", "cycles-large", "cycles-large-tolerant", "scaling-limit", "summary"],
	# The grid again, one process at a time and without certifying Gurobi,
	# after the crash at k = 16384 and the kills of run dantzig-a4104b7.
	"section4-limit": ["build", "check", "scaling-limit", "summary"],
	# All of Section 4 on one revision, after the closed forms at the right end
	# of the bracket left the exact search (review note, 06/12), with the
	# rings of m = 4096 with and without the cuts (his other note).
	"section4-all": ["build", "check", "components", "components-large", "arithmetic", "cycles", "cycles-tolerant",
		"cycles-large", "cycles-large-tolerant", "scaling", "scaling-limit", "summary"],
	# review notes of 08/12: Gurobi's visit points tested exactly (the cycle
	# steps again, with the test), the ten cycles without the closed-form steps
	# and without a time limit, and the rings against the bound of cor:cost.
	"section4-notes": ["build", "check", "cycles", "cycles-tolerant", "cycles-large", "cycles-large-tolerant",
		"components-noclosed", "bound-grid", "summary"],
	# the two review notes of 09/12: the constructions of the TPP in the certified
	# flow (paths with s != t and s = t) and in the method for the CTPP; and why
	# Gurobi fails on the first set and not on the rings (scale, degeneracy).
	"notes-0912": ["build", "check", "paths-proposals", "paths-anchored", "cycles", "cycles-large", "cycles-scaled",
		"cycles-factors", "cycles-constructions", "summary"],
	# Everything that Section 5 of the paper reports, on one revision and one
	# machine: the components, the arithmetic and Gurobi. The steps on the TPP
	# (paths-fine, paths-rational, paths-proposals, paths-anchored) and
	# cycles-constructions, only in the extended version, run with --only.
	"ctpp": ["build", "check", "components", "components-large", "arithmetic", "cycles", "cycles-tolerant",
		"cycles-large", "cycles-large-tolerant", "summary"]}


def step_build(context: Context) -> dict:
	"""The tools of the selected steps (all of them when every step runs)."""
	steps = getattr(context, "steps", None) or list(STEP_TOOLS)
	wanted = sorted({tool for step in steps for tool in STEP_TOOLS.get(step, [])})
	built = {}
	if "tpp-unordered" in wanted:
		built["tpp-unordered"] = str(native_build.ensure_tool("tpp-unordered"))
	native = [tool for tool in wanted if tool != "tpp-unordered"
		and (context.gurobi or tool not in native_build.GUROBI_ONLY_TOOLS)]
	if native:
		built.update({tool: str(path) for tool, path in zip(native, native_build.ensure_tools(native, gurobi=context.gurobi))})
	import paper1_cycles
	return {"tools": built, "environment": paper1_cycles.build_environment(context.gurobi)}


def load_tools(context: Context) -> None:
	context.tools = {"tpp-unordered": native_build.tool_path("tpp-unordered"),
		CYCLE_TOOL: native_build.tool_path(CYCLE_TOOL, gurobi=context.gurobi),
		**({tool: native_build.tool_path(tool, gurobi=True) for tool in GUROBI_TOOLS} if context.gurobi else {})}


def step_check(context: Context) -> dict:
	"""The corpus, and Gurobi: a one-triangle path, first with Gurobi's own license
	lookup, then with the license files the Fekete runs try (fekete_reference)."""
	cases = context.cases()
	if not context.gurobi:
		return {"cases": len(cases), "workers": context.workers, "cores": [list(core) for core in context.cores],
			"gurobi": None}
	probe = context.step_dir("check") / "probe.json"
	probe.write_text(json.dumps({"instances": [{"name": "probe", "start": [0, 0], "target": [4, 0],
		"polygons": [[[1, 1], [3, 1], [2, 3]]]}]}))

	def solve(license_file: str | None) -> subprocess.CompletedProcess:
		environment = dict(os.environ)
		if license_file:
			environment["GRB_LICENSE_FILE"] = license_file
		return subprocess.run([str(context.tools["tpp-convex-path-benchmark"]), str(probe), "1"],
			capture_output=True, text=True, env=environment)

	import fekete_reference
	license_file = os.environ.get("GRB_LICENSE_FILE")
	result = solve(license_file)
	for candidate in ([] if result.returncode == 0 else fekete_reference.license_candidates()):
		result = solve(str(candidate))
		if result.returncode == 0:
			license_file = str(candidate)
			break
	if result.returncode != 0:
		raise SystemExit("Gurobi could not solve a one-triangle path with any license file. Put the academic "
			"gurobi.lic in the home directory (or set GRB_LICENSE_FILE) and run again.\n" + result.stderr)
	if license_file:
		os.environ["GRB_LICENSE_FILE"] = license_file  # every later step inherits it
	return {"cases": len(cases), "workers": context.workers, "cores": [list(core) for core in context.cores],
		"license_file": license_file, "gurobi_probe": json.loads(result.stdout)["gurobi"]}


def step_paths_random(context: Context) -> dict:
	directory = context.step_dir("paths-random")
	instances = path_instances(context.smoke)
	(directory / "instances.json").write_text(json.dumps({"instances": instances}))
	# Shards balanced by size: the largest instances first, dealt round robin.
	ordered = sorted(instances, key=lambda item: -item["k"] * item["m"])
	shards = [ordered[index::context.workers] for index in range(context.workers)]
	tasks = []
	for index, shard in enumerate(shards):
		if not shard:
			continue
		path = directory / f"shard-{index:02d}.json"
		path.write_text(json.dumps({"instances": shard}))
		tasks.append({"command": [str(context.tools["tpp-convex-path-benchmark"]), str(path), "1" if context.smoke else "3"],
			"stdout": directory / f"shard-{index:02d}.jsonl"})
	failures = run_parallel(context, tasks, "paths-random")
	return {"instances": len(instances), "failures": failures, "git": workspace.git_state()}


def bnb_tasks(context: Context, directory: Path, names: Sequence[str], *, cycle: bool, seconds: float,
		max_calls: int = -1, extra: Sequence[str] = (), capture_every: int | None = None) -> list[dict]:
	cases = context.cases()
	tasks = []
	for name in names:
		case = cases[name]
		start, target = ((0.0, 0.0), (0.0, 0.0)) if cycle else (case.start, case.target)
		stdin = write_input(directory / "inputs" / f"{name}.txt", start, target, case.polygons, max_calls, seconds)
		command = [str(context.tools["tpp-unordered"]), *unordered_arguments(cycle), *extra]
		if capture_every:
			command += ["--oracle-capture", str(directory / "captures" / f"{name}.jsonl"),
				"--oracle-capture-every", str(capture_every)]
			(directory / "captures").mkdir(parents=True, exist_ok=True)
		tasks.append({"command": command, "stdin": stdin, "stdout": directory / "results" / f"{name}.json",
			"timeout": seconds + max(120.0, 0.5 * seconds)})
	return tasks


def read_result(path: Path) -> dict | None:
	try:
		return json.loads(path.read_text())
	except (OSError, json.JSONDecodeError):
		return None


def step_bnb_cycle(context: Context) -> dict:
	directory = context.step_dir("bnb-cycle")
	seconds = 10.0 if context.smoke else 300.0
	failures = run_parallel(context, bnb_tasks(context, directory, list(context.cases()), cycle=True, seconds=seconds),
		"bnb-cycle")
	return {"seconds": seconds, "failures": failures}


def bnb_calls(context: Context) -> dict[str, int]:
	"""Oracle calls of each configuration-C run (bnb-cycle)."""
	rows = {path.stem: read_result(path) for path in (context.out / "bnb-cycle" / "results").glob("*.json")}
	return {name: int(row.get("calls", 0)) for name, row in rows.items() if row}


def capture_cases(context: Context) -> list[str]:
	"""40 cases, seeded, among those whose configuration-C run made at least 1000 oracle calls."""
	rows = {path.stem: read_result(path) for path in (context.out / "bnb-cycle" / "results").glob("*.json")}
	eligible = sorted(name for name, row in rows.items() if row and row.get("convex_calls", row.get("calls", 0)) >= (
		10 if context.smoke else CAPTURE_MIN_CALLS))
	count = 2 if context.smoke else CAPTURE_CASES
	return sorted(random.Random(CORPUS_SEED).sample(eligible, min(count, len(eligible))))


def reduce_capture(full: Path, reduced: Path, keep: int) -> int:
	"""Keep at most `keep` "begin" records, evenly spaced, in their original order."""
	begins = [line for line in full.read_text().splitlines() if '"event":"begin"' in line]
	if len(begins) > keep:
		step = len(begins) / keep
		begins = [begins[int(index * step)] for index in range(keep)]
	reduced.write_text("\n".join(begins) + ("\n" if begins else ""))
	return len(begins)


def capture_step(context: Context, step: str, *, cycle: bool) -> dict:
	directory = context.step_dir(step)
	names = capture_cases(context)
	seconds = 5.0 if context.smoke else 120.0
	# One call in `every`, so that about CAPTURE_TARGET calls are captured per case
	# (from the call counts of bnb-cycle, also for the path mode).
	calls = bnb_calls(context)
	every = {name: max(1, min(calls.get(name, 0), CAPTURE_MAX_CALLS) // CAPTURE_TARGET) for name in names}
	tasks = []
	for name in names:
		tasks += bnb_tasks(context, directory, [name], cycle=cycle, seconds=seconds, max_calls=CAPTURE_MAX_CALLS,
			capture_every=every[name])
	failures = run_parallel(context, tasks, step)
	kept = {}
	for name in names:
		full, reduced = directory / "captures" / f"{name}.jsonl", directory / f"{name}.jsonl"
		if full.exists():
			kept[name] = reduce_capture(full, reduced, REPLAY_CALLS)
			full.unlink()  # the full capture can reach hundreds of MB; the reduced one is what replays
		elif reduced.exists():
			kept[name] = sum(1 for _ in reduced.open())
	return {"cases": names, "calls_kept": kept, "max_calls": CAPTURE_MAX_CALLS, "every": every,
		"failures": failures}


def replay_step(context: Context, step: str, source: str, tool: str) -> dict:
	directory = context.step_dir(step)
	tasks = [{"command": [str(context.tools[tool]), "--replay", str(capture)], "stdout": directory / f"{capture.stem}.jsonl"}
		for capture in sorted((context.out / source).glob("*.jsonl"))]
	return {"captures": len(tasks), "failures": run_parallel(context, tasks, step)}


def step_vertex_scaling(context: Context, step: str = "vertex-scaling", fine: bool = False) -> dict:
	directory = context.step_dir(step)
	instances = cycle_instances(context.smoke, fine)
	tasks = []
	for item in instances:
		path = directory / "inputs" / f"{item['name']}.json"
		path.parent.mkdir(parents=True, exist_ok=True)
		path.write_text(json.dumps({"instances": [item]}))
		tasks.append({"command": [str(context.tools["tpp-convex-vertex-scaling"]), str(path), "1" if context.smoke else "3"],
			"stdout": directory / f"{item['name']}.jsonl"})
	tasks.sort(key=lambda task: -sum(len(polygon) for polygon in json.loads(Path(task["command"][1]).read_text())["instances"][0]["polygons"]))
	result = {"instances": len(instances), "failures": run_parallel(context, tasks, step)}
	if fine:
		result["git"] = workspace.git_state()
	return result


def step_paths_fine(context: Context) -> dict:
	"""Like paths-random on the finer grid; the inputs (up to ~50 MB each) go
	under inputs/, which the tarball leaves out, and are deleted once run."""
	directory = context.step_dir("paths-fine")
	plan = fine_path_plan(context.smoke)
	(directory / "plan.json").write_text(json.dumps([{"family": f, "k": k, "m": m, "seed": seed, "runs": runs}
		for f, k, m, seed, runs in plan]))
	ordered = sorted(plan, key=lambda item: -item[1] * item[2])
	shards = [ordered[index::context.workers] for index in range(context.workers)]
	tasks = []
	for index, shard in enumerate(shards):
		if not shard:
			continue
		path = directory / "inputs" / f"shard-{index:02d}.json"
		stdout = directory / f"shard-{index:02d}.jsonl"
		if not Path(str(stdout) + ".done").exists():
			path.parent.mkdir(parents=True, exist_ok=True)
			path.write_text(json.dumps({"instances": [{**path_instance(f, k, m, seed, FINE_SCALE), "runs": runs}
				for f, k, m, seed, runs in shard]}))
		tasks.append({"command": [str(context.tools["tpp-convex-path-benchmark"]), str(path), "1" if context.smoke else "3"],
			"stdout": stdout})
	failures = run_parallel(context, tasks, "paths-fine")
	if not failures:
		import shutil
		shutil.rmtree(directory / "inputs", ignore_errors=True)
	return {"instances": len(plan), "failures": failures, "scale": FINE_SCALE, "git": workspace.git_state()}


TARGET_COUNTS = (1, 10, 100, 1000)


def path_targets(item: dict, count: int) -> list:
	"""The instance's own target, then points uniform in its bounding box
	enlarged by 2, outside every polygon (seeded by the name)."""
	rng = random.Random(f"targets-{item['name']}")
	xs = [v[0] for polygon in item["polygons"] for v in polygon]
	ys = [v[1] for polygon in item["polygons"] for v in polygon]
	box = (min(xs) - 2, max(xs) + 2, min(ys) - 2, max(ys) + 2)

	def inside(point, polygon):
		return all((b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]) >= 0
			for a, b in zip(polygon, polygon[1:] + polygon[:1]))

	targets = [item["target"]]
	while len(targets) < count:
		point = [rng.uniform(box[0], box[1]), rng.uniform(box[2], box[3])]
		if not any(inside(point, polygon) for polygon in item["polygons"]):
			targets.append(point)
	return targets


def path_shards(context: Context, step: str, items: list[dict], repetitions: int) -> list[dict]:
	"""Shards balanced by size, inputs under inputs/ (deleted when the step succeeds)."""
	directory = context.step_dir(step)
	ordered = sorted(items, key=lambda item: -sum(len(polygon) for polygon in item["polygons"]))
	shards = [ordered[index::context.workers] for index in range(context.workers)]
	tasks = []
	for index, shard in enumerate(shards):
		if not shard:
			continue
		path = directory / "inputs" / f"shard-{index:02d}.json"
		stdout = directory / f"shard-{index:02d}.jsonl"
		if not Path(str(stdout) + ".done").exists():
			path.parent.mkdir(parents=True, exist_ok=True)
			path.write_text(json.dumps({"instances": shard}))
		tasks.append({"command": [str(context.tools["tpp-convex-path-benchmark"]), str(path), str(repetitions)],
			"stdout": stdout})
	return tasks


def finish_path_step(context: Context, step: str, tasks: list[dict], extra: dict) -> dict:
	failures = run_parallel(context, tasks, step)
	if not failures:
		import shutil
		shutil.rmtree(context.step_dir(step) / "inputs", ignore_errors=True)
	return {**extra, "failures": failures, "git": workspace.git_state()}


def step_paths_rational(context: Context) -> dict:
	# On intersecting polygons "lazy", "eager" and "tan_jiang" are the exact
	# split maps (the entry points' rational path); on disjoint ones only the lazy.
	items = [{**item, "runs": ["binary64", "rational", "lazy"] + (["eager", "tan_jiang"]
		if item["family"] == "intersecting" else [])} for item in path_instances(context.smoke)]
	tasks = path_shards(context, "paths-rational", items, 1 if context.smoke else 3)
	return finish_path_step(context, "paths-rational", tasks, {"instances": len(items)})


def step_paths_targets(context: Context) -> dict:
	counts = (1, 10) if context.smoke else TARGET_COUNTS
	items = []
	for family, k, m, seed, _ in fine_path_plan(context.smoke):
		if family != "disjoint":
			continue
		item = path_instance(family, k, m, seed, FINE_SCALE)
		items.append({**item, "runs": ["targets"], "targets": path_targets(item, max(counts)), "target_counts": list(counts)})
	tasks = path_shards(context, "paths-targets", items, 1 if context.smoke else 3)
	return finish_path_step(context, "paths-targets", tasks, {"instances": len(items), "counts": list(counts),
		"scale": FINE_SCALE})


PROPOSAL_RUNS = ["certified", "certified_eager", "certified_tan_jiang", "certified_tjint"]


def step_paths_proposals(context: Context) -> dict:
	items = [{**path_instance(family, k, m, seed, FINE_SCALE), "runs": PROPOSAL_RUNS}
		for family, k, m, seed, _ in fine_path_plan(context.smoke) if family == "disjoint"]
	items += [{**item, "runs": PROPOSAL_RUNS} for item in path_instances(context.smoke)
		if item["family"] == "intersecting"]
	tasks = path_shards(context, "paths-proposals", items, 1)
	return finish_path_step(context, "paths-proposals", tasks, {"instances": len(items)})


def anchored_path_instance(family: str, k: int, m: int, seed: int) -> dict:
	"""A TPP with s = t, as the method for the CTPP solves them (review note
	of 09/12): k + 1 polygons on the ring of the second set (paper1_cycles,
	same generator and grid), s = t the midpoint of a random edge of the first
	one (exact in binary64), and the path through the other k in ring order."""
	import paper1_cycles
	ring = paper1_cycles.ring_instances_until_2026_12_11("ring", (k + 1,), (m,), seed + 1)
	ring = [item for item in ring if item["family"] == family][-1]
	rng = random.Random(f"anchored-{family}-{k}-{m}-{seed}")
	first = ring["polygons"][0]
	j = rng.randrange(len(first))
	a, b = first[j], first[(j + 1) % len(first)]
	anchor = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
	return {"name": f"anchored-{family}-k{k}-m{m}-s{seed}", "family": family, "k": k, "m": m,
		"start": anchor, "target": anchor, "polygons": ring["polygons"][1:]}


def step_paths_anchored(context: Context) -> dict:
	"""The certified flow with each construction on TPPs with s = t."""
	ks, ms, seeds = ((4, 8), (8, 64), 1) if context.smoke else ((4, 8, 16, 32, 64), (8, 64, 512, 4096), 10)
	items = [{**anchored_path_instance(family, k, m, seed), "runs": PROPOSAL_RUNS}
		for family in FAMILIES for k in ks for m in ms for seed in range(seeds)]
	tasks = path_shards(context, "paths-anchored", items, 1)
	return finish_path_step(context, "paths-anchored", tasks, {"instances": len(items)})


SCALING_TIMEOUT = 7200.0  # seconds per instance (all runs and repetitions)


def step_paths_scaling(context: Context) -> dict:
	"""The line and zigzag families, one task per instance (so a slow instance
	times out alone), the largest first. Inputs go under inputs/ and are
	deleted once every task succeeded."""
	directory = context.step_dir("paths-scaling")
	plan = scaling_plan(context.smoke)
	(directory / "plan.json").write_text(json.dumps([{"family": f, "k": k, "m": m} for f, k, m in plan]))
	tasks = []
	for family, k, m in sorted(plan, key=lambda item: -item[1] * item[2]):
		name = f"{family}-k{k}-m{m}-s0"
		path = directory / "inputs" / f"{name}.json"
		stdout = directory / "results" / f"{name}.jsonl"
		if not Path(str(stdout) + ".done").exists():
			path.parent.mkdir(parents=True, exist_ok=True)
			path.write_text(json.dumps({"instances": [{**scaling_instance(family, k, m), "runs": SCALING_RUNS}]}))
		tasks.append({"command": [str(context.tools["tpp-convex-path-benchmark"]), str(path), "1" if context.smoke else "3"],
			"stdout": stdout, "timeout": SCALING_TIMEOUT})
	failures = run_parallel(context, tasks, "paths-scaling")
	if not failures:
		import shutil
		shutil.rmtree(directory / "inputs", ignore_errors=True)
	return {"instances": len(plan), "runs": SCALING_RUNS, "timeout_s": SCALING_TIMEOUT, "failures": failures,
		"scale": FINE_SCALE, "line_spacing": LINE_SPACING, "git": workspace.git_state()}


def step_cycles(context: Context) -> dict:
	"""paper1-cycles in this campaign: the same instances, protocol and tool."""
	import paper1_cycles
	return paper1_cycles.step_cycles(context)


def step_cycles_tolerant(context: Context) -> dict:
	"""The same cycles with a gap matched to Gurobi's default tolerance."""
	import paper1_cycles
	return paper1_cycles.step_cycles(context, "cycles-tolerant", "tolerant")


def step_cycles_large(context: Context, tolerant: bool = False) -> dict:
	"""Cycles through polygons with many vertices, exact or tolerant."""
	import paper1_cycles
	return paper1_cycles.step_cycles(context, "cycles-large-tolerant" if tolerant else "cycles-large",
		"tolerant" if tolerant else "exact", large=True)


def step_anchor_probes(context: Context) -> dict:
	directory = context.step_dir("anchor-probes")
	samples, seconds = ("2", "5") if context.smoke else ("8", "30")
	tasks = [{"command": [str(context.tools["tpp-convex-anchor-probes"]), samples, seconds, str(capture)],
		"stdout": directory / f"{capture.stem}.jsonl"} for capture in sorted((context.out / "capture-cycle").glob("*.jsonl"))]
	return {"captures": len(tasks), "failures": run_parallel(context, tasks, "anchor-probes")}


def step_no_polish(context: Context) -> dict:
	directory = context.step_dir("no-polish")
	seconds = 5.0 if context.smoke else 60.0
	names = list(context.cases())
	tasks = []
	# Interleaved by case, so both variants see the same machine state.
	for name in names:
		tasks += bnb_tasks(context, directory / "default", [name], cycle=True, seconds=seconds)
		tasks += bnb_tasks(context, directory / "no-polish", [name], cycle=True, seconds=seconds, extra=["--no-cycle-polish"])
	return {"seconds": seconds, "failures": run_parallel(context, tasks, "no-polish")}


# --------------------------------------------------------------------------- summary

def jsonl(paths) -> list[dict]:
	rows = []
	for path in paths:
		for line in Path(path).read_text().splitlines():
			if line.strip().startswith("{"):
				try:
					rows.append(json.loads(line))
				except json.JSONDecodeError:
					pass
	return rows


def median(values) -> float | None:
	values = [value for value in values if value is not None and math.isfinite(value)]
	return statistics.median(values) if values else None


def geometric_mean(values) -> float | None:
	values = [value for value in values if value and value > 0 and math.isfinite(value)]
	return math.exp(sum(map(math.log, values)) / len(values)) if values else None


def below_lower(rows, ours_key: str) -> dict:
	"""How often Gurobi's objective falls below our proved lower bound, and by how much (relative)."""
	gaps = []
	for row in rows:
		lower, objective = row[ours_key].get("lower"), row["gurobi"].get("objective")
		if lower is not None and objective is not None and objective < lower:
			gaps.append((lower - objective) / max(1.0, abs(lower)))
	return {"count": len(gaps), "of": len(rows), "max_relative": max(gaps) if gaps else 0.0}


def count_by(values) -> dict:
	out: dict = {}
	for value in values:
		out[value] = out.get(value, 0) + 1
	return dict(sorted(out.items()))


def path_table(rows: list[dict]) -> list[dict]:
	"""Rows of tpp-convex-path-benchmark grouped by family, k and m (from the
	name): medians over seeds and repetitions, with whichever runs are present."""
	groups: dict = {}
	for row in rows:
		family, k, m = row["name"].split("-")[:3]  # disjoint-k4-m8-s0
		groups.setdefault((family, int(k[1:]), int(m[1:])), []).append(row)
	table = []
	for (family, k, m), group in sorted(groups.items()):
		entry = {"family": family, "k": k, "m": m, "rows": len(group), "vertices": median(r["vertices"] for r in group)}
		for run in ("certified", "tolerant", "lazy", "eager", "tan_jiang"):
			if run in group[0]:
				entry[f"{run}_mean_s"] = median(r[run]["mean"] or r[run]["seconds"] for r in group)
				if "cones" in group[0][run]:
					entry[f"{run}_cones"] = median(r[run]["cones"] for r in group)
		if "gurobi" in group[0]:
			entry["gurobi_total_s"] = median(r["gurobi"]["total"] for r in group)
			entry["gurobi_build_s"] = gurobi_part(group, "build")
			entry["gurobi_optimize_s"] = gurobi_part(group, "optimize")
			if "certified" in group[0]:
				entry["gurobi_over_certified"] = geometric_mean(r["gurobi"]["total"] / r["certified"]["mean"] for r in group if r["certified"]["mean"])
				entry["gurobi_below_lower"] = below_lower(group, "certified")
		if "certified" in group[0]:
			entry["certified_closed_by"] = count_by(r["certified"]["closed_by"] for r in group)
			entry["certified_optimal"] = sum(1 for r in group if r["certified"]["upper"] is not None
				and r["certified"]["upper"] - r["certified"]["lower"] <= 4e-16 * abs(r["certified"]["upper"]))
		lengths = [(r["certified"]["upper"], r[run]["length"]) for r in group for run in ("lazy", "eager", "tan_jiang")
			if run in r and "certified" in r and r["certified"]["upper"]]
		if lengths:
			entry["construction_max_relative_deviation"] = max(abs(b - a) / a for a, b in lengths)
		table.append(entry)
	return table


def per_instance(rows: list[dict]) -> dict[str, list[dict]]:
	out: dict = {}
	for row in rows:
		out.setdefault(row["name"], []).append(row)
	return out


def run_time(repetitions: list[dict], run: str) -> float | None:
	"""Median over repetitions of a run's mean time."""
	return median(row[run]["mean"] for row in repetitions if run in row)


def ratio_stats(values) -> dict:
	values = [value for value in values if value and value > 0 and math.isfinite(value)]
	return {"n": len(values), "geometric_mean": geometric_mean(values), "median": median(values),
		"min": min(values) if values else None, "max": max(values) if values else None}


def summarize_paths_rational(rows: list[dict]) -> dict:
	"""The rational construction of Step 3 against the binary64 one of Step 1.
	Instances where the binary64 construction threw (the flow then recovers)
	are counted and left out of the ratios."""
	instances = per_instance(rows)
	failed = {name for name, reps in instances.items() if any("failure" in row["binary64"] for row in reps)}
	out = {}
	for family in ("disjoint", "intersecting", "all"):
		group = {name: reps for name, reps in instances.items() if (family == "all" or name.startswith(family))
			and name not in failed}
		out[family] = {"instances": len(group),
			"binary64_failures": sorted(name for name in failed if family == "all" or name.startswith(family)),
			"rational_over_binary64": ratio_stats(run_time(reps, "rational") / run_time(reps, "binary64")
				for reps in group.values() if run_time(reps, "binary64")),
			"rational_over_lazy": ratio_stats(run_time(reps, "rational") / run_time(reps, "lazy")
				for reps in group.values() if run_time(reps, "lazy")),
			"binary64_median_s": median(run_time(reps, "binary64") for reps in group.values()),
			"rational_median_s": median(run_time(reps, "rational") for reps in group.values()),
			"rational_max_s": max((run_time(reps, "rational") or 0 for reps in group.values()), default=None)}
		# The exact split maps built by the three constructions (intersecting polygons).
		exact = [reps for reps in group.values() if all(run_time(reps, run) for run in ("lazy", "eager", "tan_jiang"))]
		if exact:
			out[family]["exact_constructions"] = {"instances": len(exact),
				"eager_over_lazy": ratio_stats(run_time(reps, "eager") / run_time(reps, "lazy") for reps in exact),
				"tan_jiang_over_lazy": ratio_stats(run_time(reps, "tan_jiang") / run_time(reps, "lazy") for reps in exact),
				"tan_jiang_over_eager": ratio_stats(run_time(reps, "tan_jiang") / run_time(reps, "eager") for reps in exact),
				"tan_jiang_fastest": sum(1 for reps in exact if run_time(reps, "tan_jiang")
					< min(run_time(reps, "lazy"), run_time(reps, "eager"))),
				"max_relative_deviation": max((abs(row[run]["length"] - row["lazy"]["length"]) / abs(row["lazy"]["length"])
					for reps in exact for row in reps for run in ("eager", "tan_jiang")
					if row[run].get("length") is not None and row["lazy"].get("length")), default=None)}
	table = {}
	for name, reps in instances.items():
		family, k, m = name.split("-")[:3]
		table.setdefault((family, int(k[1:]), int(m[1:])), []).append(reps)
	out["table"] = [{"family": family, "k": k, "m": m, "instances": len(group),
		"binary64_median_s": median(run_time(reps, "binary64") for reps in group),
		"rational_median_s": median(run_time(reps, "rational") for reps in group),
		"rational_over_binary64_geomean": geometric_mean(run_time(reps, "rational") / run_time(reps, "binary64")
			for reps in group if run_time(reps, "binary64")),
		**{f"exact_{run}_median_s": median(run_time(reps, run) for reps in group)
			for run in ("lazy", "eager", "tan_jiang") if any(run in row for reps in group for row in reps)}}
		for (family, k, m), group in sorted(table.items())]
	return out


def summarize_paths_targets(rows: list[dict]) -> dict:
	"""Many targets on one set of maps: who is fastest at each r."""
	instances = per_instance(rows)
	methods = ("lazy", "eager", "tan_jiang")
	counts = sorted({entry["r"] for row in rows for entry in row["targets"]["counts"]})
	out = {"instances": len(instances), "max_relative_deviation": max(row["targets"]["max_relative_deviation"] for row in rows),
		"by_r": []}
	for r in counts:
		times = {}
		cones = []
		for name, reps in instances.items():
			entries = [entry for row in reps for entry in row["targets"]["counts"] if entry["r"] == r]
			if not entries:
				continue
			times[name] = {method: median(entry[method]["mean"] for entry in entries) for method in methods}
			eager_cones = median(entry["eager"]["cones"] for entry in entries)
			if eager_cones:
				cones.append(median(entry["lazy"]["cones"] for entry in entries) / eager_cones)
		wins = count_by(min(methods, key=lambda method: value[method]) for value in times.values())
		out["by_r"].append({"r": r, "instances": len(times), "fastest": wins,
			"eager_over_lazy": ratio_stats(value["eager"] / value["lazy"] for value in times.values()),
			"tan_jiang_over_lazy": ratio_stats(value["tan_jiang"] / value["lazy"] for value in times.values()),
			"tan_jiang_over_eager": ratio_stats(value["tan_jiang"] / value["eager"] for value in times.values()),
			"lazy_cone_fraction": {"median": median(cones), "max": max(cones) if cones else None}})
	return out


def summarize_paths_proposals(rows: list[dict]) -> dict:
	"""Step 2 of the flow (exact replay and certificate) after each construction;
	against ours (certified), per instance (median of the repetitions): the
	geometric mean of the time ratio, overall and by k, and the instances where
	the construction was faster."""
	out = {}
	for family in ("disjoint", "intersecting"):
		group = [row for row in rows if row["name"].removeprefix("anchored-").startswith(family)]
		entry = {"instances": len(group)}
		by_name: dict = {}
		for row in group:
			by_name.setdefault(row["name"], []).append(row)
		for run in PROPOSAL_RUNS[1:]:
			pairs = [(reps[0]["k"], median(r[run]["mean"] for r in reps) / median(r["certified"]["mean"] for r in reps))
				for reps in by_name.values() if run in reps[0] and "certified" in reps[0]]
			if pairs:
				entry[f"{run}_over_ours"] = {"geomean": geometric_mean(ratio for _, ratio in pairs),
					"faster": sum(1 for _, ratio in pairs if ratio < 1), "of": len(pairs),
					"by_k": {k: geometric_mean(ratio for kk, ratio in pairs if kk == k) for k in sorted({kk for kk, _ in pairs})}}
		for run in PROPOSAL_RUNS:
			present = [row for row in group if run in row]
			if not present:
				continue
			closed = count_by(row[run]["closed_by"] for row in present)
			entry[run] = {"closed_by": closed, "failed_at_step2": sum(count for key, count in closed.items() if key != "double_kkt"),
				"optimal": sum(1 for row in present if row[run]["upper"] is not None
					and row[run]["upper"] - row[run]["lower"] <= 4e-16 * abs(row[run]["upper"])),
				"median_s": median(row[run]["mean"] for row in present)}
		out[family] = entry
	return out


SCALING_TIMES = ("certified", "lazy_core", "eager_core", "tan_jiang_core", "input_check")
SCALING_CONSTRUCTIONS = ("lazy_core", "eager_core", "tan_jiang_core")


def loglog_slope(points) -> float | None:
	"""Least-squares slope of log y against log x."""
	points = [(x, y) for x, y in points if x and y and x > 0 and y > 0 and math.isfinite(y)]
	if len(points) < 2:
		return None
	lx, ly = [math.log(x) for x, _ in points], [math.log(y) for _, y in points]
	mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
	den = sum((a - mx) ** 2 for a in lx)
	return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / den if den else None


def scaling_table(rows: list[dict]) -> list[dict]:
	"""One entry per instance of paths-scaling: medians over the repetitions."""
	table = []
	for name, reps in sorted(per_instance(rows).items(), key=lambda item: instance_key(item[0])):
		family, k, m, _ = instance_key(name)
		first = reps[0]
		entry = {"family": family, "k": k, "m": m, "vertices": first["vertices"], "repeats": len(reps)}
		for run in SCALING_TIMES:
			entry[f"{run}_s"] = run_time(reps, run)
		entry["gurobi_s"] = median(row["gurobi"]["total"] for row in reps if "gurobi" in row)
		entry["gurobi_build_s"] = gurobi_part(reps, "build")
		entry["gurobi_optimize_s"] = gurobi_part(reps, "optimize")
		entry["gurobi_status"] = first.get("gurobi", {}).get("status")
		for run in SCALING_CONSTRUCTIONS:
			entry[f"{run}_cones"] = median(row[run]["cones"] for row in reps if run in row)
			entry[f"{run}_locations"] = median(row[run].get("locations") for row in reps if run in row)
		certified = first.get("certified", {})
		entry["closed_by"] = certified.get("closed_by")
		entry["optimal"] = all(exact_optimal(row["certified"]) for row in reps if "certified" in row)
		upper = certified.get("upper")
		lengths = [row[run].get("length") for row in reps for run in SCALING_CONSTRUCTIONS if run in row]
		entry["construction_max_relative_deviation"] = max((abs(x - upper) / abs(upper) for x in lengths
			if x is not None and upper), default=None)
		entry["failures"] = sorted({run for row in reps for run in SCALING_CONSTRUCTIONS if run in row and "failure" in row[run]})
		table.append(entry)
	return table


def scaling_slopes(table: list[dict]) -> list[dict]:
	"""Log-log slopes along each sweep with at least four points: against m for
	fixed k (m >= 128), against k for fixed m (k >= 16)."""
	keys = [*(f"{run}_s" for run in SCALING_TIMES), "gurobi_s",
		*(f"{run}_locations" for run in ("lazy_core", "eager_core")), "lazy_core_cones"]
	out = []
	for family in SCALING_FAMILIES:
		rows = [entry for entry in table if entry["family"] == family]
		for fixed, varied, floor in (("k", "m", 128), ("m", "k", 16)):
			for value in sorted({entry[fixed] for entry in rows}):
				sweep = sorted((entry for entry in rows if entry[fixed] == value), key=lambda entry: entry[varied])
				if len(sweep) < 4:
					continue
				tail = [entry for entry in sweep if entry[varied] >= floor] or sweep
				out.append({"family": family, "fixed": fixed, fixed: value, f"{varied}s": [entry[varied] for entry in tail],
					**{key: loglog_slope((entry[varied], entry[key]) for entry in tail) for key in keys}})
	return out


def saved_paths_scaling(table: list[dict], directory: Path) -> None:
	fields = ["name", "family", "k", "m", "vertices", "repeats", "certified_ms", "lazy_core_ms", "eager_core_ms",
		"tan_jiang_core_ms", "input_check_ms", "gurobi_s", "gurobi_build_s", "gurobi_optimize_s", "gurobi_status", "lazy_cones", "eager_cones", "tan_jiang_cones",
		"lazy_locations", "eager_locations", "closed_by", "optimal", "construction_max_relative_deviation", "failures"]
	rows = []
	for e in table:
		ms = lambda key: number(e[key] * 1e3) if e.get(key) is not None else ""  # noqa: E731
		rows.append([f"{e['family']}-k{e['k']}-m{e['m']}", e["family"], e["k"], e["m"], e["vertices"], e["repeats"],
			ms("certified_s"), ms("lazy_core_s"), ms("eager_core_s"), ms("tan_jiang_core_s"), ms("input_check_s"),
			number(e["gurobi_s"]), number(e["gurobi_build_s"]), number(e["gurobi_optimize_s"]), e["gurobi_status"], number(e["lazy_core_cones"]), number(e["eager_core_cones"]),
			number(e["tan_jiang_core_cones"]), number(e["lazy_core_locations"]), number(e["eager_core_locations"]),
			e["closed_by"], e["optimal"], number(e["construction_max_relative_deviation"], 3), " ".join(e["failures"])])
	write_csv(directory / "paths-scaling-per-instance.csv", fields, rows)


def summarize_replay(rows: list[dict]) -> dict:
	"""Captured oracle calls replayed against Gurobi's SOCP (replay-cycle, replay-path;
	paper2-experiments step oracle-gurobi): medians, the ratio and how ours closed."""
	return {"calls": len(rows), "ours_median_s": median(r["ours"]["seconds"] for r in rows),
		"gurobi_median_s": median(r["gurobi"]["total"] for r in rows),
		"gurobi_build_median_s": gurobi_part(rows, "build"), "gurobi_optimize_median_s": gurobi_part(rows, "optimize"),
		"gurobi_over_ours": geometric_mean(r["gurobi"]["total"] / r["ours"]["seconds"] for r in rows if r["ours"]["seconds"]),
		"closed_by": count_by(r["ours"].get("closed_by") or ("interval" if r["ours"].get("interval_closed")
			else "polish" if r["ours"].get("polish_closed") else "exact") for r in rows),
		"gurobi_below_lower": below_lower(rows, "ours")}


def summarize(context: Context) -> dict:
	out = context.out
	summary: dict = {"output": str(out), "machine": workspace.machine_state(), "git": workspace.git_state(),
		"smoke": context.smoke}
	paths = jsonl(sorted((out / "paths-random").glob("shard-*.jsonl")))
	fine = jsonl(sorted((out / "paths-fine").glob("shard-*.jsonl")))
	if fine:
		summary["paths_fine"] = path_table(fine)
	if paths:
		groups: dict = {}
		for row in paths:
			family = row["name"].split("-k")[0]
			groups.setdefault((family, row["k"], row["vertices"] // max(1, row["k"])), []).append(row)
		table = []
		for (family, k, per_polygon), rows in sorted(groups.items()):
			table.append({"family": family, "k": k, "vertices_per_polygon": per_polygon, "rows": len(rows),
				"certified_mean_s": median(r["certified"]["mean"] for r in rows),
				"tolerant_mean_s": median(r["tolerant"]["mean"] for r in rows),
				"lazy_mean_s": median(r["lazy"]["mean"] for r in rows),
				"eager_mean_s": median(r["eager"]["mean"] for r in rows),
				"gurobi_total_s": median(r["gurobi"]["total"] for r in rows),
				"gurobi_build_s": gurobi_part(rows, "build"), "gurobi_optimize_s": gurobi_part(rows, "optimize"),
				"gurobi_over_certified": geometric_mean(r["gurobi"]["total"] / r["certified"]["mean"] for r in rows if r["certified"]["mean"]),
				"lazy_cones": median(r["lazy"]["cones"] for r in rows), "eager_cones": median(r["eager"]["cones"] for r in rows),
				"certified_closed_by": count_by(r["certified"]["closed_by"] for r in rows),
				"certified_optimal": sum(1 for r in rows if r["certified"]["lower"] == r["certified"]["upper"]
					or (r["certified"]["upper"] is not None and r["certified"]["upper"] - r["certified"]["lower"] <= 4e-16 * abs(r["certified"]["upper"]))),
				"gurobi_below_lower": below_lower(rows, "certified")})
		summary["paths_random"] = table
	for step, key in (("replay-path", "replay_path"), ("replay-cycle", "replay_cycle")):
		rows = jsonl(sorted((out / step).glob("*.jsonl")))
		if rows:
			summary[key] = summarize_replay(rows)
	rows = [row for row in (read_result(path) for path in (out / "bnb-cycle" / "results").glob("*.json")) if row]
	if rows:
		total = sum(r.get("convex_calls", r.get("calls", 0)) for r in rows)
		import fekete_reference
		closed = sum(1 for r in rows if r.get("lower_bound") is not None and r.get("upper_bound") is not None
			and r["upper_bound"] <= (1 + fekete_reference.EPS) * r["lower_bound"])
		summary["bnb_cycle"] = {"cases": len(rows), "closed_ub_le_1.001_lb": closed, "oracle_calls": total,
			"closed_by_construction": sum(r.get("oracle_interval_bound_calls", 0) for r in rows),
			"closed_by_polish": sum(r.get("oracle_float_calls", 0) for r in rows),
			"exact_path": sum(r.get("oracle_rational_calls", 0) for r in rows)}
	for step, key in (("vertex-scaling", "vertex_scaling"), ("vertex-scaling-fine", "vertex_scaling_fine")):
		rows = jsonl(sorted((out / step).glob("*.jsonl")))
		if rows:
			groups = {}
			for row in rows:
				_, k, m = row["name"].split("-")[:3]  # cycle-k3-m8-disk-0
				groups.setdefault((int(k[1:]), int(m[1:])), []).append(row)
			summary[key] = [{"k": k, "m": m, "rows": len(group), "vertices": median(r["vertices"] for r in group),
				"largest": median(r["largest"] for r in group),
				"ours_ids_mean_s": median(r["ids"]["mean"] for r in group), "ours_cold_s": median(r["cold"]["seconds"] for r in group),
				"gurobi_total_s": median(r["gurobi"]["total"] for r in group),
				"gurobi_build_s": gurobi_part(group, "build"), "gurobi_optimize_s": gurobi_part(group, "optimize")}
				for (k, m), group in sorted(groups.items())]
	for step, key, function in (("paths-rational", "paths_rational", summarize_paths_rational),
			("paths-targets", "paths_targets", summarize_paths_targets),
			("paths-proposals", "paths_proposals", summarize_paths_proposals),
			("paths-anchored", "paths_anchored", summarize_paths_proposals)):
		rows = jsonl(sorted((out / step).glob("shard-*.jsonl")))
		if rows:
			summary[key] = function(rows)
	rows = jsonl(sorted((out / "cycles" / "results").glob("*.jsonl")))
	if rows:
		import paper1_cycles
		summary["cycles"] = paper1_cycles.summarize_cycles(rows)
	rows = jsonl(sorted((out / "cycles-tolerant" / "results").glob("*.jsonl")))
	if rows:
		import paper1_cycles
		summary["cycles_tolerant"] = paper1_cycles.summarize_cycles(rows)
	rows = jsonl(sorted((out / "cycles-scaled" / "results").glob("*.jsonl")))
	if rows:
		import paper1_cycles
		summary["cycles_scaled"] = paper1_cycles.summarize_cycles(rows)
	for step, key in (("cycles-large", "cycles_large"), ("cycles-large-tolerant", "cycles_large_tolerant")):
		rows = jsonl(sorted((out / step / "results").glob("*.jsonl")))
		if rows:
			import paper1_cycles
			summary[key] = paper1_cycles.summarize_large(rows, paper1_cycles.eligible_by_name(out, step))
	rows = jsonl(sorted((out / "paths-scaling" / "results").glob("*.jsonl")))
	if rows:
		table = scaling_table(rows)
		summary["paths_scaling"] = {"instances": len(table), "slopes": scaling_slopes(table), "table": table}
	rows = jsonl(sorted((out / "anchor-probes").glob("*.jsonl")))
	if rows:
		summary["anchor_probes"] = {"calls": len(rows), "keys": sorted(rows[0].keys())}
	variants = {}
	for variant in ("default", "no-polish"):
		variants[variant] = {path.stem: read_result(path) for path in (out / "no-polish" / variant / "results").glob("*.json")}
	if variants["default"]:
		both = [name for name in variants["default"] if variants["default"][name] and variants["no-polish"].get(name)]
		summary["no_polish"] = {"cases": len(both), "time_ratio_geometric": geometric_mean(
			variants["no-polish"][name].get("seconds", 0) / variants["default"][name].get("seconds", 1) for name in both
			if variants["default"][name].get("seconds"))}
	return summary


# --------------------------------------------------------------------------- saved/

def instance_key(name: str) -> tuple[str, int, int, int]:
	family, k, m, seed = name.split("-")[:4]  # disjoint-k4-m8-s0
	return family, int(k[1:]), int(m[1:]), int(seed[1:])


def write_csv(path: Path, fields: list[str], rows: list[list]) -> None:
	import csv
	with path.open("w", newline="") as file:
		writer = csv.writer(file, lineterminator="\n")
		writer.writerow(fields)
		writer.writerows(rows)


def number(value, digits: int = 6) -> str:
	return "" if value is None or (isinstance(value, float) and not math.isfinite(value)) else f"{value:.{digits}g}"


def milliseconds(seconds: float | None) -> float | None:
	return None if seconds is None else seconds * 1e3


def exact_optimal(run: dict) -> bool:
	return run.get("upper") is not None and run.get("lower") is not None and \
		run["upper"] - run["lower"] <= 4e-16 * abs(run["upper"])


def gurobi_total(row: dict) -> float:
	"""Gurobi's time in one run of a cycle: the mean of the repeated calls when
	the first took less than 0.05 s (the rule of ours, since 25/12)."""
	return row["gurobi"].get("mean", row["gurobi"]["total"])


def gurobi_part(reps: list[dict], part: str) -> float | None:
	"""Median over the repetitions of one part of Gurobi's time: "build" (the
	model, from the environment to setObjective) or "optimize" (optimize()
	alone). The total, measured around both, stays in its own column; the
	medians of the parts need not add up to the median of the total. In the
	cycles, short calls are repeated and each part is the mean of the calls."""
	return median(row["gurobi"].get(f"mean_{part}", row["gurobi"].get(part)) for row in reps if "gurobi" in row)


def saved_paths_random(rows: list[dict], directory: Path) -> dict:
	"""paths-random in the format of paper1-armijo-2026-11-03 (the table the
	figure script reads), with one CSV row per instance: medians of the
	repetitions, and per group the medians over the seeds."""
	instances = per_instance(rows)
	fields = ["name", "family", "k", "m", "seed", "vertices", "repeats", "certified_ms", "tolerant_ms", "lazy_ms",
		"eager_ms", "gurobi_ms", "gurobi_build_ms", "gurobi_optimize_ms", "closed_by", "lazy_cones", "eager_cones",
		"gurobi_minus_L_rel"]
	table_rows, per, errors, below = [], {}, [], []
	for name, reps in sorted(instances.items(), key=lambda item: instance_key(item[0])):
		family, k, m, seed = instance_key(name)
		first = reps[0]
		lower, upper, objective = first["certified"]["lower"], first["certified"]["upper"], first["gurobi"]["objective"]
		gap = None if lower is None or objective is None else (objective - lower) / max(1.0, abs(lower))
		if objective is not None and upper:
			errors.append(abs(objective - upper) / abs(upper))
		if gap is not None and gap < 0:
			below.append(-gap)
		value = {"vertices": first["vertices"], "certified": run_time(reps, "certified"), "tolerant": run_time(reps, "tolerant"),
			"lazy": run_time(reps, "lazy"), "eager": run_time(reps, "eager"),
			"gurobi": median(row["gurobi"]["total"] for row in reps),
			"gurobi_build": gurobi_part(reps, "build"), "gurobi_optimize": gurobi_part(reps, "optimize"),
			"lazy_cones": median(row["lazy"]["cones"] for row in reps), "eager_cones": median(row["eager"]["cones"] for row in reps),
			"closed_by": first["certified"]["closed_by"], "optimal": all(exact_optimal(row["certified"]) for row in reps)}
		per.setdefault((family, k, m), []).append(value)
		table_rows.append([name, family, k, m, seed, value["vertices"], len(reps), number(value["certified"] * 1e3),
			number(value["tolerant"] * 1e3), number(value["lazy"] * 1e3), number(value["eager"] * 1e3),
			number(value["gurobi"] * 1e3), number(milliseconds(value["gurobi_build"])),
			number(milliseconds(value["gurobi_optimize"])), value["closed_by"], number(value["lazy_cones"]), number(value["eager_cones"]),
			number(gap, 3)])
	write_csv(directory / "paths-random-per-instance.csv", fields, table_rows)
	table = []
	for (family, k, m), group in sorted(per.items()):
		table.append({"family": family, "k": k, "m": m, "n_median": median(v["vertices"] for v in group),
			"certified_ms": median(v["certified"] for v in group) * 1e3, "gurobi_ms": median(v["gurobi"] for v in group) * 1e3,
			"gurobi_build_ms": milliseconds(median(v["gurobi_build"] for v in group)),
			"gurobi_optimize_ms": milliseconds(median(v["gurobi_optimize"] for v in group)),
			"gurobi_over_certified_gm": geometric_mean(v["gurobi"] / v["certified"] for v in group),
			"lazy_ms": median(v["lazy"] for v in group) * 1e3, "eager_ms": median(v["eager"] for v in group) * 1e3,
			"lazy_cones_pct": median(100 * v["lazy_cones"] / v["eager_cones"] for v in group if v["eager_cones"]),
			"closed_by": count_by(v["closed_by"] for v in group)})
	values = [v for group in per.values() for v in group]
	return {"instances": len(values), "repetitions": max(len(reps) for reps in instances.values()),
		"certified_optimal": sum(v["optimal"] for v in values), "closed_by": count_by(v["closed_by"] for v in values),
		"gurobi_rel_error_median": median(errors), "gurobi_rel_error_max": max(errors) if errors else None,
		"gurobi_below_lower": {"count": len(below), "max_relative": max(below) if below else 0.0},
		"gurobi_over_certified": {family: ratio_stats(v["gurobi"] / v["certified"] for (f, _, _), group in per.items()
			if f == family for v in group) for family in ("disjoint", "intersecting")},
		"table": table}


def saved_paths_fine(rows: list[dict], directory: Path) -> dict:
	"""paths-fine as paper1-armijo-a5753c0-2026-11-05/paths-fine-per-instance.csv,
	which the figure script reads, and the comparisons of the constructions."""
	instances = per_instance(rows)
	core = ("lazy_core", "eager_core", "tan_jiang_core")
	fields = ["name", "family", "k", "m", "seed", "vertices", "repeats", "lazy_ms", "eager_ms", "tan_jiang_ms",
		"certified_ms", "gurobi_s", "gurobi_build_s", "gurobi_optimize_s", "lazy_cones", "lazy_core_ms", "eager_core_ms", "tan_jiang_core_ms", "lazy_core_cones",
		"core_failures"]
	table_rows, constructions, certified = [], [], {"disjoint": [], "intersecting": []}
	split = []  # binary64 split maps on intersecting polygons
	for name, reps in sorted(instances.items(), key=lambda item: instance_key(item[0])):
		family, k, m, seed = instance_key(name)
		times = {run: run_time(reps, run) for run in ("lazy", "eager", "tan_jiang", "certified", *core)}
		gurobi = median(row["gurobi"]["total"] for row in reps)
		cones = median(row["lazy"]["cones"] for row in reps if "lazy" in row)
		core_cones = median(row["lazy_core"]["cones"] for row in reps if "lazy_core" in row)
		failures = sorted({run for row in reps for run in core if run in row and "failure" in row[run]})
		table_rows.append([name, family, k, m, seed, reps[0]["vertices"], len(reps),
			*(number(times[run] * 1e3) if times[run] is not None else "" for run in ("lazy", "eager", "tan_jiang", "certified")),
			number(gurobi), number(gurobi_part(reps, "build")), number(gurobi_part(reps, "optimize")), number(cones),
			*(number(times[run] * 1e3) if times[run] is not None and not failures else "" for run in core),
			number(core_cones), " ".join(failures)])
		if times["lazy_core"] is not None and not failures:
			upper = median(row["certified"]["upper"] for row in reps)
			lengths = [row[run]["length"] for row in reps for run in core if run in row]
			split.append({"k": k, "m": m, "times": times, "cone_fraction": core_cones / reps[0]["vertices"],
				"max_relative_deviation": max(abs(x - upper) / abs(upper) for x in lengths) if upper else None})
		elif failures:
			split.append({"k": k, "m": m, "failures": failures})
		certified[family].append((all(exact_optimal(row["certified"]) for row in reps), gurobi / times["certified"]))
		if times["lazy"] is not None:
			pairs = [(row["lazy"]["mean"], row["eager"]["mean"], row["tan_jiang"]["mean"]) for row in reps]
			constructions.append({"k": k, "m": m, "times": times, "cone_fraction": cones / reps[0]["vertices"],
				"lazy_fastest_in_every_repetition": all(l < min(e, t) for l, e, t in pairs)})
	write_csv(directory / "paths-fine-per-instance.csv", fields, table_rows)
	out = {"instances": len(instances), "certified": {family: {"instances": len(values),
		"optimal": sum(ok for ok, _ in values), "gurobi_over_certified": ratio_stats(r for _, r in values)}
		for family, values in certified.items()}}
	if constructions:
		times = [c["times"] for c in constructions]
		out["constructions"] = {"instances": len(constructions),
			"lazy_fastest": sum(1 for t in times if t["lazy"] < min(t["eager"], t["tan_jiang"])),
			"lazy_fastest_in_every_repetition": sum(c["lazy_fastest_in_every_repetition"] for c in constructions),
			"tan_jiang_faster_than_eager": sum(1 for t in times if t["tan_jiang"] < t["eager"]),
			"eager_over_lazy": ratio_stats(t["eager"] / t["lazy"] for t in times),
			"tan_jiang_over_lazy": ratio_stats(t["tan_jiang"] / t["lazy"] for t in times),
			"tan_jiang_over_eager": ratio_stats(t["tan_jiang"] / t["eager"] for t in times),
			"tan_jiang_over_lazy_by_k_at_largest_m": {k: geometric_mean(c["times"]["tan_jiang"] / c["times"]["lazy"]
				for c in constructions if c["k"] == k and c["m"] == max(x["m"] for x in constructions))
				for k in sorted({c["k"] for c in constructions})},
			"lazy_cone_fraction": {"min": min(c["cone_fraction"] for c in constructions),
				"max": max(c["cone_fraction"] for c in constructions)}}
	if split:
		ok = [c for c in split if "times" in c]
		times = [c["times"] for c in ok]
		largest = max((c["m"] for c in ok), default=None)
		out["constructions_intersecting_binary64"] = {"instances": len(split), "with_failures": len(split) - len(ok),
			"lazy_fastest": sum(1 for t in times if t["lazy_core"] < min(t["eager_core"], t["tan_jiang_core"])),
			"tan_jiang_fastest": sum(1 for t in times if t["tan_jiang_core"] < min(t["eager_core"], t["lazy_core"])),
			"eager_over_lazy": ratio_stats(t["eager_core"] / t["lazy_core"] for t in times),
			"tan_jiang_over_lazy": ratio_stats(t["tan_jiang_core"] / t["lazy_core"] for t in times),
			"tan_jiang_over_eager": ratio_stats(t["tan_jiang_core"] / t["eager_core"] for t in times),
			"tan_jiang_over_lazy_by_k_at_largest_m": {k: geometric_mean(c["times"]["tan_jiang_core"] / c["times"]["lazy_core"]
				for c in ok if c["k"] == k and c["m"] == largest) for k in sorted({c["k"] for c in ok})},
			"lazy_cone_fraction": {"min": min((c["cone_fraction"] for c in ok), default=None),
				"max": max((c["cone_fraction"] for c in ok), default=None)},
			"max_relative_deviation_from_certified": max((c["max_relative_deviation"] or 0 for c in ok), default=None)}
	return out


def saved_vertex_scaling_fine(rows: list[dict], directory: Path) -> None:
	"""vertex-scaling-fine as paper1-armijo-d9c7ee0-2026-11-05/vertex-scaling-fine-per-run.csv,
	which the figure script reads: one line per run, the first call (cold) in
	ms, the prepared call (region ids, mean of the block) in µs, Gurobi in s."""
	fields = ["name", "k", "m", "shape", "sample", "repeat", "vertices", "largest", "first_ms", "prepared_us", "gurobi_s",
		"gurobi_build_s", "gurobi_optimize_s"]
	table = []
	for row in rows:
		_, k, m, shape, sample = row["name"].split("-")  # cycle-k10-m128-disk-0
		table.append([row["name"], int(k[1:]), int(m[1:]), shape, int(sample), row.get("repeat", 0), row["vertices"],
			row["largest"], number(row["cold"]["seconds"] * 1e3), number(row["ids"]["mean"] * 1e6),
			number(row["gurobi"]["total"]), number(row["gurobi"].get("build")), number(row["gurobi"].get("optimize"))])
	table.sort(key=lambda line: (line[1], line[2], line[3], line[4], line[5]))
	write_csv(directory / "vertex-scaling-fine-per-run.csv", fields, table)


def write_saved(context: Context, summary: dict) -> Path:
	"""The compact files for benchmarks/results-saved/<name>/: summary.json and
	per-instance CSVs, for whichever of the paper's steps ran."""
	out = context.out
	directory = out / "saved"
	directory.mkdir(parents=True, exist_ok=True)
	check = out / "check" / "done.json"
	saved = {"output": out.name, "git": summary["git"], "machine": {key: summary["machine"].get(key)
		for key in ("host", "cpu_model", "cpus", "system")}, "workers": context.workers,
		"pinned_cores": [list(core) for core in context.cores],
		"gurobi_probe": json.loads(check.read_text()).get("gurobi_probe") if check.exists() else None}
	steps = {}
	for step in ("paths-random", "paths-fine", "vertex-scaling-fine", "paths-rational", "paths-targets", "paths-proposals",
			"cycles", "cycles-tolerant", "cycles-large", "cycles-large-tolerant", "cycles-scaled", "paths-scaling"):
		done = out / step / "done.json"
		if done.exists():
			record = json.loads(done.read_text())
			steps[step] = {"seconds": record.get("seconds"), "failures": record.get("failures"),
				"revision": (record.get("git") or {}).get("revision")}
	saved["steps"] = steps
	rows = jsonl(sorted((out / "paths-random").glob("shard-*.jsonl")))
	if rows:
		saved["paths_random"] = saved_paths_random(rows, directory)
	rows = jsonl(sorted((out / "paths-fine").glob("shard-*.jsonl")))
	if rows:
		saved["paths_fine"] = saved_paths_fine(rows, directory)
	rows = jsonl(sorted((out / "vertex-scaling-fine").glob("*.jsonl")))
	if rows:
		saved["vertex_scaling_fine"] = summary.get("vertex_scaling_fine")
		saved_vertex_scaling_fine(rows, directory)
	for key in ("paths_rational", "paths_targets", "paths_proposals", "paths_anchored", "cycles", "cycles_tolerant",
			"cycles_large", "cycles_large_tolerant", "cycles_scaled", "cycles_constructions"):
		if summary.get(key):
			saved[key] = summary[key]
	if summary.get("cycles"):
		import paper1_cycles
		paper1_cycles.write_per_instance(out, directory / "cycles-per-instance.csv")
	if summary.get("cycles_tolerant"):
		import paper1_cycles
		paper1_cycles.write_per_instance(out, directory / "cycles-tolerant-per-instance.csv", "cycles-tolerant")
	if summary.get("cycles_scaled"):
		import paper1_cycles
		paper1_cycles.write_per_instance(out, directory / "cycles-scaled-per-instance.csv", "cycles-scaled")
	if (out / "cycles-factors" / "results").exists():
		import paper1_cycles
		paper1_cycles.write_per_instance(out, directory / "cycles-factors-per-instance.csv", "cycles-factors")
	for step, key in (("cycles-large", "cycles_large"), ("cycles-large-tolerant", "cycles_large_tolerant")):
		if summary.get(key):
			import paper1_cycles
			paper1_cycles.write_per_instance(out, directory / f"{step}-per-instance.csv", step)
	if summary.get("paths_scaling"):
		scaling = summary["paths_scaling"]
		saved["paths_scaling"] = {"instances": scaling["instances"], "slopes": scaling["slopes"],
			"not_optimal": [f"{e['family']}-k{e['k']}-m{e['m']}" for e in scaling["table"] if not e["optimal"]],
			"construction_failures": {f"{e['family']}-k{e['k']}-m{e['m']}": e["failures"] for e in scaling["table"] if e["failures"]},
			"construction_max_relative_deviation": max((e["construction_max_relative_deviation"] or 0 for e in scaling["table"]),
				default=None)}
		saved_paths_scaling(scaling["table"], directory)
	for key in ("components", "components_large", "components_noclosed", "arithmetic", "bound_grid", "cycles_constructions", "scaling",
			"scaling_limit", "environment"):
		if summary.get(key):
			saved[key] = summary[key]
	import shutil
	for name in ("components-per-instance.csv", "components-large-per-instance.csv", "components-noclosed-per-instance.csv",
			"bound-grid-per-instance.csv", "cycles-constructions-per-instance.csv", "arithmetic-per-instance.csv", "scaling-per-instance.csv",
			"scaling-counters-per-instance.csv", "scaling-limit-per-instance.csv", "scaling-limit-counters-per-instance.csv"):
		if (out / name).exists():
			shutil.copy2(out / name, directory / name)
	(directory / "summary.json").write_text(json.dumps(saved, indent=1, default=str) + "\n")
	return directory


def write_summary(context: Context) -> dict:
	summary = summarize(context)
	import paper1_cycles
	paper1_cycles.write_section4(context, summary)
	saved = write_saved(context, summary)
	(context.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
	lines = [f"# Paper 1 experiments: {context.out.name}", "",
		f"Machine: {summary['machine'].get('cpu_model')} ({summary['machine'].get('host')}); "
		f"commit {(summary['git'].get('revision') or '?')[:10]}{' (dirty)' if summary['git'].get('dirty') else ''}.", ""]
	for key, value in summary.items():
		if key in ("output", "machine", "git", "smoke"):
			continue
		lines += [f"## {key}", "", "```json", json.dumps(value, indent=1, default=str), "```", ""]
	(context.out / "summary.md").write_text("\n".join(lines))
	# Everything but the inputs and logs, to bring back to the Mac.
	archive = context.out.parent / f"{context.out.name}.tar.gz"
	with tarfile.open(archive, "w:gz") as tar:
		for path in sorted(context.out.rglob("*")):
			if path.is_file() and "inputs" not in path.parts and not path.name.endswith((".log", ".done")):
				tar.add(path, arcname=str(path.relative_to(context.out.parent)))
	return {"archive": str(archive), "saved": str(saved)}


# --------------------------------------------------------------------------- driver

STEPS: list[tuple[str, Callable[[Context], dict]]] = [
	("build", step_build),
	("check", step_check),
	("paths-random", step_paths_random),
	("bnb-cycle", step_bnb_cycle),
	("capture-cycle", lambda context: capture_step(context, "capture-cycle", cycle=True)),
	("replay-cycle", lambda context: replay_step(context, "replay-cycle", "capture-cycle", "tpp-convex-vertex-scaling")),
	("capture-path", lambda context: capture_step(context, "capture-path", cycle=False)),
	("replay-path", lambda context: replay_step(context, "replay-path", "capture-path", "tpp-convex-path-benchmark")),
	("vertex-scaling", step_vertex_scaling),
	("anchor-probes", step_anchor_probes),
	("no-polish", step_no_polish),
	("paths-fine", step_paths_fine),
	("vertex-scaling-fine", lambda context: step_vertex_scaling(context, "vertex-scaling-fine", fine=True)),
	("paths-rational", step_paths_rational),
	("paths-targets", step_paths_targets),
	("paths-proposals", step_paths_proposals),
	("paths-anchored", step_paths_anchored),
	("cycles", step_cycles),
	("cycles-tolerant", step_cycles_tolerant),
	("cycles-large", step_cycles_large),
	("cycles-large-tolerant", lambda context: step_cycles_large(context, tolerant=True)),
	("components", lambda context: __import__("paper1_cycles").step_components(context)),
	("components-large", lambda context: __import__("paper1_cycles").step_components_large(context)),
	("arithmetic", lambda context: __import__("paper1_cycles").step_arithmetic(context)),
	("scaling", lambda context: __import__("paper1_cycles").step_scaling(context)),
	("scaling-limit", lambda context: __import__("paper1_cycles").step_scaling_limit(context)),
	("components-noclosed", lambda context: __import__("paper1_cycles").step_components_noclosed(context)),
	("bound-grid", lambda context: __import__("paper1_cycles").step_bound_grid(context)),
	("cycles-scaled", lambda context: __import__("paper1_cycles").step_cycles_scaled(context)),
	("cycles-constructions", lambda context: __import__("paper1_cycles").step_cycles_constructions(context)),
	("cycles-factors", lambda context: __import__("paper1_cycles").step_cycles_factors(context)),
	("paths-scaling", step_paths_scaling),
	("summary", write_summary),
]


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(prog="tpp.py paper1-experiments", description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--smoke", action="store_true", help="small sizes, a few minutes (separate output directory)")
	parser.add_argument("--plan", action="store_true", help="print the steps, sizes and output directory, and stop")
	parser.add_argument("--only", action="append", choices=[name for name, _ in STEPS], help="run only this step (repeatable)")
	parser.add_argument("--redo", action="append", choices=[name for name, _ in STEPS], default=[],
		help="run this step again even if it is done (repeatable)")
	parser.add_argument("--workers", type=int, help="parallel processes (default: one per physical core)")
	parser.add_argument("--output", help="output directory (default: workspace/experiments/paper1/<host>-<commit>)")
	parser.add_argument("--foreground", action="store_true", help="run here instead of starting a detached job")
	parser.add_argument("--archive", help="the 558-case archive (default: the copy in third_party/tspn-socg, else the upstream checkout of fekete-setup)")
	parser.add_argument("--profile", choices=sorted(PROFILES), help="a fixed set of steps (ctpp: what the submitted paper reports)")
	parser.add_argument("--seconds", type=float, default=600.0, help="cycles: cap on each of our calls (default 600)")
	parser.add_argument("--limit", type=int, help="cycles: only the first N corpus cases in name order")
	args = parser.parse_args(argv)
	if args.profile and args.only:
		parser.error("--profile and --only are exclusive")
	if args.profile:
		args.only = PROFILES[args.profile]
	return args


def main(argv: Sequence[str] | None = None) -> int:
	args = parse(argv)
	needs = [name for name, _ in STEPS if (not args.only or name in args.only) and name not in GUROBI_FREE_STEPS]
	if needs and native_build.gurobi_home() is None:
		raise SystemExit(f"Gurobi was not found (set GUROBI_HOME), and these steps need it: {', '.join(needs)}. "
			"Without Gurobi, run the steps of our method alone: "
			"--only build --only check --only components --only components-large --only arithmetic "
			"--only cycles-constructions --only summary.")
	if not args.foreground and not args.plan:
		import jobs
		return jobs.main(["start", "--name", "paper1-experiments", "--", "paper1-experiments", "--foreground",
			*(argv if argv is not None else sys.argv[1:])])
	context = Context(args)
	steps = [(name, function) for name, function in STEPS if not args.only or name in args.only]
	context.steps = [name for name, _ in steps]
	context.gurobi = native_build.gurobi_home() is not None
	if args.plan:
		print(f"output: {context.out}\nworkers: {context.workers} (cores: {len(context.cores) or 'no pinning'})")
		print(f"Gurobi: {native_build.gurobi_home() or 'not found'}")
		print("steps, with their time in the run of the paper (revision a41ca11, 8 workers on an Intel Core i9-12900K):")
		total = 0.0
		for name, _ in steps:
			seconds = PAPER_STEP_SECONDS.get(name)
			total += seconds or 0.0
			done = " (done)" if (context.out / name / "done.json").exists() else ""
			print(f"  {name:<24}{format_minutes(seconds) if seconds is not None and not args.smoke else '':>10}{done}")
		if not args.smoke and total:
			print(f"  {'total':<24}{format_minutes(total):>10}")
		return 0
	context.out.mkdir(parents=True, exist_ok=True)
	(context.out / "plan.json").write_text(json.dumps({"argv": list(argv or sys.argv[1:]), "git": workspace.git_state(),
		"machine": workspace.machine_state(), "workers": context.workers, "smoke": args.smoke,
		"steps": [name for name, _ in steps]}, indent=2) + "\n")
	context.log(f"paper1-experiments: {context.out} ({context.workers} workers)")
	began = time.monotonic()
	for name, function in steps:
		done = context.out / name / "done.json"
		if done.exists() and name not in args.redo and name != "summary":
			context.log(f"{name}: done before, skipped")
			if name == "build":
				load_tools(context)
			if name == "check":
				license_file = json.loads(done.read_text()).get("license_file")
				if license_file:
					os.environ["GRB_LICENSE_FILE"] = license_file
			continue
		if name in args.redo and name not in ("build", "summary"):
			import shutil
			shutil.rmtree(context.out / name, ignore_errors=True)  # its per-case results too
		if name != "build" and not context.tools:
			load_tools(context)
		context.log(f"{name}: started")
		started = time.monotonic()
		result = function(context)
		result["seconds"] = round(time.monotonic() - started, 1)
		context.step_dir(name)
		done.write_text(json.dumps(result, indent=2, default=str) + "\n")
		context.log(f"{name}: done in {result['seconds']:.0f} s")
	context.log(f"all steps done in {(time.monotonic() - began) / 3600:.2f} h; summary: {context.out / 'summary.md'}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
