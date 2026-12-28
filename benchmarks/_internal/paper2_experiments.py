"""Paper 2 (branch and bound for the TSPN with polygonal neighbourhoods): every experiment in one resumable command.

    python3 benchmarks/tpp.py paper2-experiments --profile tspn            # a detached job
    python3 benchmarks/tpp.py paper2-experiments --profile tspn --plan     # steps, run counts, time estimates
    python3 benchmarks/tpp.py paper2-experiments --profile tspn --smoke    # tiny subsets, seconds-long limits
    python3 benchmarks/tpp.py paper2-experiments --foreground --only world

Steps of --profile tspn, in order (each writes STEP/done.json and is skipped when
run again; a step stopped midway resumes run by run):

  build          tpp-unordered and its tests (as fekete_reference's configuration C),
                 the Gurobi replay tool, and Fekete et al.'s unmodified solver
                 (tpp.py fekete-setup, kept when already built)
  check          CPU, cores, memory, compiler, GMP, Boost, Gurobi versions, the
                 revision and its tag, and a Gurobi solve by Fekete's solver
  fekete-ours    the 558 simplified instances, ours in configuration C (one thread,
                 U <= 1.001 L, strict certificate), 3 x 300 s; the instances left
                 open, 1 x 900 s; still open, one run of up to 24 h without a cap
                 on oracle calls
  fekete-theirs  Fekete et al.: A (CHR root, one thread per logical CPU of the
                 performance cores, one run at a time, alone on the machine) and
                 B (CHR root, one thread, one run per performance core), 3 x 300 s,
                 then 900 s on the open ones; every tour validated against the regions
  fekete-holes   the 52 instances of the unsimplified archive (instances_socg.zip)
                 whose regions have holes, annotated by Fekete's own code: ours with
                 holes filled (the default) and kept (--no-hole-removal), and B,
                 3 x 300 s
  paula          the 235 npol-le-100 instances of Birgin and Ertel's collection
                 (local, not redistributable): ours with absolute gap 0 and
                 U <= (1 + 1e-6) L, 3 x 300 s; Fekete B with eps 1e-3, 1 x 300 s, on
                 the instances whose regions are all polygons (its unmodified code
                 reads only polygons; points and segments are recorded as
                 unsupported)
  paula-long     the instances ours left open in paula, through paula-campaign:
                 10 ILS seeds x 1200 s, then B&B for up to 24 h from the best tour
                 (checkpoints, frontier budget and memory guard)
  sao-paulo      96sp4966.dat translated by integers (314000, 7345000): ILS (one
                 thread, 1200 s), then B&B from its tour with 8 subtree threads on
                 the performance cores, alone, up to 24 h, U <= (1 + 1e-6) L
  smoothed       the six smoothed instances (tpp.py smoothed-instances: hull and
                 m = 256, 2048, 16384, 65536): ours 3 x 300 s, Fekete B and A
                 1 x 300 s plus 900 s on the open ones (failures recorded)
  world          Natural Earth 1:50m countries with continents, subregions and
                 unions (tpp.py world-countries): ours, one thread, 1800 s (3600 s
                 for the whole map), and with holes kept on the instances with holes
  scaling        201pr1002, 200E1k.0 and 200i2000-606 (npol-gt-100), five random
                 orders (seeds 1-5), the first i regions for i in SCALING_SIZES,
                 configuration C, 300 s; an order stops after two consecutive i
                 that do not certify
  ablation       60 of the 558 instances (seed 20261022 among those whose C run made
                 at least 1000 oracle calls, as ablation-mac-2026-10-21): C and C
                 without each component, 3 x 40 s
  oracle-gurobi  oracle calls captured from C's B&B on 40 instances (seed 20261021,
                 as oracle-gurobi-corpus-mac-2026-10-21), at most 400 per instance,
                 replayed against Gurobi's SOCP of the same cycle
  gomes          (profile gomes only) the 45 instances of Gomes, Marques, de Magalhães
                 and dos Santos (SBPO 2026; gomes_instances.py): paths with fixed ends
                 through 15 to 2000 polygons. Ours, one thread: the ILS with their time
                 limits (10 to 360 s), 10 seeds, against the average costs they publish,
                 and the B&B with U <= (1 + 1e-6) L up to 60 polygons (3 x 300 s; 60:
                 one run of up to 12 h)
  summary        summary.json, CSVs per step, saved/paper2-<host>-<rev>-<date>/ (the
                 compact files and a README section for benchmarks/results-saved)
                 and a tarball of the outputs without inputs, logs and checkpoints

Every step but fekete-theirs's A and sao-paulo runs one single-threaded process per
performance core, pinned on Linux (cpu_affinity.py); those two run alone. A profile
refuses a working tree with uncommitted changes (except with --smoke), so that every
number comes from one recorded revision.

Output: benchmarks/workspace/experiments/paper2/<host>-<commit>[-smoke]/.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import platform
import queue
import random
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fekete_reference  # noqa: E402
import native_build  # noqa: E402
import paper1_experiments as paper1  # noqa: E402
import workspace  # noqa: E402

ROOT = workspace.ROOT
PAULA = ROOT / "third_party/paula-tspn"
PAULA_SMALL = PAULA / "tspn-instances/tspn-instances/npol-le-100"
PAULA_LARGE = PAULA / "tspn-instances/tspn-instances/npol-gt-100"
SAO_PAULO = PAULA / "sao-paulo/96sp4966.dat"
SAO_PAULO_OFFSET = (314000, 7345000)  # integers: the translation is exact in binary64
NATURAL_EARTH = "natural-earth-5.1.1/ne_50m_admin_0_countries.zip"
REPLAY_TOOL = "tpp-convex-vertex-scaling"

REPETITIONS = 3
SECONDS = 300
EXTEND_SECONDS = 900
LONG_SECONDS = 86400  # the "no time limit" runs stop at 24 h
VALIDATION_TOLERANCE = 1e-7
PAULA_EPS = 1e-6
PAULA_SEEDS, PAULA_ILS_SECONDS = 10, 1200
SAO_PAULO_THREADS, SAO_PAULO_FRONTIER_MIB = 8, 512
WORLD_SECONDS, WORLD_WHOLE_SECONDS = 1800, 3600
SCALING_INSTANCES = {"201pr1002": "gtsplib/201pr1002.dat", "200E1k.0": "gtsplib/200E1k.0.dat",
	"200i2000-606": "momlib/200i2000-606.dat"}
SCALING_SEEDS = (1, 2, 3, 4, 5)
SCALING_SIZES = (5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100, 120)
SCALING_STOP = 2  # consecutive sizes that do not certify
ABLATION_SEED, ABLATION_CASES, ABLATION_SECONDS, ABLATION_MIN_CALLS = 20261022, 60, 40, 1000
CAPTURE_SEED, CAPTURE_CASES, CAPTURE_SECONDS = 20261021, 40, 120
# Step gomes: ILS seeds per instance (they report the average of 10 runs), and the B&B on up to
# GOMES_BNB_SIZE polygons, of which those of that size run long (one run instead of three).
GOMES_SEEDS, GOMES_BNB_SIZE, GOMES_BNB_SECONDS, GOMES_BNB_LONG_SECONDS = 10, 60, 300, 43200
GOMES_FRONTIER_MIB = 2048
GOMES_ARGUMENTS = ("--absolute-gap", "0", "--relative-gap", "1e-6")


def _without(arguments: Sequence[str], optimization: str) -> list[str]:
	out, items = [], list(arguments)
	index = 0
	while index < len(items):
		if items[index] == "--cycle-optimization" and items[index + 1] == optimization:
			index += 2
			continue
		out.append(items[index])
		index += 1
	return out


# Configuration C and C without one component at a time (ablation).
ABLATION_VARIANTS = {
	"C": list(fekete_reference.OUR_ARGUMENTS),
	"no-cycle-float": [*fekete_reference.OUR_ARGUMENTS, "--no-cycle-float"],
	"no-binary-insertion": [*fekete_reference.OUR_ARGUMENTS, "--no-cycle-binary-insertion"],
	"no-polish": [*fekete_reference.OUR_ARGUMENTS, "--no-cycle-polish"],
	"no-cache": _without(fekete_reference.OUR_ARGUMENTS, "cache"),
	"no-root": _without(fekete_reference.OUR_ARGUMENTS, "root"),
}

STEP_NAMES = ["build", "check", "fekete-ours", "fekete-theirs", "fekete-holes", "paula", "paula-long", "sao-paulo",
	"smoothed", "world", "scaling", "ablation", "oracle-gurobi", "gomes", "summary"]
PROFILES = {"tspn": [name for name in STEP_NAMES if name != "gomes"], "gomes": ["build", "gomes", "summary"]}
# Steps whose later phases need an earlier step's results.
REQUIRES = {"paula-long": "paula", "ablation": "fekete-ours", "oracle-gurobi": "fekete-ours"}


# --------------------------------------------------------------------------- context

class Context:
	def __init__(self, args: argparse.Namespace):
		self.args = args
		self.smoke = args.smoke
		git = workspace.git_state()
		self.git = git
		commit = (git.get("revision") or "unknown")[:7] + ("-dirty" if git.get("dirty") else "")
		self.host = platform.node().split(".")[0]
		# The build of profile gomes has only our solver, so it has its own directory.
		label = f"{self.host}-{commit}" + ("-gomes" if getattr(args, "profile", None) == "gomes" else "") + (
			"-smoke" if self.smoke else "")
		self.out = Path(args.output).resolve() if args.output else workspace.experiments_dir() / "paper2" / label
		self.cores = performance_cores()
		self.workers = args.workers or (len(self.cores) if self.cores else
			fekete_reference.default_workers(fekete_reference.CONFIGURATIONS["C"]))
		self.tools: dict[str, Path] = {}
		self.stop = threading.Event()
		self.setup_ours: dict = {}
		self.setup_fekete: dict = {}
		self._memory = None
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

	def limit(self, full: float, smoke: float) -> float:
		return smoke if self.smoke else full

	def memory_guard(self, workers: int | None = None) -> int:
		"""Resident size above which one of our runs is stopped: 80% of the memory
		shared by the concurrent runs, at least 4 GiB."""
		if self._memory is None:
			self._memory = workspace.machine_state().get("memory_bytes") or 16 * 2**30
		return max(4 * 2**30, int(0.8 * self._memory / (workers or self.workers)))

	def cases(self) -> dict:
		"""The 558 corpus cases (converted), for paper1_experiments.bnb_tasks."""
		if self._cases is None:
			from convert_instances import convert_json_case
			cases = {}
			with zipfile.ZipFile(paper1.corpus_archive()) as file:
				for member in sorted(file.namelist()):
					if member.endswith(".json"):
						cases[Path(member).stem] = convert_json_case(member, file.read(member))
			self._cases = cases
		return self._cases


def performance_cores() -> list[tuple[int, ...]]:
	"""Logical CPUs of each performance core (Linux), empty where pinning is unavailable."""
	if not hasattr(os, "sched_setaffinity"):
		return []
	try:
		from cpu_affinity import detect_cores
		cores = detect_cores()
	except Exception:
		return []
	return [core.cpus for core in cores if core.performance] or [core.cpus for core in cores]


@contextlib.contextmanager
def archive_override(path: Path | None):
	"""fekete_reference reads Fekete's instances from this archive (None: the paper's)."""
	previous = fekete_reference.ARCHIVE_OVERRIDE
	fekete_reference.ARCHIVE_OVERRIDE = path
	try:
		yield
	finally:
		fekete_reference.ARCHIVE_OVERRIDE = previous


def write_json(path: Path, data) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	temporary = path.with_name(path.name + ".tmp")
	temporary.write_text(json.dumps(data, indent=1, default=str, allow_nan=True) + "\n")
	temporary.replace(path)


def read_json(path: Path):
	try:
		return json.loads(path.read_text())
	except (OSError, json.JSONDecodeError):
		return None


def finite(value) -> bool:
	return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def gap_closed(lower, upper, eps: float) -> bool:
	return finite(lower) and finite(upper) and 0 <= lower <= upper <= (1 + eps) * lower


# --------------------------------------------------------------------------- our runs

# Result fields kept in our rows (the rest of the solver's JSON is diagnostics).
KEEP = ("termination", "exact", "lower_bound", "upper_bound", "seconds", "nodes", "calls", "oracle_interval_bound_calls",
	"oracle_float_calls", "oracle_rational_calls", "cycle_polish_calls", "region_holes", "region_holes_filled",
	"general_regions", "peak_frontier_bytes", "frontier_discarded_nodes", "frontier_completions", "subtree_threads",
	"checkpoint_resumed", "primal_ils_iterations", "first_incumbent_seconds", "process_peak_rss_bytes", "path")


def solve(context: Context, spec: dict, cpus: tuple[int, ...] | None) -> dict | None:
	"""One run of tpp-unordered, its tour validated independently; the row goes to
	spec["output"] (written once the run ends, so a stopped run is repeated).

	spec: polygons, arguments, seconds, eps, output, fields (copied into the row),
	and optionally initial_path, threads (CPUs to pin to: all of `cpus`), memory, keep
	(more result fields) and endpoints (start, target: a path instead of a closed tour)."""
	from unordered_runner import SolverKilled, run_unordered_solver
	from unordered_validation import validate_cycle
	output = Path(spec["output"])
	start, target = spec.get("endpoints") or ((0.0, 0.0), (0.0, 0.0))
	if output.exists():
		return read_json(output)
	if context.stop.is_set():
		return None
	polygons, seconds = spec["polygons"], spec["seconds"]
	memory_hits: list[int] = []

	def started(pid: int) -> None:
		if cpus and hasattr(os, "sched_setaffinity"):
			with contextlib.suppress(OSError):
				os.sched_setaffinity(pid, set(cpus))

	began = time.monotonic()
	try:
		result = run_unordered_solver(context.tools["tpp-unordered"], start, target, polygons, -1, seconds,
			spec["arguments"], initial_path=spec.get("initial_path"),
			process_timeout=seconds + max(120.0, 0.05 * seconds), on_start=started,
			max_memory_bytes=spec.get("memory") or context.memory_guard(), on_memory_limit=memory_hits.append)
	except SolverKilled as error:
		result = {"termination": "killed", "error": str(error)[:500]}
	except subprocess.TimeoutExpired:
		result = {"termination": "killed", "error": "process timeout"}
	except Exception as error:  # noqa: BLE001
		result = {"termination": "error", "error": f"{type(error).__name__}: {error}"[:500]}
	if context.stop.is_set() and not memory_hits:
		return None  # stopped by the user: repeated on resume
	row = {**spec.get("fields", {}), "seconds_limit": seconds, "regions": len(polygons),
		**{key: result[key] for key in (*KEEP, *spec.get("keep", ())) if key in result}}
	if "error" in result:
		row["error"] = result["error"]
	if "convex_oracle_seconds" in (result.get("profile") or {}):
		row["oracle_seconds"] = result["profile"]["convex_oracle_seconds"]
	row["process_seconds"] = round(time.monotonic() - began, 3)
	if cpus:
		row["cpus"] = list(cpus)
	if memory_hits:
		row["memory_guard_bytes"] = memory_hits[0]
	path = row.get("path") or []
	if len(path) < 2:
		validation = {"valid": False, "status": "no tour"}
	elif spec.get("endpoints"):
		import gomes_instances
		validation = gomes_instances.validate(start, target, polygons, path, VALIDATION_TOLERANCE)
	else:
		validation = validate_cycle(polygons, path, VALIDATION_TOLERANCE)
	row["validation"] = {key: validation.get(key) for key in ("valid", "status", "recomputed_length",
		"max_polygon_distance") if key in validation}
	row["valid"] = bool(validation.get("valid"))
	row["gap_closed"] = gap_closed(row.get("lower_bound"), row.get("upper_bound"), spec["eps"])
	row["certified"] = row["gap_closed"] and row["valid"]
	write_json(output, row)
	return row


def run_jobs(context: Context, jobs: Sequence[Callable[[tuple | None], object]], label: str,
		workers: int | None = None) -> None:
	"""Run callables, each given the CPUs of one performance core (None without
	pinning), `workers` at a time. Ctrl+C stops the running solvers (their runs
	are not recorded) and re-raises."""
	if not jobs:
		return
	workers = min(workers or context.workers, len(jobs))
	cores: queue.Queue = queue.Queue()
	for index in range(workers):
		cores.put(context.cores[index % len(context.cores)] if context.cores else None)
	started, finished = time.monotonic(), [0]

	def run(job):
		cpus = cores.get()
		try:
			return job(cpus)
		finally:
			cores.put(cpus)

	pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
	futures = [pool.submit(run, job) for job in jobs]
	try:
		for future in concurrent.futures.as_completed(futures):
			future.result()
			finished[0] += 1
			if finished[0] % max(1, len(jobs) // 20) == 0 or finished[0] == len(jobs):
				context.log(f"  {label}: {finished[0]}/{len(jobs)} in {time.monotonic() - started:.0f} s")
	except KeyboardInterrupt:
		from unordered_runner import interrupt_running_solvers
		context.stop.set()
		interrupt_running_solvers()
		pool.shutdown(wait=True, cancel_futures=True)
		raise
	pool.shutdown(wait=True)


def solve_all(context: Context, specs: Sequence[dict], label: str) -> list[dict]:
	"""Run every spec not yet recorded and return all their rows."""
	pending = [spec for spec in specs if not Path(spec["output"]).exists()]
	if pending:
		context.log(f"  {label}: {len(pending)} of {len(specs)} runs pending, {min(context.workers, len(pending))} at a time")
	run_jobs(context, [(lambda cpus, spec=spec: solve(context, spec, cpus)) for spec in pending], label)
	return [row for row in (read_json(Path(spec["output"])) for spec in specs) if row]


# --------------------------------------------------------------------------- the reference runner

def reference_phase(context: Context, directory: Path, configuration, seconds: float, tasks: list,
		sizes: dict, polygons: dict, setup: dict, workers: int, memory: int | None = None) -> dict:
	"""fekete_reference's runner (the protocol of fekete-paper and ours-single-thread)
	on these tasks, in this directory; resumes from runs.jsonl."""
	directory.mkdir(parents=True, exist_ok=True)
	plan_path = directory / "plan.json"
	fingerprint = setup.get("fingerprint")
	earlier = read_json(plan_path)
	if earlier and earlier.get("setup_fingerprint") != fingerprint:
		raise SystemExit(f"The solver build changed since {directory} started; move that directory away to rerun it.")
	ours = configuration.solver == "ours"
	if earlier is None:
		archive = fekete_reference.instance_archive()
		write_json(plan_path, {"configuration": configuration.key, "roots": list(configuration.roots),
			"threads": configuration.threads, "time_limit": seconds, "eps": configuration.eps,
			"arguments": fekete_reference.our_arguments(configuration) if ours else None,
			"stopping_rule": configuration.stopping_rule if ours else "fekete", "workers": workers,
			"tasks": len(tasks), "instances": len({task.instance for task in tasks}), "setup_fingerprint": fingerprint,
			"instance_archive": None if ours else str(archive), "instance_archive_sha256": None if ours or not
			archive.is_file() else hashlib.sha256(archive.read_bytes()).hexdigest(),
			"validation_tolerance": fekete_reference.VALIDATION_TOLERANCE, "memory_guard_bytes": memory})
	rows = fekete_reference.read_rows(directory / "runs.jsonl")
	done = fekete_reference.completed_keys(rows)
	pending = [task for task in tasks if task.key not in done]
	if pending:
		context.log(f"  {directory.relative_to(context.out)}: {len(pending)} of {len(tasks)} runs pending, "
			f"{workers} at a time, {configuration.threads} thread(s) each, {seconds:g} s")
		runner = fekete_reference.Runner(configuration, int(seconds), workers, directory, sizes, setup.get("license_file"),
			len(tasks), len(tasks) - len(pending), polygons=polygons,
			binary=Path(setup["binary"]) if ours else None, max_memory_bytes=memory)
		fekete_reference.work(runner, pending)
	if tasks:
		fekete_reference.write_summary(configuration, int(seconds), directory, tasks, setup)
	summary = fekete_reference.summarize(configuration, fekete_reference.read_rows(directory / "runs.jsonl"), tasks)
	return {**summary, "seconds_limit": seconds, "instances": len({task.instance for task in tasks})}


def escalate(context: Context, directory: Path, configuration, instances: Sequence[str],
		phases: Sequence[tuple[str, float, int]], sizes: dict, polygons: dict, setup: dict, workers: int,
		memory: int | None = None) -> dict:
	"""Phases (label, seconds, repetitions): the first on every instance, each later
	one on what the previous left open in some repetition."""
	results = {}
	previous = None
	for label, seconds, repetitions in phases:
		if previous is None:
			tasks = fekete_reference.plan_tasks(list(instances), configuration.roots, repetitions)
		else:
			tasks = fekete_reference.unsolved_tasks(previous, repetitions)
		phase_dir = directory / label
		results[label] = reference_phase(context, phase_dir, configuration, seconds, tasks, sizes, polygons, setup,
			workers, memory)
		previous = phase_dir
	return results


def configuration(name: str, **changes):
	"""C (ours), A and B (Fekete, the CHR root alone) of fekete_reference."""
	base = fekete_reference.CONFIGURATIONS[name]
	if name == "A":
		changes.setdefault("threads", len(fekete_reference.performance_cpus()) or 1)
	if name == "B":
		changes.setdefault("roots", ("OrderRoot",))
	return replace(base, **changes)


def corpus() -> tuple[Path, dict, dict]:
	archive = paper1.corpus_archive()
	if not archive.is_file():
		raise SystemExit(f"The 558-instance archive is missing ({archive}); run tpp.py fekete-setup or "
			"git submodule update --init third_party/tspn-socg.")
	return archive, fekete_reference.load_instances(archive), fekete_reference.load_polygons(archive)


def annotated_archive(context: Context, items: Sequence[dict], target: Path) -> dict:
	"""An archive in Fekete's format ({name}.json with WKT polygons, meta and his
	add_order_annotations), written by his code (smoothed_instances_child.py), as his
	CHR root needs the annotations. An instance his code cannot annotate is left out
	and listed. items: name, polygons (WKT), meta."""
	manifest_path = target.with_suffix(".json")
	if target.exists() and manifest_path.exists():
		return read_json(manifest_path)
	import smoothed_instances
	python = fekete_reference.VENV / "bin/python"
	if not python.is_file():
		raise SystemExit("Fekete's solver is not set up; run the build step (tpp.py fekete-setup).")
	failures = {}
	with tempfile.TemporaryDirectory(prefix="paper2-annotate-") as scratch:
		scratch = Path(scratch)

		def annotate(batch: Sequence[dict], output: Path) -> subprocess.CompletedProcess:
			lines = scratch / "instances.jsonl"
			lines.write_text("".join(json.dumps({"name": item["name"], "polygons": item["polygons"],
				"meta": item.get("meta", {})}) + "\n" for item in batch))
			return subprocess.run([str(python), str(smoothed_instances.CHILD), str(lines), str(output)],
				env=fekete_reference.child_environment(None), cwd=scratch, capture_output=True, text=True, check=False)

		temporary = target.with_name(target.name + ".tmp")
		if annotate(items, temporary).returncode:
			# One instance at a time, to keep every one the code accepts.
			with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as out:
				for item in items:
					single = scratch / "one.zip"
					single.unlink(missing_ok=True)
					done = annotate([item], single)
					if done.returncode:
						failures[item["name"]] = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["failed"]
						continue
					with zipfile.ZipFile(single) as one:
						for member in one.namelist():
							out.writestr(member, one.read(member))
		temporary.replace(target)
	manifest = {"instances": len(items) - len(failures), "failures": failures,
		"sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "annotated_by": "tspn_bnb2.order_annotation"}
	write_json(manifest_path, manifest)
	return manifest


def wkt(polygon: Sequence[Sequence[float]]) -> str:
	ring = [*polygon, polygon[0]]
	return "POLYGON((" + ", ".join(f"{x!r} {y!r}" for x, y in ring) + "))"


# --------------------------------------------------------------------------- steps

def step_build(context: Context) -> dict:
	"""Our solver (built and tested once per build), the replay tool and Fekete's solver."""
	ours = fekete_reference.prepare_ours()
	ours["fingerprint"] = ours["binary_sha256"]
	built = {"tpp-unordered": ours["binary"]}
	if getattr(context.args, "profile", None) == "gomes":  # it runs only our solver
		return {"tools": built, "ours": ours, "fekete": {}}
	if native_build.gurobi_home() is not None:
		built[REPLAY_TOOL] = str(native_build.ensure_tool(REPLAY_TOOL, gurobi=True))
	# An existing setup is kept as it is (its record names its build); otherwise build it.
	fekete = fekete_reference.read_setup() or fekete_reference.prepare(force_check=False)
	fekete["fingerprint"] = fekete.get("fingerprint") or fekete.get("binding_sha256")
	return {"tools": built, "ours": ours, "fekete": fekete}


def load_build(context: Context) -> None:
	record = read_json(context.out / "build" / "done.json") or {}
	if not record:
		raise SystemExit(f"The build step has not run in {context.out}; run it first (--only build).")
	context.setup_ours, context.setup_fekete = record["ours"], record["fekete"]
	context.tools = {name: Path(path) for name, path in record["tools"].items()}
	if context.setup_fekete.get("license_file"):
		os.environ["GRB_LICENSE_FILE"] = context.setup_fekete["license_file"]


def git_tag() -> str | None:
	result = subprocess.run(["git", "-C", str(ROOT), "describe", "--tags", "--exact-match"], capture_output=True,
		text=True, check=False)
	return result.stdout.strip() or None


def step_check(context: Context) -> dict:
	"""What the paper states about the machine and the builds, and a Gurobi solve by Fekete's solver."""
	import paper1_cycles
	machine = workspace.machine_state()
	environment = paper1_cycles.build_environment(gurobi=False)
	environment["gurobi_version_replay"] = paper1_cycles.gurobi_version(native_build.gurobi_home())
	packages = context.setup_fekete.get("conan_packages", {})
	ok, message = fekete_reference.check_gurobi(context.setup_fekete.get("license_file"))
	if not ok:
		raise SystemExit("Fekete's solver could not solve its warm-up instance with Gurobi:\n" + message.strip())
	return {"machine": {key: machine.get(key) for key in ("host", "cpu_model", "cpus", "memory_bytes", "system")},
		"performance_cores": [list(core) for core in context.cores], "workers": context.workers,
		"fekete_a_threads": len(fekete_reference.performance_cpus()),
		"environment": environment, "arithmetic": context.setup_ours.get("arithmetic"),
		"fekete": {"commit": fekete_reference.UPSTREAM_COMMIT, "compiler": context.setup_fekete.get("compiler"),
			"python": context.setup_fekete.get("python"), "gurobi": packages.get("gurobi"), "boost": packages.get("boost"),
			"cgal": packages.get("cgal")},
		"git": workspace.git_state(), "tag": git_tag(), "binary_sha256": context.setup_ours.get("binary_sha256")}


def corpus_selection(context: Context, sizes: dict) -> list[str]:
	if not context.smoke:
		return list(sizes)
	# The five smallest and the largest, which stays open for the later phases.
	return sorted(fekete_reference.smoke_instances(sizes)[:5] + [max(sizes, key=lambda name: (sizes[name], name))])


def step_fekete_ours(context: Context) -> dict:
	archive, sizes, polygons = corpus()
	instances = corpus_selection(context, sizes)
	phases = [("r300", context.limit(SECONDS, 1), context.limit(REPETITIONS, 1)),
		("r900", context.limit(EXTEND_SECONDS, 2), 1), ("long", context.limit(LONG_SECONDS, 4), 1)]
	with archive_override(None):
		results = escalate(context, context.step_dir("fekete-ours"), configuration("C"), instances, phases, sizes,
			polygons, context.setup_ours, context.workers)
	return {"instances": len(instances), "archive": str(archive), "phases": results}


def step_fekete_theirs(context: Context) -> dict:
	archive, sizes, polygons = corpus()
	# Smoke: two small instances and the largest, which stays open for the 900 s phase.
	instances = corpus_selection(context, sizes)[-3:] if context.smoke else list(sizes)
	phases = [("r300", context.limit(SECONDS, 2), context.limit(REPETITIONS, 1)), ("r900", context.limit(EXTEND_SECONDS, 4), 1)]
	directory = context.step_dir("fekete-theirs")
	with archive_override(None):
		# A first: one run at a time with every CPU of the performance cores.
		a = escalate(context, directory / "A", configuration("A"), instances, phases, sizes, polygons,
			context.setup_fekete, 1)
		b = escalate(context, directory / "B", configuration("B"), instances, phases, sizes, polygons,
			context.setup_fekete, context.workers)
	return {"instances": len(instances), "threads_a": configuration("A").threads, "A": a, "B": b}


def holes_instances(archive: Path) -> list[dict]:
	"""The instances of the unsimplified archive with a hole in some region, as WKT."""
	from convert_instances import convert_json_case
	from regions import components
	items = []
	with zipfile.ZipFile(archive) as file:
		for member in sorted(file.namelist()):
			if not member.endswith(".json"):
				continue
			payload = file.read(member)
			case = convert_json_case(member, payload)
			holes = sum(len(holes) for region in case.polygons for _, holes in components(region))
			if holes:
				data = json.loads(payload)
				items.append({"name": Path(member).stem, "polygons": data["polygons"], "meta": data.get("meta", {}),
					"holes": holes, "regions": len(case.polygons)})
	return items


def step_fekete_holes(context: Context) -> dict:
	source = fekete_reference.SOURCE / "instances/instances_socg.zip"
	if not source.is_file():
		raise SystemExit(f"{source} is missing; run tpp.py fekete-setup.")
	items = holes_instances(source)
	if context.smoke:
		items = sorted(items, key=lambda item: (item["regions"], item["name"]))[:2]
	directory = context.step_dir("fekete-holes")
	target = directory / "instances-with-holes.zip"
	manifest = annotated_archive(context, items, target)
	with archive_override(target):
		sizes = fekete_reference.load_instances(target)
		polygons = fekete_reference.load_polygons(target)
		instances = sorted(sizes)
		phases = [("r300", context.limit(SECONDS, 3), context.limit(REPETITIONS, 1))]
		filled = escalate(context, directory / "ours-filled", configuration("C"), instances, phases, sizes, polygons,
			context.setup_ours, context.workers)
		kept = escalate(context, directory / "ours-kept", configuration("C", key="C-kept",
			extra_arguments=("--no-hole-removal",)), instances, phases, sizes, polygons, context.setup_ours, context.workers)
		b = escalate(context, directory / "B", configuration("B"), instances, phases, sizes, polygons,
			context.setup_fekete, context.workers)
	return {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
		"instances": len(instances), "holes": {item["name"]: item["holes"] for item in items}, "annotation": manifest,
		"ours-filled": filled, "ours-kept": kept, "B": b}


def paula_instances(context: Context) -> dict[str, dict]:
	import paula_campaign
	instances = paula_campaign.load_instances(Path(context.args.paula_source) if context.args.paula_source else PAULA_SMALL)
	if context.smoke:
		polygons_only = sorted((name for name, item in instances.items() if all(len(r) >= 3 for r in item["polygons"])),
			key=lambda name: (len(instances[name]["polygons"]), name))[:2]
		mixed = sorted((name for name, item in instances.items() if any(len(r) < 3 for r in item["polygons"])),
			key=lambda name: (len(instances[name]["polygons"]), name))[:2]
		instances = {name: instances[name] for name in sorted(polygons_only + mixed)}
	return instances


def step_paula(context: Context) -> dict:
	instances = paula_instances(context)
	directory = context.step_dir("paula")
	sizes = {name: len(item["polygons"]) for name, item in instances.items()}
	polygons = {name: item["polygons"] for name, item in instances.items()}
	ours = configuration("C", key="C-paula", eps=PAULA_EPS)
	phases = [("r300", context.limit(SECONDS, 3), context.limit(REPETITIONS, 1))]
	with archive_override(None):
		results = escalate(context, directory / "ours", ours, sorted(instances), phases, sizes, polygons,
			context.setup_ours, context.workers)
	supported = [name for name in sorted(instances) if all(len(region) >= 3 for region in polygons[name])]
	target = directory / "paula-polygons.zip"
	manifest = annotated_archive(context, [{"name": name, "polygons": [wkt(region) for region in polygons[name]],
		"meta": {"source": "Birgin and Ertel, npol-le-100", "sha256": instances[name]["sha256"]}}
		for name in supported], target)
	with archive_override(target):
		annotated = sorted(fekete_reference.load_instances(target))
		fekete = escalate(context, directory / "B", configuration("B"), annotated,
			[("r300", context.limit(SECONDS, 3), 1)], {name: sizes[name] for name in annotated},
			{name: polygons[name] for name in annotated}, context.setup_fekete, context.workers)
	return {"instances": len(instances), "eps": PAULA_EPS, "ours": results, "fekete_supported": len(annotated),
		"fekete_unsupported": sorted(set(instances) - set(supported)), "annotation": manifest, "B": fekete,
		"sha256": {name: item["sha256"] for name, item in instances.items()}}


def paula_open(context: Context) -> list[str]:
	"""The instances that some repetition of ours left open in step paula."""
	rows = fekete_reference.latest_rows(fekete_reference.read_rows(context.out / "paula/ours/r300/runs.jsonl"))
	if not rows:
		raise SystemExit("Step paula has no results here; run it first.")
	return sorted({row["instance"] for row in rows.values() if not fekete_reference.solved(row)})


def step_paula_long(context: Context) -> dict:
	import paula_campaign
	names = paula_open(context)
	if context.smoke and not names:
		names = [max(paula_instances(context), key=lambda name: (len(paula_instances(context)[name]["polygons"]), name))]
	directory = context.step_dir("paula-long")
	if not names:
		return {"instances": [], "note": "every instance was certified in step paula"}
	argv = ["--campaign", str(directory / "campaign"), "--instances", ",".join(names),
		"--seeds", str(context.limit(PAULA_SEEDS, 2)), "--ils-seconds", str(context.limit(PAULA_ILS_SECONDS, 2)),
		"--bnb-seconds", str(context.limit(LONG_SECONDS, 4)), "--workers", str(context.workers)]
	if context.args.paula_source:
		argv += ["--source", context.args.paula_source]
	context.log(f"  paula-campaign {' '.join(argv)}")
	code = paula_campaign.main(argv)
	if code == 130:
		raise KeyboardInterrupt
	report = read_json(directory / "campaign/report.json") or {}
	return {"instances": names, "exit": code, "arguments": argv, "summary": report.get("summary"),
		"protocol": report.get("protocol")}


def sao_paulo_regions() -> tuple[list, str]:
	from convert_paula import parse_dat
	if not SAO_PAULO.is_file():
		raise SystemExit(f"{SAO_PAULO} is missing (local file, not in Git).")
	raw = SAO_PAULO.read_bytes()
	regions = [[(x - SAO_PAULO_OFFSET[0], y - SAO_PAULO_OFFSET[1]) for x, y in region]
		for region in parse_dat(raw.decode("utf-8"))]
	return regions, hashlib.sha256(raw).hexdigest()


def step_sao_paulo(context: Context) -> dict:
	import paula_campaign
	regions, digest = sao_paulo_regions()
	directory = context.step_dir("sao-paulo")
	frontier = SAO_PAULO_FRONTIER_MIB
	threads = int(context.limit(SAO_PAULO_THREADS, 2))
	base = [*paula_campaign.BASE_ARGUMENTS, "--max-frontier-mib", str(frontier)]
	ils = solve(context, {"polygons": regions, "seconds": context.limit(PAULA_ILS_SECONDS, 3), "eps": PAULA_EPS,
		"arguments": [*base, *paula_campaign.ILS_ARGUMENTS, "--primal-ils-seed", "0"], "output": directory / "ils.json",
		"fields": {"name": "96sp4966", "phase": "ils", "seed": 0}}, context.cores[0] if context.cores else None)
	if ils is None:
		raise KeyboardInterrupt
	# The B&B alone on the machine, on every CPU of the performance cores.
	cpus = tuple(cpu for core in context.cores for cpu in core) or None
	checkpoint = directory / "checkpoints/96sp4966.ckpt"
	checkpoint.parent.mkdir(parents=True, exist_ok=True)
	memory = int(frontier * 2**20 * 1.25) + 2**30 + threads * 2**28
	bnb = solve(context, {"polygons": regions, "seconds": context.limit(LONG_SECONDS, 5), "eps": PAULA_EPS,
		"arguments": [*base, *paula_campaign.BNB_ARGUMENTS, "--subtree-threads", str(threads), "--checkpoint",
			str(checkpoint)], "initial_path": ils.get("path") if ils.get("valid") else None, "memory": max(memory,
			context.memory_guard(1) // 2), "output": directory / "bnb.json",
		"fields": {"name": "96sp4966", "phase": "bnb", "threads": threads}}, cpus)
	if bnb is None:
		raise KeyboardInterrupt
	return {"sha256": digest, "offset": SAO_PAULO_OFFSET, "regions": len(regions),
		"vertices": sum(len(region) for region in regions), "threads": threads, "frontier_mib": frontier,
		"ils": {key: ils.get(key) for key in ("upper_bound", "termination", "seconds", "valid")},
		"bnb": {key: bnb.get(key) for key in ("lower_bound", "upper_bound", "termination", "seconds", "nodes", "valid",
			"certified")}}


def step_smoothed(context: Context) -> dict:
	import smoothed_instances
	directory = context.step_dir("smoothed")
	archive = directory / "smoothed.zip"
	variants = "hull,256" if context.smoke else "hull,256,2048,16384,65536"
	sources = smoothed_instances.SOURCE_INSTANCES[:2] if context.smoke else smoothed_instances.SOURCE_INSTANCES
	if not archive.exists():
		code = smoothed_instances.main(["--variants", variants, "--instances", ",".join(sources), "--output", str(archive)])
		if code:
			raise SystemExit("smoothed-instances failed")
	with archive_override(archive):
		sizes = fekete_reference.load_instances(archive)
		polygons = fekete_reference.load_polygons(archive)
		instances = sorted(sizes)
		ours = escalate(context, directory / "C", configuration("C"), instances,
			[("r300", context.limit(SECONDS, 3), context.limit(REPETITIONS, 1))], sizes, polygons, context.setup_ours,
			context.workers)
		phases = [("r300", context.limit(SECONDS, 3), 1), ("r900", context.limit(EXTEND_SECONDS, 6), 1)]
		b = escalate(context, directory / "B", configuration("B"), instances, phases, sizes, polygons,
			context.setup_fekete, context.workers, memory=context.memory_guard())
		a = escalate(context, directory / "A", configuration("A"), instances, phases, sizes, polygons,
			context.setup_fekete, 1, memory=context.memory_guard(1))
	manifest = read_json(archive.with_suffix(".json")) or {}
	return {"variants": variants, "sources": list(sources), "instances": len(instances),
		"sha256": manifest.get("sha256"), "vertices": manifest.get("instances"), "C": ours, "B": b, "A": a}


def world_inputs(context: Context) -> list[dict]:
	import world_countries
	directory = context.step_dir("world") / "inputs"
	inputs = directory / "inputs.json"
	if not inputs.exists():
		archive = Path(context.args.natural_earth) if context.args.natural_earth else workspace.regions_dir() / NATURAL_EARTH
		if not archive.is_file():
			raise SystemExit(f"{archive} is missing; download {world_countries.SOURCE_URL.format(scale='50m')} "
				"there (or pass --natural-earth PATH).")
		world_countries.main([str(archive), "--output", str(directory), "--subsets", "continents", "--subsets",
			"subregions", "--subsets", "unions"])
	instances = json.loads(inputs.read_text())["instances"]
	if context.smoke:
		small = sorted(instances, key=lambda item: (item["meta"]["regions"], item["name"]))
		chosen = small[:2] + [item for item in small if item["meta"].get("holes")][:1]
		instances = list({item["name"]: item for item in chosen}.values())
	return instances


def step_world(context: Context) -> dict:
	instances = world_inputs(context)
	directory = context.step_dir("world")
	specs = []
	for item in instances:
		whole = item["meta"].get("subset") == "world"
		seconds = context.limit(WORLD_WHOLE_SECONDS if whole else WORLD_SECONDS, 3)
		runs = [("main", [])] + ([("keep-holes", ["--no-hole-removal"])] if item["meta"].get("holes") else [])
		for run, extra in runs:
			specs.append({"polygons": item["polygons"], "seconds": seconds, "eps": fekete_reference.EPS,
				"arguments": [*fekete_reference.OUR_ARGUMENTS, *extra], "output": directory / "results" / run /
				f"{item['name']}.json", "fields": {"name": item["name"], "run": run,
				**{key: item["meta"].get(key) for key in ("subset", "label", "regions", "components", "holes",
				"holes_not_filled", "vertices")}}})
	specs.sort(key=lambda spec: -spec["seconds"] * spec["fields"].get("vertices", 0))
	rows = solve_all(context, specs, "world")
	return {"instances": len(instances), "runs": len(rows), "certified": sum(row["certified"] for row in rows),
		"manifest": read_json(directory / "inputs/manifest.json")}


def scaling_regions(context: Context) -> dict[str, tuple[list, str]]:
	from convert_paula import parse_dat
	names = ["200i2000-606"] if context.smoke else list(SCALING_INSTANCES)
	out = {}
	for name in names:
		path = PAULA_LARGE / SCALING_INSTANCES[name]
		if not path.is_file():
			raise SystemExit(f"{path} is missing (local file, not in Git).")
		raw = path.read_bytes()
		out[name] = (parse_dat(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest())
	return out


def scaling_sequence(context: Context, name: str, regions: list, seed: int, sizes: Sequence[int], seconds: float,
		directory: Path, cpus) -> None:
	"""The first i regions of one random order, for growing i, until SCALING_STOP
	consecutive sizes do not certify."""
	order = list(range(len(regions)))
	random.Random(seed).shuffle(order)
	failures = 0
	for size in [i for i in sizes if i <= len(regions)]:
		row = solve(context, {"polygons": [regions[k] for k in order[:size]], "seconds": seconds,
			"eps": fekete_reference.EPS, "arguments": list(fekete_reference.OUR_ARGUMENTS),
			"output": directory / f"{name}-s{seed}-i{size}.json", "fields": {"name": name, "seed": seed, "i": size}}, cpus)
		if row is None:
			return
		failures = 0 if row["certified"] else failures + 1
		if failures == SCALING_STOP:
			return


def step_scaling(context: Context) -> dict:
	regions = scaling_regions(context)
	directory = context.step_dir("scaling") / "results"
	seeds = (1,) if context.smoke else SCALING_SEEDS
	sizes = (5, 10, 15) if context.smoke else SCALING_SIZES
	seconds = context.limit(SECONDS, 2)
	jobs = [(lambda cpus, name=name, seed=seed: scaling_sequence(context, name, regions[name][0], seed, sizes, seconds,
		directory, cpus)) for seed in seeds for name in regions]
	run_jobs(context, jobs, "scaling")
	return {"instances": {name: {"regions": len(item[0]), "sha256": item[1]} for name, item in regions.items()},
		"seeds": list(seeds), "sizes": list(sizes), "seconds": seconds, "stop_after": SCALING_STOP}


def corpus_calls(context: Context) -> dict[str, int]:
	"""Oracle calls of the first repetition of fekete-ours (configuration C, 300 s)."""
	rows = fekete_reference.read_rows(context.out / "fekete-ours/r300/runs.jsonl")
	if not rows:
		raise SystemExit("Step fekete-ours has no results here; run it first.")
	return {row["instance"]: int((row.get("result") or {}).get("calls") or 0) for row in rows
		if row.get("repetition") == 0 and row.get("status") == "ok"}


def sample_cases(calls: dict[str, int], minimum: int, count: int, seed: int) -> list[str]:
	"""`count` instances, seeded, among those with at least `minimum` oracle calls."""
	eligible = sorted(name for name, value in calls.items() if value >= minimum)
	return sorted(random.Random(seed).sample(eligible, min(count, len(eligible))))


def step_ablation(context: Context) -> dict:
	calls = corpus_calls(context)
	names = sample_cases(calls, 1 if context.smoke else ABLATION_MIN_CALLS, 3 if context.smoke else ABLATION_CASES,
		ABLATION_SEED)
	cases = context.cases()
	directory = context.step_dir("ablation") / "results"
	repetitions = context.limit(REPETITIONS, 1)
	seconds = context.limit(ABLATION_SECONDS, 2)
	specs = []
	# Interleaved by case and repetition, so every variant sees the same machine state.
	for repetition in range(repetitions):
		for name in names:
			for variant, arguments in ABLATION_VARIANTS.items():
				specs.append({"polygons": cases[name].polygons, "seconds": seconds, "eps": fekete_reference.EPS,
					"arguments": list(arguments), "output": directory / variant / f"{name}-r{repetition}.json",
					"fields": {"name": name, "variant": variant, "repetition": repetition}})
	solve_all(context, specs, "ablation")
	return {"cases": names, "eligible": sum(value >= ABLATION_MIN_CALLS for value in calls.values()),
		"seed": ABLATION_SEED, "seconds": seconds, "repetitions": repetitions,
		"variants": {variant: arguments for variant, arguments in ABLATION_VARIANTS.items()}}


def step_oracle_gurobi(context: Context) -> dict:
	"""paper1-experiments' capture-cycle and replay-cycle on the C runs of fekete-ours."""
	if REPLAY_TOOL not in context.tools:
		raise SystemExit("Gurobi was not found when the tools were built (set GUROBI_HOME and redo the build step).")
	calls = corpus_calls(context)
	names = sample_cases(calls, 1 if context.smoke else paper1.CAPTURE_MIN_CALLS, 2 if context.smoke else CAPTURE_CASES,
		CAPTURE_SEED)
	directory = context.step_dir("oracle-gurobi")
	seconds = context.limit(CAPTURE_SECONDS, 3)
	every = {name: max(1, min(calls[name], paper1.CAPTURE_MAX_CALLS) // paper1.CAPTURE_TARGET) for name in names}
	tasks = []
	for name in names:
		tasks += paper1.bnb_tasks(context, directory, [name], cycle=True, seconds=seconds,
			max_calls=paper1.CAPTURE_MAX_CALLS, capture_every=every[name])
	failures = paper1.run_parallel(context, tasks, "oracle-gurobi capture")
	kept = {}
	(directory / "kept").mkdir(exist_ok=True)
	for name in names:
		full, reduced = directory / "captures" / f"{name}.jsonl", directory / "kept" / f"{name}.jsonl"
		if full.exists():
			kept[name] = paper1.reduce_capture(full, reduced, paper1.REPLAY_CALLS)
			full.unlink()
		elif reduced.exists():
			kept[name] = sum(1 for _ in reduced.open())
	replays = [{"command": [str(context.tools[REPLAY_TOOL]), "--replay", str(capture)],
		"stdout": directory / "replay" / f"{capture.stem}.jsonl"} for capture in sorted((directory / "kept").glob("*.jsonl"))]
	failures += paper1.run_parallel(context, replays, "oracle-gurobi replay")
	return {"cases": names, "every": every, "calls_kept": kept, "seconds": seconds, "seed": CAPTURE_SEED,
		"failures": failures}


# --------------------------------------------------------------------------- summary

def step_gomes(context: Context) -> dict:
	import gomes_instances as gomes
	checkout = gomes.fetch()
	instances = gomes.load(checkout)
	if context.smoke:
		instances = {key: instances[key] for key in ((15, "C"), (60, "A"), (2000, "C"))}
	directory = context.step_dir("gomes") / "results"
	specs = []
	for (size, kind), item in instances.items():
		common = {"polygons": item["polygons"], "endpoints": (item["start"], item["target"]), "eps": PAULA_EPS,
			"keep": ("incumbent_history",)}
		name = f"{size}{kind}"
		seconds = gomes.time_limit(size)
		for seed in range(int(context.limit(GOMES_SEEDS, 2))):
			specs.append({**common, "seconds": context.limit(seconds, 3), "arguments": [*GOMES_ARGUMENTS, "--primal-ils",
				"0.99", "--primal-ils-seed", str(seed)], "output": directory / "ils" / f"{name}-s{seed}.json",
				"fields": {"name": name, "size": size, "kind": kind, "phase": "ils", "seed": seed}})
		if size > GOMES_BNB_SIZE:
			continue
		long = size == GOMES_BNB_SIZE
		seconds = context.limit(GOMES_BNB_LONG_SECONDS if long else GOMES_BNB_SECONDS, 5)
		# The long runs start from a short ILS and use the second search mode, as paula-long.
		extra = ["--primal-ils", repr(min(0.5, 60 / seconds)), "--lazy-oracles", "--dive-interval", "0"] if long else []
		for repetition in range(1 if long else int(context.limit(REPETITIONS, 1))):
			specs.append({**common, "seconds": seconds, "arguments": [*GOMES_ARGUMENTS, "--strict-certificate",
				"--max-frontier-mib", str(GOMES_FRONTIER_MIB), *extra], "output": directory / "bnb" /
				f"{name}-r{repetition}.json", "fields": {"name": name, "size": size, "kind": kind, "phase": "bnb",
				"repetition": repetition}})
	specs.sort(key=lambda spec: -spec["seconds"])
	rows = solve_all(context, specs, "gomes")
	return {"repository": gomes.REPOSITORY, "revision": gomes.REVISION, "instances": len(instances), "runs": len(rows),
		"valid": sum(row["valid"] for row in rows), "tag": git_tag(), "machine": {key: workspace.machine_state().get(key)
			for key in ("host", "cpu_model", "cpus", "memory_bytes", "system")},
		"cores": [list(core) for core in context.cores], "binary_sha256": context.setup_ours.get("binary_sha256")}


def latest(directory: Path) -> list[dict]:
	return list(fekete_reference.latest_rows(fekete_reference.read_rows(directory / "runs.jsonl")).values())


def solve_time(row: dict) -> float | None:
	value = row.get("solve_time")
	return value if finite(value) else None


def instance_table(step_dir: Path, labels: Sequence[str]) -> dict[str, dict]:
	"""Per instance over the phases of an escalation: solved repetitions, the median
	time of the solved ones, and the first phase solved in every repetition."""
	table: dict[str, dict] = {}
	for label in labels:
		for row in latest(step_dir / label):
			entry = table.setdefault(row["instance"], {"instance": row["instance"], "polygons": row.get("polygons"),
				"certified_in": None})
			phase = entry.setdefault(label, {"runs": 0, "solved": 0, "times": [], "valid": 0, "statuses": []})
			phase["runs"] += 1
			phase["statuses"].append(row.get("status"))
			if fekete_reference.solved(row):
				phase["solved"] += 1
				phase["times"].append(solve_time(row))
			phase["valid"] += bool((row.get("validation") or {}).get("valid"))
			entry["lower_bound"], entry["upper_bound"] = row.get("lower_bound"), row.get("upper_bound")
	for entry in table.values():
		for label in labels:
			phase = entry.get(label)
			if phase:
				times = [t for t in phase.pop("times") if t is not None]
				phase["median_s"] = statistics.median(times) if times and phase["solved"] == phase["runs"] else None
				if entry["certified_in"] is None and phase["solved"] == phase["runs"]:
					entry["certified_in"] = label
	return table


def table_counts(table: dict, labels: Sequence[str]) -> dict:
	return {"instances": len(table), "certified": sum(entry["certified_in"] is not None for entry in table.values()),
		"certified_in": paper1.count_by(entry["certified_in"] or "open" for entry in table.values()),
		**{f"solved_every_repetition_{label}": sum(1 for entry in table.values() if entry.get(label)
			and entry[label]["solved"] == entry[label]["runs"]) for label in labels},
		"valid_tours": sum(entry[label]["valid"] for entry in table.values() for label in labels if entry.get(label)),
		"runs": sum(entry[label]["runs"] for entry in table.values() for label in labels if entry.get(label)),
		"open": sorted(name for name, entry in table.items() if entry["certified_in"] is None)}


def speedup(theirs: dict, ours: dict, label: str = "r300", ours_label: str = "r300") -> dict:
	"""Their median time over ours, on the instances both solve in every repetition."""
	ratios = [theirs[name][label]["median_s"] / ours[name][ours_label]["median_s"] for name in theirs
		if name in ours and theirs[name].get(label) and ours[name].get(ours_label)
		and theirs[name][label]["median_s"] and ours[name][ours_label]["median_s"]]
	return {**paper1.ratio_stats(ratios), "both_solved": len(ratios)}


def table_csv(path: Path, table: dict, labels: Sequence[str]) -> None:
	fields = ["instance", "polygons", "certified_in", *[f"{label}_{key}" for label in labels
		for key in ("runs", "solved", "valid", "median_s")], "lower_bound", "upper_bound"]
	rows = []
	for name, entry in sorted(table.items()):
		line = [name, entry.get("polygons"), entry["certified_in"] or ""]
		for label in labels:
			phase = entry.get(label) or {}
			line += [phase.get("runs", ""), phase.get("solved", ""), phase.get("valid", ""), paper1.number(phase.get("median_s"))]
		line += [paper1.number(entry.get("lower_bound"), 12), paper1.number(entry.get("upper_bound"), 12)]
		rows.append(line)
	paper1.write_csv(path, fields, rows)


def rows_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
	def cell(value):
		if isinstance(value, float):
			return paper1.number(value, 12)
		return "" if value is None else value
	paper1.write_csv(path, list(fields), [[cell(row.get(field)) for field in fields] for row in rows])


def summarize_fekete(context: Context, saved: Path) -> dict:
	out = {}
	labels = ["r300", "r900", "long"]
	ours_dir = context.out / "fekete-ours"
	ours = instance_table(ours_dir, labels) if ours_dir.exists() else {}
	if ours:
		out["ours_C"] = table_counts(ours, labels)
		table_csv(saved / "fekete-ours-per-instance.csv", ours, labels)
	for key in ("A", "B"):
		directory = context.out / "fekete-theirs" / key
		if directory.exists():
			table = instance_table(directory, ["r300", "r900"])
			out[f"fekete_{key}"] = {**table_counts(table, ["r300", "r900"]),
				**({"over_ours_300s": speedup(table, ours)} if ours else {})}
			table_csv(saved / f"fekete-{key}-per-instance.csv", table, ["r300", "r900"])
	return out


def summarize_variants(context: Context, step: str, keys: Sequence[str], labels_of: dict, saved: Path) -> dict:
	out = {}
	tables = {}
	for key in keys:
		directory = context.out / step / key
		if directory.exists():
			labels = labels_of.get(key, ["r300"])
			tables[key] = instance_table(directory, labels)
			out[key] = table_counts(tables[key], labels)
			table_csv(saved / f"{step}-{key}-per-instance.csv", tables[key], labels)
	ours = next((tables[key] for key in keys if key in tables and key.startswith(("C", "ours"))), None)
	for key, table in tables.items():
		if ours is not None and table is not ours:
			out[key]["over_ours_300s"] = speedup(table, ours)
	return out


def summarize_paula(context: Context, saved: Path) -> dict:
	directory = context.out / "paula"
	if not directory.exists():
		return {}
	ours = instance_table(directory / "ours", ["r300"])
	fekete = instance_table(directory / "B", ["r300"]) if (directory / "B").exists() else {}
	rows = []
	for name, entry in sorted(ours.items()):
		phase = entry["r300"]
		times = [row["solve_time"] for row in latest(directory / "ours" / "r300") if row["instance"] == name
			and fekete_reference.solved(row) and solve_time(row) is not None]
		their = (fekete.get(name) or {}).get("r300") or {}
		rows.append({"instance": name, "regions": entry.get("polygons"), "ours_runs": phase["runs"],
			"ours_solved": phase["solved"], "ours_median_s": phase.get("median_s"),
			"ours_max_s": max(times) if len(times) == phase["runs"] and times else None,
			"lower_bound": entry.get("lower_bound"), "upper_bound": entry.get("upper_bound"),
			"fekete": "run" if name in fekete else "unsupported", "fekete_solved": their.get("solved"),
			"fekete_s": their.get("median_s"), "fekete_valid": their.get("valid")})
	rows_csv(saved / "paula-per-instance.csv", rows, ["instance", "regions", "ours_runs", "ours_solved", "ours_median_s",
		"ours_max_s", "lower_bound", "upper_bound", "fekete", "fekete_solved", "fekete_s", "fekete_valid"])
	every = [row for row in rows if row["ours_solved"] == row["ours_runs"]]
	return {"instances": len(rows),
		"ours_certified_every_repetition_300s": len(every),
		"ours_certified_every_repetition_60s": sum(1 for row in every if row["ours_max_s"] is not None
			and row["ours_max_s"] <= 60),
		"ours_certified_median_60s": sum(1 for row in every if row["ours_median_s"] is not None and row["ours_median_s"] <= 60),
		"ours_certified_some_repetition": sum(1 for row in rows if row["ours_solved"]),
		"ours_valid_tours": sum(entry["r300"]["valid"] for entry in ours.values()),
		"fekete_run": len(fekete), "fekete_unsupported": sum(row["fekete"] == "unsupported" for row in rows),
		"fekete_solved": sum(1 for entry in fekete.values() if entry["r300"]["solved"]),
		"fekete_valid_tours": sum(entry["r300"]["valid"] for entry in fekete.values()),
		"fekete_over_ours": speedup(fekete, ours) if fekete else None,
		"open": sorted(row["instance"] for row in rows if row["ours_solved"] < row["ours_runs"])}


def summarize_paula_long(context: Context, saved: Path) -> dict:
	report = read_json(context.out / "paula-long/campaign/report.json")
	if not report:
		return {}
	instances = report.get("instances", [])
	rows_csv(saved / "paula-long-per-instance.csv", instances, ["name", "m", "ils_runs", "ils_valid_runs", "best",
		"ils_best", "ils_mean", "ils_worst", "lower_bound", "gap", "certified", "vs_paula_best", "delta_percent"])
	return {"summary": report.get("summary"), "protocol": report.get("protocol")}


def summarize_world(context: Context, saved: Path) -> dict:
	rows = [read_json(path) for path in sorted((context.out / "world/results").glob("*/*.json"))]
	rows = [row for row in rows if row]
	if not rows:
		return {}
	for row in rows:
		lower, upper = row.get("lower_bound"), row.get("upper_bound")
		row["relative_gap"] = (upper / lower - 1) if finite(lower) and finite(upper) and lower > 0 else None
	rows.sort(key=lambda row: (row["run"], -(row.get("regions") or 0), row["name"]))
	rows_csv(saved / "world-per-instance.csv", rows, ["run", "name", "subset", "regions", "components", "holes",
		"holes_not_filled", "vertices", "seconds_limit", "certified", "termination", "lower_bound", "upper_bound",
		"relative_gap", "seconds", "nodes", "calls", "region_holes_filled", "process_peak_rss_bytes", "valid"])
	main = [row for row in rows if row["run"] == "main"]
	kept = {row["name"]: row for row in rows if row["run"] == "keep-holes"}
	same = [name for name, row in kept.items() if any(m["name"] == name and m.get("lower_bound") == row.get("lower_bound")
		and m.get("upper_bound") == row.get("upper_bound") for m in main)]
	return {"instances": len(main), "certified": sum(row["certified"] for row in main),
		"open": {row["name"]: row["relative_gap"] for row in main if not row["certified"]},
		"keep_holes": {"runs": len(kept), "certified": sum(row["certified"] for row in kept.values()),
			"same_bounds_as_main": len(same)}, "valid_tours": sum(row["valid"] for row in rows), "runs": len(rows)}


def summarize_scaling(context: Context, saved: Path) -> dict:
	rows = [read_json(path) for path in sorted((context.out / "scaling/results").glob("*.json"))]
	rows = sorted((row for row in rows if row), key=lambda row: (row["name"], row["seed"], row["i"]))
	if not rows:
		return {}
	rows_csv(saved / "scaling-per-run.csv", rows, ["name", "seed", "i", "certified", "termination", "seconds",
		"nodes", "calls", "lower_bound", "upper_bound", "valid"])
	record = read_json(context.out / "scaling/done.json") or {}
	seeds = record.get("seeds") or sorted({row["seed"] for row in rows})
	table, largest = [], {}
	for name in sorted({row["name"] for row in rows}):
		sizes = sorted({row["i"] for row in rows if row["name"] == name})
		for size in sizes:
			group = [row for row in rows if row["name"] == name and row["i"] == size]
			times = [row["seconds"] for row in group if row["certified"] and finite(row.get("seconds"))]
			certified = sum(row["certified"] for row in group)  # sizes not run count as not certified
			table.append({"name": name, "i": size, "certified": certified, "of": len(seeds),
				"median_s": statistics.median(times) if times else None, "max_s": max(times) if times else None})
		every = [entry["i"] for entry in table if entry["name"] == name and entry["certified"] == len(seeds)]
		prefix = 0
		for size in sizes:
			if size not in every:
				break
			prefix = size
		largest[name] = prefix
	rows_csv(saved / "scaling-per-size.csv", table, ["name", "i", "certified", "of", "median_s", "max_s"])
	return {"largest_i_all_orders_certified": largest, "table": table, "runs": len(rows),
		"valid_tours": sum(row["valid"] for row in rows)}


def summarize_gomes(context: Context, saved: Path) -> dict:
	"""Our ILS against the published averages, and the B&B, per instance."""
	import gomes_instances as gomes
	rows = [read_json(path) for path in sorted((context.out / "gomes/results").glob("*/*.json"))]
	rows = [row for row in rows if row]
	if not rows:
		return {}

	def reached(row: dict, cost: float) -> float | None:
		# The history is in the solver's internal scale: its last value is the final length.
		# They print two decimals, so a tie counts as reached.
		history = row.get("incumbent_history") or []
		scale = row["upper_bound"] / history[-1][1] if history and history[-1][1] else math.nan
		return next((seconds for seconds, value in history if value * scale <= cost + 0.005), None)

	table = []
	for size, kind in sorted({(row["size"], row["kind"]) for row in rows}):
		group = [row for row in rows if (row["size"], row["kind"]) == (size, kind)]
		ils = [row for row in group if row["phase"] == "ils" and row["valid"] and finite(row.get("upper_bound"))]
		bnb = [row for row in group if row["phase"] == "bnb"]
		theirs, costs = gomes.published(size, kind), [row["upper_bound"] for row in ils]
		times = [reached(row, theirs) for row in ils]
		lower = max((row["lower_bound"] for row in bnb if finite(row.get("lower_bound"))), default=None)
		best = min([*costs, *(row["upper_bound"] for row in bnb if row["valid"] and finite(row.get("upper_bound")))],
			default=None)
		entry = {"name": f"{size}{kind}", "size": size, "kind": kind, "limit_s": gomes.time_limit(size), "theirs_mean": theirs,
			"runs": len(ils), "ours_mean": statistics.fmean(costs) if costs else None, "ours_min": min(costs, default=None),
			"ours_max": max(costs, default=None), "runs_reaching_theirs": sum(value is not None for value in times),
			"median_s_to_reach": statistics.median(times) if times and None not in times else None,
			"bnb_certified": bool(bnb) and all(row["certified"] for row in bnb) if bnb else None,
			"bnb_median_s": statistics.median(row["seconds"] for row in bnb if finite(row.get("seconds"))) if bnb and all(
				finite(row.get("seconds")) for row in bnb) else None,
			"lower_bound": lower, "best_known": best}
		entry["theirs_over_ours"] = theirs / entry["ours_mean"] - 1 if costs else None
		entry["best_gap"] = best / lower - 1 if best and lower else None
		table.append(entry)
	rows_csv(saved / "gomes-per-instance.csv", table, list(table[0]))
	blocks = {}
	for limit in sorted({entry["limit_s"] for entry in table}):
		group = [entry for entry in table if entry["limit_s"] == limit and entry["theirs_over_ours"] is not None]
		if group:
			blocks[f"{limit}s"] = {"instances": len(group), "mean_theirs_over_ours": statistics.fmean(entry[
				"theirs_over_ours"] for entry in group), "runs": sum(entry["runs"] for entry in group),
				"runs_reaching_theirs": sum(entry["runs_reaching_theirs"] for entry in group)}
	# Their costs have two decimals: a difference below 0.01 is a tie.
	differences = [entry["theirs_mean"] - entry["ours_mean"] for entry in table if entry["ours_mean"] is not None]
	return {"instances": len(table), "runs": len(rows), "valid": sum(row["valid"] for row in rows),
		"ours_better": sum(value > 0.01 for value in differences), "ties": sum(abs(value) <= 0.01 for value in differences),
		"theirs_better": sum(value < -0.01 for value in differences), "blocks": blocks,
		"bnb_certified": [entry["name"] for entry in table if entry["bnb_certified"]],
		"bnb_open": {entry["name"]: entry["best_gap"] for entry in table if entry["bnb_certified"] is False}}


def summarize_ablation(context: Context, saved: Path) -> dict:
	rows = [read_json(path) for path in sorted((context.out / "ablation/results").glob("*/*.json"))]
	rows = [row for row in rows if row]
	if not rows:
		return {}
	by: dict = {}
	for row in rows:
		by.setdefault((row["variant"], row["name"]), []).append(row)
	per = []
	for (variant, name), group in sorted(by.items()):
		per.append({"variant": variant, "name": name, "runs": len(group), "closed": sum(row["certified"] for row in group),
			"median_s": paper1.median(row.get("seconds") for row in group),
			"nodes": paper1.median(row.get("nodes") for row in group), "calls": paper1.median(row.get("calls") for row in group),
			"oracle_s": paper1.median(row.get("oracle_seconds") for row in group),
			"rational_calls": paper1.median(row.get("oracle_rational_calls") for row in group)})
	rows_csv(saved / "ablation-per-instance.csv", per, ["variant", "name", "runs", "closed", "median_s", "nodes", "calls",
		"oracle_s", "rational_calls"])
	index = {(entry["variant"], entry["name"]): entry for entry in per}
	out = {}
	for variant in ABLATION_VARIANTS:
		entries = [entry for entry in per if entry["variant"] == variant]
		both = [entry["name"] for entry in entries if entry["closed"] == entry["runs"]
			and (base := index.get(("C", entry["name"]))) and base["closed"] == base["runs"]]

		def ratio(key):
			return paper1.geometric_mean(index[(variant, name)][key] / index[("C", name)][key] for name in both
				if index[(variant, name)][key] and index[("C", name)][key])

		out[variant] = {"closed_every_repetition": sum(entry["closed"] == entry["runs"] for entry in entries),
			"of": len(entries), "both_closed": len(both), "time_over_C": ratio("median_s"), "nodes_over_C": ratio("nodes"),
			"calls_over_C": ratio("calls"), "oracle_over_C": ratio("oracle_s"),
			"rational_calls": sum(entry["rational_calls"] or 0 for entry in entries)}
	return out


def summarize_oracle(context: Context) -> dict:
	rows = paper1.jsonl(sorted((context.out / "oracle-gurobi/replay").glob("*.jsonl")))
	if not rows:
		return {}
	ks = [row.get("k") for row in rows if row.get("k")]
	return {**paper1.summarize_replay(rows), "cases": len(list((context.out / "oracle-gurobi/replay").glob("*.jsonl"))),
		"k_median": paper1.median(ks), "k_range": [min(ks), max(ks)] if ks else None}


def summarize_sao_paulo(context: Context) -> dict:
	record = read_json(context.out / "sao-paulo/done.json")
	return {key: value for key, value in record.items() if key != "seconds"} if record else {}


def saved_name(context: Context) -> str:
	revision = (context.git.get("revision") or "unknown")[:7]
	return f"paper2-{context.host}-{revision}-{time.strftime('%Y-%m-%d')}" + ("-smoke" if context.smoke else "")


def write_summary(context: Context) -> dict:
	saved = context.out / "saved" / saved_name(context)
	if saved.exists():
		shutil.rmtree(saved)
	saved.mkdir(parents=True)
	check = read_json(context.out / "check/done.json") or {}
	if not check:  # profile gomes has no step check
		check = read_json(context.out / "gomes/done.json") or {}
		check = {"tag": check.get("tag"), "machine": check.get("machine"), "performance_cores": check.get("cores"),
			"binary_sha256": check.get("binary_sha256")}
	steps = {}
	for name in STEP_NAMES:
		record = read_json(context.out / name / "done.json")
		if record and name != "summary":
			steps[name] = {"seconds": record.get("seconds"), "revision": (record.get("git") or {}).get("revision")}
	summary = {"output": context.out.name, "smoke": context.smoke, "git": workspace.git_state(), "tag": check.get("tag"),
		"machine": check.get("machine"), "performance_cores": check.get("performance_cores"),
		"workers": context.workers, "environment": check.get("environment"), "fekete_build": check.get("fekete"),
		"arithmetic": check.get("arithmetic"), "binary_sha256": check.get("binary_sha256"), "steps": steps,
		"protocol": protocol(context)}
	summary["fekete"] = summarize_fekete(context, saved)
	summary["fekete_holes"] = summarize_variants(context, "fekete-holes", ["ours-filled", "ours-kept", "B"], {}, saved)
	summary["paula"] = summarize_paula(context, saved)
	summary["paula_long"] = summarize_paula_long(context, saved)
	summary["sao_paulo"] = summarize_sao_paulo(context)
	summary["smoothed"] = summarize_variants(context, "smoothed", ["C", "B", "A"], {"B": ["r300", "r900"],
		"A": ["r300", "r900"]}, saved)
	summary["world"] = summarize_world(context, saved)
	summary["scaling"] = summarize_scaling(context, saved)
	summary["ablation"] = summarize_ablation(context, saved)
	summary["oracle_gurobi"] = summarize_oracle(context)
	summary["gomes"] = summarize_gomes(context, saved)
	summary = {key: value for key, value in summary.items() if value not in ({}, None) or key in ("tag",)}
	write_json(saved / "summary.json", summary)
	(saved / "README-section.md").write_text(readme_section(saved.name, summary))
	write_json(context.out / "summary.json", summary)
	# Everything but inputs, logs, checkpoints and markers, to bring back to the Mac.
	archive = context.out.parent / f"{context.out.name}.tar.gz"
	with tarfile.open(archive, "w:gz") as tar:
		for path in sorted(context.out.rglob("*")):
			if path.is_file() and not {"inputs", "checkpoints", "captures"} & set(path.parts) \
					and not path.name.endswith((".log", ".done", ".ckpt", ".zip")):
				tar.add(path, arcname=str(path.relative_to(context.out.parent)))
	return {"archive": str(archive), "saved": str(saved)}


def protocol(context: Context) -> dict:
	return {"our_arguments_C": list(fekete_reference.OUR_ARGUMENTS),
		"stopping_rule": "U <= (1 + eps) L with proved bounds, strict certificate; eps 1e-3 (Fekete's 0.1%) "
		"except Paula's collection and São Paulo (1e-6)", "validation_tolerance": VALIDATION_TOLERANCE,
		"repetitions": context.limit(REPETITIONS, 1), "time_limits_s": {"corpus": context.limit(SECONDS, 1),
		"extension": context.limit(EXTEND_SECONDS, 2), "long": context.limit(LONG_SECONDS, 4)},
		"fekete": {"upstream_commit": fekete_reference.UPSTREAM_COMMIT, "eps": fekete_reference.EPS,
			"A": "CHR root, one thread per logical CPU of the performance cores, one run at a time",
			"B": "CHR root, one thread, one run per performance core"},
		"paula_campaign": {"seeds": PAULA_SEEDS, "ils_seconds": PAULA_ILS_SECONDS, "bnb_seconds": LONG_SECONDS},
		"sao_paulo": {"offset": SAO_PAULO_OFFSET, "threads": SAO_PAULO_THREADS, "frontier_mib": SAO_PAULO_FRONTIER_MIB},
		"scaling": {"sizes": list(SCALING_SIZES), "seeds": list(SCALING_SEEDS), "stop_after": SCALING_STOP},
		"ablation": {"seed": ABLATION_SEED, "cases": ABLATION_CASES, "min_calls": ABLATION_MIN_CALLS,
			"seconds": ABLATION_SECONDS}, "oracle_gurobi": {"seed": CAPTURE_SEED, "cases": CAPTURE_CASES,
			"min_calls": paper1.CAPTURE_MIN_CALLS, "kept_per_case": paper1.REPLAY_CALLS},
		"memory_guard_bytes": context.memory_guard()}


def readme_section(name: str, summary: dict) -> str:
	"""A draft of the section for benchmarks/results-saved/README.md (to review before committing)."""
	machine = summary.get("machine") or {}
	environment = summary.get("environment") or {}
	revision = (summary.get("git") or {}).get("revision") or "?"
	fekete = summary.get("fekete") or {}
	lines = [f"## {name}", "",
		"**Pergunta.** Todos os experimentos do artigo 2 (B&B para o TSPN com vizinhanças poligonais) numa só "
		"revisão e numa só máquina.", "",
		f"**Formulação.** `python3 benchmarks/tpp.py paper2-experiments --profile tspn` na {machine.get('host')} "
		f"({machine.get('cpu_model')}), commit {revision[:7]}" + (f" (tag `{summary['tag']}`)" if summary.get("tag") else "")
		+ f", {summary.get('workers')} processos " + ("fixados nos núcleos de desempenho; " if summary.get(
		"performance_cores") else "sem fixação de núcleos; ") +
		f"{(environment.get('cxx_version') or ['?'])[0]}, GMP {environment.get('gmp_version', '?')}, "
		f"Gurobi {environment.get('gurobi_version_replay', '?')} (réplica), Fekete et al. `{fekete_reference.UPSTREAM_COMMIT[:7]}` "
		f"com Gurobi {(summary.get('fekete_build') or {}).get('gurobi', '?')}. TSPN de ciclo fechado, ordem livre, sem "
		"ponto fixo. O nosso: certificado estrito, `U <= (1 + eps) L` com limites provados, eps = 1e-3 (o 0,1% de Fekete "
		"et al.) e 1e-6 na coleção de Birgin e Ertel e em São Paulo; todo tour validado de forma independente "
		f"(tolerância {VALIDATION_TOLERANCE:g}).", "", "**Resultados.**"]
	ours = fekete.get("ours_C")
	if ours:
		lines.append(f"- Corpus de Fekete et al. (558): o nosso (C, 1 thread) certifica {ours['certified']} "
			"(" + ", ".join(f"{key}: {value}" for key, value in ours["certified_in"].items())
			+ f"); tours válidos {ours['valid_tours']} de {ours['runs']}.")
	for key in ("A", "B"):
		data = fekete.get(f"fekete_{key}")
		if data:
			ratio = (data.get("over_ours_300s") or {}).get("geometric_mean")
			lines.append(f"- Fekete {key}: resolve em todas as repetições {data['solved_every_repetition_r300']} em 300 s "
				f"e {data['certified']} contando 900 s; tours válidos {data['valid_tours']} de {data['runs']}"
				+ (f"; razão de tempo sobre o nosso {ratio:.2g}× (média geométrica, {data['over_ours_300s']['both_solved']} "
				"instâncias)" if ratio else "") + ".")
	holes = summary.get("fekete_holes") or {}
	if holes:
		lines.append("- Instâncias com buracos: " + "; ".join(f"{key} certifica {value['certified']} de {value['instances']}"
			for key, value in holes.items()) + ".")
	paula = summary.get("paula") or {}
	if paula:
		lines.append(f"- Birgin e Ertel ({paula['instances']}): o nosso certifica {paula['ours_certified_every_repetition_60s']} "
			f"em até 60 s e {paula['ours_certified_every_repetition_300s']} em até 300 s (todas as repetições); "
			f"Fekete B roda {paula['fekete_run']} (só polígonos) e fecha {paula['fekete_solved']}.")
	long = (summary.get("paula_long") or {}).get("summary")
	if long:
		lines.append(f"- Abertas, ILS + B&B de até 24 h: {long.get('certified')} de {long.get('instances')} certificadas; "
			f"gap mediano {long.get('median_gap')}.")
	sao = (summary.get("sao_paulo") or {}).get("bnb")
	if sao:
		lines.append(f"- São Paulo: LB {sao.get('lower_bound')}, UB {sao.get('upper_bound')}, {sao.get('termination')}, "
			f"{sao.get('seconds')} s.")
	smoothed = summary.get("smoothed") or {}
	if smoothed:
		lines.append("- Suavizadas: " + "; ".join(f"{key} certifica {value['certified']} de {value['instances']}"
			for key, value in smoothed.items()) + ".")
	world = summary.get("world") or {}
	if world:
		lines.append(f"- Mapa-múndi (1:50m): {world['certified']} de {world['instances']} certificadas; abertas: "
			+ (", ".join(f"{name} ({gap:.2%})" if gap is not None else name for name, gap in world["open"].items()) or "nenhuma")
			+ ".")
	scaling = summary.get("scaling") or {}
	if scaling:
		lines.append("- Escala: maior i com as 5 ordens certificadas: " + ", ".join(f"{name} {value}" for name, value in
			scaling["largest_i_all_orders_certified"].items()) + ".")
	ablation = summary.get("ablation") or {}
	if ablation:
		lines.append("- Ablação (tempo × C, média geométrica nas que fecham): " + "; ".join(
			f"{variant} {value['time_over_C']:.2f}" if value.get("time_over_C") else f"{variant} –"
			for variant, value in ablation.items()) + ".")
	oracle = summary.get("oracle_gurobi") or {}
	if oracle:
		lines.append(f"- Oráculo contra o SOCP do Gurobi: {oracle['calls']} chamadas, razão Gurobi/nosso {paper1.number(oracle.get('gurobi_over_ours'), 3)} "
			f"(média geométrica); Gurobi abaixo do nosso limite provado em {oracle['gurobi_below_lower']['count']}.")
	gomes = summary.get("gomes") or {}
	if gomes:
		lines.append(f"- Gomes, Marques, de Magalhães e dos Santos (SBPO 2026), caminhos com extremos fixos: a nossa busca "
			f"local iterada, com o limite de tempo deles e 1 thread, é melhor que a média publicada em {gomes['ours_better']} "
			f"instâncias, empata em {gomes['ties']} e perde em {gomes['theirs_better']}; o B&B certifica "
			f"{len(gomes['bnb_certified'])} (1e-6), abertas: "
			+ (", ".join(f"{name} ({gap:.2%})" if gap is not None else name for name, gap in gomes["bnb_open"].items())
			or "nenhuma") + ". Os custos deles são os do artigo, noutra máquina.")
	lines += ["", "**Exatidão.** Os nossos limites são provados (certificado estrito); os do Fekete são numéricos "
		"(SOCP do Gurobi), e os tours dele são validados à parte. \"Certificado\" é `U <= (1 + eps) L`, não ótimo "
		"algébrico quando eps > 0.", "",
		"**Limitações.** Uma rodada; o Fekete B lê só polígonos na coleção de Birgin e Ertel; as instâncias de "
		"Birgin e Ertel e de São Paulo são locais (só agregados e resultados por instância aqui). Dados brutos: "
		f"local, em `benchmarks/workspace/experiments/paper2/{summary.get('output')}`.", ""]
	return "\n".join(lines)


# --------------------------------------------------------------------------- plan

def makespan(limits: Sequence[float], workers: int) -> float:
	"""Longest-first list scheduling of runs that each use their whole limit."""
	loads = [0.0] * max(1, workers)
	for limit in sorted(limits, reverse=True):
		index = loads.index(min(loads))
		loads[index] += limit
	return max(loads)


# Sizes of the later phases in the worst case, from the earlier runs on dantzig
# (results-saved: fekete-reference-dantzig-2026-10-20, fekete-smoothed-dantzig-2026-10-22,
# tspn-paula-cycle-2026-10-06, world-paper2 of 2026-12-20).
ASSUMED = {"ours-open": 1, "A-open": 13, "B-open": 30, "paula-open": 38, "smoothed-B-open": 26, "smoothed-A-open": 22,
	"holes": 52, "paula-polygons": 129, "world": 28, "world-holes": 7}
# Hours the same work took in earlier campaigns (dantzig unless said otherwise).
EARLIER = {"fekete-ours": (1.6, "C 300 s 0.05 h + 900 s 0.03 h; case 189 closed in 1.5 h on armijo"),
	"fekete-theirs": (12.1, "A 7.0 + 2.9 h, B (CHR of CHR+LEFP) about 2.2 h"),
	"smoothed": (8.0, "m <= 16384: A 5.7 h, B about 1 h; m = 65536 is new"),
	"sao-paulo": (1.2, "B&B 2932 s with 6 threads on the Mac, ILS 1200 s"),
	"world": (1.0, "the whole map 3600 s, the rest minutes (Mac)"),
	"paula": (2.5, "estimate: 38 open x 3 x 300 s on 8 cores, B at most 1.3 h"),
	"paula-long": (40.0, "estimate: ILS 15.8 h; in 2026-10, 7 of 13 open closed in 2-18 h, 6 ran 24 h"),
	"scaling": (0.5, "47 min with 4 processes on the Mac, 2026-12-20")}


def plan(context: Context) -> list[dict]:
	w = context.workers
	hard = lambda seconds: seconds + max(120.0, 0.5 * seconds)  # noqa: E731  fekete_reference's kill
	rows = []

	def add(step, runs, worst, note=""):
		rows.append({"step": step, "runs": runs, "worst_s": worst, "note": note,
			"earlier_h": EARLIER.get(step, (None,))[0], "earlier": EARLIER.get(step, (None, ""))[1]})

	add("build", 0, 0, "Fekete's build, if missing: 20-60 min")
	add("check", 0, 0)
	r = REPETITIONS
	add("fekete-ours", 558 * r + 2 * ASSUMED["ours-open"],
		makespan([SECONDS] * 558 * r, w) + EXTEND_SECONDS + LONG_SECONDS,
		f"558 x {r} x {SECONDS} s; open: {ASSUMED['ours-open']} x {EXTEND_SECONDS} s, then up to 24 h")
	add("fekete-theirs", 2 * 558 * r + ASSUMED["A-open"] + ASSUMED["B-open"],
		558 * r * hard(SECONDS) + ASSUMED["A-open"] * hard(EXTEND_SECONDS) + makespan([hard(SECONDS)] * 558 * r, w)
		+ makespan([hard(EXTEND_SECONDS)] * ASSUMED["B-open"], w),
		f"A alone: 558 x {r} x {SECONDS} s + {ASSUMED['A-open']} x {EXTEND_SECONDS} s; B: same on {w} cores "
		f"+ {ASSUMED['B-open']} open")
	holes = ASSUMED["holes"]
	add("fekete-holes", 3 * holes * r, 2 * makespan([SECONDS] * holes * r, w) + makespan([hard(SECONDS)] * holes * r, w),
		f"{holes} x {r} x {SECONDS} s, ours filled and kept, Fekete B")
	add("paula", 235 * r + ASSUMED["paula-polygons"], makespan([SECONDS] * 235 * r, w)
		+ makespan([hard(SECONDS)] * ASSUMED["paula-polygons"], w),
		f"ours 235 x {r} x {SECONDS} s; B on {ASSUMED['paula-polygons']} polygon-only x {SECONDS} s")
	open_ = ASSUMED["paula-open"]
	add("paula-long", open_ * (PAULA_SEEDS + 1), makespan([PAULA_ILS_SECONDS] * open_ * PAULA_SEEDS, w)
		+ makespan([LONG_SECONDS] * open_, w),
		f"assumes {open_} open (as after 60 s in 2026-10): {PAULA_SEEDS} ILS x {PAULA_ILS_SECONDS} s, B&B up to 24 h each")
	add("sao-paulo", 2, PAULA_ILS_SECONDS + LONG_SECONDS, f"ILS {PAULA_ILS_SECONDS} s, then B&B with "
		f"{SAO_PAULO_THREADS} threads alone, up to 24 h")
	n = 30
	add("smoothed", n * r + 2 * n + ASSUMED["smoothed-B-open"] + ASSUMED["smoothed-A-open"],
		makespan([SECONDS] * n * r, w) + makespan([hard(SECONDS)] * n, w)
		+ makespan([hard(EXTEND_SECONDS)] * ASSUMED["smoothed-B-open"], w) + n * hard(SECONDS)
		+ ASSUMED["smoothed-A-open"] * hard(EXTEND_SECONDS), f"6 instances x 5 variants; ours x {r}, B and A x 1 + 900 s")
	world = [WORLD_WHOLE_SECONDS] + [WORLD_SECONDS] * (ASSUMED["world"] - 1 + ASSUMED["world-holes"])
	add("world", len(world), makespan(world, w), f"{ASSUMED['world']} instances + {ASSUMED['world-holes']} with holes kept")
	sequences = len(SCALING_INSTANCES) * len(SCALING_SEEDS)
	add("scaling", sequences * len(SCALING_SIZES), makespan([SECONDS * len(SCALING_SIZES)] * sequences, w),
		f"{sequences} orders x up to {len(SCALING_SIZES)} sizes x {SECONDS} s")
	add("ablation", ABLATION_CASES * len(ABLATION_VARIANTS) * r,
		makespan([ABLATION_SECONDS] * ABLATION_CASES * len(ABLATION_VARIANTS) * r, w),
		f"{ABLATION_CASES} x {len(ABLATION_VARIANTS)} variants x {r} x {ABLATION_SECONDS} s")
	add("oracle-gurobi", 2 * CAPTURE_CASES, makespan([CAPTURE_SECONDS + 120] * CAPTURE_CASES, w)
		+ makespan([60] * CAPTURE_CASES, w), f"{CAPTURE_CASES} captures x {CAPTURE_SECONDS} s, then replays")
	from gomes_instances import SIZES, time_limit
	long = [GOMES_BNB_LONG_SECONDS] * 3
	short = [GOMES_BNB_SECONDS] * 3 * REPETITIONS * sum(size < GOMES_BNB_SIZE for size in SIZES)
	ils = [time_limit(size) for size in SIZES for _ in range(3 * GOMES_SEEDS)]
	add("gomes", len(long) + len(short) + len(ils), makespan(long + short + ils, w),
		f"ILS 45 x {GOMES_SEEDS} seeds x 10-360 s; B&B on 15, three of them up to {GOMES_BNB_LONG_SECONDS // 3600} h")
	add("summary", 0, 0)
	return rows


def print_plan(context: Context, steps: Sequence[str]) -> None:
	print(f"output: {context.out}\nworkers: {context.workers} (performance cores: "
		f"{len(context.cores) or 'no pinning here'}); Fekete A threads: {len(fekete_reference.performance_cpus())}")
	print(f"Gurobi (replay): {native_build.gurobi_home() or 'not found'}")
	if context.smoke:
		print("smoke: tiny subsets with limits of a few seconds; steps: " + ", ".join(steps))
		return
	print("Worst case: every run uses its whole limit (Fekete's runs until their kill at 1.5x); open sets of later phases")
	print("as in the earlier runs. 'Earlier' is what the same work took before, where known.")
	print(f"  {'step':<15}{'runs':>7}{'worst':>10}{'earlier':>10}  notes")
	worst = earlier = 0.0
	for row in plan(context):
		if row["step"] not in steps:
			continue
		done = " (done)" if (context.out / row["step"] / "done.json").exists() else ""
		worst += row["worst_s"]
		earlier += (row["earlier_h"] or row["worst_s"] / 3600)
		print(f"  {row['step']:<15}{row['runs']:>7}{row['worst_s'] / 3600:>9.1f}h"
			f"{(str(row['earlier_h']) + 'h') if row['earlier_h'] is not None else '–':>10}  {row['note']}"
			+ (f"; earlier: {row['earlier']}" if row["earlier"] else "") + done)
	print(f"  {'total':<15}{'':>7}{worst / 3600:>9.1f}h  ({worst / 86400:.1f} days; with the earlier times where known "
		f"and the worst case elsewhere: {earlier:.0f} h)")


# --------------------------------------------------------------------------- driver

STEPS: list[tuple[str, Callable[[Context], dict]]] = [
	("build", step_build),
	("check", step_check),
	("fekete-ours", step_fekete_ours),
	("fekete-theirs", step_fekete_theirs),
	("fekete-holes", step_fekete_holes),
	("paula", step_paula),
	("paula-long", step_paula_long),
	("sao-paulo", step_sao_paulo),
	("smoothed", step_smoothed),
	("world", step_world),
	("scaling", step_scaling),
	("ablation", step_ablation),
	("oracle-gurobi", step_oracle_gurobi),
	("gomes", step_gomes),
	("summary", write_summary),
]
assert [name for name, _ in STEPS] == STEP_NAMES


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(prog="tpp.py paper2-experiments", description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--profile", choices=sorted(PROFILES), help="a fixed set of steps (tspn: what paper 2 reports; "
		"gomes: only the comparison with Gomes et al., SBPO 2026)")
	parser.add_argument("--smoke", action="store_true", help="tiny subsets and limits of seconds (separate output directory)")
	parser.add_argument("--plan", action="store_true", help="print the steps, run counts and time estimates, and stop")
	parser.add_argument("--only", action="append", choices=STEP_NAMES, help="run only this step (repeatable)")
	parser.add_argument("--redo", action="append", choices=STEP_NAMES, default=[],
		help="run this step again from scratch even if it is done (repeatable)")
	parser.add_argument("--workers", type=int, help="parallel single-threaded runs (default: one per performance core)")
	parser.add_argument("--output", help="output directory (default: workspace/experiments/paper2/<host>-<commit>)")
	parser.add_argument("--foreground", action="store_true", help="run here instead of starting a detached job")
	parser.add_argument("--natural-earth", help=f"ne_50m_admin_0_countries.zip (default: workspace/regions/{NATURAL_EARTH})")
	parser.add_argument("--paula-source", help="the 235 npol-le-100 .dat files (default: third_party/paula-tspn/...)")
	args = parser.parse_args(argv)
	if args.profile and args.only:
		parser.error("--profile and --only are exclusive")
	if not args.profile and not args.only:
		parser.error("choose --profile tspn or the steps with --only")
	if args.profile:
		args.only = PROFILES[args.profile]
	if args.workers is not None and args.workers < 1:
		parser.error("--workers must be positive")
	return args


def main(argv: Sequence[str] | None = None) -> int:
	argv = list(sys.argv[1:] if argv is None else argv)
	args = parse(argv)
	if args.profile and not args.smoke and not args.plan:
		state = workspace.git_state()
		if state.get("dirty") is not False:
			raise SystemExit("--profile runs only on a committed tree (git status shows changes to tracked files): every "
				"number must come from one recorded revision. Commit, tag and run again (or use --smoke).")
	if not args.foreground and not args.plan:
		import jobs
		return jobs.main(["start", "--name", "paper2-experiments", "--", "paper2-experiments", "--foreground", *argv])
	context = Context(args)
	steps = [(name, function) for name, function in STEPS if name in args.only]
	if args.plan:
		print_plan(context, [name for name, _ in steps])
		return 0
	context.out.mkdir(parents=True, exist_ok=True)
	write_json(context.out / "plan.json", {"argv": argv, "git": workspace.git_state(), "tag": git_tag(),
		"machine": workspace.machine_state(), "workers": context.workers, "smoke": args.smoke,
		"steps": [name for name, _ in steps]})
	context.log(f"paper2-experiments: {context.out} ({context.workers} workers, revision "
		f"{(context.git.get('revision') or '?')[:10]}{' dirty' if context.git.get('dirty') else ''})")

	def interrupt(*_) -> None:
		raise KeyboardInterrupt

	signal.signal(signal.SIGTERM, interrupt)
	began = time.monotonic()
	try:
		for name, function in steps:
			done = context.out / name / "done.json"
			if name != "build" and not context.setup_ours:
				load_build(context)
			if done.exists() and name not in args.redo and name != "summary":
				context.log(f"{name}: done before, skipped")
				continue
			if name in REQUIRES and not (context.out / REQUIRES[name] / "done.json").exists():
				raise SystemExit(f"{name} needs step {REQUIRES[name]} first.")
			if name in args.redo and name not in ("build", "summary"):
				shutil.rmtree(context.out / name, ignore_errors=True)
			context.log(f"{name}: started")
			started = time.monotonic()
			result = function(context)
			result["seconds"] = round(time.monotonic() - started, 1)
			result["git"] = workspace.git_state()
			write_json(context.step_dir(name) / "done.json", result)
			context.log(f"{name}: done in {result['seconds']:.0f} s")
	except KeyboardInterrupt:
		context.log("interrupted; the finished runs are saved, and the same command resumes")
		return 130
	except (SystemExit, Exception) as error:  # the reason also goes to log.txt, not only to the job's output
		context.log(f"stopped: {type(error).__name__}: {error} (details: tpp.py jobs log paper2-experiments)")
		raise
	context.log(f"all steps done in {(time.monotonic() - began) / 3600:.2f} h; summary: {context.out / 'summary.json'}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
