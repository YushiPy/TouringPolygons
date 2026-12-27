"""Paper 1 (the CTPP), Section 4: cycles through random sequences of polygons,
by the boundary-anchor method (Algorithm S4.2 of the supplement, no sweeps)
against Gurobi's SOCP.

    python3 benchmarks/tpp.py paper1-cycles                 # starts a detached job
    python3 benchmarks/tpp.py paper1-cycles --plan          # sizes and output, nothing run
    python3 benchmarks/tpp.py paper1-cycles --smoke         # a few instances, minutes
    python3 benchmarks/tpp.py paper1-cycles --foreground --limit 200

Instances: for each of the 558 instances of Fekete et al. and each k in
{4, 8, 16, 32} not larger than its number of regions, k regions drawn with a
fixed seed (random.Random("paper1-cycles-<case>-<k>")), their exact convex
hulls, in a random cyclic order: 1638 cycles. --limit N keeps the first N
cases in name order (all their k), and states the cut in the summary.

Steps (each writes STEP/done.json; cycles resumes instance by instance):

  build    tpp-convex-cycle-sequences (with Gurobi)
  check    the corpus archive, and a one-triangle Gurobi solve
  cycles   ours (refine_contacts=false, gap zero, no polish; 3 repetitions,
           calls under 0.05 s repeated back to back) and Gurobi (unit
           normals, default parameters, one thread), one process per
           instance, --seconds caps each of our calls
  summary  summary.json and summary.md

Output: benchmarks/workspace/experiments/paper1-cycles/<host>-<commit>[-smoke]/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import native_build  # noqa: E402
import paper1_experiments as paper1  # noqa: E402
import workspace  # noqa: E402

KS = (4, 8, 16, 32)
REPETITIONS = 3
TOOL = "tpp-convex-cycle-sequences"


def hull(points) -> list[list[float]]:
	"""Counterclockwise convex hull of binary64 points, decided exactly
	(Fractions), without collinear vertices; the vertices stay binary64."""
	unique = sorted({(float(x), float(y)) for x, y in points})
	exact = {point: (Fraction(point[0]), Fraction(point[1])) for point in unique}

	def cross(o, a, b):
		(ox, oy), (ax, ay), (bx, by) = exact[o], exact[a], exact[b]
		return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)

	if len(unique) < 3:
		return [list(point) for point in unique]
	lower: list = []
	for point in unique:
		while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
			lower.pop()
		lower.append(point)
	upper: list = []
	for point in reversed(unique):
		while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
			upper.pop()
		upper.append(point)
	return [list(point) for point in lower[:-1] + upper[:-1]]


def cycle_instances(cases: dict, smoke: bool, limit: int | None) -> list[dict]:
	names = sorted(cases)
	if limit:
		names = names[:limit]
	instances = []
	for name in names:
		regions = cases[name].polygons
		for k in KS:
			if k > len(regions):
				continue
			rng = random.Random(f"paper1-cycles-{name}-{k}")
			chosen = rng.sample(range(len(regions)), k)
			rng.shuffle(chosen)  # the cyclic order
			instances.append({"name": f"{Path(name).stem}-k{k}", "case": name, "k": k, "regions": chosen,
				"polygons": [hull(regions[index]) for index in chosen]})
	if smoke:
		instances = [item for item in instances if item["k"] in (4, 8)][:8]
	return instances


class Context(paper1.Context):
	def __init__(self, args: argparse.Namespace):
		if not args.output:
			git = workspace.git_state()
			commit = (git.get("revision") or "unknown")[:7] + ("-dirty" if git.get("dirty") else "")
			label = f"{platform.node().split('.')[0]}-{commit}" + ("-anchors" if getattr(args, "anchor", None) else "") + \
				("-smoke" if args.smoke else "")
			args.output = str(workspace.experiments_dir() / "paper1-cycles" / label)
		super().__init__(args)


def power_state() -> str | None:
	"""macOS: the power source and Low Power Mode, which slows timings."""
	if platform.system() != "Darwin":
		return None
	try:
		battery = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()[:1]
		mode = [line.strip() for line in subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout.splitlines()
			if "powermode" in line or "lowpowermode" in line]
		return "; ".join(battery + mode)
	except OSError:
		return None


def build_environment(gurobi: bool = True) -> dict:
	"""What the paper states about the build and the machine (paper 1, start of
	Section 4): compiler and its version, release flags, GMP, Boost and Gurobi,
	from the CMake cache of the build (the Gurobi build when there is one), and
	the distribution and maximum clock."""
	cache = native_build.build_directory(gurobi=gurobi) / "CMakeCache.txt"
	values: dict = {}
	if cache.exists():
		for line in cache.read_text(errors="replace").splitlines():
			if ":" in line and "=" in line and not line.startswith(("//", "#")):
				key, rest = line.split(":", 1)
				values[key] = rest.split("=", 1)[1]
	def run(command):
		try:
			return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout.strip()
		except (OSError, subprocess.SubprocessError):
			return None
	compiler = values.get("CMAKE_CXX_COMPILER")
	out = {"cxx_compiler": compiler, "cxx_version": (run([compiler, "--version"]) or "").splitlines()[:1] if compiler else None,
		"cxx_flags_release": values.get("CMAKE_CXX_FLAGS_RELEASE"), "cxx_standard": values.get("TPP_CXX_STANDARD"),
		"boost_include": values.get("TPP_BOOST_INCLUDE_DIR"), "gmp_library": values.get("TPP_GMP_LIBRARY"),
		"gmp_include": values.get("TPP_GMP_INCLUDE_DIR")}
	header = Path(values.get("TPP_GMP_INCLUDE_DIR") or "/nonexistent") / "gmp.h"
	if header.exists():
		text = header.read_text(errors="replace")
		parts = [next((line.split()[-1] for line in text.splitlines() if line.startswith(f"#define {name} ")), "?")
			for name in ("__GNU_MP_VERSION", "__GNU_MP_VERSION_MINOR", "__GNU_MP_VERSION_PATCHLEVEL")]
		out["gmp_version"] = ".".join(parts)
	out["gurobi_version"] = gurobi_version(values.get("GUROBI_HOME") or native_build.gurobi_home()) if gurobi else None
	release = Path("/etc/os-release")
	if release.exists():
		out["os"] = next((line.split("=", 1)[1].strip('"') for line in release.read_text().splitlines()
			if line.startswith("PRETTY_NAME=")), None)
	lscpu = run(["lscpu"])
	if lscpu:
		out["cpu_max_mhz"] = next((line.split(":", 1)[1].strip() for line in lscpu.splitlines() if "max MHz" in line), None)
	# Paths inside the checkout (the fetched Boost headers, for example) are
	# written relative to it, so that saved summaries carry no home directory.
	root = str(Path(__file__).resolve().parents[2])
	return {key: value.replace(root, "<repo>") if isinstance(value, str) else value for key, value in out.items()}


def gurobi_version(home) -> str | None:
	"""Major.minor.technical, from gurobi_c.h of the installation the tools link."""
	header = Path(home or "/nonexistent") / "include" / "gurobi_c.h"
	if not header.exists():
		return None
	text = header.read_text(errors="replace")
	parts = [next((line.split()[2] for line in text.splitlines() if line.startswith(f"#define {name} ")), "?")
		for name in ("GRB_VERSION_MAJOR", "GRB_VERSION_MINOR", "GRB_VERSION_TECHNICAL")]
	return ".".join(parts)


def step_build(context: Context) -> dict:
	path = native_build.ensure_tools([TOOL], gurobi=True)[0]
	return {"tools": {TOOL: str(path)}, "environment": build_environment()}


def load_tools(context: Context) -> None:
	context.tools = {TOOL: native_build.tool_path(TOOL, gurobi=True),
		"tpp-convex-path-benchmark": native_build.tool_path("tpp-convex-path-benchmark", gurobi=True)}


def step_check(context: Context) -> dict:
	native_build.ensure_tools(["tpp-convex-path-benchmark"], gurobi=True)
	return paper1.step_check(context)


LARGE_KS = {"disjoint": (4, 8, 16, 32, 64), "intersecting": (4, 8, 16, 32, 64)}
LARGE_MS = (64, 512, 4096, 32768)
LARGE_SEEDS = 3


def exact_integers(polygons) -> list[list[tuple[int, int]]]:
	"""The binary64 vertices times one power of two that makes them all integers."""
	ratios = [[(x.as_integer_ratio(), y.as_integer_ratio()) for x, y in ((float(x), float(y)) for x, y in polygon)]
		for polygon in polygons]
	scale = max((ratio[1] for polygon in ratios for point in polygon for ratio in point), default=1)
	return [[(x[0] * (scale // x[1]), y[0] * (scale // y[1])) for x, y in polygon] for polygon in ratios]


def edge_separates(p, q, strict: bool) -> bool:
	"""Whether the line of some edge of p has q on its outer side, exactly: q may
	touch the line, unless strict. Both are convex and counterclockwise, with
	integer coordinates. One vertex of q farthest inwards follows the edges of p."""
	n, m = len(p), len(q)
	if n < 2:
		return False
	far = None
	for i in range(n):
		(ax, ay), (bx, by) = p[i], p[(i + 1) % n]
		dx, dy = bx - ax, by - ay
		if far is None or n < 3 or m < 3:
			far = max(range(m), key=lambda j: dx * q[j][1] - dy * q[j][0])
		else:
			while True:
				(ux, uy), (vx, vy) = q[far], q[(far + 1) % m]
				if dx * (vy - uy) - dy * (vx - ux) <= 0:
					break
				far = (far + 1) % m
		value = dx * (q[far][1] - ay) - dy * (q[far][0] - ax)
		if value < 0 or (value == 0 and not strict):
			return True
	return False


def meets_interior(p, q) -> bool:
	"""Whether q meets the interior of p (integer coordinates, exact). Two convex
	sets are separated by a line parallel to an edge of one of them."""
	return len(p) >= 3 and not edge_separates(p, q, False) and not edge_separates(q, p, False)


def has_eligible_polygon(polygons) -> bool:
	"""Whether some P_i has an interior that P_{i-1} or P_{i+1} misses (paper 1,
	Section 3.2), decided exactly on the binary64 vertices."""
	p = exact_integers(polygons)
	k = len(p)
	return any(not meets_interior(p[i], p[i - 1]) or not meets_interior(p[i], p[(i + 1) % k]) for i in range(k))


def have_common_point(polygons) -> bool:
	"""Whether all the polygons (at least three vertices each) have a common
	point, exactly: two opposite polygons that a line strictly separates, or
	Seidel's incremental linear program over the halfplanes of all the edges,
	with the lexicographic maximum of (x, y)."""
	p = exact_integers(polygons)
	k = len(p)
	for i in range(k // 2):
		if edge_separates(p[i], p[i + k // 2], True) or edge_separates(p[i + k // 2], p[i], True):
			return False
	# a x + b y <= c on the left of the edge from (px, py) in the direction (-b, a).
	planes = []
	for polygon in p:
		for (px, py), (qx, qy) in zip(polygon, polygon[1:] + polygon[:1]):
			a, b = qy - py, px - qx
			planes.append((a, b, a * px + b * py, px, py))
	random.Random(0).shuffle(planes)
	bound = 1 + max(abs(value) for polygon in p for point in polygon for value in point)
	planes[:0] = [(1, 0, bound, bound, 0), (0, 1, bound, 0, bound)]
	x, y, w = bound, bound, 1  # the point (x / w, y / w), w > 0
	for index, (a, b, c, px, py) in enumerate(planes):
		if a * x + b * y <= c * w:
			continue
		dx, dy = (-b, a) if (-b, a) > (0, 0) else (b, -a)
		low = high = None  # the parameter t of (px + t dx, py + t dy), as (numerator, denominator > 0)
		for a2, b2, c2, _, _ in planes[:index]:
			slope, room = a2 * dx + b2 * dy, c2 - a2 * px - b2 * py
			if slope == 0:
				if room < 0:
					return False
			elif slope > 0:
				if high is None or room * high[1] < high[0] * slope:
					high = (room, slope)
			elif low is None or -room * low[1] > low[0] * -slope:
				low = (-room, -slope)
		if low is not None and high is not None and low[0] * high[1] > high[0] * low[1]:
			return False
		x, y, w = px * high[1] + high[0] * dx, py * high[1] + high[0] * dy, high[1]
	return True


def ring_polygon(rng: random.Random, family: str, k: int, m: int, i: int) -> list[list[float]]:
	"""Polygon i of a ring of the second set, with the shift of its center."""
	spacing, wobble = paper1.FAMILIES[family]
	radius = spacing / (2 * math.sin(math.pi / k))
	angle = 2 * math.pi * i / k
	r = radius + (rng.uniform(-wobble, wobble) if family == "intersecting" else 0.0)
	return paper1.convex_polygon(rng, (r * math.cos(angle), r * math.sin(angle)),
		rng.uniform(0.6, 1.0), m, rng.uniform(0.5, 1.0), paper1.FINE_SCALE)


def ring_wants_eligible(k: int, m: int, seed: int) -> bool:
	"""The type of an intersecting ring (25/12): each k has six rings with an
	eligible polygon and six without, over the four m and the three seeds."""
	even = (LARGE_KS["intersecting"].index(k) + LARGE_MS.index(m)) % 2 == 0
	return seed in ((0, 1) if even else (0,))


def ring_polygons(family: str, k: int, m: int, seed: int) -> list[list[list[float]]]:
	"""One ring of the second set. An intersecting ring with an eligible polygon
	is generated whole until some polygon is eligible. In one without, each
	polygon is generated until its interior meets that of the previous one and,
	for the last, also that of the first. Either is generated again if all its
	polygons have a common point. All the attempts use one random sequence."""
	rng = random.Random(f"cycle-large-{family}-{k}-{m}-{seed}")
	if family == "disjoint":
		return [ring_polygon(rng, family, k, m, i) for i in range(k)]
	eligible = ring_wants_eligible(k, m, seed)
	while True:
		polygons: list = []
		for i in range(k):
			while True:
				polygon = ring_polygon(rng, family, k, m, i)
				neighbours = polygons[-1:] + (polygons[:1] if i == k - 1 else [])
				if eligible or all(meets_interior(*exact_integers([polygon, other])) for other in neighbours):
					break
			polygons.append(polygon)
		if has_eligible_polygon(polygons) == eligible and not have_common_point(polygons):
			return polygons


def ring_instance(prefix: str, family: str, k: int, m: int, seed: int) -> dict:
	return {"name": f"{prefix}-{family}-k{k}-m{m}-s{seed}", "case": f"{prefix}-{family}", "k": k,
		"family": family, "m": m, "regions": [], "polygons": ring_polygons(family, k, m, seed)}


def large_cycle_instances(smoke: bool) -> list[dict]:
	"""Cycles through polygons with many vertices (paper 1, the second set of
	instances): the polygons of paths-fine (hulls of m points on an ellipse,
	grid 2^-30) on a ring in cyclic order, consecutive centers 2.4 apart
	(disjoint, no radial shift) or 1.1 apart with a radial shift in [-0.3, 0.3]
	(intersecting, half of them with an eligible polygon since 25/12:
	ring_polygons). No ring has a common point."""
	ks = {"disjoint": (4, 8), "intersecting": (8,)} if smoke else LARGE_KS
	ms = (64, 512) if smoke else LARGE_MS
	instances = [ring_instance("large", family, k, m, seed) for family, family_ks in ks.items()
		for k in family_ks for m in ms for seed in range(1 if smoke and family == "disjoint" else LARGE_SEEDS)]
	if not smoke:
		count = sum(has_eligible_polygon(item["polygons"]) for item in instances if item["family"] == "intersecting")
		if count != 30:
			raise SystemExit(f"{count} intersecting rings with an eligible polygon, not 30")
	return instances


def step_cycles(context: Context, step: str = "cycles", config: str = "exact", large: bool = False,
		instances: list[dict] | None = None, anchor: str | None = None, seconds: float | None = None,
		repetitions: int | None = None) -> dict:
	"""config exact: gap zero (the paper's runs). tolerant: gap 1e-6 times the
	perimeter of the cycle through the polygons' vertex means, Gurobi's default
	scale, with Algorithm S4.2 in binary64 first (tpp-convex-cycle-sequences
	CONFIG); same instances and protocol."""
	directory = context.step_dir(step)
	if instances is None:
		instances = large_cycle_instances(context.smoke) if large else cycle_instances(context.cases(), context.smoke, context.args.limit)
	anchor = anchor or getattr(context.args, "anchor", None)
	seconds = seconds or context.args.seconds
	repetitions = 1 if context.smoke else (repetitions or REPETITIONS)
	plan = [{**{key: item[key] for key in ("name", "case", "k", "regions")}, "eligible": has_eligible_polygon(item["polygons"])}
		for item in instances]
	(directory / "plan.json").write_text(json.dumps(plan))
	tasks = []
	for item in sorted(instances, key=lambda item: -sum(len(polygon) for polygon in item["polygons"])):
		path = directory / "inputs" / f"{item['name']}.json"
		path.parent.mkdir(parents=True, exist_ok=True)
		path.write_text(json.dumps({"instances": [{"name": item["name"], "polygons": item["polygons"]}]}))
		rules = max(1, len((anchor or "eligible").split(",")))
		tasks.append({"command": [str(context.tools[TOOL]), str(path), str(repetitions),
			str(seconds), *([config] if config != "exact" or anchor else []), *([anchor] if anchor else [])],
			"stdout": directory / "results" / f"{item['name']}.jsonl",
			"timeout": repetitions * (rules + 1) * (seconds + 600)})
	failures = paper1.run_parallel(context, tasks, step)
	return {"instances": len(instances), "config": config, "large": large, "anchor": anchor,
		"limit": context.args.limit, "seconds_cap": seconds, "repetitions": repetitions,
		"with_eligible_polygon": sum(item["eligible"] for item in plan),
		"failures": failures, "git": workspace.git_state(), "power": power_state()}


# ----------------------------------------------------- paper 1, Section 4 (06/12)
# The review plan of 05/12: the components of the search (4.1), floating point
# against rational arithmetic (4.2), Gurobi (4.3, the cycles steps) and a grid
# in n and k (4.4). Every step uses the same tool, protocol and machine.

# The three configurations of Table tab:components. Until 11/12 the step also
# ran eligible-nocuts-noclosed, which the paper does not report, under a cap of
# 60 s that stopped ten calls without the closed-form steps (run
# dantzig-9979613, rerun without a limit in 014a01b). Since 11/12 the cap only
# guards against a hang, so that every call of the table ends in one run.
COMPONENT_RULES = "eligible,eligible-nocuts,eligible-noclosed"
ARITHMETIC_RULES = "eligible,eligible-rational"
COMPONENT_SECONDS = 4 * 3600.0
# How the effect of the cuts grows with m (review note in Section 4.2 of the 06/12 draft, now 4.3,
# 06/12): the rings with m = 4096, with and without the cuts, under a cap far
# above what any call needs, so that every call finishes.
COMPONENT_LARGE_RULES = "eligible,eligible-nocuts"
COMPONENT_LARGE_M = 4096
COMPONENT_LARGE_SECONDS = 12 * 3600.0
SCALING_KS = (4, 16, 64, 256, 1024)
SCALING_MS = (16, 128, 1024, 8192, 65536)
SCALING_MAX_VERTICES = 2 ** 21
# Past the grid of step scaling, where it stopped well within the cap (06/12): more
# and larger polygons, up to 2^23 points, one process at a time, since
# Gurobi's model grows with the number of edges.
SCALING_LIMIT_KS = (4, 16, 64, 256, 1024, 4096, 16384)
SCALING_LIMIT_MS = (16, 128, 1024, 8192, 65536, 524288)
SCALING_LIMIT_MAX_VERTICES = 2 ** 23
SCALING_LIMIT_WORKERS = 1


def ring_instances(prefix: str, ks, ms, seeds: int) -> list[dict]:
	"""The rings of large_cycle_instances with these k and m (both families)."""
	return [ring_instance(prefix, family, k, m, seed) for family in ("disjoint", "intersecting")
		for k in ks for m in ms for seed in range(seeds)]


def ring_instances_until_2026_12_11(prefix: str, ks, ms, seeds: int, max_vertices: int | None = None) -> list[dict]:
	"""The rings of the second set until the run of 2026-12-11, for any k and m
	(both families), without control of the eligible polygons. Kept for the TPPs
	with s = t (paths-anchored) and for the grids of earlier drafts."""
	import math
	instances = []
	for family in ("disjoint", "intersecting"):
		spacing, wobble = paper1.FAMILIES[family]
		for k in ks:
			for m in ms:
				if max_vertices and k * m > max_vertices:
					continue
				for seed in range(seeds):
					rng = random.Random(f"cycle-large-{family}-{k}-{m}-{seed}")
					radius = spacing / (2 * math.sin(math.pi / k))
					polygons = []
					for i in range(k):
						angle = 2 * math.pi * i / k
						r = radius + (rng.uniform(-wobble, wobble) if family == "intersecting" else 0.0)
						polygons.append(paper1.convex_polygon(rng, (r * math.cos(angle), r * math.sin(angle)),
							rng.uniform(0.6, 1.0), m, rng.uniform(0.5, 1.0), paper1.FINE_SCALE))
					instances.append({"name": f"{prefix}-{family}-k{k}-m{m}-s{seed}", "case": f"{prefix}-{family}", "k": k,
						"family": family, "m": m, "regions": [], "polygons": polygons})
	return instances


def section4_instances(context: Context, ring_ms) -> list[dict]:
	"""The corpus cycles and the rings with these m (k = 4 to 64, all seeds)."""
	corpus = cycle_instances(context.cases(), context.smoke, context.args.limit)
	if context.smoke:
		return corpus + ring_instances("large", (4, 8), (64,), LARGE_SEEDS)
	return corpus + ring_instances("large", LARGE_KS["disjoint"], ring_ms, LARGE_SEEDS)


def step_components(context: Context) -> dict:
	"""4.1: with and without the subgradient cuts and the closed-form steps,
	ours alone (solo), on the corpus and the rings with m <= 512."""
	return step_cycles(context, "components", "solo", instances=section4_instances(context, (64, 512)),
		anchor=COMPONENT_RULES, seconds=COMPONENT_SECONDS)


def step_components_large(context: Context) -> dict:
	"""4.1 continued: with and without the cuts on the rings with m = 4096
	(k = 4 to 64, three seeds, both families), ours alone, cap of twelve
	hours (one hour until 11/12), since without eligible polygons up to k
	boundaries are searched."""
	instances = (ring_instances("large", (4, 8), (512,), LARGE_SEEDS) if context.smoke
		else ring_instances("large", LARGE_KS["disjoint"], (COMPONENT_LARGE_M,), LARGE_SEEDS))
	return step_cycles(context, "components-large", "solo", instances=instances,
		anchor=COMPONENT_LARGE_RULES, seconds=COMPONENT_LARGE_SECONDS)


# The ten corpus cycles that the configuration without the closed-form steps
# did not solve within 60 s (run dantzig-9979613): review note of 08/12 asks
# for them without a time limit. Each ends in Step 3 (rational bisection); on
# the Mac the first took 77 s. The cap only guards against a hang.
NOCLOSED_UNSOLVED = ("bangkok_n010_seed1279-k8", "berlin_n010_seed1797-k4", "chicago_n005_seed9203-k4",
	"kuala_lumpur_n010_seed4184-k8", "melbourne_n010_seed3556-k4", "melbourne_n010_seed3556-k8",
	"mumbai_n015_seed1126-k4", "osaka_n005_seed1680-k4", "osaka_n010_seed5583-k8", "tokyo_n010_seed5766-k8")
NOCLOSED_SECONDS = 4 * 3600.0


def step_components_noclosed(context: Context) -> dict:
	"""4.2 continued: the ten cycles above without the closed-form steps and
	without a practical time limit (ours alone)."""
	corpus = cycle_instances(context.cases(), context.smoke, context.args.limit)
	names = set(NOCLOSED_UNSOLVED)
	instances = corpus[:2] if context.smoke else [item for item in corpus if item["name"] in names]
	if not context.smoke and len(instances) != len(names):
		raise SystemExit(f"components-noclosed: found {len(instances)} of {len(names)} cycles")
	return step_cycles(context, "components-noclosed", "solo", instances=instances,
		anchor="eligible-noclosed", seconds=NOCLOSED_SECONDS)


# Section 4.4 of the 08/12 draft (review note; Scalability, removed): does the time approach the bound of
# Corollary cor:cost when the cuts and the closed-form steps are off? The
# rings of the second set with m <= 4096 (k = 4 to 64, three seeds, both
# families), Algorithm 3.1 with a tolerance eps > 0 as in the corollary
# (config solo-width: eps is the tolerant gap, 1e-6 times the perimeter through
# the vertex means, as the width of the bisection; no early stop on the proved
# gap, no rational fallback), ours alone, without and with the two components. m = 32768 is left out: without the cuts it would take
# hours per call (m = 4096 took up to 238 s with the closed-form steps).
BOUND_RULES = "eligible-nocuts-noclosed,eligible"
BOUND_MS = (64, 512, 4096)
BOUND_SECONDS = 3600.0


def step_bound_grid(context: Context) -> dict:
	instances = (ring_instances_until_2026_12_11("large", (4, 8), (64,), 1) if context.smoke
		else ring_instances_until_2026_12_11("large", LARGE_KS["disjoint"], BOUND_MS, LARGE_SEEDS))
	return step_cycles(context, "bound-grid", "solo-width", instances=instances,
		anchor=BOUND_RULES, seconds=BOUND_SECONDS)


# Review note of 09/12 on Section 4.4: on the rings, Gurobi's objective
# never fell below the optimum and no visit point was outside its polygon,
# whereas on the first set both happened in about half and three quarters of
# the calls. Hypothesis (1), scale: the first set has coordinates above 1e5 and
# Gurobi's tolerances are absolute. The corpus cycles multiplied by a power of
# two into [-1, 1]^2 (exact in binary64; config scaled), ours and Gurobi once.
# Hypothesis (2), degeneracy, needs no step: every exact run reports
# vertex_contacts and coincident_contacts of its optimal tour.
def step_cycles_scaled(context: Context) -> dict:
	return step_cycles(context, "cycles-scaled", "scaled", repetitions=1)


# Neither hypothesis explained the difference on the Mac (09/12): scaled, the
# corpus still had about half below and three quarters outside, and the rings
# have most visit points at vertices too. What did change it: few vertices per
# polygon and a tour that turns sharply. Rings with m in {4, 8, 16, 64, 512},
# in ring order and with the polygons shuffled (a random cyclic order, as in
# the corpus); ours and Gurobi once (config uncertified).
FACTOR_MS = (4, 8, 16, 64, 512)


def step_cycles_factors(context: Context) -> dict:
	rings = ring_instances_until_2026_12_11("factors", (4, 8) if context.smoke else LARGE_KS["disjoint"], (8, 64) if context.smoke else FACTOR_MS,
		1 if context.smoke else LARGE_SEEDS)
	shuffled = []
	for item in rings:
		polygons = item["polygons"][:]
		random.Random(item["name"]).shuffle(polygons)
		shuffled.append({**item, "name": "shuffled-" + item["name"], "polygons": polygons})
	return step_cycles(context, "cycles-factors", "uncertified", instances=rings + shuffled, repetitions=1)


# Review note of 09/12 on the construction of the TPP: the method for the
# CTPP with each construction of the maps of its anchored TPPs (binary64 and
# the rational recoveries on intersecting polygons): ours, every cone first
# (Dror et al.), Tan and Jiang's, and ours on disjoint polygons with Tan and
# Jiang's on the others. The corpus and the rings with m <= 4096, ours alone.
CONSTRUCTION_RULES = "eligible,eligible-eager,eligible-tanjiang,eligible-tjint"


def step_cycles_constructions(context: Context) -> dict:
	return step_cycles(context, "cycles-constructions", "solo", instances=section4_instances(context, (64, 512, 4096)),
		anchor=CONSTRUCTION_RULES, seconds=COMPONENT_LARGE_SECONDS)


# The order of the boundaries without an eligible polygon (26/12): that of the input
# (the paper's run) against first those at which the shortest tour so far bends
# (eligible-lazy), the same with the pieces discarded by value and searched by turns
# and the exact cycle rebuilt from the geometry of a tour (eligible-geometry), and
# Gurobi, in turn in one process.
ORDER_RULES = "eligible,eligible-lazy,eligible-geometry"
ORDER_SECONDS = 100.0


def two_small_instance(position: str, k: int, m: int, seed: int) -> dict:
	"""Two small disjoint polygons and k - 2 large ones that contain the segment
	between them in the interior: none is eligible and an optimal tour bends only
	at the small ones, which are the last ones that are not consecutive (end) or
	the first (start)."""
	rng = random.Random(f"{k}-{m}-{seed}")
	small = [paper1.convex_polygon(rng, (side * 2.0, 0), rng.uniform(0.6, 1), m, rng.uniform(0.5, 1), paper1.FINE_SCALE)
		for side in (-1, 1)]
	polygons = []
	for _ in range(k - 2):
		center = (rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1))
		width, aspect = rng.uniform(2.0, 3.0), rng.uniform(0.6, 1)
		polygons.append(paper1.convex_polygon(rng, center, width / aspect, m, aspect, paper1.FINE_SCALE))
	first, second = (k - 3, k - 1) if position == "end" else (0, 2)
	polygons.insert(first, small[0])
	polygons.insert(second, small[1])
	if has_eligible_polygon(polygons) or have_common_point(polygons):
		raise SystemExit(f"two-small-{position}-k{k}-m{m}-s{seed}: an eligible polygon or a common point")
	return {"name": f"two-small-{position}-k{k}-m{m}-s{seed}", "case": f"two-small-{position}", "k": k,
		"regions": [], "polygons": polygons}


def scattered_instances(seed: int, count: int) -> list[dict]:
	"""Polygons of very different sizes and places, no eligible polygon and no
	common point."""
	import math
	rng = random.Random(seed)
	instances = []
	while len(instances) < count:
		k, m = rng.choice((4, 5, 6, 8, 12)), rng.choice((3, 4, 6, 12, 40))
		spread, (low, high) = rng.choice((1, 2, 3)), rng.choice(((0.3, 1), (0.5, 3), (0.2, 4)))
		polygons = []
		for i in range(k):
			for _ in range(60):
				polygon = paper1.convex_polygon(rng, (rng.uniform(-spread, spread), rng.uniform(-spread, spread)),
					math.exp(rng.uniform(math.log(low), math.log(high))), m, rng.uniform(0.4, 1), paper1.FINE_SCALE)
				neighbours = polygons[-1:] + (polygons[:1] if i == k - 1 else [])
				if len(polygon) >= 3 and all(meets_interior(*exact_integers([polygon, other])) for other in neighbours):
					polygons.append(polygon)
					break
			else:
				break
		if len(polygons) < k or has_eligible_polygon(polygons) or have_common_point(polygons):
			continue
		instances.append({"name": f"scattered-{seed}-{len(instances)}-k{k}-m{m}", "case": "scattered", "k": k,
			"regions": [], "polygons": polygons})
	return instances


def step_cycles_order(context: Context) -> dict:
	small = context.smoke
	instances = [two_small_instance(position, k, m, seed) for position in ("end", "start")
		for k in ((8,) if small else (8, 16, 32, 64)) for m in ((64,) if small else (64, 512, 4096))
		for seed in range(1 if small else 2)]
	instances += [item for seed in ((1, 2) if small else range(1, 9))
		for item in scattered_instances(seed, 5 if small else 400 if seed <= 2 else 300)]
	instances += large_cycle_instances(small) + cycle_instances(context.cases(), small, context.args.limit)
	return step_cycles(context, "cycles-order", "uncertified", instances=instances, anchor=ORDER_RULES, seconds=ORDER_SECONDS)


# The 30 rings of the paper without an eligible polygon (27/12), with the paper's
# protocol: the method of the paper's run, the order of the boundaries alone
# (eligible-lazy), the order and the exact cycle rebuilt from the geometry of a tour
# (eligible-rebuild), and these with the pieces discarded by value and searched by
# turns (eligible-geometry). Gurobi runs in the same process.
ORDER_RINGS_RULES = "eligible,eligible-lazy,eligible-rebuild,eligible-geometry"


def step_cycles_order_rings(context: Context) -> dict:
	instances = [item for item in large_cycle_instances(context.smoke) if not has_eligible_polygon(item["polygons"])]
	if not context.smoke and len(instances) != 30:
		raise SystemExit(f"{len(instances)} rings without an eligible polygon, not 30")
	return step_cycles(context, "cycles-order-rings", "exact", instances=instances, anchor=ORDER_RINGS_RULES)


def step_arithmetic(context: Context) -> dict:
	"""4.2: binary64 first against the whole method in rational arithmetic,
	on the corpus and the rings with m <= 512 (small and medium)."""
	return step_cycles(context, "arithmetic", "solo", instances=section4_instances(context, (64, 512)),
		anchor=ARITHMETIC_RULES)


def step_scaling(context: Context) -> dict:
	"""4.4: rings on a grid of k and m (k m <= 2^21), one seed, ours and Gurobi
	with the same cap, which stops each solver past it."""
	instances = (ring_instances_until_2026_12_11("scale", (4, 64), (16, 1024), 1) if context.smoke
		else ring_instances_until_2026_12_11("scale", SCALING_KS, SCALING_MS, 1, SCALING_MAX_VERTICES))
	return step_cycles(context, "scaling", "exact", instances=instances, repetitions=1 if not context.smoke else None)


def scaling_limit_instances(smoke: bool) -> list[dict]:
	"""The rings of the larger grid that the grid of step scaling does not have."""
	if smoke:
		return [item for item in ring_instances_until_2026_12_11("scale", (4, 128), (16, 2048), 1, 2 ** 12)
			if not (item["k"] in (4, 64) and item["m"] in (16, 1024))]
	in_scaling = lambda item: (item["k"] in SCALING_KS and item["m"] in SCALING_MS
		and item["k"] * item["m"] <= SCALING_MAX_VERTICES)
	return [item for item in ring_instances_until_2026_12_11("scale", SCALING_LIMIT_KS, SCALING_LIMIT_MS, 1, SCALING_LIMIT_MAX_VERTICES)
		if not in_scaling(item)]


def step_scaling_limit(context: Context) -> dict:
	"""Section 4.4 of the 08/12 draft (Scalability, not in the submitted paper), continued: where the method stops solving within the cap, with Gurobi
	under the same cap; one seed, one repetition, one process at a time (the
	instances of 2^23 points take tens of gigabytes with Gurobi; four at once
	were killed by the system on dantzig, run dantzig-a4104b7). Gurobi's points
	are not certified ("uncertified"): that section compared the two solvers'
	times only, and certifying took 1000 s at k = 4096."""
	workers = context.workers
	context.workers = min(workers, SCALING_LIMIT_WORKERS)
	try:
		return step_cycles(context, "scaling-limit", "uncertified", instances=scaling_limit_instances(context.smoke),
			repetitions=1 if not context.smoke else None)
	finally:
		context.workers = workers


RULE_FIELDS = ("anchored", "probes", "closed_form", "pieces", "pieces_cut", "piece_ends", "piece_ends_evaluated",
	"pieces_searched", "rational_anchored", "rational_probes", "rational_cycle_recoveries", "rational_anchor_recoveries")


def eligible_by_name(out: Path, step: str) -> dict:
	"""Name of each instance of the step -> whether it has an eligible polygon."""
	path = out / step / "plan.json"
	return {item["name"]: item["eligible"] for item in json.loads(path.read_text()) if "eligible" in item} if path.exists() else {}


def write_rules_per_instance(out: Path, step: str, target: Path) -> int:
	"""One row per instance and rule: median time over the repetitions, the
	status and the counters of the first repetition, and the bounds of the exact
	certificate (binary64 roundings of its lower and upper bounds, empty when
	the call did not return exact contacts), so that the lengths of the rules
	can be compared from this file alone."""
	import csv
	by: dict = {}
	for row in paper1.jsonl(sorted((out / step / "results").glob("*.jsonl"))):
		by.setdefault((row["name"], row.get("anchor_rule", "eligible")), []).append(row)
	with target.open("w", newline="") as file:
		writer = csv.writer(file, lineterminator="\n")
		writer.writerow(["name", "k", "n", "largest", "rule", "ms", "status", "step", "exact", *RULE_FIELDS,
			"exact_lower", "exact_upper", "eligible"])
		eligible = eligible_by_name(out, step)
		for (name, rule) in sorted(by):
			reps = by[(name, rule)]
			ours = reps[0]["ours"]
			writer.writerow([name, reps[0]["k"], reps[0]["vertices"], reps[0]["largest"], rule,
				f"{paper1.median(row['ours']['mean'] for row in reps) * 1e3:.6g}", STATUS.get(ours["status"], ours["status"]),
				ours.get("step"), ours.get("exact"), *(ours.get(field, "") for field in RULE_FIELDS),
				# The rational implementation reports its exact bounds as lower and upper.
				*(paper1.number(ours.get(f"exact_{bound}", ours.get(bound)) if ours.get("exact") else None, 17)
					for bound in ("lower", "upper")), eligible.get(name, "")])
	return len(by)


def summarize_rules(out: Path, step: str) -> dict | None:
	"""Per rule and instance set (corpus, rings): instances, exact, interrupted,
	geometric mean and total of the times, and the summed counters."""
	rows = paper1.jsonl(sorted((out / step / "results").glob("*.jsonl")))
	if not rows:
		return None
	by: dict = {}
	for row in rows:
		by.setdefault((row["name"], row.get("anchor_rule", "eligible")), []).append(row)
	groups: dict = {}
	for (name, rule), reps in by.items():
		kind = "rings" if name.startswith(("large-", "scale-")) else "corpus"
		groups.setdefault((rule, kind), []).append((paper1.median(r["ours"]["mean"] for r in reps), reps[0]["ours"]))
	summary: dict = {}
	for (rule, kind), items in sorted(groups.items()):
		entry = {"instances": len(items), "exact": sum(1 for _, o in items if o.get("exact")),
			"interrupted": sum(1 for _, o in items if o["status"] == 6),
			"geomean_ms": (paper1.geometric_mean(t * 1e3 for t, _ in items if t > 0) or 0),
			"total_s": sum(t for t, _ in items)}
		for field in RULE_FIELDS:
			entry[field] = sum(o.get(field, 0) or 0 for _, o in items)
		summary.setdefault(rule, {})[kind] = entry
	return summary

# --------------------------------------------------------------------------- summary

STATUS = {0: "InvalidInput", 1: "UnsupportedIntersection", 2: "Optimal", 3: "FloatingPointLimit", 4: "OracleFailure",
	5: "CertifiedBound", 6: "Interrupted", 7: "ProposalLimit", 8: "GapClosed",
	9: "ToleranceReached"}


def summarize_cycles(rows: list[dict]) -> dict:
	"""Per k and overall. Time per instance: the median over repetitions of our
	mean and of Gurobi's total; the speed is their ratio, in geometric mean."""
	by_instance: dict = {}
	for row in rows:
		by_instance.setdefault(row["name"], []).append(row)
	groups: dict = {}
	for name, repetitions in by_instance.items():
		groups.setdefault(repetitions[0]["k"], []).append(repetitions)
	groups["all"] = [repetitions for group in list(groups.values()) for repetitions in group]
	out = {}
	for key, instances in sorted(groups.items(), key=lambda item: (isinstance(item[0], str), item[0])):
		calls = [row for repetitions in instances for row in repetitions]
		first = [repetitions[0] for repetitions in instances]
		ours = [paper1.median(row["ours"]["mean"] for row in repetitions) for repetitions in instances]
		gurobi = [paper1.median(paper1.gurobi_total(row) for row in repetitions) for repetitions in instances]
		exact = [row for row in first if row["ours"]["exact"]]
		# Gurobi's objective against our proved lower bound L, per call.
		below = []
		errors = []
		for row in calls:
			lower, objective = row["ours"].get("exact_lower"), row["gurobi"].get("objective")
			if lower is None or objective is None or not row["ours"]["exact"]:
				continue
			errors.append(abs(objective - lower) / max(1e-300, abs(lower)) if lower else abs(objective))
			if objective < lower:
				below.append((lower - objective) / max(1.0, abs(lower)))
		with_exact = sum(1 for row in calls if row["ours"]["exact"] and row["gurobi"].get("objective") is not None)
		# Every call against its requested gap (zero in the exact runs), and Gurobi
		# against our proved lower bound, exact or outward-rounded.
		within = sum(1 for row in calls if row["ours"]["exact"] or (row["ours"].get("upper") is not None
			and row["ours"].get("lower") is not None and row["ours"]["upper"] - row["ours"]["lower"] <= row.get("gap", 0.0)))
		below_proved = []
		for row in calls:
			lower = row["ours"].get("exact_lower") if row["ours"]["exact"] else row["ours"].get("lower")
			objective = row["gurobi"].get("objective")
			if lower is not None and objective is not None and objective < lower:
				below_proved.append((lower - objective) / max(1.0, abs(lower)))
		entry = {
			"instances": len(instances), "calls": len(calls),
			"config": first[0].get("config", "exact") if first else None,
			"calls_within_gap": within,
			"gurobi_below_proved_lower": {"calls": len(below_proved), "share": len(below_proved) / len(calls) if calls else None,
				"max_relative": max(below_proved) if below_proved else 0.0},
			"vertices_median": paper1.median(row["vertices"] for row in first),
			"status": paper1.count_by(STATUS.get(row["ours"]["status"], str(row["ours"]["status"])) for row in first),
			"exact_optimal": len(exact),
			"step": paper1.count_by(row["ours"]["step"] for row in first),
			"step2_share": (sum(1 for row in exact if row["ours"]["step"] == 2) / len(exact)) if exact else None,
			"step3_share": (sum(1 for row in exact if row["ours"]["step"] == 3) / len(exact)) if exact else None,
			"ours_median_s": paper1.median(ours), "ours_max_s": max(value for value in ours if value is not None) if ours else None,
			"gurobi_median_s": paper1.median(gurobi),
			# Building the model and optimize() alone (medians per instance, then
			# over the instances); gurobi_median_s is the total around both.
			"gurobi_build_median_s": paper1.median(paper1.gurobi_part(repetitions, "build") for repetitions in instances),
			"gurobi_optimize_median_s": paper1.median(paper1.gurobi_part(repetitions, "optimize") for repetitions in instances),
			"gurobi_over_ours_geomean": paper1.geometric_mean(g / o for g, o in zip(gurobi, ours) if g and o),
			"gurobi_faster_instances": sum(1 for g, o in zip(gurobi, ours) if g and o and g < o),
			"gurobi_status": paper1.count_by(row["gurobi"]["status"] for row in first),
			"gurobi_below_L": {"calls": len(below), "of": with_exact, "share": len(below) / with_exact if with_exact else None,
				"max_relative": max(below) if below else 0.0},
			"gurobi_relative_error": {"median": paper1.median(errors), "max": max(errors) if errors else None},
			# Gurobi's visit points tested exactly against their polygons (08/12):
			# calls with a point outside, and the largest distance of such a point
			# to its polygon over our length (the exact optimum in the exact mode).
			"gurobi_outside": outside_summary(calls),
			"anchored_tpps": {"median": paper1.median(row["ours"]["anchored"] for row in first),
				"max": max((row["ours"]["anchored"] for row in first), default=None),
				"total": sum(row["ours"]["anchored"] for row in first)},
			"bisection_probes": {"median": paper1.median(row["ours"]["probes"] for row in first),
				"max": max((row["ours"]["probes"] for row in first), default=None),
				"total": sum(row["ours"]["probes"] for row in first)},
			"rational_anchor_recoveries": {"instances": sum(1 for row in first if row["ours"]["rational_anchor_recoveries"]),
				"total": sum(row["ours"]["rational_anchor_recoveries"] for row in first)},
			# The exact baseline: Gurobi's points rebuilt and certified exactly
			# (exact runs only); its time is Gurobi's plus the certification.
			"gurobi_certified": certified_summary(instances, ours),
			"rational_search": {"instances": sum(1 for row in first if row["ours"]["rational_cycle_recoveries"]),
				"anchored_total": sum(row["ours"]["rational_anchored"] for row in first),
				"probes_total": sum(row["ours"]["rational_probes"] for row in first)},
		}
		out[str(key)] = entry
	return out


def outside_summary(calls: list) -> dict | None:
	tested = [row for row in calls if "outside" in row["gurobi"]]
	if not tested:
		return None
	relative = [row["gurobi"]["max_outside_distance"] / abs(row["ours"]["upper"]) for row in tested
		if row["gurobi"]["outside"] and row["ours"].get("upper")]
	return {"calls": len(tested), "outside": sum(1 for row in tested if row["gurobi"]["outside"]),
		"share": sum(1 for row in tested if row["gurobi"]["outside"]) / len(tested),
		"max_relative_distance": max(relative) if relative else 0.0,
		"median_relative_distance": paper1.median(relative) if relative else None}


def certified_summary(instances: list, ours: list) -> dict | None:
	"""Gurobi with our certificate: how many of Gurobi's answers were rebuilt
	into a certified optimal cycle, and the time of Gurobi plus the
	certification against ours (medians per instance, geometric mean)."""
	rows = [[row for row in repetitions if row["gurobi"].get("certified")] for repetitions in instances]
	if not any(rows):
		return None
	certified = sum(1 for repetitions in rows if repetitions and repetitions[0]["gurobi"]["certified"]["status"] == 2)
	baseline = [paper1.median(paper1.gurobi_total(row) + row["gurobi"]["certified"]["mean"] for row in repetitions)
		if repetitions else None for repetitions in rows]
	pairs = [(b, o) for b, o, repetitions in zip(baseline, ours, rows)
		if b and o and repetitions and repetitions[0]["gurobi"]["certified"]["status"] == 2]
	return {"instances": sum(1 for repetitions in rows if repetitions), "certified_optimal": certified,
		"certify_median_s": paper1.median(paper1.median(row["gurobi"]["certified"]["mean"] for row in repetitions)
			for repetitions in rows if repetitions),
		"baseline_over_ours_geomean_certified": paper1.geometric_mean(b / o for b, o in pairs),
		"baseline_faster_certified": sum(1 for b, o in pairs if b < o)}


def summarize_large(rows: list[dict], eligible: dict | None = None) -> dict:
	"""The large cycles per family and k (name large-FAMILY-kK-mM-sS), and per
	family and m, with the summary of summarize_cycles in each group. With
	eligible (eligible_by_name), also the disjoint rings and the intersecting
	ones with and without an eligible polygon."""
	out = {}
	for key in ("k", "m"):
		groups: dict = {}
		for row in rows:
			parts = row["name"].split("-")
			family, k, m = parts[1], int(parts[2][1:]), int(parts[3][1:])
			groups.setdefault(f"{family}-{key}{k if key == 'k' else m}", []).append(row)
		for name, group in groups.items():
			out[name] = summarize_cycles(group)["all"]
	groups = {}
	for row in rows if eligible else []:
		family = row["name"].split("-")[1]
		groups.setdefault(family if family == "disjoint" else
			f"{family}-{'with' if eligible[row['name']] else 'without'}-eligible", []).append(row)
	for name, group in groups.items():
		out[name] = summarize_cycles(group)["all"]
	out["all"] = summarize_cycles(rows)["all"]
	return out


def write_per_instance(out: Path, target: Path, step: str = "cycles") -> int:
	"""One row per instance: medians of the repetitions; gurobi_minus_L_rel is
	(objective - L) / max(1, L), with L our lower bound (exact when the call
	returned exact contacts, outward-rounded otherwise)."""
	import csv
	by: dict = {}
	for row in paper1.jsonl(sorted((out / step / "results").glob("*.jsonl"))):
		by.setdefault(row["name"], []).append(row)
	with target.open("w", newline="") as file:
		writer = csv.writer(file, lineterminator="\n")
		writer.writerow(["name", "k", "n", "step", "ours_ms", "gurobi_ms", "gurobi_build_ms", "gurobi_optimize_ms",
			"gurobi_status", "gurobi_minus_L_rel", "anchored", "probes", "rational_anchor_recoveries",
			"certified_status", "certify_ms", "ours_upper", "ours_exact_upper", "gurobi_outside",
			"gurobi_outside_rel", "vertex_contacts", "coincident_contacts", "scale", "eligible"])
		eligible = eligible_by_name(out, step)
		for name in sorted(by):
			reps = by[name]
			ours, gurobi = reps[0]["ours"], reps[0]["gurobi"]
			lower = ours.get("exact_lower") if ours.get("exact") else ours.get("lower")
			objective = gurobi.get("objective")
			gap = "" if lower is None or objective is None else f"{(objective - lower) / max(1.0, abs(lower)):.3g}"
			writer.writerow([name, reps[0]["k"], reps[0]["vertices"], ours["step"],
				f"{paper1.median(row['ours']['mean'] for row in reps) * 1e3:.4g}",
				f"{paper1.median(paper1.gurobi_total(row) for row in reps) * 1e3:.4g}",
				*(paper1.number(paper1.milliseconds(paper1.gurobi_part(reps, part)), 4) for part in ("build", "optimize")),
				gurobi["status"], gap, ours["anchored"], ours["probes"], ours["rational_anchor_recoveries"],
				gurobi["certified"]["status"] if gurobi.get("certified") else "",
				f"{paper1.median(row['gurobi']['certified']['mean'] for row in reps) * 1e3:.4g}" if gurobi.get("certified") else "",
				# Our length (binary64 upper bound; the tolerant mode's answer) and the
				# exact optimum when known; Gurobi's points outside their polygons, the
				# largest count and relative distance over the repetitions.
				paper1.number(ours.get("upper"), 17), paper1.number(ours.get("exact_upper") if ours.get("exact") else None, 17),
				max((row["gurobi"].get("outside", 0) for row in reps), default="") if "outside" in gurobi else "",
				f"{max(row['gurobi']['max_outside_distance'] for row in reps) / abs(ours['upper']):.3g}"
				if "outside" in gurobi and ours.get("upper") else "",
				ours.get("vertex_contacts", ""), ours.get("coincident_contacts", ""), reps[0].get("scale", ""),
				eligible.get(name, "")])
	return len(by)


def summarize_anchors(context: Context) -> dict | None:
	"""--anchor runs: per step and anchor rule, the cycle summary, and against
	the first rule the per-cycle time ratios and the tail."""
	if not getattr(context.args, "anchor", None):
		return None
	rules = context.args.anchor.split(",")
	out = {}
	for step in ("cycles", "cycles-tolerant"):
		rows = paper1.jsonl(sorted((context.out / step / "results").glob("*.jsonl")))
		if not rows:
			continue
		by_rule: dict = {}
		for row in rows:
			by_rule.setdefault(row.get("anchor_rule", "eligible"), []).append(row)
		times = {rule: {} for rule in by_rule}
		for rule, group in by_rule.items():
			reps: dict = {}
			for row in group:
				reps.setdefault(row["name"], []).append(row["ours"]["mean"])
			times[rule] = {name: paper1.median(values) for name, values in reps.items()}
		base = times.get(rules[0], {})
		entry = {}
		for rule in rules:
			t = times.get(rule, {})
			names = [name for name in t if name in base and t[name] and base[name]]
			entry[rule] = {"summary": summarize_cycles(by_rule.get(rule, []))["all"] if by_rule.get(rule) else None,
				"total_s": sum(t.values()), "max_s": max(t.values()) if t else None,
				"over_50ms": sum(1 for value in t.values() if value > 0.05),
				"geomean_over_first": paper1.geometric_mean(t[name] / base[name] for name in names),
				"slower_2x": {"cycles": sum(1 for name in names if t[name] > 2 * base[name]),
					"extra_s": sum(t[name] - base[name] for name in names if t[name] > 2 * base[name])},
				"faster_2x": {"cycles": sum(1 for name in names if t[name] < base[name] / 2),
					"saved_s": sum(base[name] - t[name] for name in names if t[name] < base[name] / 2)}}
		out[step] = entry
	return out


def write_summary(context: Context) -> dict:
	anchors = summarize_anchors(context)
	if anchors is not None:
		summary = {"output": str(context.out), "machine": workspace.machine_state(), "git": workspace.git_state(),
			"power": power_state(), "anchor": context.args.anchor, "anchors": anchors}
		(context.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
		lines = [f"# Paper 1 cycles, anchor rules: {context.out.name}", ""]
		for step, entry in anchors.items():
			lines += [f"## {step}", "", "| rule | total s | max ms | > 50 ms | geomean vs first | slower 2x (extra s) | faster 2x (saved s) |",
				"|---|---|---|---|---|---|---|"]
			for rule, value in entry.items():
				lines.append(f"| {rule} | {value['total_s']:.2f} | {(value['max_s'] or 0) * 1e3:.1f} | {value['over_50ms']} | "
					f"{value['geomean_over_first'] or 0:.3f} | {value['slower_2x']['cycles']} ({value['slower_2x']['extra_s']:.2f}) | "
					f"{value['faster_2x']['cycles']} ({value['faster_2x']['saved_s']:.2f}) |")
			lines.append("")
		(context.out / "summary.md").write_text("\n".join(lines))
		return {"anchors": list(anchors)}
	rows = paper1.jsonl(sorted((context.out / "cycles" / "results").glob("*.jsonl")))
	cycles_done = context.out / "cycles" / "done.json"
	summary = {"output": str(context.out), "machine": workspace.machine_state(), "git": workspace.git_state(),
		"power": power_state(), "smoke": context.smoke,
		"cycles_step": json.loads(cycles_done.read_text()) if cycles_done.exists() else None,
		"cycles": summarize_cycles(rows) if rows else None}
	(context.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
	lines = [f"# Paper 1 cycles: {context.out.name}", ""]
	for key, value in summary.items():
		lines += [f"## {key}", "", "```json", json.dumps(value, indent=1, default=str), "```", ""]
	(context.out / "summary.md").write_text("\n".join(lines))
	if rows:
		write_per_instance(context.out, context.out / "cycles-per-instance.csv")
	return {"rows": len(rows)}


def write_section4(context: Context, summary: dict) -> None:
	"""The Section 4 steps, when they ran: per-instance CSVs and their summaries."""
	for step in ("components", "components-large", "components-noclosed", "arithmetic", "bound-grid", "cycles-constructions"):
		if (context.out / step / "results").exists():
			write_rules_per_instance(context.out, step, context.out / f"{step}-per-instance.csv")
			summary[step.replace("-", "_")] = summarize_rules(context.out, step)
	for step in ("scaling", "scaling-limit"):
		if (context.out / step / "results").exists():
			write_per_instance(context.out, context.out / f"{step}-per-instance.csv", step)
			write_rules_per_instance(context.out, step, context.out / f"{step}-counters-per-instance.csv")
			summary[step.replace("-", "_")] = summarize_rules(context.out, step)
	build = context.out / "build" / "done.json"
	if build.exists():
		summary["environment"] = json.loads(build.read_text()).get("environment")


STEPS: list[tuple[str, Callable[[Context], dict]]] = [
	("build", step_build),
	("check", step_check),
	("cycles", step_cycles),
	("cycles-tolerant", lambda context: step_cycles(context, "cycles-tolerant", "tolerant")),
	("summary", write_summary),
]


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(prog="tpp.py paper1-cycles", description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--smoke", action="store_true", help="a few instances (separate output directory)")
	parser.add_argument("--plan", action="store_true", help="print the sizes and output directory, and stop")
	parser.add_argument("--only", action="append", choices=[name for name, _ in STEPS], help="run only this step (repeatable)")
	parser.add_argument("--redo", action="append", choices=[name for name, _ in STEPS], default=[],
		help="run this step again even if it is done (repeatable)")
	parser.add_argument("--workers", type=int, help="parallel processes (default: one per physical core)")
	parser.add_argument("--limit", type=int, help="only the first N corpus cases in name order (all their k)")
	parser.add_argument("--seconds", type=float, default=600.0, help="cap on each of our calls (default 600)")
	parser.add_argument("--output", help="output directory (default: workspace/experiments/paper1-cycles/<host>-<commit>)")
	parser.add_argument("--foreground", action="store_true", help="run here instead of starting a detached job")
	parser.add_argument("--archive", help="the 558-case archive (default: the copy in third_party/tspn-socg, else the upstream checkout of fekete-setup)")
	parser.add_argument("--tolerant", action="store_true", help="also run the tolerant mode (step cycles-tolerant)")
	parser.add_argument("--anchor", help="anchor rules of Algorithm 3.1 (Step 1), comma-separated, alternated per cycle in one "
		"process (tpp-convex-cycle-sequences ANCHOR: eligible, the default, or every, with -peredge and -reflect), e.g. every-peredge-reflect,eligible; the summary compares them with the first")
	return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
	args = parse(argv)
	if not args.foreground and not args.plan:
		import jobs
		return jobs.main(["start", "--name", "paper1-cycles", "--", "paper1-cycles", "--foreground",
			*(argv if argv is not None else sys.argv[1:])])
	context = Context(args)
	steps = [(name, function) for name, function in STEPS if (not args.only or name in args.only)
		and (name != "cycles-tolerant" or args.tolerant)]
	if args.plan:
		instances = cycle_instances(context.cases(), args.smoke, args.limit)
		print(f"output: {context.out}\nworkers: {context.workers}\ncycles: {len(instances)} instances "
			f"({paper1.count_by(item['k'] for item in instances)} by k), {REPETITIONS} repetitions, cap {args.seconds} s")
		for name, _ in steps:
			print(f"  {name}{' (done)' if (context.out / name / 'done.json').exists() else ''}")
		return 0
	context.out.mkdir(parents=True, exist_ok=True)
	(context.out / "plan.json").write_text(json.dumps({"argv": list(argv or sys.argv[1:]), "git": workspace.git_state(),
		"machine": workspace.machine_state(), "power": power_state(), "workers": context.workers, "smoke": args.smoke,
		"limit": args.limit, "seconds": args.seconds, "steps": [name for name, _ in steps]}, indent=2) + "\n")
	context.log(f"paper1-cycles: {context.out} ({context.workers} workers; {power_state()})")
	began = time.monotonic()
	for name, function in steps:
		done = context.out / name / "done.json"
		if done.exists() and name not in args.redo and name != "summary":
			context.log(f"{name}: done before, skipped")
			if name == "check":
				license_file = json.loads(done.read_text()).get("license_file")
				if license_file:
					os.environ["GRB_LICENSE_FILE"] = license_file
			continue
		if name in args.redo and name not in ("build", "summary"):
			import shutil
			shutil.rmtree(context.out / name, ignore_errors=True)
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
