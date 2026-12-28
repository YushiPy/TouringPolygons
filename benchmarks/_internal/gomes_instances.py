"""The 45 instances of Gomes, Marques, de Magalhães and dos Santos (SBPO 2026).

"A GPU-Accelerated Two-Level Hybrid Approach for the Traveling Salesperson Problem
with Non-Convex Neighborhoods", doi 10.59254/sbpo-2026-232968. Each instance has a
departure point, an arrival point and 15 to 2000 disjoint simple polygons (type A:
convex, B: mixed, C: non-convex), and asks for a shortest path between the two points
that visits every polygon, in a free order. The files are public (CC BY 4.0) and are
fetched at a fixed revision into the ignored workspace, never versioned here.
"""
from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import workspace

REPOSITORY = "https://github.com/IanOtoni/tspn-nonconvex-benchmark.git"
REVISION = "15185410b1991458c0828079d0d455f23c824a57"
SIZES = (15, 25, 35, 45, 60, 100, 150, 200, 250, 350, 500, 750, 1000, 1500, 2000)

# Table 2 of the paper, column MMAS+LS: the average cost of 10 runs, for types A, B, C.
PUBLISHED = {
	15: (4367.11, 4104.01, 3766.62), 25: (6366.02, 6464.48, 6927.79), 35: (10195.34, 9681.38, 7852.21),
	45: (11842.94, 12236.65, 11922.28), 60: (15942.84, 16061.23, 15954.22), 100: (25458.02, 24922.40, 25912.59),
	150: (40552.66, 42927.00, 41455.82), 200: (53372.35, 56279.58, 54699.94), 250: (66138.81, 65552.30, 65097.47),
	350: (91078.53, 89920.14, 91866.62), 500: (132315.42, 136240.57, 134658.55), 750: (202037.55, 201012.77, 203227.00),
	1000: (273431.31, 274935.71, 271911.24), 1500: (411805.13, 411151.82, 416064.94),
	2000: (564833.86, 561029.30, 556792.56)}


def published(size: int, kind: str) -> float:
	return PUBLISHED[size]["ABC".index(kind)]


def time_limit(size: int) -> int:
	"""Wall-clock limit of one of their runs, in seconds (Table 1 of the paper)."""
	return 10 if size <= 60 else 40 if size <= 350 else 180 if size <= 1000 else 360


def fetch(target: Path | None = None) -> Path:
	"""The checkout of the instances at REVISION, cloned when missing."""
	target = target or workspace.regions_dir() / "gomes-2026"
	if not (target / ".git").exists():
		target.parent.mkdir(parents=True, exist_ok=True)
		subprocess.run(["git", "clone", "--quiet", REPOSITORY, str(target)], check=True)
	subprocess.run(["git", "-C", str(target), "checkout", "--quiet", REVISION], check=True)
	changed = subprocess.run(["git", "-C", str(target), "status", "--porcelain"], check=True, capture_output=True, text=True)
	if changed.stdout.strip():
		raise SystemExit(f"{target} differs from revision {REVISION[:7]}:\n{changed.stdout}")
	return target


def parse(text: str) -> dict:
	lines = text.splitlines()
	name = lines[0].strip()
	start, target = (tuple(map(float, lines[row].split())) for row in (1, 2))
	count = int(lines[4])
	polygons = []
	for line in lines[5:5 + count]:
		values = line.split()
		numbers = list(map(float, values[1:]))
		if len(numbers) != 2 * int(values[0]):
			raise ValueError(f"{name}: a polygon has {len(numbers)} coordinates, expected {2 * int(values[0])}")
		polygons.append(list(zip(numbers[::2], numbers[1::2])))
	if len(polygons) != count or len(start) != 2 or len(target) != 2:
		raise ValueError(f"{name}: incomplete instance")
	return {"name": name, "start": start, "target": target, "polygons": polygons}


def load(directory: Path) -> dict[tuple[int, str], dict]:
	out = {}
	for path in sorted((directory / "instances").glob("*/*.txt")):
		match = re.fullmatch(r"[A-Z][a-z]+_(\d+)_([ABC])", path.stem)
		if match:
			out[int(match[1]), match[2]] = parse(path.read_text())
	missing = {(size, kind) for size in SIZES for kind in "ABC"} - set(out)
	if missing or any(len(item["polygons"]) != size for (size, _), item in out.items()):
		raise ValueError(f"unexpected instances in {directory}: missing {sorted(missing)}")
	return out


def validate(start, target, polygons, path, tolerance: float) -> dict:
	"""Independent check of a path: its ends, and every polygon met by one of its
	segments (validate_cycle's exact predicates, on the segments whose bounding box
	meets the polygon's; the distance to the whole path when none does)."""
	from unordered_validation import validate_cycle
	points = [tuple(map(float, point)) for point in path]
	if len(points) < 2 or not all(math.isfinite(value) for point in points for value in point):
		return {"valid": False, "status": "no path"}
	segments = [(a, b, min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1]))
		for a, b in zip(points, points[1:])]
	worst = 0.0
	for polygon in polygons:
		xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
		left, right, low, high = min(xs), max(xs), min(ys), max(ys)
		if not any(x0 <= right and x1 >= left and y0 <= high and y1 >= low
				and validate_cycle([polygon], [a, b], 0.0)["max_polygon_distance"] == 0
				for a, b, x0, x1, y0, y1 in segments):
			worst = max(worst, validate_cycle([polygon], points, 0.0)["max_polygon_distance"])
	ends = max(math.dist(points[0], start), math.dist(points[-1], target))
	return {"valid": worst <= tolerance and ends <= tolerance, "max_polygon_distance": worst, "end_distance": ends,
		"recomputed_length": math.fsum(math.dist(a, b) for a, b in zip(points, points[1:]))}
