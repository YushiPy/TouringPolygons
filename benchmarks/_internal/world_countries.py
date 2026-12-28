"""World map TSPN instances from Natural Earth admin-0 countries.

Reads one or more ``ne_<scale>_admin_0_countries.zip`` archives (Natural
Earth 5.1.1, public domain) and writes a ``tspn-benchmark --inputs`` file with
closed-tour instances: the whole map of each scale and, on request, its
continents and subregions (Natural Earth's ``CONTINENT`` and ``SUBREGION``
fields) and the unions Americas and Afro-Eurasia. Each country is one region:
the union of its kept parts (exterior rings), each with its holes, in the
general form of
``benchmarks/_internal/regions.py`` (``docs/algorithms/tspn.md``, "Holes and
disconnected regions"). It also writes ``polygons-<scale>.csv`` (one row per
country), ``holes-<scale>.csv`` (one row per hole and instance) and
``manifest.json`` (SHA-256 of the archives, counts per instance).

Conversion:

- countries: the home feature of each sovereignty (``ADMIN == SOVEREIGNT``),
  which includes Taiwan as its own unit in Natural Earth's default point of
  view, minus ``Indeterminate`` features (Antarctica and unclaimed areas),
  plus Palestine and Western Sahara; dependencies are left out;
- parts: the exterior rings of at least ``--min-part-km2`` (always the
  largest), plus every part that lies in a hole of another selected country
  (an enclave or exclave, such as Oman's Madha in the United Arab Emirates);
  island countries (no part within 2 km of another Natural Earth feature)
  whose kept area is below ``--min-island-km2`` are left out;
- holes: every hole of a kept part, whatever it contains. The solver fills a
  hole as soon as one other region lies outside it (a bounding-box test; see
  "Removing holes no tour needs" in docs/algorithms/tspn.md), so with three or
  more countries an enclave such as Lesotho does not keep its hole; the counts
  give the holes, the holes not filled and the holes another region enters;
- Equal Earth (EPSG:8857, WGS 84, central meridian 0), in metres, translated
  by the lower-left corner of the bounding box of the whole map, so the subsets
  share the coordinates of the whole map;
- a source polygon that is not valid is repaired with Shapely's
  ``make_valid`` and its largest part kept;
- topology-preserving Douglas-Peucker (Shapely) on each part with its holes,
  with one fixed tolerance; a result whose rings are not simple, whose holes
  are not strictly inside the outer ring and pairwise disjoint, or that lost a
  hole is retried with half the tolerance.

Parts of different countries are simplified independently, so neighbouring
countries may overlap or leave slivers along their borders, which the TSPN
allows. The tour minimises Euclidean length in the Equal Earth plane, which is
not the geodesic length on the Earth, and the map is cut at the antimeridian:
a tour cannot cross the Pacific there.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import struct
import zipfile
from collections.abc import Sequence
from pathlib import Path

from benchmark_cases import segments_intersect_or_touch
from regions import components, make_region, rings

Point = tuple[float, float]

ROOT = Path(__file__).resolve().parents[2]
SOURCE_URL = "https://naciscdn.org/naturalearth/{scale}/cultural/ne_{scale}_admin_0_countries.zip"
ADDED = {"PSX", "SAH"}  # Palestine and Western Sahara, not home features in NE
# Unions of Natural Earth continents for --subsets unions.
UNIONS = {"Americas": ("North America", "South America"), "Afro-Eurasia": ("Africa", "Asia", "Europe")}

# WGS 84 and the Equal Earth coefficients (Šavrič, Patterson and Jenny, 2018).
WGS84_A = 6_378_137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)
WGS84_E = math.sqrt(WGS84_E2)
A1, A2, A3, A4 = 1.340264, -0.081106, 0.000893, 0.003796
M = math.sqrt(3) / 2


def _q(sine: float) -> float:
	return (1 - WGS84_E2) * (
		sine / (1 - WGS84_E2 * sine * sine)
		- math.log((1 - WGS84_E * sine) / (1 + WGS84_E * sine)) / (2 * WGS84_E)
	)


Q_POLE = _q(1.0)
AUTHALIC_RADIUS = WGS84_A * math.sqrt(Q_POLE / 2)


def equal_earth(longitude: float, latitude: float) -> Point:
	"""EPSG:8857 forward projection (ellipsoidal, through the authalic latitude)."""
	beta = math.asin(max(-1.0, min(1.0, _q(math.sin(math.radians(latitude))) / Q_POLE)))
	theta = math.asin(M * math.sin(beta))
	t2 = theta * theta
	t6 = t2 * t2 * t2
	x = 2 * math.sqrt(3) * math.radians(longitude) * math.cos(theta) / (3 * (9 * A4 * t6 * t2 + 7 * A3 * t6 + 3 * A2 * t2 + A1))
	y = theta * (A1 + A2 * t2 + t6 * (A3 + A4 * t2))
	return AUTHALIC_RADIUS * x, AUTHALIC_RADIUS * y


def dbf_rows(data: bytes) -> list[dict[str, str]]:
	count = struct.unpack_from("<I", data, 4)[0]
	header_length, record_length = struct.unpack_from("<HH", data, 8)
	fields: list[tuple[str, int]] = []
	offset = 32
	while data[offset] != 0x0D:
		descriptor = data[offset:offset + 32]
		fields.append((descriptor[:11].split(b"\0", 1)[0].decode("ascii"), descriptor[16]))
		offset += 32
	rows = []
	for index in range(count):
		record = data[header_length + index * record_length:header_length + (index + 1) * record_length]
		if record[:1] == b"*":
			continue
		cursor, row = 1, {}
		for name, width in fields:
			row[name] = record[cursor:cursor + width].decode("utf-8").strip("\0 ")
			cursor += width
		rows.append(row)
	return rows


def shapefile_rings(data: bytes) -> list[list[list[Point]]]:
	"""Rings of each Polygon record, in lon/lat, without the closing vertex."""
	if struct.unpack_from(">i", data, 0)[0] != 9994 or struct.unpack_from("<i", data, 32)[0] != 5:
		raise ValueError("expected a Polygon shapefile")
	features, position = [], 100
	while position < len(data):
		_, words = struct.unpack_from(">ii", data, position)
		record = data[position + 8:position + 8 + 2 * words]
		position += 8 + 2 * words
		if struct.unpack_from("<i", record, 0)[0] != 5:
			raise ValueError("unexpected shapefile record type")
		parts, points = struct.unpack_from("<ii", record, 36)
		starts = list(struct.unpack_from(f"<{parts}i", record, 44)) + [points]
		coordinates = [struct.unpack_from("<dd", record, 44 + 4 * parts + 16 * i) for i in range(points)]
		feature_rings = []
		for first, last in zip(starts, starts[1:]):
			ring = coordinates[first:last]
			if len(ring) >= 2 and ring[0] == ring[-1]:
				ring.pop()
			if len(ring) >= 3:
				feature_rings.append(ring)
		features.append(feature_rings)
	return features


def read_archive(path: Path) -> tuple[list[dict[str, str]], list[list[list[Point]]]]:
	stem = path.name.removesuffix(".zip")
	with zipfile.ZipFile(path) as archive:
		rows = dbf_rows(archive.read(f"{stem}.dbf"))
		features = shapefile_rings(archive.read(f"{stem}.shp"))
	if len(rows) != len(features):
		raise ValueError(f"{path.name}: {len(rows)} DBF rows and {len(features)} shapes")
	return rows, features


def signed_area2(ring: Sequence[Point]) -> float:
	return sum(x * ring[(i + 1) % len(ring)][1] - ring[(i + 1) % len(ring)][0] * y for i, (x, y) in enumerate(ring))


def is_simple(polygon: Sequence[Point]) -> bool:
	count = len(polygon)
	if count < 3 or len(set(polygon)) != count:
		return False
	edges = [(polygon[i], polygon[(i + 1) % count]) for i in range(count)]
	boxes = [(min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1])) for a, b in edges]
	for i in range(count):
		for j in range(i + 2, count):
			if i == 0 and j == count - 1:
				continue
			p, q = boxes[i], boxes[j]
			if p[1] < q[0] or q[1] < p[0] or p[3] < q[2] or q[3] < p[2]:
				continue
			if segments_intersect_or_touch(*edges[i], *edges[j]):
				return False
	return True


def ring_coordinates(ring) -> list[Point]:
	return [(float(x), float(y)) for x, y in list(ring.coords)[:-1]]


def meets_contract(outer: list[Point], holes: list[list[Point]]) -> bool:
	"""The component contract of docs/algorithms/tspn.md: simple rings of positive
	area, holes strictly inside the outer ring and pairwise disjoint (closed sets)."""
	from shapely.geometry import LinearRing, Polygon

	if not is_simple(outer) or not all(len(hole) >= 3 and is_simple(hole) for hole in holes):
		return False
	shell = Polygon(outer)
	boundary = LinearRing(outer)
	filled = [Polygon(hole) for hole in holes]
	if any(not shell.contains(hole) or not boundary.disjoint(hole) for hole in filled):
		return False
	return all(a.disjoint(b) for i, a in enumerate(filled) for b in filled[i + 1:])


def generalize(outer: list[Point], holes: list[list[Point]], tolerance: float) -> tuple[list[Point], list[list[Point]], float]:
	"""Topology-preserving Douglas-Peucker (Shapely) of a part with its holes; halve
	the tolerance until the result meets the component contract with every hole."""
	from shapely.geometry import Polygon

	current = tolerance
	while current >= 1.0:
		simplified = Polygon(outer, holes).simplify(current, preserve_topology=True)
		if simplified.geom_type == "Polygon" and not simplified.is_empty and len(simplified.interiors) == len(holes):
			candidate = ring_coordinates(simplified.exterior)
			candidate_holes = [ring_coordinates(ring) for ring in simplified.interiors]
			if len(candidate) >= 3 and meets_contract(candidate, candidate_holes):
				return candidate, candidate_holes, current
		current /= 2
	if not meets_contract(outer, holes):
		raise ValueError("part does not meet the component contract even without simplification")
	return outer[:], [hole[:] for hole in holes], 0.0


def repair(outer: list[Point], holes: list[list[Point]]) -> tuple[list[Point], list[list[Point]]]:
	"""The largest polygon of Shapely's make_valid, with its holes."""
	from shapely import make_valid
	from shapely.geometry import Polygon

	fixed = make_valid(Polygon(outer, holes))
	parts = [g for g in getattr(fixed, "geoms", [fixed]) if g.geom_type == "Polygon"]
	largest = max(parts, key=lambda g: g.area)
	return ring_coordinates(largest.exterior), [ring_coordinates(ring) for ring in largest.interiors]


def selected(row: dict[str, str]) -> bool:
	if row["ADM0_A3"] in ADDED:
		return True
	return row["ADMIN"] == row["SOVEREIGNT"] and row["TYPE"] != "Indeterminate"


def split_feature(rings_lonlat: list[list[Point]]) -> list[tuple[list[Point], list[list[Point]]]]:
	"""Projected (outer, holes) parts of a feature. Shapefile exterior rings are
	clockwise and holes counterclockwise; the projection keeps orientation."""
	from shapely.geometry import Polygon

	projected = [[equal_earth(lon, lat) for lon, lat in ring] for ring in rings_lonlat]
	exteriors = [ring for ring in projected if signed_area2(ring) < 0]
	holes = [ring for ring in projected if signed_area2(ring) > 0]
	if not exteriors:
		exteriors, holes = projected, []
	shells = [Polygon(ring) for ring in exteriors]
	parts: list[tuple[list[Point], list[list[Point]]]] = [(ring, []) for ring in exteriors]
	for hole in holes:
		inside = Polygon(hole).representative_point()
		owners = [i for i, shell in enumerate(shells) if shell.contains(inside)]
		if not owners:
			raise ValueError("a hole outside every exterior ring of its feature")
		# The smallest exterior that contains it (an island in a lake of an island).
		parts[min(owners, key=lambda i: shells[i].area)][1].append(hole)
	return parts


def convert_archive(path: Path, tolerance: float, min_part_km2: float = 1000.0,
		min_island_km2: float = 5000.0) -> tuple[list[dict[str, object]], list]:
	"""One region per country: its kept parts, each with its holes."""
	from shapely import make_valid, unary_union
	from shapely.geometry import Polygon
	from shapely.strtree import STRtree

	rows, features = read_archive(path)
	parts_of = [split_feature(rings_lonlat) for rings_lonlat in features]
	# Filled shapes for the island test, as in the first version.
	shapes = [unary_union([make_valid(Polygon(outer)) for outer, _ in parts]) for parts in parts_of]
	tree = STRtree(shapes)
	chosen = sorted((i for i, row in enumerate(rows) if selected(row)), key=lambda i: rows[i]["ADM0_A3"])
	# Holes of the selected countries, to keep the parts that lie in them.
	hole_shapes = [(i, Polygon(hole)) for i in chosen for _, holes in parts_of[i] for hole in holes]
	entries, regions = [], []
	for source_index in chosen:
		row, parts = rows[source_index], parts_of[source_index]
		areas = [abs(signed_area2(outer)) / 2e6 for outer, _ in parts]
		order = sorted(range(len(parts)), key=lambda i: -areas[i])
		enclaves = set()
		for i in order:
			point = Polygon(parts[i][0]).representative_point()
			if any(owner != source_index and hole.contains(point) for owner, hole in hole_shapes):
				enclaves.add(i)
		kept = [i for i in order if i == order[0] or areas[i] >= min_part_km2 or i in enclaves]
		neighbours = [j for j in tree.query(shapes[source_index].buffer(2000)) if j != source_index
			and shapes[j].distance(shapes[source_index]) <= 2000]
		island = not neighbours
		kept_area = sum(areas[i] for i in kept)
		if island and kept_area < min_island_km2:
			continue
		simplified, repaired, used_tolerances = [], False, []
		for i in kept:
			outer, holes = parts[i]
			if not Polygon(outer, holes).is_valid:
				outer, holes = repair(outer, holes)
				repaired = True
			outer, holes, used = generalize(outer, holes, tolerance)
			if signed_area2(outer) < 0:
				outer.reverse()
			holes = [hole[::-1] if signed_area2(hole) > 0 else hole for hole in holes]
			simplified.append((outer, holes))
			used_tolerances.append(used)
		entries.append({
			"adm0_a3": row["ADM0_A3"], "iso_a3": row["ISO_A3"], "name": row["NAME"], "admin": row["ADMIN"],
			"sovereignt": row["SOVEREIGNT"], "type": row["TYPE"], "continent": row["CONTINENT"],
			"subregion": row["SUBREGION"], "source_feature_index": source_index, "source_parts_total": len(parts),
			"parts_kept": len(simplified), "enclave_parts_kept": sum(1 for i in kept if i in enclaves and i != order[0]),
			"holes_kept": sum(len(holes) for _, holes in simplified),
			"source_holes_total": sum(len(holes) for _, holes in parts), "island": island,
			"area_km2_kept": round(kept_area, 1), "area_km2_all_parts": round(sum(areas), 1),
			"vertices": sum(len(outer) + sum(map(len, holes)) for outer, holes in simplified),
			"tolerance_m": min(used_tolerances), "repaired": repaired,
		})
		regions.append(make_region(simplified))
	return entries, regions


def box(points: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
	xs = [p[0] for p in points]
	ys = [p[1] for p in points]
	return min(xs), min(ys), max(xs), max(ys)


def region_box(region) -> tuple[float, float, float, float]:
	return box([p for outer, _ in components(region) for p in outer])


def hole_report(regions: Sequence, names: Sequence[str]) -> list[dict[str, object]]:
	"""Every hole of the instance: whether the solver fills it and which other regions
	really enter its interior. As in prepare_region_shapes, a hole is filled when some
	other region's closed bounding box misses the hole's open bounding box: a tour
	visits that region outside the hole, so it cannot stay inside it, and filling
	the hole changes neither the feasible set nor the optimum."""
	from shapely.geometry import Polygon

	boxes = [region_box(region) for region in regions]
	shapes = [[Polygon(outer, holes) for outer, holes in components(region)] for region in regions]
	report = []
	for i, region in enumerate(regions):
		for c, (_, holes) in enumerate(components(region)):
			for h, hole in enumerate(holes):
				x0, y0, x1, y1 = box(hole)
				meets = [j for j, (a0, b0, a1, b1) in enumerate(boxes)
					if j != i and a0 < x1 and x0 < a1 and b0 < y1 and y0 < b1]
				interior = Polygon(hole)
				inside = [j for j in meets if any(interior.intersection(shape).area > 0 for shape in shapes[j])]
				report.append({"region_index": i, "country": names[i], "component": c, "hole": h,
					"vertices": len(hole), "area_km2": round(interior.area / 1e6, 3),
					"filled_by_solver": len(meets) < len(regions) - 1, "box_meets": ";".join(names[j] for j in meets),
					"entered_by": ";".join(names[j] for j in inside)})
	return report


def instance_counts(regions: Sequence, names: Sequence[str]) -> dict[str, int]:
	holes = hole_report(regions, names)
	return {
		"regions": len(regions),
		"components": sum(len(components(region)) for region in regions),
		"regions_with_several_components": sum(1 for region in regions if len(components(region)) > 1),
		"holes": len(holes),
		"holes_not_filled": sum(1 for hole in holes if not hole["filled_by_solver"]),
		"holes_entered": sum(1 for hole in holes if hole["entered_by"]),
		"vertices": sum(len(ring) for region in regions for ring in rings(region)),
	}


def slug(text: str) -> str:
	return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def translate(region, dx: float, dy: float):
	return make_region([([(x - dx, y - dy) for x, y in outer], [[(x - dx, y - dy) for x, y in hole] for hole in holes])
		for outer, holes in components(region)])


def subsets_of(entries: Sequence[dict], kinds: Sequence[str]) -> list[tuple[str, str, list[int]]]:
	"""(field, label, region indices) of every continent, subregion or union of continents
	(UNIONS) with at least two countries; a set of countries already listed (South America
	as a continent and as a subregion) is not repeated."""
	result, seen = [], set()
	for kind in kinds:
		if kind == "unions":
			for label, continents in UNIONS.items():
				members = [i for i, entry in enumerate(entries) if entry["continent"] in continents]
				if len(members) >= 2 and tuple(members) not in seen:
					seen.add(tuple(members))
					result.append(("union", label, members))
			continue
		field = "continent" if kind == "continents" else "subregion"
		for label in sorted({str(entry[field]) for entry in entries}):
			members = [i for i, entry in enumerate(entries) if entry[field] == label]
			if len(members) >= 2 and tuple(members) not in seen:
				seen.add(tuple(members))
				result.append((field, label, members))
	return result


def path_of(outer, holes):
	"""A matplotlib path of a polygon with holes (even-odd filling)."""
	from matplotlib.path import Path as MplPath

	vertices, codes = [], []
	for ring in (outer, *holes):
		vertices += [tuple(p) for p in ring] + [tuple(ring[0])]
		codes += [MplPath.MOVETO] + [MplPath.LINETO] * (len(ring) - 1) + [MplPath.CLOSEPOLY]
	return MplPath(vertices, codes)


def draw_tours(archives: Sequence[Path], inputs_dir: Path, run_dir: Path) -> None:
	"""One PNG per tour of a tspn-benchmark run (raw.jsonl): every Natural Earth
	feature, the instance's regions with their holes, and the tour."""
	import matplotlib

	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	from matplotlib.collections import PathCollection

	inputs = {case["name"]: case for case in json.loads((inputs_dir / "inputs.json").read_text())["instances"]}
	rows = [json.loads(line) for line in (run_dir / "raw.jsonl").read_text().splitlines() if line.strip()]
	by_scale = {path.name.split("_")[1]: path for path in archives}
	for row in rows:
		case = inputs.get(row["name"])
		path = row.get("path") or []
		if case is None or not path:
			continue
		scale = case["meta"]["scale"]
		dx, dy = case["meta"]["offset_m"]
		background = []
		if scale in by_scale:
			_, features = read_archive(by_scale[scale])
			for feature in features:
				for outer, holes in split_feature(feature):
					background.append(path_of([(x - dx, y - dy) for x, y in outer],
						[[(x - dx, y - dy) for x, y in hole] for hole in holes]))
		regions = [path_of(outer, holes) for region in case["polygons"] for outer, holes in components(region)]
		xs, ys = zip(*[(p[0], p[1]) for p in path] + [tuple(path[0])])
		x0, y0, x1, y1 = box([p for region in case["polygons"] for outer, _ in components(region) for p in outer] + list(path))
		margin = 0.03 * max(x1 - x0, y1 - y0)
		width = 16 if (x1 - x0) >= (y1 - y0) else 10
		fig, ax = plt.subplots(figsize=(width, width * (y1 - y0 + 2 * margin) / (x1 - x0 + 2 * margin) + 0.6), dpi=150)
		ax.add_collection(PathCollection(background, facecolor="#ececec", edgecolor="#c8c8c8", linewidth=0.2, zorder=1))
		ax.add_collection(PathCollection(regions, facecolor="#cfe0f1", edgecolor="#4a6f94", linewidth=0.35, zorder=2))
		ax.plot(xs, ys, color="#c0392b", linewidth=0.9, zorder=4)
		ax.scatter(xs[:-1], ys[:-1], s=3, color="#c0392b", zorder=5)
		lower, upper = row.get("lower_bound"), row.get("upper_bound")
		gap = upper / lower - 1 if lower and upper else math.inf
		status = f"{'certified' if row.get('gap_closed') else 'not certified'}, U/L - 1 = {gap:.1e}"
		ax.set_title(f"{row['name']}: {len(case['polygons'])} countries (Natural Earth 1:{scale}, Equal Earth), "
			f"tour {upper / 1000:,.0f} km, {status}", fontsize=11)
		ax.set_xlim(x0 - margin, x1 + margin)
		ax.set_ylim(y0 - margin, y1 + margin)
		ax.set_aspect("equal")
		ax.set_axis_off()
		fig.tight_layout()
		fig.savefig(run_dir / f"{row['name']}.png")
		plt.close(fig)
		print(f"figure: {run_dir / (row['name'] + '.png')}")


def write_csv(path: Path, rows: Sequence[dict]) -> None:
	if not rows:
		path.write_text("")
		return
	with path.open("w", encoding="utf-8", newline="") as file:
		writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
		writer.writeheader()
		writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("archives", nargs="+", type=Path, help="ne_<scale>_admin_0_countries.zip files")
	parser.add_argument("--output", type=Path, required=True, help="directory for inputs.json, CSVs and manifest")
	parser.add_argument("--tolerance-km", type=float, default=20.0, help="Douglas-Peucker tolerance (default 20 km)")
	parser.add_argument("--min-part-km2", type=float, default=1000.0,
		help="keep the parts (exterior rings) of a country of at least this area, its largest, and its enclaves (default 1000)")
	parser.add_argument("--min-island-km2", type=float, default=5000.0,
		help="leave out island countries whose kept area is below this (default 5000)")
	parser.add_argument("--subsets", action="append", choices=("continents", "subregions", "unions"), default=[],
		help="also write one instance per continent, subregion or union of continents (the Americas, "
		"Afro-Eurasia) with at least two countries (repeatable)")
	parser.add_argument("--figure", type=Path, metavar="RUN",
		help="draw the tours of a tspn-benchmark run directory over the map (no conversion)")
	args = parser.parse_args(argv)
	if args.figure:
		draw_tours(args.archives, args.output.resolve(), args.figure.resolve())
		return 0
	tolerance = args.tolerance_km * 1000
	output = args.output.resolve()
	output.mkdir(parents=True, exist_ok=True)
	instances, manifest_instances = [], {}
	formulation = ("TSPN, free cyclic order, no fixed point; one region per country, the union of its parts "
		f"of at least {args.min_part_km2:g} km2, its largest and its enclaves, each with its holes; island countries "
		f"below {args.min_island_km2:g} km2 left out; Equal Earth EPSG:8857 metres, Euclidean length in the projected plane")
	for path in args.archives:
		scale = path.name.split("_")[1]
		entries, regions = convert_archive(path, tolerance, args.min_part_km2, args.min_island_km2)
		points = [p for region in regions for ring in rings(region) for p in ring]
		min_x, min_y, _, _ = box(points)
		regions = [translate(region, min_x, min_y) for region in regions]
		names = [str(entry["name"]) for entry in entries]
		write_csv(output / f"polygons-{scale}.csv", [{"polygon_index": i, **entry} for i, entry in enumerate(entries)])
		source = {"scale": scale, "file": path.name, "url": SOURCE_URL.format(scale=scale),
			"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "tolerance_m": tolerance}
		groups = [("world", "world", list(range(len(entries))))] + subsets_of(entries, args.subsets)
		hole_rows = []
		for kind, label, members in groups:
			name = f"world-{scale}" + ("" if kind == "world" else f"-{slug(label)}")
			subset = [regions[i] for i in members]
			subset_names = [names[i] for i in members]
			counts = instance_counts(subset, subset_names)
			instances.append({"name": name, "polygons": subset, "vertex_count": counts["vertices"],
				"meta": {"scale": scale, "subset": kind, "label": label, "offset_m": [min_x, min_y],
					"countries": [entries[i]["adm0_a3"] for i in members], **counts}})
			manifest_instances[name] = {"formulation": formulation, "subset": kind, "label": label, **source, **counts}
			hole_rows += [{"instance": name, **hole} for hole in hole_report(subset, subset_names)]
			print(f"{name}: {counts['regions']} regions, {counts['components']} components, "
				f"{counts['holes']} holes ({counts['holes_not_filled']} not filled, {counts['holes_entered']} entered), "
				f"{counts['vertices']} vertices")
		write_csv(output / f"holes-{scale}.csv", hole_rows)
	inputs_path = output / "inputs.json"
	previous = json.loads(inputs_path.read_text())["instances"] if inputs_path.exists() else []
	names_written = {case["name"] for case in instances}
	merged = [case for case in previous if case["name"] not in names_written] + instances
	inputs_path.write_text(json.dumps({"formulation": "TSPN, free cyclic order, no fixed point (see manifest.json)",
		"instances": merged}))
	manifest_path = output / "manifest.json"
	manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
	manifest.setdefault("source", "Natural Earth 5.1.1 admin-0 countries (public domain)")
	manifest.setdefault("selection", "ADMIN == SOVEREIGNT and TYPE != Indeterminate, plus PSX and SAH")
	manifest.setdefault("projection", "EPSG:8857 Equal Earth (WGS 84), translated by the bounding-box corner of the whole map")
	manifest.setdefault("instances", {})
	manifest["instances"].update(manifest_instances)
	manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
