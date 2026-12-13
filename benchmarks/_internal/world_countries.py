"""World map TSPN instances from Natural Earth admin-0 countries.

Reads one or more ``ne_<scale>_admin_0_countries.zip`` archives (Natural
Earth 5.1, public domain), keeps one region per country and writes a
``tspn-benchmark --inputs`` file with one closed-tour instance per scale, plus
a ``polygons-<scale>.csv`` mapping and a ``manifest.json``.

Conversion, following ``benchmarks/suites/br-estados``:

- countries: the home feature of each sovereignty (``ADMIN == SOVEREIGNT``),
  which includes Taiwan as its own unit in Natural Earth's default point of
  view, minus ``Indeterminate`` features (Antarctica and unclaimed areas),
  plus Palestine and Western Sahara; dependencies are left out;
- the largest exterior ring of each feature (islands, exclaves and holes are
  left out, as for the Brazilian states);
- Equal Earth (EPSG:8857, WGS 84, central meridian 0), in metres, translated
  by the lower-left corner of the bounding box;
- a source ring that is not simple (Sudan and Mozambique at 1:110m, Egypt
  at 1:10m) is repaired with
  Shapely's ``make_valid`` and its largest part kept;
- topology-preserving Douglas-Peucker (Shapely) with one fixed tolerance; a
  result that still touches itself is retried with half the tolerance.

The tour minimises Euclidean length in the Equal Earth plane, which is not the
geodesic length on the Earth, and the map is cut at the antimeridian: a tour
cannot cross the Pacific there.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import struct
import zipfile
from collections.abc import Sequence
from pathlib import Path

from benchmark_cases import segments_intersect_or_touch

Point = tuple[float, float]

ROOT = Path(__file__).resolve().parents[2]
SOURCE_URL = "https://naciscdn.org/naturalearth/{scale}/cultural/ne_{scale}_admin_0_countries.zip"
ADDED = {"PSX", "SAH"}  # Palestine and Western Sahara, not home features in NE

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
		rings = []
		for first, last in zip(starts, starts[1:]):
			ring = coordinates[first:last]
			if len(ring) >= 2 and ring[0] == ring[-1]:
				ring.pop()
			if len(ring) >= 3:
				rings.append(ring)
		features.append(rings)
	return features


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


def generalize(ring: list[Point], tolerance: float) -> tuple[list[Point], float]:
	"""Topology-preserving Douglas-Peucker (Shapely); halve the tolerance if the result touches itself."""
	from shapely.geometry import Polygon

	current = tolerance
	while current >= 1.0:
		simplified = Polygon(ring).simplify(current, preserve_topology=True)
		if simplified.geom_type == "Polygon" and not simplified.is_empty:
			candidate = [(float(x), float(y)) for x, y in list(simplified.exterior.coords)[:-1]]
			if len(candidate) >= 3 and is_simple(candidate):
				return candidate, current
		current /= 2
	return ring[:], 0.0


def repair(ring: list[Point]) -> list[Point]:
	"""Exterior of the largest part of a self-intersecting ring, via Shapely's make_valid."""
	from shapely import make_valid
	from shapely.geometry import Polygon

	fixed = make_valid(Polygon(ring))
	parts = [g for g in getattr(fixed, "geoms", [fixed]) if g.geom_type == "Polygon"]
	exterior = list(max(parts, key=lambda g: g.area).exterior.coords)[:-1]
	if not is_simple(exterior):
		raise ValueError("ring could not be repaired")
	return [(float(x), float(y)) for x, y in exterior]


def polygon_is_valid(ring: list[Point]) -> bool:
	from shapely.geometry import Polygon

	return Polygon(ring).is_valid


def selected(row: dict[str, str]) -> bool:
	if row["ADM0_A3"] in ADDED:
		return True
	return row["ADMIN"] == row["SOVEREIGNT"] and row["TYPE"] != "Indeterminate"


def convert_archive(path: Path, tolerance: float, min_part_km2: float = 1000.0, min_island_km2: float = 5000.0,
		largest_ring_only: bool = False) -> tuple[list[dict[str, object]], list[list]]:
	"""One region per country: a polygon, or a list of polygons (its parts).

	With ``largest_ring_only`` each country is its largest exterior ring (the
	first version). Otherwise a country is the union of its exterior rings of at
	least ``min_part_km2`` (always including the largest), and island countries
	(no part within 2 km of another Natural Earth feature) whose kept area is
	below ``min_island_km2`` are left out.
	"""
	from shapely import make_valid, unary_union
	from shapely.geometry import Polygon
	from shapely.strtree import STRtree

	stem = path.name.removesuffix(".zip")
	with zipfile.ZipFile(path) as archive:
		rows = dbf_rows(archive.read(f"{stem}.dbf"))
		features = shapefile_rings(archive.read(f"{stem}.shp"))
	if len(rows) != len(features):
		raise ValueError(f"{path.name}: {len(rows)} DBF rows and {len(features)} shapes")
	# Shapefile exterior rings are clockwise, holes counterclockwise; the
	# projection keeps orientation, so exteriors have a negative signed area.
	projected_features = [[[equal_earth(lon, lat) for lon, lat in ring] for ring in rings] for rings in features]
	exteriors = [[ring for ring in rings if signed_area2(ring) < 0] or rings for rings in projected_features]
	shapes = [unary_union([make_valid(Polygon(ring)) for ring in rings]) for rings in exteriors]
	tree = STRtree(shapes)
	chosen = sorted((i for i, row in enumerate(rows) if selected(row)), key=lambda i: rows[i]["ADM0_A3"])
	entries, regions = [], []
	for source_index in chosen:
		row, rings = rows[source_index], exteriors[source_index]
		areas = [abs(signed_area2(ring)) / 2e6 for ring in rings]
		order = sorted(range(len(rings)), key=lambda i: -areas[i])
		kept = order[:1] if largest_ring_only else [i for i in order if i == order[0] or areas[i] >= min_part_km2]
		neighbours = [j for j in tree.query(shapes[source_index].buffer(2000)) if j != source_index
			and shapes[j].distance(shapes[source_index]) <= 2000]
		island = not neighbours
		kept_area = sum(areas[i] for i in kept)
		if not largest_ring_only and island and kept_area < min_island_km2:
			continue
		parts, repaired, used_tolerances = [], False, []
		for i in kept:
			ring = rings[i]
			if not polygon_is_valid(ring):
				ring, repaired = repair(ring), True
			polygon, used = generalize(ring, tolerance)
			if signed_area2(polygon) < 0:
				polygon.reverse()
			parts.append(polygon)
			used_tolerances.append(used)
		entries.append({
			"adm0_a3": row["ADM0_A3"], "iso_a3": row["ISO_A3"], "name": row["NAME"], "admin": row["ADMIN"],
			"sovereignt": row["SOVEREIGNT"], "type": row["TYPE"], "continent": row["CONTINENT"],
			"source_feature_index": source_index, "source_parts_total": len(rings), "parts_kept": len(parts),
			"island": island, "area_km2_kept": round(kept_area, 1), "area_km2_all_parts": round(sum(areas), 1),
			"vertices": sum(map(len, parts)), "tolerance_m": min(used_tolerances), "repaired": repaired,
		})
		regions.append(parts[0] if len(parts) == 1 else parts)
	return entries, regions


def region_components(region) -> list:
	return region if region and isinstance(region[0][0], (list, tuple)) else [region]


PALETTES = {
	"amber": {"background": "#0d1726", "land": "#1f3756", "region": "#1f3756", "border": "#3d6390",
		"tour": "#ffb347", "glow": "#ff8c1a", "contact": "#ffe2b0"},
	"aurora": {"background": "#080c16", "land": "#232c3d", "region": "#18233a", "border": "#2f4466",
		"tour": ["#3ee6c4", "#4aa8ff", "#a06bff", "#ff5fa2", "#ffb347", "#3ee6c4"], "glow": None, "contact": "#ffffff"},
	"paper": {"background": "#f7f5f0", "land": "#ddd8cc", "region": "#ddd8cc", "border": "#b9b2a3",
		"tour": "#d1495b", "glow": "#d1495b", "contact": "#7a1f2b"},
}


def best_rows(run_dir: Path) -> list[dict]:
	"""The tours of a tspn-benchmark run (raw.jsonl), or the best valid tour per instance of a campaign (runs.jsonl)."""
	if (run_dir / "raw.jsonl").exists():
		return [json.loads(line) for line in (run_dir / "raw.jsonl").read_text().splitlines() if line.strip()]
	rows = [json.loads(line) for line in (run_dir / "runs.jsonl").read_text().splitlines() if line.strip()]
	best: dict[str, dict] = {}
	for row in rows:
		if row.get("valid") and row.get("path") and (row["name"] not in best or row["length"] < best[row["name"]]["length"]):
			best[row["name"]] = row
	for name, row in best.items():
		lower = max((r.get("lower_bound") or 0 for r in rows if r["name"] == name and r.get("complete")), default=0)
		row["upper_bound"], row["lower_bound"] = row["length"], lower
		row["final_relative_gap"] = (row["length"] - lower) / row["length"]
		row["exact"] = row["final_relative_gap"] <= 1e-6
		row.setdefault("solver_seconds", sum(r.get("process_seconds", 0) for r in rows if r["name"] == name))
	return list(best.values())


def _instance_name(scale: str, suffix: str) -> str:
	return f"world-{scale}{'-' + suffix if suffix else ''}"


def draw_tours(archives: Sequence[Path], inputs_dir: Path, run_dir: Path, style: str = "report",
		latitudes: tuple[float, float] = (-57.0, 84.0), palette: str = "amber", fill_visits: bool = False,
		banner_height: float = 0.9, banner_shift: float = 0.0) -> None:
	"""One PNG per tour of the run: every Natural Earth feature, the regions and the tour.

	``report`` titles the figure with length, status and time; ``banner`` draws
	a dark, untitled map cropped to ``latitudes`` (``<name>-map.png``) and a
	1584x396 LinkedIn banner preview at 2x with the map in the middle
	(``<name>-banner.png``).
	"""
	import matplotlib

	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	from matplotlib.collections import LineCollection, PolyCollection
	from matplotlib.colors import LinearSegmentedColormap

	inputs = {case["name"]: case for case in json.loads((inputs_dir / "inputs.json").read_text())["instances"]}
	rows = best_rows(run_dir)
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
			stem = by_scale[scale].name.removesuffix(".zip")
			with zipfile.ZipFile(by_scale[scale]) as archive:
				background = [[(x - dx, y - dy) for x, y in map(lambda p: equal_earth(*p), ring)]
					for rings in shapefile_rings(archive.read(f"{stem}.shp")) for ring in rings]
		regions = [[tuple(p) for p in component] for region in case["polygons"] for component in region_components(region)]
		xs, ys = zip(*[(p[0], p[1]) for p in path] + [tuple(path[0])])
		if style == "banner":
			colors = PALETTES[palette]
			low, high = (equal_earth(0, latitude)[1] - dy for latitude in latitudes)
			# The land inside the latitude band, with a 1 % margin, sets the width.
			inside = [x for ring in background + regions for x, y in ring if low <= y <= high]
			margin = 0.01 * (max(inside) - min(inside))
			left, right = min(inside) - margin, max(inside) + margin
			aspect = (right - left) / (high - low)
			fig = plt.figure(figsize=(aspect * 4, 4), dpi=300)
			ax = fig.add_axes((0, 0, 1, 1))
			fig.patch.set_facecolor(colors["background"])
			ax.set_facecolor(colors["background"])
			# Holes (Lesotho, the Vatican) are drawn over by their own features.
			ax.add_collection(PolyCollection(background, facecolor=colors["land"], edgecolor="none", zorder=1))
			ax.add_collection(PolyCollection(regions, facecolor=colors["region"], edgecolor=colors["border"],
				linewidth=0.3, zorder=2))
			if isinstance(colors["tour"], list):
				# A gradient along the tour, from its westernmost contact.
				start = min(range(len(xs) - 1), key=lambda i: xs[i])
				ring = list(zip(xs[:-1], ys[:-1]))
				ring = ring[start:] + ring[:start + 1]
				segments, steps = [], []
				for (ax0, ay0), (ax1, ay1) in zip(ring, ring[1:]):
					pieces = max(1, int(math.dist((ax0, ay0), (ax1, ay1)) / 50_000))
					for k in range(pieces):
						t0, t1 = k / pieces, (k + 1) / pieces
						segments.append([(ax0 + t0 * (ax1 - ax0), ay0 + t0 * (ay1 - ay0)), (ax0 + t1 * (ax1 - ax0), ay0 + t1 * (ay1 - ay0))])
				lengths = [math.dist(*segment) for segment in segments]
				total, run = sum(lengths), 0.0
				for length in lengths:
					steps.append((run + length / 2) / total)
					run += length
				cmap = LinearSegmentedColormap.from_list("tour", colors["tour"])
				if fill_visits:
					# Each country takes the tour's colour where the tour first meets it.
					from shapely.geometry import LineString, Polygon as ShapelyPolygon

					line = LineString(ring)
					tinted, tints = [], []
					for region in case["polygons"]:
						components = [[tuple(p) for p in c] for c in region_components(region)]
						first = math.inf
						for component in components:
							shape = ShapelyPolygon(component) if len(component) >= 3 else LineString(component)
							meet = line.intersection(shape.buffer(1.0))
							if not meet.is_empty:
								points = [meet] if meet.geom_type == "Point" else list(getattr(meet, "geoms", [meet]))
								first = min(first, min(line.project(g.representative_point()) if g.geom_type != "LineString"
									else line.project(g.interpolate(0)) for g in points))
						if math.isfinite(first):
							tinted += components
							tints += [cmap(first / line.length)] * len(components)
					ax.add_collection(PolyCollection(tinted, facecolor=tints, edgecolor="none", alpha=0.32, zorder=2.5))
				for width, alpha in ((5.0, 0.05), (3.0, 0.10), (1.8, 0.22), (0.8, 1.0)):
					lines = LineCollection(segments, colors=cmap(steps), linewidths=width, alpha=alpha,
						capstyle="round", joinstyle="round", zorder=3 if alpha < 1 else 4)
					ax.add_collection(lines)
			else:
				for width, alpha in ((5.0, 0.06), (3.0, 0.12), (1.8, 0.25)):
					ax.plot(xs, ys, color=colors["glow"], linewidth=width, alpha=alpha, solid_capstyle="round", zorder=3)
				ax.plot(xs, ys, color=colors["tour"], linewidth=0.8, solid_capstyle="round", solid_joinstyle="round", zorder=4)
			ax.scatter(xs[:-1], ys[:-1], s=1.6, color=colors["contact"], linewidths=0, zorder=5)
			ax.set_xlim(left, right)
			ax.set_ylim(low, high)
			ax.set_aspect("equal")
			ax.set_axis_off()
			tag = f"{row['name']}-{palette}{'-fill' if fill_visits else ''}"
			if tuple(latitudes) != (-57.0, 84.0) or banner_height != 0.9:
				tag += f"-lat{latitudes[0]:g}_{latitudes[1]:g}-h{banner_height:g}"
			if banner_shift:
				tag += f"-shift{banner_shift:g}"
			map_path = run_dir / f"{tag}-map.png"
			fig.savefig(map_path, facecolor=colors["background"])
			plt.close(fig)
			# The banner preview: 1584x396 at 2x, the map centred at banner_height of the height.
			image = plt.imread(map_path)
			banner = plt.figure(figsize=(15.84, 3.96), dpi=200)
			banner.patch.set_facecolor(colors["background"])
			height = banner_height
			width = min(1.0, height * aspect * 396 / 1584)
			holder = banner.add_axes(((1 - width) / 2 + banner_shift, (1 - height) / 2, width, height))
			holder.imshow(image)
			holder.set_axis_off()
			banner.savefig(run_dir / f"{tag}-banner.png", facecolor=colors["background"])
			plt.close(banner)
			print(f"figure: {run_dir / (tag + '-banner.png')}")
			continue
		taiwan = next((i for i, entry in enumerate(csv.DictReader((inputs_dir / f"polygons-{case['meta'].get('tag', scale)}.csv").open()))
			if entry["adm0_a3"] == "TWN"), None)
		fig, ax = plt.subplots(figsize=(16, 8.4), dpi=150)
		ax.add_collection(PolyCollection(background, facecolor="#ececec", edgecolor="#c8c8c8", linewidth=0.2, zorder=1))
		ax.add_collection(PolyCollection(regions, facecolor="#cfe0f1", edgecolor="#4a6f94", linewidth=0.35, zorder=2))
		if taiwan is not None:
			ax.add_collection(PolyCollection([[tuple(p) for p in c] for c in region_components(case["polygons"][taiwan])],
				facecolor="#f2c14e", edgecolor="#8a6410", linewidth=0.8, zorder=3))
		ax.plot(xs, ys, color="#c0392b", linewidth=0.9, zorder=4)
		ax.scatter(xs[:-1], ys[:-1], s=3, color="#c0392b", zorder=5)
		status = "ótimo provado" if row.get("exact") else f"factível, gap {100 * row['final_relative_gap']:.1f}%".replace(".", ",")
		length = f"{row['upper_bound'] / 1000:,.0f}".replace(",", ".")
		ax.set_title(f"TSPN, {len(case['polygons'])} países (Natural Earth 1:{scale}, Equal Earth): "
			f"{length} km, {status}, {row['solver_seconds']:.0f} s", fontsize=11)
		ax.set_aspect("equal")
		ax.autoscale_view()
		ax.set_axis_off()
		fig.tight_layout()
		fig.savefig(run_dir / f"{row['name']}.png")
		plt.close(fig)
		print(f"figure: {run_dir / (row['name'] + '.png')}")


def main(argv: Sequence[str] | None = None) -> int:
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("archives", nargs="+", type=Path, help="ne_<scale>_admin_0_countries.zip files")
	parser.add_argument("--output", type=Path, required=True, help="directory for inputs.json, CSVs and manifest")
	parser.add_argument("--tolerance-km", type=float, default=20.0, help="Douglas-Peucker tolerance (default 20 km)")
	parser.add_argument("--min-part-km2", type=float, default=1000.0,
		help="keep the parts (exterior rings) of a country of at least this area, and its largest (default 1000)")
	parser.add_argument("--min-island-km2", type=float, default=5000.0,
		help="leave out island countries whose kept area is below this (default 5000)")
	parser.add_argument("--largest-ring-only", action="store_true",
		help="one ring per country and no island filter (the first version)")
	parser.add_argument("--suffix", default="", help="appended to the instance names (world-<scale>-<suffix>)")
	parser.add_argument("--figure", type=Path, metavar="RUN",
		help="draw the tours of a tspn-benchmark run directory over the map (no conversion)")
	parser.add_argument("--style", choices=("report", "banner"), default="report", help="figure style")
	parser.add_argument("--palette", choices=tuple(PALETTES), default="amber", help="banner colours")
	parser.add_argument("--fill-visits", action="store_true",
		help="gradient palettes: tint each country with the tour colour where the tour first meets it")
	parser.add_argument("--latitudes", type=float, nargs=2, default=(-57.0, 84.0), metavar=("SOUTH", "NORTH"),
		help="banner: latitude band of the map (default -57 84)")
	parser.add_argument("--banner-height", type=float, default=0.9,
		help="banner: fraction of the banner height the map takes (default 0.9)")
	parser.add_argument("--banner-shift", type=float, default=0.0,
		help="banner: move the map right by this fraction of the banner width (default 0)")
	args = parser.parse_args(argv)
	if args.figure:
		draw_tours(args.archives, args.output.resolve(), args.figure.resolve(), args.style, palette=args.palette,
			fill_visits=args.fill_visits, latitudes=tuple(args.latitudes), banner_height=args.banner_height,
			banner_shift=args.banner_shift)
		return 0
	tolerance = args.tolerance_km * 1000
	output = args.output.resolve()
	output.mkdir(parents=True, exist_ok=True)
	instances, sources = [], []
	for path in args.archives:
		scale = path.name.split("_")[1]
		tag = scale + (f"-{args.suffix}" if args.suffix else "")
		entries, regions = convert_archive(path, tolerance, args.min_part_km2, args.min_island_km2, args.largest_ring_only)
		points = [p for region in regions for component in region_components(region) for p in component]
		min_x = min(x for x, _ in points)
		min_y = min(y for _, y in points)
		def shift(polygon):
			return [[x - min_x, y - min_y] for x, y in polygon]
		regions = [shift(region) if len(region_components(region)) == 1 and region is region_components(region)[0]
			else [shift(component) for component in region] for region in regions]
		name = _instance_name(scale, args.suffix)
		instances.append({"name": name, "polygons": regions, "vertex_count": len(points),
			"meta": {"scale": scale, "tag": tag, "offset_m": [min_x, min_y]}})
		with (output / f"polygons-{tag}.csv").open("w", encoding="utf-8", newline="") as file:
			writer = csv.DictWriter(file, ["polygon_index", *entries[0]], lineterminator="\n")
			writer.writeheader()
			for index, entry in enumerate(entries):
				writer.writerow({"polygon_index": index, **entry})
		sources.append({"scale": scale, "file": path.name, "url": SOURCE_URL.format(scale=scale),
			"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "countries": len(entries),
			"components": sum(len(region_components(r)) for r in regions), "vertices": len(points),
			"taiwan_index": next((i for i, e in enumerate(entries) if e["adm0_a3"] == "TWN"), None)})
		print(f"{name}: {len(entries)} countries, {sources[-1]['components']} components, {len(points)} vertices, "
			f"Taiwan at index {sources[-1]['taiwan_index']}")
	regions_text = ("largest ring" if args.largest_ring_only else
		f"union of parts of at least {args.min_part_km2:g} km2; island countries below {args.min_island_km2:g} km2 left out")
	formulation = (f"TSPN, free cyclic order, no fixed point; one region per country ({regions_text}), "
		"Equal Earth EPSG:8857 metres, Euclidean length in the projected plane")
	inputs_path = output / "inputs.json"
	previous = json.loads(inputs_path.read_text())["instances"] if inputs_path.exists() else []
	names = {case["name"] for case in instances}
	merged = [case for case in previous if case["name"] not in names] + instances
	inputs_path.write_text(json.dumps({"formulation": "TSPN, free cyclic order, no fixed point (see manifest.json)",
		"instances": merged}))
	manifest_path = output / "manifest.json"
	manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
	manifest.setdefault("source", "Natural Earth 5.1.1 admin-0 countries (public domain)")
	manifest.setdefault("selection", "ADMIN == SOVEREIGNT and TYPE != Indeterminate, plus PSX and SAH")
	manifest.setdefault("projection", "EPSG:8857 Equal Earth (WGS 84), translated by the bounding-box corner")
	manifest.setdefault("instances", {})
	for case, source in zip(instances, sources):
		manifest["instances"][case["name"]] = {"formulation": formulation, "tolerance_m": tolerance, **source}
	manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
