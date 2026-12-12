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


def convert_archive(path: Path, tolerance: float) -> tuple[list[dict[str, object]], list[list[Point]]]:
	stem = path.name.removesuffix(".zip")
	with zipfile.ZipFile(path) as archive:
		rows = dbf_rows(archive.read(f"{stem}.dbf"))
		features = shapefile_rings(archive.read(f"{stem}.shp"))
	if len(rows) != len(features):
		raise ValueError(f"{path.name}: {len(rows)} DBF rows and {len(features)} shapes")
	chosen = sorted((i for i, row in enumerate(rows) if selected(row)), key=lambda i: rows[i]["ADM0_A3"])
	entries, polygons = [], []
	for source_index in chosen:
		row, rings = rows[source_index], features[source_index]
		main = max(rings, key=lambda ring: abs(signed_area2([equal_earth(*p) for p in ring])))
		longitudes = [lon for lon, _ in main]
		if max(longitudes) - min(longitudes) > 180:
			raise ValueError(f"{row['ADMIN']}: largest ring crosses the antimeridian")
		projected = [equal_earth(lon, lat) for lon, lat in main]
		repaired = not polygon_is_valid(projected)
		if repaired:
			projected = repair(projected)
		polygon, used = generalize(projected, tolerance)
		if signed_area2(polygon) < 0:
			polygon.reverse()
		entries.append({
			"adm0_a3": row["ADM0_A3"], "iso_a3": row["ISO_A3"], "name": row["NAME"], "admin": row["ADMIN"],
			"sovereignt": row["SOVEREIGNT"], "type": row["TYPE"], "continent": row["CONTINENT"],
			"source_feature_index": source_index, "source_parts_total": len(rings),
			"source_vertices_selected_ring": len(main), "vertices": len(polygon), "tolerance_m": used, "repaired": repaired,
			"area_km2_selected_ring": abs(signed_area2(polygon)) / 2e6,
		})
		polygons.append(polygon)
	return entries, polygons


def draw_tours(archives: Sequence[Path], inputs_dir: Path, run_dir: Path) -> None:
	"""One PNG per solved scale: every Natural Earth feature, the regions and the tour."""
	import matplotlib

	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	from matplotlib.collections import PolyCollection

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
		taiwan = next((i for i, entry in enumerate(csv.DictReader((inputs_dir / f"polygons-{scale}.csv").open()))
			if entry["adm0_a3"] == "TWN"), None)
		fig, ax = plt.subplots(figsize=(16, 8.4), dpi=150)
		if scale in by_scale:
			stem = by_scale[scale].name.removesuffix(".zip")
			with zipfile.ZipFile(by_scale[scale]) as archive:
				background = [ring for rings in shapefile_rings(archive.read(f"{stem}.shp")) for ring in rings]
			ax.add_collection(PolyCollection([[(x - dx, y - dy) for x, y in map(lambda p: equal_earth(*p), ring)]
				for ring in background], facecolor="#ececec", edgecolor="#c8c8c8", linewidth=0.2, zorder=1))
		regions = [[tuple(p) for p in polygon] for polygon in case["polygons"]]
		ax.add_collection(PolyCollection(regions, facecolor="#cfe0f1", edgecolor="#4a6f94", linewidth=0.35, zorder=2))
		if taiwan is not None:
			ax.add_collection(PolyCollection([regions[taiwan]], facecolor="#f2c14e", edgecolor="#8a6410", linewidth=0.8, zorder=3))
		xs, ys = zip(*[(p[0], p[1]) for p in path] + [tuple(path[0])])
		ax.plot(xs, ys, color="#c0392b", linewidth=0.9, zorder=4)
		ax.scatter(xs[:-1], ys[:-1], s=3, color="#c0392b", zorder=5)
		status = "ótimo provado" if row.get("exact") else f"factível, gap {100 * row['final_relative_gap']:.1f}%".replace(".", ",")
		length = f"{row['upper_bound'] / 1000:,.0f}".replace(",", ".")
		ax.set_title(f"TSPN, {len(regions)} países (Natural Earth 1:{scale}, Equal Earth): "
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
	parser.add_argument("--figure", type=Path, metavar="RUN",
		help="draw the tours of a tspn-benchmark run directory over the map (no conversion)")
	args = parser.parse_args(argv)
	if args.figure:
		draw_tours(args.archives, args.output.resolve(), args.figure.resolve())
		return 0
	tolerance = args.tolerance_km * 1000
	output = args.output.resolve()
	output.mkdir(parents=True, exist_ok=True)
	instances, sources = [], []
	for path in args.archives:
		scale = path.name.split("_")[1]
		entries, polygons = convert_archive(path, tolerance)
		min_x = min(x for polygon in polygons for x, _ in polygon)
		min_y = min(y for polygon in polygons for _, y in polygon)
		polygons = [[[x - min_x, y - min_y] for x, y in polygon] for polygon in polygons]
		name = f"world-{scale}"
		instances.append({"name": name, "polygons": polygons, "vertex_count": sum(map(len, polygons)),
			"meta": {"scale": scale, "offset_m": [min_x, min_y]}})
		with (output / f"polygons-{scale}.csv").open("w", encoding="utf-8", newline="") as file:
			writer = csv.DictWriter(file, ["polygon_index", *entries[0]], lineterminator="\n")
			writer.writeheader()
			for index, entry in enumerate(entries):
				writer.writerow({"polygon_index": index, **entry})
		sources.append({"scale": scale, "file": path.name, "url": SOURCE_URL.format(scale=scale),
			"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "countries": len(entries),
			"vertices": instances[-1]["vertex_count"], "taiwan_index": next(
				(i for i, e in enumerate(entries) if e["adm0_a3"] == "TWN"), None)})
		print(f"{name}: {len(entries)} countries, {instances[-1]['vertex_count']} vertices, "
			f"Taiwan at index {sources[-1]['taiwan_index']}")
	formulation = ("TSPN, free cyclic order, no fixed point; one region per country (largest ring), "
		"Equal Earth EPSG:8857 metres, Euclidean length in the projected plane")
	(output / "inputs.json").write_text(json.dumps({"formulation": formulation, "instances": instances}))
	manifest = {"formulation": formulation, "source": "Natural Earth 5.1.1 admin-0 countries (public domain)",
		"selection": "ADMIN == SOVEREIGNT and TYPE != Indeterminate, plus PSX and SAH",
		"projection": "EPSG:8857 Equal Earth (WGS 84), translated by the bounding-box corner",
		"tolerance_m": tolerance, "archives": sources}
	(output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
