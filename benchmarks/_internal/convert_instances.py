#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


from regions import any_general, make_region, rings

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPO_ROOT / "third_party/tspn-socg/instances/instances_socg_simplified.zip"
DEFAULT_OUTPUT = REPO_ROOT / "benchmarks/suites/fekete-instances.bin"
POLYGON_RE = re.compile(r"^\s*POLYGON\s*\(\((.*)\)\)\s*$")
GEOMETRY_RE = re.compile(r"^\s*(POLYGON|MULTIPOLYGON)\s*(\(.*\))\s*$", re.IGNORECASE | re.DOTALL)


Point = tuple[float, float]


@dataclass(frozen=True)
class ConvertedCase:
	name: str
	start: Point
	target: Point
	polygons: list[list[Point]]
	meta: dict


def parse_polygon_wkt(wkt: str) -> list[Point]:
	match = POLYGON_RE.match(wkt)
	if match is None or ")" in match.group(1):
		raise ValueError(f"Unsupported polygon WKT: {wkt[:80]}")
	return parse_ring(match.group(1), wkt)


def _nested(text: str, wkt: str):
	"""The parenthesized groups of a WKT body: nested lists with coordinate text leaves."""
	stack: list[list] = [[]]
	leaf = ""
	for char in text:
		if char == "(":
			stack.append([])
			leaf = ""
		elif char == ")":
			if leaf.strip():
				stack[-1].append(leaf)
			leaf = ""
			if len(stack) < 2:
				raise ValueError(f"Unbalanced WKT: {wkt[:80]}")
			group = stack.pop()
			stack[-1].append(group)
		elif len(stack) > 1:
			leaf += char
	if len(stack) != 1 or len(stack[0]) != 1:
		raise ValueError(f"Unbalanced WKT: {wkt[:80]}")
	return stack[0][0]


def parse_region_wkt(wkt: str):
	"""POLYGON, possibly with holes, or MULTIPOLYGON: a plain ring when it is one
	polygon without holes, else the general region of benchmarks/_internal/regions.py."""
	match = GEOMETRY_RE.match(wkt)
	if match is None:
		raise ValueError(f"Unsupported polygon WKT: {wkt[:80]}")
	body = _nested(match.group(2), wkt)
	polygons = [body] if match.group(1).upper() == "POLYGON" else body
	parsed = []
	for polygon in polygons:
		if not isinstance(polygon, list) or not polygon or not all(isinstance(ring, list) and len(ring) == 1 for ring in polygon):
			raise ValueError(f"Malformed polygon WKT: {wkt[:80]}")
		parsed.append((parse_ring(polygon[0][0], wkt), [parse_ring(ring[0], wkt) for ring in polygon[1:]]))
	if not parsed:
		raise ValueError(f"Empty polygon WKT: {wkt[:80]}")
	return make_region(parsed)


def parse_ring(text: str, wkt: str) -> list[Point]:
	points: list[Point] = []
	for pair in text.split(","):
		parts = pair.strip().split()
		if len(parts) < 2:
			raise ValueError(f"Malformed WKT coordinate pair: {pair!r}")
		points.append((float(parts[0]), float(parts[1])))

	if len(points) > 1 and points[0] == points[-1]:
		points.pop()

	if len(points) < 3:
		raise ValueError(f"Polygon has fewer than 3 distinct vertices: {wkt[:80]}")

	# Counterclockwise rings, holes included (the solvers accept either orientation).
	if signed_area2(points) < 0.0:
		points.reverse()

	return points


def signed_area2(polygon: Sequence[Point]) -> float:
	area = 0.0
	for index, point in enumerate(polygon):
		next_point = polygon[(index + 1) % len(polygon)]
		area += point[0] * next_point[1] - next_point[0] * point[1]
	return area


def bounding_box(polygons) -> tuple[float, float, float, float]:
	xs = [point[0] for region in polygons for ring in rings(region) for point in ring]
	ys = [point[1] for region in polygons for ring in rings(region) for point in ring]
	return min(xs), min(ys), max(xs), max(ys)


def convert_json_case(name: str, payload: bytes) -> ConvertedCase:
	data = json.loads(payload)
	polygons = [parse_region_wkt(wkt) for wkt in data["polygons"]]
	min_x, min_y, max_x, max_y = bounding_box(polygons)
	return ConvertedCase(
		name=name,
		start=(min_x, min_y),
		target=(max_x, max_y),
		polygons=polygons,
		meta=data.get("meta", {}),
	)


def write_vector(file, point: Point) -> None:
	file.write(struct.pack("<dd", point[0], point[1]))


def write_size(file, value: int) -> None:
	file.write(struct.pack("<Q", value))


def write_binary_cases(cases: Sequence[ConvertedCase], path: Path) -> None:
	# The binary suites hold simple polygons only (the fixed-order tools read them).
	for case in cases:
		if any_general(case.polygons):
			raise ValueError(f"{case.name}: the binary format has no holes or multipolygons; "
				"use the JSON instances of benchmarks/tpp.py tspn-benchmark")
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("wb") as file:
		for case in cases:
			write_vector(file, case.start)
			write_vector(file, case.target)
			write_size(file, len(case.polygons))
			for polygon in case.polygons:
				write_size(file, len(polygon))
				for point in polygon:
					write_vector(file, point)
			write_size(file, 0)


def load_cases(input_path: Path, *, sort_by_name: bool) -> list[ConvertedCase]:
	with zipfile.ZipFile(input_path) as archive:
		names = [name for name in archive.namelist() if name.endswith(".json")]
		if sort_by_name:
			names.sort()
		return [convert_json_case(name, archive.read(name)) for name in names]


def make_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Convert TSPN JSON archive instances to TouringPolygons binary format.")
	parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
	parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
	parser.add_argument("--zip-order", action="store_true", help="Preserve the zip entry order instead of sorting by filename.")
	return parser


def main(argv: Sequence[str] | None = None) -> int:
	args = make_parser().parse_args(argv)
	input_path = args.input.resolve()
	output_path = args.output.resolve()

	if not input_path.exists():
		raise SystemExit(f"Input zip does not exist: {input_path}")

	cases = load_cases(input_path, sort_by_name=not args.zip_order)
	write_binary_cases(cases, output_path)
	print(f"Wrote {len(cases)} cases to {output_path}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
