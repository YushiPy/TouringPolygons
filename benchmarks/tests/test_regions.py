"""Regions with holes or several components: conversion, solver input and validation."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_internal"))
from convert_instances import convert_json_case, parse_region_wkt, write_binary_cases
from regions import components, hole_count, is_general, vertex_count
from unordered_runner import encode_instance, region_arguments
from unordered_validation import validate_cycle, validate_path

RING = {"components": [{"outer": [[0, 0], [10, 0], [10, 10], [0, 10]], "holes": [[[2, 2], [8, 2], [8, 8], [2, 8]]]}]}


class RegionTests(unittest.TestCase):
	def test_wkt_polygons_holes_and_multipolygons(self):
		plain = parse_region_wkt("POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))")
		self.assertEqual(plain, [(1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)])
		holed = parse_region_wkt("POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (2 2, 2 8, 8 8, 8 2, 2 2))")
		self.assertTrue(is_general(holed))
		self.assertEqual(hole_count(holed), 1)
		self.assertEqual(vertex_count(holed), 8)
		multi = parse_region_wkt("MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), ((5 5, 6 5, 6 6, 5 5)))")
		self.assertEqual([len(outer) for outer, _ in components(multi)], [3, 3])
		single = parse_region_wkt("MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)))")
		self.assertFalse(is_general(single))
		for bad in ("POINT (0 0)", "POLYGON ((0 0, 1 0, 1 1)", "POLYGON ((0 0, 1 0, 0 0))"):
			with self.assertRaises(ValueError):
				parse_region_wkt(bad)

	def test_case_conversion_and_binary_refusal(self):
		payload = json.dumps({"polygons": ["POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (2 2, 8 2, 8 8, 2 8, 2 2))",
			"POLYGON ((3 4, 4 4, 4 5, 3 5, 3 4))"], "meta": {}}).encode()
		case = convert_json_case("courtyard.json", payload)
		self.assertTrue(is_general(case.polygons[0]))
		self.assertEqual((case.start, case.target), ((0.0, 0.0), (10.0, 10.0)))
		with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
			write_binary_cases([case], Path(directory) / "cases.bin")

	def test_regions_input_format(self):
		polygons = [RING, [[3, 4.5], [4, 4.5], [4, 5.5]], {"components": [{"outer": [[1, 1]], "holes": []},
			{"outer": [[5, 5], [6, 6]], "holes": []}]}]
		self.assertEqual(region_arguments(polygons), ["--regions"])
		self.assertEqual(region_arguments([[[0, 0]], [[1, 1], [2, 2]]]), [])
		lines = encode_instance((0, 0), (0, 0), polygons, 10, 1.5).splitlines()
		self.assertEqual(lines[0], "0 0 0 0 3 10 1.5")
		self.assertEqual(lines[1], "1 4 0 0 10 0 10 10 0 10 1 4 2 2 8 2 8 8 2 8")
		self.assertEqual(lines[2], "1 3 3 4.5 4 4.5 4 5.5 0")
		self.assertEqual(lines[3], "2 1 1 1 0 2 5 5 6 6 0")

	def test_exact_validation_with_holes(self):
		boxes = [[[3, 4.5], [4, 4.5], [4, 5.5], [3, 5.5]], [[6, 4.5], [7, 4.5], [7, 5.5], [6, 5.5]]]
		inside = [[4, 5], [6, 5], [4, 5]]
		self.assertFalse(validate_cycle([RING, *boxes], inside, 1e-9)["valid"])
		self.assertTrue(validate_cycle([RING[  "components"][0]["outer"], *boxes], inside, 1e-9)["valid"])
		self.assertAlmostEqual(validate_cycle([RING, *boxes], inside, 1e-9)["max_polygon_distance"], 2.0)
		reaching = [[4, 5], [6, 5], [5, 8], [4, 5]]
		self.assertTrue(validate_cycle([RING, *boxes], reaching, 0)["exactly_covers"])
		outside = [[-1, 5], [-1, 6], [-1, 5]]
		self.assertAlmostEqual(validate_cycle([RING], outside, 1e-9)["max_polygon_distance"], 1.0)
		split = {"components": [{"outer": [[20, 0], [21, 0], [21, 1]], "holes": []}, RING["components"][0]]}
		self.assertTrue(validate_cycle([split], [[20.5, 0.2], [20.5, 0.2]], 0)["valid"])
		self.assertTrue(validate_path((4, 5), (6, 5), [RING], [[4, 5], [2, 5], [6, 5]], 1e-9)["valid"])
		self.assertFalse(validate_path((4, 5), (6, 5), [RING], [[4, 5], [6, 5]], 1e-9)["valid"])


if __name__ == "__main__":
	unittest.main()
