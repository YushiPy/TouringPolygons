"""The rings of the second set of the CTPP paper: exact eligibility, common
points, and the two types of intersecting rings."""
from __future__ import annotations

import itertools
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_internal"))

import paper1_cycles
import paper1_experiments


def separated(p, q) -> bool:
	"""Whether some edge of p has all of q on its outer side or on its line."""
	return any(all((bx - ax) * (y - ay) - (by - ay) * (x - ax) <= 0 for x, y in q)
		for (ax, ay), (bx, by) in zip(p, p[1:] + p[:1]))


def common_point_by_clipping(polygons) -> bool:
	current = [(Fraction(x), Fraction(y)) for x, y in polygons[0]]
	for polygon in polygons[1:]:
		for (ax, ay), (bx, by) in zip(polygon, polygon[1:] + polygon[:1]):
			side = [(bx - ax) * (y - ay) - (by - ay) * (x - ax) for x, y in current]
			clipped = []
			for u, v, su, sv in zip(current, current[1:] + current[:1], side, side[1:] + side[:1]):
				if su >= 0:
					clipped.append(u)
				if su * sv < 0:
					t = su / (su - sv)
					clipped.append((u[0] + t * (v[0] - u[0]), u[1] + t * (v[1] - u[1])))
			current = clipped
			if not current:
				return False
	return True


class RingTests(unittest.TestCase):
	def test_predicates_against_brute_force(self):
		rng = random.Random(1)
		seen = set()
		for _ in range(1500):
			size = rng.choice((4, 8, 20, 60))
			polygons = []
			while len(polygons) < 4:
				ox, oy = rng.randrange(size), rng.randrange(size)
				hull = paper1_experiments.exact_hull([(ox + rng.randrange(size), oy + rng.randrange(size))
					for _ in range(rng.choice((3, 6, 14)))])
				if len(hull) >= 3:
					polygons.append(hull)
			for p, q in itertools.permutations(polygons, 2):
				meets = paper1_cycles.meets_interior(p, q)
				self.assertEqual(meets, not separated(p, q) and not separated(q, p))
				seen.add(("meets", meets))
			common = paper1_cycles.have_common_point(polygons)
			self.assertEqual(common, common_point_by_clipping(polygons))
			seen.add(("common", common))
		self.assertEqual(len(seen), 4)

	def test_segments_are_eligible(self):
		square = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]
		shifted = [[x + 1, y + 1] for x, y in square]
		third = [[x + 0.5, y + 0.5] for x, y in square]
		self.assertFalse(paper1_cycles.has_eligible_polygon([square, shifted, third]))
		self.assertTrue(paper1_cycles.has_eligible_polygon([square, [[0.5, 0.5], [1.5, 1.5]], shifted]))
		self.assertTrue(paper1_cycles.has_eligible_polygon([square, [[x + 2, y] for x, y in square], third]))

	def test_types_of_the_intersecting_rings(self):
		types = [paper1_cycles.ring_wants_eligible(k, m, seed) for k in paper1_cycles.LARGE_KS["intersecting"]
			for m in paper1_cycles.LARGE_MS for seed in range(paper1_cycles.LARGE_SEEDS)]
		self.assertEqual([sum(types[i:i + 12]) for i in range(0, 60, 12)], [6] * 5)
		for item in paper1_cycles.ring_instances("large", (4, 8, 16), (64,), paper1_cycles.LARGE_SEEDS):
			seed = int(item["name"].rsplit("-s", 1)[1])
			eligible = item["family"] == "disjoint" or paper1_cycles.ring_wants_eligible(item["k"], item["m"], seed)
			self.assertEqual(paper1_cycles.has_eligible_polygon(item["polygons"]), eligible, item["name"])
			self.assertFalse(paper1_cycles.have_common_point(item["polygons"]), item["name"])

	def test_the_disjoint_rings_did_not_change(self):
		def disjoint(rings):
			return {item["name"]: item["polygons"] for item in rings if item["family"] == "disjoint"}
		self.assertEqual(disjoint(paper1_cycles.ring_instances("large", (4, 8), (64, 512), 3)),
			disjoint(paper1_cycles.ring_instances_until_2026_12_11("large", (4, 8), (64, 512), 3)))


if __name__ == "__main__":
	unittest.main()
