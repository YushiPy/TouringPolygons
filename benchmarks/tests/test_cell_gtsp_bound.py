"""Experimental cell bound: exact geometry always; the LP only where highspy is installed."""

import importlib.util
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_internal"))

import cell_gtsp_bound as cell

HAS_LP = all(importlib.util.find_spec(name) for name in ("highspy", "networkx"))


def square(x, y):
	return [
		(x - 0.5, y - 0.5),
		(x + 0.5, y - 0.5),
		(x + 0.5, y + 0.5),
		(x - 0.5, y + 0.5),
	]


class ExactGeometry(unittest.TestCase):
	def test_distance_below_is_a_lower_bound(self):
		self.assertEqual(
			cell.exact_segment_distance_below((0, 0, 2, 2), (0, 2, 2, 0)), 0.0
		)
		self.assertEqual(
			cell.exact_segment_distance_below((0, 0, 1, 0), (3, 0, 5, 0)), 2.0
		)
		d = cell.exact_segment_distance_below((0, 0, 0, 0), (1, 1, 1, 1))
		self.assertLessEqual(Fraction(d) ** 2, 2)
		self.assertGreater(d, 1.4142135)

	def test_interior_tour_check(self):
		self.assertTrue(cell.no_interior_tour([square(0, 0), square(10, 0), [(5, 5)]]))
		big = [(-10, -10), (10, -10), (10, 10), (-10, 10)]
		self.assertFalse(cell.no_interior_tour([big, square(0, 0), square(1, 1)]))


@unittest.skipUnless(HAS_LP, "highspy and networkx are not installed")
class CellLP(unittest.TestCase):
	def test_four_squares(self):
		# Optimum: the square through the inner corners, 4 * 9 = 36.
		regions = [square(0, 0), square(10, 0), square(10, 10), square(0, 10)]
		cells, clusters = cell.make_cells(regions, 0.25)
		lp = cell.CellLP(cells, clusters, cell.coordinate_margin(regions))
		value = lp.solve()
		certified, _ = cell.certify(lp, regions)
		self.assertLessEqual(certified, 36)
		self.assertGreater(float(certified), 36 - 1e-6)
		self.assertLessEqual(value, 36 + 1e-9)


if __name__ == "__main__":
	unittest.main()
