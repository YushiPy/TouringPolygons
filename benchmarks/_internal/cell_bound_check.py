"""Independent checker for a TSPN lower bound given as cells and Lagrangian duals.

Standalone: it imports neither the producer (cell_gtsp_bound.py) nor the solver,
reads the instance file itself and uses only exact rationals and integers, plus
binary64 with outward rounding for screening. Usage:

	python benchmarks/_internal/cell_bound_check.py INSTANCE.dat CERTIFICATE.json

Claim checked (docs/algorithms/tspn-cell-bound.md): every closed curve that meets
every region has length at least the printed bound. Regions are the instance's
points, segments and simple polygons, with coordinates exactly as written in the
file (decimal strings read as rationals).

Argument, with what is verified here marked [checked]:
1. Every polygon is simple [checked], so its boundary is the union of its edges.
2. For every polygon P some region's bounding box is disjoint from P's
   [checked]; so no tour lies in the interior of P, and a tour (connected) that
   meets P meets its boundary. A tour meets a point or a segment on the region itself.
3. The cells cover every edge (parameter intervals over [0, 1]) and every point
   [checked]. So each tour T yields one point x_i of T per region on a cell of
   that region; ordered along T they form a closed polygon no longer than T, and
   with consecutive regions i, j its length is at least the sum of the cell
   distances: a generalized-TSP solution with one cell per region, n >= 3
   [checked].
4. That solution (x, y in {0, 1}, x on pairs of cells of different regions)
   satisfies x(delta(v)) = 2 y_v, y(C_k) = 1, x(v : C_k) <= y_v and
   x(delta(union of S)) >= 2 for proper nonempty region sets S. For any duals with
   signs <= 0 on the link rows and >= 0 on the cut rows [checked], its cost is at
   least  b.dual + sum_j min(0, reduced cost_j), since 0 <= x, y <= 1.
5. Reduced costs use lower bounds of the cell distances on the grid 2**-30:
   bounding-box distances in binary64 rounded down at every operation, and, for
   every pair whose reduced cost that leaves negative, the exact distance from
   rationals with an integer square root. Everything after that is integer
   arithmetic on the grid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np


def fail(message):
	raise SystemExit(f"REJECTED: {message}")


def parse_instance(text):
	tokens = text.split()
	count = int(tokens[0])
	position, regions = 2, []
	for _ in range(count):
		size = int(tokens[position])
		position += 1
		region = []
		for _ in range(size):
			region.append((Fraction(tokens[position]), Fraction(tokens[position + 1])))
			position += 2
		regions.append(region)
	if position != len(tokens):
		fail("trailing data in the instance")
	return regions


def edges_of(region):
	if len(region) == 1:
		return []
	if len(region) == 2:
		return [(region[0], region[1])]
	return [(region[k], region[(k + 1) % len(region)]) for k in range(len(region))]


def orient(a, b, c):
	return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def on_segment(p, a, b):
	return (
		orient(a, b, p) == 0
		and min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
		and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
	)


def segments_meet(a, b, c, d):
	o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
	if o1 * o2 < 0 and o3 * o4 < 0:
		return True
	return (
		on_segment(c, a, b)
		or on_segment(d, a, b)
		or on_segment(a, c, d)
		or on_segment(b, c, d)
	)


def check_simple(region, index):
	m = len(region)
	if m < 3:
		if m == 2 and region[0] == region[1]:
			return  # a degenerate segment is a point; its cells still cover it
		return
	if len(set(region)) != m:
		fail(f"region {index}: repeated vertex")
	area2 = sum(
		region[k][0] * region[(k + 1) % m][1] - region[(k + 1) % m][0] * region[k][1]
		for k in range(m)
	)
	if area2 == 0:
		fail(f"region {index}: zero area")
	edges = edges_of(region)
	for i in range(m):
		for j in range(i + 1, m):
			a, b = edges[i]
			c, d = edges[j]
			if j == i + 1 or (i == 0 and j == m - 1):
				shared = b if j == i + 1 else a
				other_i = a if j == i + 1 else b
				other_j = d if j == i + 1 else c
				# adjacent edges meet only at the shared vertex: not collinear and overlapping
				if orient(other_i, shared, other_j) == 0 and (
					on_segment(other_j, other_i, shared)
					or on_segment(other_i, shared, other_j)
				):
					fail(f"region {index}: adjacent edges {i}, {j} overlap")
			elif segments_meet(a, b, c, d):
				fail(f"region {index}: edges {i} and {j} intersect")


def box(region):
	return (
		min(p[0] for p in region),
		min(p[1] for p in region),
		max(p[0] for p in region),
		max(p[1] for p in region),
	)


def check_no_interior_tour(regions):
	boxes = [box(r) for r in regions]
	for i, region in enumerate(regions):
		if len(region) < 3:
			continue
		a = boxes[i]
		if not any(
			b[0] > a[2] or b[2] < a[0] or b[1] > a[3] or b[3] < a[1] for b in boxes
		):
			fail(f"region {i}: no region lies outside its bounding box")


def cell_points(regions, cell, t_bits):
	r, e, t0, t1 = cell
	if e < 0:
		return regions[r][0], regions[r][0]
	(x0, y0), (x1, y1) = edges_of(regions[r])[e]
	s0, s1 = Fraction(t0, 1 << t_bits), Fraction(t1, 1 << t_bits)
	return (x0 + (x1 - x0) * s0, y0 + (y1 - y0) * s0), (
		x0 + (x1 - x0) * s1,
		y0 + (y1 - y0) * s1,
	)


def check_cover(regions, cells, t_bits):
	full = 1 << t_bits
	intervals = {}
	for r, e, t0, t1 in cells:
		if not 0 <= r < len(regions):
			fail(f"cell region {r}")
		if e < 0:
			if len(regions[r]) != 1 or (t0, t1) != (0, full):
				fail(f"point cell on region {r}")
		elif not (e < len(edges_of(regions[r])) and 0 <= t0 < t1 <= full):
			fail(f"cell {(r, e, t0, t1)}")
		intervals.setdefault((r, e), []).append((t0, t1))
	for r, region in enumerate(regions):
		keys = (
			[(r, -1)]
			if len(region) == 1
			else [(r, e) for e in range(len(edges_of(region)))]
		)
		for key in keys:
			reach = 0
			for t0, t1 in sorted(intervals.get(key, [])):
				if t0 > reach:
					fail(f"gap in the cells of region {r}, edge {key[1]}")
				reach = max(reach, t1)
			if reach != full:
				fail(f"cells do not cover region {r}, edge {key[1]}")


def down(x):
	return np.nextafter(x, -np.inf)


def float_enclosure(q):
	f = float(q)
	return (f if Fraction(f) <= q else math.nextafter(f, -math.inf)), (
		f if Fraction(f) >= q else math.nextafter(f, math.inf)
	)


def exact_distance2(a, b, c, d):
	def point_segment2(p, u, v):
		dx, dy = v[0] - u[0], v[1] - u[1]
		length2 = dx * dx + dy * dy
		t = (
			Fraction(0)
			if length2 == 0
			else min(
				Fraction(1),
				max(Fraction(0), ((p[0] - u[0]) * dx + (p[1] - u[1]) * dy) / length2),
			)
		)
		ex, ey = p[0] - u[0] - t * dx, p[1] - u[1] - t * dy
		return ex * ex + ey * ey

	o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
	if o1 * o2 < 0 and o3 * o4 < 0:
		return Fraction(0)
	return min(
		point_segment2(a, c, d),
		point_segment2(b, c, d),
		point_segment2(c, a, b),
		point_segment2(d, a, b),
	)


def check(instance_path, certificate_path, chunk=256):
	raw = Path(instance_path).read_bytes()
	data = json.loads(Path(certificate_path).read_text())
	if data.get("format") != "tspn-cell-lagrangian-1":
		fail("unknown certificate format")
	if data["instance_sha256"] != hashlib.sha256(raw).hexdigest():
		fail("certificate is for another instance file")
	regions = parse_instance(raw.decode())
	n = len(regions)
	if n < 3:
		fail("fewer than three regions")
	for i, region in enumerate(regions):
		check_simple(region, i)
	check_no_interior_tour(regions)
	t_bits, bits = int(data["t_bits"]), int(data["dual_bits"])
	cells = [tuple(int(v) for v in c) for c in data["cells"]]
	check_cover(regions, cells, t_bits)
	N = len(cells)
	clus = np.array([c[0] for c in cells])
	pi = np.array([int(v) for v in data["pi"]], dtype=object)
	g = [int(v) for v in data["g"]]
	if len(pi) != N or len(g) != n:
		fail("dual vector sizes")
	big = 1 << 61
	if max([abs(int(v)) for v in pi] + [abs(v) for v in g] + [0]) > big // 64:
		fail("duals too large for the integer kernel")
	pi = pi.astype(np.int64)
	M = np.zeros((N, n), np.int64)
	for v, k, value in data["links"]:
		v, k, value = int(v), int(k), int(value)
		if not (0 <= v < N and 0 <= k < n and k != clus[v] and value <= 0):
			fail(f"link dual {(v, k, value)}")
		M[v, k] += value
	W = np.zeros((n, n), np.int64)
	cut_total = 0
	for members, value in data["secs"]:
		value = int(value)
		member = np.zeros(n, bool)
		member[[int(k) for k in members]] = True
		if value < 0 or not (0 < member.sum() < n):
			fail("cut dual")
		W += value * (member[:, None] != member[None, :]).astype(np.int64)
		cut_total += value
	if np.abs(M).sum(axis=1).max() > big // 64 or cut_total > big // 64:
		fail("duals too large for the integer kernel")

	ends = [cell_points(regions, c, t_bits) for c in cells]
	lo = np.array(
		[
			[
				float_enclosure(p[0])[0],
				float_enclosure(p[1])[0],
				float_enclosure(q[0])[0],
				float_enclosure(q[1])[0],
			]
			for p, q in ends
		]
	)
	hi = np.array(
		[
			[
				float_enclosure(p[0])[1],
				float_enclosure(p[1])[1],
				float_enclosure(q[0])[1],
				float_enclosure(q[1])[1],
			]
			for p, q in ends
		]
	)
	bx_lo, by_lo = np.minimum(lo[:, 0], lo[:, 2]), np.minimum(lo[:, 1], lo[:, 3])
	bx_hi, by_hi = np.maximum(hi[:, 0], hi[:, 2]), np.maximum(hi[:, 1], hi[:, 3])
	scale = 2.0**bits
	total = sum(g) + 2 * cut_total
	exact_pairs = 0
	for s in range(0, N, chunk):
		rows = np.arange(s, min(N, s + chunk))
		gx = np.maximum(
			0.0,
			np.maximum(
				down(bx_lo[None, :] - bx_hi[rows, None]),
				down(bx_lo[rows, None] - bx_hi[None, :]),
			),
		)
		gy = np.maximum(
			0.0,
			np.maximum(
				down(by_lo[None, :] - by_hi[rows, None]),
				down(by_lo[rows, None] - by_hi[None, :]),
			),
		)
		d = np.maximum(
			0.0, down(np.sqrt(np.maximum(0.0, down(down(gx * gx) + down(gy * gy)))))
		)
		D = np.floor(d * scale).astype(np.int64)
		R = (
			D
			- pi[rows, None]
			- pi[None, :]
			- W[clus[rows]][:, clus]
			- M[rows][:, clus]
			- M[:, clus[rows]].T
		)
		upper = np.arange(N)[None, :] > rows[:, None]
		valid = upper & (clus[rows, None] != clus[None, :])
		for i, j in np.argwhere(valid & (R < 0)).tolist():
			a, b = rows[i], j
			(p0, p1), (q0, q1) = ends[a], ends[b]
			exact = math.isqrt(
				math.floor(exact_distance2(p0, p1, q0, q1) * (1 << (2 * bits)))
			)
			rc = int(R[i, j]) - int(D[i, j]) + exact
			exact_pairs += 1
			if rc < 0:
				total += rc
	ry = 2 * pi - np.array([g[k] for k in clus], np.int64) + M.sum(axis=1)
	total += int(sum(int(v) for v in ry[ry < 0]))
	bound = Fraction(total, 1 << bits)
	return bound, {
		"regions": n,
		"cells": N,
		"exact_pairs": exact_pairs,
		"links": len(data["links"]),
		"cuts": len(data["secs"]),
	}


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
	parser.add_argument("instance", type=Path)
	parser.add_argument("certificate", type=Path)
	parser.add_argument(
		"--upper", type=float, help="a tour length, to print the certified gap"
	)
	args = parser.parse_args(argv)
	bound, info = check(args.instance, args.certificate)
	value = float(bound)
	if Fraction(value) > bound:
		value = math.nextafter(value, -math.inf)
	result = {
		"accepted": True,
		"lower_bound": value,
		"lower_bound_exact": f"{bound.numerator}/{bound.denominator}",
		**info,
	}
	if args.upper:
		result["gap"] = 1 - value / args.upper
	print(json.dumps(result))
	return 0


if __name__ == "__main__":
	sys.exit(main())
