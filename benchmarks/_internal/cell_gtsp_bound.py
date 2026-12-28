"""Experimental TSPN lower bound: a generalized-TSP LP over boundary cells.

Not part of tpp.py and not used by any campaign. It needs numpy, networkx
and highspy, which are not project dependencies; run it with, for example,

	uv run --no-project --with numpy --with networkx --with highspy \
		python benchmarks/_internal/cell_gtsp_bound.py INSTANCE.dat --upper LENGTH

Argument (docs/algorithms/tspn-cell-bound.md): if no tour can lie in the
interior of a polygon region, every tour has one visit point per region on the
region's boundary, so the shortest closed polygon through one point of each
boundary (free order) is at most the tour length. Cover each boundary by short
segments ("cells"); a cell-to-cell distance is at most the distance between any
two of their points, so the generalized TSP over cells, with one cell per region,
is a lower bound, and so is the Lagrangian value of its LP relaxation for any
dual vector. `certify` evaluates that value with rounded duals: exactly in
rational arithmetic where it matters, and elsewhere with a priori error bounds
for binary64.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_paula import parse_dat

INF = math.inf
UNIT = 2.0**-53


# --- geometry (binary64) ------------------------------------------------------


def _point_segment(px, py, ax, ay, bx, by):
	dx, dy = bx - ax, by - ay
	length2 = dx * dx + dy * dy
	safe = np.where(length2 > 0, length2, 1.0)
	t = np.clip(
		np.where(length2 > 0, ((px - ax) * dx + (py - ay) * dy) / safe, 0.0), 0.0, 1.0
	)
	return np.hypot(px - ax - t * dx, py - ay - t * dy)


def _orient(ax, ay, bx, by, cx, cy):
	left, right = (bx - ax) * (cy - ay), (by - ay) * (cx - ax)
	# Shewchuk's orient2d bound for the computed sign, enlarged.
	return left - right, (4 * UNIT) * (np.abs(left) + np.abs(right))


def segment_distances(a, b):
	"""Binary64 segment distances and a mask of pairs whose sign tests are not certain."""
	ax, ay, bx, by = (a[..., k] for k in range(4))
	cx, cy, dx, dy = (b[..., k] for k in range(4))
	d = np.minimum(
		np.minimum(
			_point_segment(ax, ay, cx, cy, dx, dy),
			_point_segment(bx, by, cx, cy, dx, dy),
		),
		np.minimum(
			_point_segment(cx, cy, ax, ay, bx, by),
			_point_segment(dx, dy, ax, ay, bx, by),
		),
	)
	tests = [
		_orient(ax, ay, bx, by, cx, cy),
		_orient(ax, ay, bx, by, dx, dy),
		_orient(cx, cy, dx, dy, ax, ay),
		_orient(cx, cy, dx, dy, bx, by),
	]
	uncertain = np.zeros(np.broadcast(ax, cx).shape, bool)
	for value, bound in tests:
		uncertain |= (np.abs(value) <= bound) & (bound > 0)
	(o1, _), (o2, _), (o3, _), (o4, _) = tests
	cross = (o1 * o2 < 0) & (o3 * o4 < 0)
	return np.where(cross, 0.0, d), uncertain


def _exact_orient(a, b, c):
	return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _exact_point_segment2(p, a, b):
	dx, dy = b[0] - a[0], b[1] - a[1]
	length2 = dx * dx + dy * dy
	t = (
		Fraction(0)
		if length2 == 0
		else min(
			Fraction(1),
			max(Fraction(0), ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2),
		)
	)
	ex, ey = p[0] - a[0] - t * dx, p[1] - a[1] - t * dy
	return ex * ex + ey * ey


def exact_segment_distance_below(s, t):
	"""A binary64 number at most the exact distance between two segments with binary64 endpoints."""
	a, b, c, d = (
		(Fraction(float(v[0])), Fraction(float(v[1])))
		for v in ((s[0], s[1]), (s[2], s[3]), (t[0], t[1]), (t[2], t[3]))
	)
	o1, o2, o3, o4 = (
		_exact_orient(a, b, c),
		_exact_orient(a, b, d),
		_exact_orient(c, d, a),
		_exact_orient(c, d, b),
	)
	if o1 * o2 < 0 and o3 * o4 < 0:
		return 0.0
	q = min(
		_exact_point_segment2(a, c, d),
		_exact_point_segment2(b, c, d),
		_exact_point_segment2(c, a, b),
		_exact_point_segment2(d, a, b),
	)
	r = math.sqrt(float(q))
	while r > 0 and Fraction(r) ** 2 > q:
		r = math.nextafter(r, 0.0)
	return r


T_BITS = 40  # cell parameters are integers over 2**T_BITS along their edge


def region_edges(region):
	"""Edges of a region: one for a segment, the closed polyline for a polygon, none for a point."""
	if len(region) == 1:
		return []
	if len(region) == 2:
		return [(region[0], region[1])]
	return [(region[k], region[(k + 1) % len(region)]) for k in range(len(region))]


def cell_endpoints(region, edge, t0, t1):
	"""Binary64 endpoints of the cell [t0, t1] / 2**T_BITS of an edge (edge -1: the point region)."""
	if edge < 0:
		((x, y),) = region
		return (x, y, x, y)
	(x0, y0), (x1, y1) = region_edges(region)[edge]
	scale = 2.0**-T_BITS
	return (
		x0 + (x1 - x0) * (t0 * scale),
		y0 + (y1 - y0) * (t0 * scale),
		x0 + (x1 - x0) * (t1 * scale),
		y0 + (y1 - y0) * (t1 * scale),
	)


def boundary_cells(region, length):
	"""Descriptors (edge, t0, t1) of cells covering the boundary; each edge is split into a power of two."""
	if len(region) == 1:
		return [(-1, 0, 1 << T_BITS)]
	cells = []
	for edge, ((x0, y0), (x1, y1)) in enumerate(region_edges(region)):
		parts = 1
		while parts < (1 << 20) and math.hypot(x1 - x0, y1 - y0) / parts > length:
			parts *= 2
		step = (1 << T_BITS) // parts
		cells += [(edge, k * step, (k + 1) * step) for k in range(parts)]
	return cells


def no_interior_tour(regions):
	"""True if no tour can lie in the interior of a polygon: some region's bounding box is disjoint from its box."""
	boxes = [
		(
			min(x for x, _ in r),
			min(y for _, y in r),
			max(x for x, _ in r),
			max(y for _, y in r),
		)
		for r in regions
	]

	def apart(i, j):
		a, b = boxes[i], boxes[j]
		return b[0] > a[2] or b[2] < a[0] or b[1] > a[3] or b[3] < a[1]

	return all(
		len(r) < 3 or any(apart(i, j) for j in range(len(regions)))
		for i, r in enumerate(regions)
	)


# --- LP ----------------------------------------------------------------------


class CellLP:
	"""min d.x  s.t.  x(delta(v)) = 2 y_v,  y(C_k) = 1,  x(v:C_k) <= y_v,  x(delta(union of clusters)) >= 2,  0 <= x, y <= 1."""

	def __init__(self, cells, clusters, margin, link_cuts=True, subtour_cuts=True):
		"""`link_cuts` and `subtour_cuts` switch off a lazy family, for ablations only (both rows stay valid)."""
		import highspy

		self.link_cuts, self.subtour_cuts = link_cuts, subtour_cuts
		self.cells, self.clus = cells, clusters
		self.N, self.n = len(cells), int(clusters.max()) + 1
		self.margin = margin
		self.D = np.empty((self.N, self.N))
		self.uncertain = np.zeros((self.N, self.N), bool)
		for s in range(0, self.N, 256):
			self.D[s : s + 256], self.uncertain[s : s + 256] = segment_distances(
				cells[s : s + 256, None, :], cells[None, :, :]
			)
		# Pairs whose orientation signs binary64 cannot decide are recomputed exactly.
		for a, b in np.argwhere(np.triu(self.uncertain)).tolist():
			if clusters[a] != clusters[b]:
				self.D[a, b] = self.D[b, a] = exact_segment_distance_below(
					cells[a], cells[b]
				)
		# Lower bound used by the LP and the certificate (see `certify`).
		self.D = np.maximum(self.D - margin, 0.0)
		self.D[clusters[:, None] == clusters[None, :]] = np.inf
		h = self.h = highspy.Highs()
		h.setOptionValue("output_flag", False)
		h.setOptionValue("threads", 1)
		h.addVars(self.N, np.zeros(self.N), np.ones(self.N))
		for v in range(self.N):
			h.addRow(0.0, 0.0, 1, np.array([v], np.int32), np.array([-2.0]))
		for k in range(self.n):
			idx = np.where(clusters == k)[0].astype(np.int32)
			h.addRow(1.0, 1.0, len(idx), idx, np.ones(len(idx)))
		self.nrow = self.N + self.n
		self.edges, self.edge_set, self.inc = [], set(), {}
		self.links, self.secs = {}, []

	def add_edges(self, pairs):
		new = list(dict.fromkeys((min(v, w), max(v, w)) for v, w in pairs))
		new = [e for e in new if e not in self.edge_set]
		if not new:
			return 0
		starts, rows, vals, costs = [], [], [], []
		for v, w in new:
			kv, kw = self.clus[v], self.clus[w]
			starts.append(len(rows))
			r = [v, w] + [
				self.links[key] for key in ((v, kw), (w, kv)) if key in self.links
			]
			r += [row for row, member in self.secs if member[kv] != member[kw]]
			rows += r
			vals += [1.0] * len(r)
			costs.append(self.D[v, w])
			j = len(self.edges) + len(costs) - 1
			self.inc.setdefault((v, kw), []).append(j)
			self.inc.setdefault((w, kv), []).append(j)
			self.edge_set.add((v, w))
		self.h.addCols(
			len(new),
			np.array(costs),
			np.zeros(len(new)),
			np.ones(len(new)),
			len(rows),
			np.array(starts, np.int32),
			np.array(rows, np.int32),
			np.array(vals),
		)
		self.edges += new
		return len(new)

	def solution(self):
		value = np.array(self.h.getSolution().col_value)
		return value[: self.N], value[self.N :]

	def duals(self):
		"""Row duals with the signs a Lagrangian bound needs (>= rows nonnegative, <= rows nonpositive)."""
		dual = np.array(self.h.getSolution().row_dual)
		for row in self.links.values():
			dual[row] = min(dual[row], 0.0)
		for row, _ in self.secs:
			dual[row] = max(dual[row], 0.0)
		return dual

	def cluster_cut_weights(self, dual):
		W = np.zeros((self.n, self.n))
		for row, member in self.secs:
			W += dual[row] * (member[:, None] != member[None, :])
		return W

	def link_matrix(self, dual):
		M = np.zeros((self.N, self.n))
		for (v, k), row in self.links.items():
			M[v, k] = dual[row]
		return M

	def reduced_costs(self, dual):
		pi = dual[: self.N]
		R = self.D - pi[:, None] - pi[None, :]
		R -= self.cluster_cut_weights(dual)[self.clus][:, self.clus]
		M = self.link_matrix(dual)[:, self.clus]
		R -= M + M.T
		return R

	def y_reduced_costs(self, dual):
		return (
			2 * dual[: self.N]
			- dual[self.N + self.clus]
			+ self.link_matrix(dual).sum(axis=1)
		)

	def lagrangian(self, dual):
		R = self.reduced_costs(dual)
		value = dual[self.N : self.N + self.n].sum() + 2 * sum(
			dual[row] for row, _ in self.secs
		)
		upper = np.triu(np.minimum(R, 0.0), 1)
		value += (
			upper[np.isfinite(upper)].sum()
			+ np.minimum(self.y_reduced_costs(dual), 0.0).sum()
		)
		return float(value), R

	def separate(self, eps=1e-6):
		import networkx as nx

		y, x = self.solution()
		E = np.array(self.edges)
		active = x > 1e-9
		Ea, xa = E[active], x[active]
		kv, kw = self.clus[Ea[:, 0]], self.clus[Ea[:, 1]]
		load = {}
		for (v, w), a, b, value in zip(
			Ea.tolist(), kv.tolist(), kw.tolist(), xa.tolist()
		):
			load[(v, b)] = load.get((v, b), 0.0) + value
			load[(w, a)] = load.get((w, a), 0.0) + value
		added = 0
		for (v, k), value in load.items() if self.link_cuts else ():
			if value > y[v] + eps and (v, k) not in self.links:
				cols = [v] + [self.N + j for j in self.inc.get((v, k), [])]
				self.h.addRow(
					-INF,
					0.0,
					len(cols),
					np.array(cols, np.int32),
					np.array([-1.0] + [1.0] * (len(cols) - 1)),
				)
				self.links[(v, k)] = self.nrow
				self.nrow += 1
				added += 1
		graph = nx.Graph()
		graph.add_nodes_from(range(self.n))
		for a, b, value in zip(kv.tolist(), kw.tolist(), xa.tolist()):
			if graph.has_edge(a, b):
				graph[a][b]["capacity"] += value
			else:
				graph.add_edge(a, b, capacity=value)
		seen = set()
		for t in range(1, self.n) if self.subtour_cuts else ():
			cut, (_, side) = nx.minimum_cut(graph, 0, t)
			if cut < 2 - eps:
				member = np.zeros(self.n, bool)
				member[list(side)] = True
				if member.tobytes() in seen:
					continue
				seen.add(member.tobytes())
				crossing = member[self.clus[E[:, 0]]] != member[self.clus[E[:, 1]]]
				cols = (self.N + np.where(crossing)[0]).astype(np.int32)
				self.h.addRow(2.0, INF, len(cols), cols, np.ones(len(cols)))
				self.secs.append((self.nrow, member))
				self.nrow += 1
				added += 1
		return added

	def price(self, R, limit=20000):
		i, j = np.triu_indices(self.N, 1)
		rc = R[i, j]
		chosen = np.where(rc < -1e-9)[0]
		if len(chosen) > limit:
			chosen = chosen[np.argpartition(rc[chosen], limit)[:limit]]
		return self.add_edges(zip(i[chosen].tolist(), j[chosen].tolist()))

	def initial_edges(self, clusters_per_cell=8, cells_per_cluster=3):
		pairs = []
		for v in range(self.N):
			nearest = np.full(self.n, np.inf)
			np.minimum.at(nearest, self.clus, self.D[v])
			for k in np.argsort(nearest)[:clusters_per_cell]:
				if k == self.clus[v]:
					continue
				idx = np.where(self.clus == k)[0]
				pairs += [
					(v, int(w))
					for w in idx[np.argsort(self.D[v, idx])[:cells_per_cluster]]
				]
		# One complete tour through the first cell of every cluster keeps the restricted LP feasible.
		first = [int(np.argmax(self.clus == k)) for k in range(self.n)]
		pairs += [(first[k], first[(k + 1) % self.n]) for k in range(self.n)]
		self.add_edges(pairs)

	def solve(self, time_limit=1800.0):
		import highspy

		"""Cut and price until no cut is violated and no column prices out; returns the best Lagrangian value."""
		start, best = time.time(), -math.inf
		self.initial_edges()
		while time.time() - start < time_limit:
			self.h.run()
			if self.h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
				raise RuntimeError(f"cell LP: {self.h.getModelStatus()}")
			if self.separate():
				continue
			value, R = self.lagrangian(self.duals())
			best = max(best, value)
			if not self.price(R):
				break
		return best


def make_cells(regions, length):
	"""Binary64 cells, their regions, and exact descriptors (region, edge, t0, t1)."""
	desc = [
		(i, *c)
		for i, region in enumerate(regions)
		for c in boundary_cells(region, length)
	]
	return cells_from_descriptors(regions, np.array(desc, np.int64))


def cells_from_descriptors(regions, desc):
	cells = np.array(
		[cell_endpoints(regions[r], e, t0, t1) for r, e, t0, t1 in desc.tolist()], float
	)
	return cells, desc[:, 0].copy(), desc


def refine(regions, desc, y, shortest):
	"""Halve every cell the LP visits (y > 0) and that is longer than `shortest`."""
	cells, _, _ = cells_from_descriptors(regions, desc)
	length = np.hypot(cells[:, 2] - cells[:, 0], cells[:, 3] - cells[:, 1])
	split = (
		(y > 1e-7)
		& (length > shortest)
		& (desc[:, 1] >= 0)
		& (desc[:, 3] - desc[:, 2] >= 2)
	)
	a = desc[split]
	middle = (a[:, 2] + a[:, 3]) // 2
	left = np.c_[a[:, :3], middle]
	right = np.c_[a[:, :2], middle, a[:, 3]]
	new = np.concatenate([desc[~split], left, right])
	order = np.lexsort((new[:, 2], new[:, 1], new[:, 0]))
	return new[order], int(split.sum())


# --- certificate ----------------------------------------------------------------


def coordinate_margin(regions):
	"""Absolute bound on the binary64 errors in cell endpoints and distances (generous)."""
	scale = max(1.0, max(abs(c) for r in regions for p in r for c in p))
	return 1e-9 * scale


def certify(lp, regions):
	"""Lower bound on the TSPN optimum from the LP's current duals, proved without trusting the LP solver.

	The cells' binary64 endpoints lie within 4u*scale of the exact subdivision points, so the cells cover
	every boundary up to that distance; segment distances carry a relative error of a few u. The LP's
	distances already subtract `margin` = 1e-9*scale, which dominates both by orders of magnitude, and pairs
	whose orientation signs are uncertain count as distance zero. Every reduced cost is evaluated in binary64
	with an a priori error bound; columns whose reduced cost is not certainly nonnegative, and the dual
	objective, are then evaluated in exact rational arithmetic from the binary64 duals.
	"""
	if not no_interior_tour(regions):
		raise ValueError(
			"a tour could lie inside a polygon; the boundary argument does not apply"
		)
	if lp.n < 3:
		raise ValueError("the link rows and x <= 1 need at least three regions")
	dual = lp.duals()
	N = lp.N
	M = lp.link_matrix(dual)
	pi = dual[:N]
	R = lp.reduced_costs(dual)
	# |error| of R <= 8u * (|D| + |pi_a| + |pi_b| + |W| + |M_a| + |M_b|) + accumulation in W (bounded below).
	absW = np.zeros((lp.n, lp.n))
	for row, member in lp.secs:
		absW += abs(dual[row]) * (member[:, None] != member[None, :])
	absM = np.abs(M)
	D = np.where(np.isfinite(lp.D), lp.D, 0.0)
	size = 8 + len(lp.secs) + 8
	bound = (
		size
		* UNIT
		* (
			D
			+ np.abs(pi)[:, None]
			+ np.abs(pi)[None, :]
			+ absW[lp.clus][:, lp.clus]
			+ absM[:, lp.clus]
			+ absM[:, lp.clus].T
		)
	)
	same = lp.clus[:, None] == lp.clus[None, :]
	critical = np.triu((R - bound < 0) & ~same, 1)
	exact = lambda v: Fraction(float(v))
	secs = [(exact(dual[row]), member) for row, member in lp.secs if dual[row] != 0]
	links = {key: exact(dual[row]) for key, row in lp.links.items() if dual[row] != 0}
	value = sum((exact(dual[N + k]) for k in range(lp.n)), Fraction(0)) + 2 * sum(
		(w for w, _ in secs), Fraction(0)
	)
	negative = Fraction(0)
	pairs = np.argwhere(critical)
	for a, b in pairs.tolist():
		ka, kb = lp.clus[a], lp.clus[b]
		rc = (
			exact(lp.D[a, b])
			- exact(pi[a])
			- exact(pi[b])
			- links.get((a, kb), 0)
			- links.get((b, ka), 0)
		)
		rc -= sum((w for w, member in secs if member[ka] != member[kb]), Fraction(0))
		if rc < 0:
			negative += rc
	link_sum = {}
	for (u, _), w in links.items():
		link_sum[u] = link_sum.get(u, Fraction(0)) + w
	for v in range(N):
		rc = (
			2 * exact(pi[v])
			- exact(dual[N + lp.clus[v]])
			+ link_sum.get(v, Fraction(0))
		)
		if rc < 0:
			negative += rc
	return value + negative, len(pairs)


DUAL_BITS = 30  # exported duals are integers over 2**DUAL_BITS


def export_certificate(lp, desc, instance, path):
	"""Cells and duals rounded to multiples of 2**-DUAL_BITS, for the independent checker."""
	import hashlib

	dual = lp.duals()
	q = lambda v: round(float(v) * 2.0**DUAL_BITS)
	data = {
		"format": "tspn-cell-lagrangian-1",
		"instance_sha256": hashlib.sha256(Path(instance).read_bytes()).hexdigest(),
		"t_bits": T_BITS,
		"dual_bits": DUAL_BITS,
		"cells": desc.tolist(),
		"pi": [q(v) for v in dual[: lp.N]],
		"g": [q(v) for v in dual[lp.N : lp.N + lp.n]],
		"links": [
			[v, k, min(0, q(dual[row]))]
			for (v, k), row in lp.links.items()
			if q(dual[row]) < 0
		],
		"secs": [
			[np.where(m)[0].tolist(), max(0, q(dual[row]))]
			for row, m in lp.secs
			if q(dual[row]) > 0
		],
	}
	Path(path).write_text(json.dumps(data))


# --- driver -------------------------------------------------------------------


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
	parser.add_argument("instance", type=Path, help="Paula-format .dat file")
	parser.add_argument(
		"--upper", type=float, help="best known tour length, for percentages"
	)
	parser.add_argument(
		"--cell",
		type=float,
		default=0.2,
		help="initial cell length as a fraction of upper/n (default 0.2)",
	)
	parser.add_argument(
		"--rounds", type=int, default=10, help="refinement rounds (default 10)"
	)
	parser.add_argument("--max-cells", type=int, default=4000)
	parser.add_argument(
		"--export",
		type=Path,
		help="write the last round's cells and rounded duals here (JSON)",
	)
	parser.add_argument(
		"--certify", action="store_true", help="certify the last round's bound (slow)"
	)
	args = parser.parse_args(argv)
	regions = parse_dat(args.instance.read_text())
	scale = (args.upper or 1.0) / len(regions)
	cells, clusters, desc = make_cells(
		regions, args.cell * scale if args.upper else math.inf
	)
	margin = coordinate_margin(regions)
	start = time.time()
	for round_ in range(args.rounds):
		lp = CellLP(cells, clusters, margin)
		value = lp.solve()
		record = {
			"round": round_,
			"cells": lp.N,
			"bound": value,
			"seconds": round(time.time() - start, 1),
		}
		if args.upper:
			record["percent"] = 100 * value / args.upper
		y, _ = lp.solution()
		desc2, split = refine(regions, desc, y, 1e-3 * scale)
		last = round_ == args.rounds - 1 or not split or len(desc2) > args.max_cells
		if last and args.certify:
			certified, critical = certify(lp, regions)
			down = float(certified)
			if Fraction(down) > certified:
				down = math.nextafter(down, -math.inf)
			record |= {"certified": down, "critical_pairs": critical}
		if last and args.export:
			export_certificate(lp, desc, args.instance, args.export)
			record["exported"] = str(args.export)
		print(json.dumps(record), flush=True)
		if last:
			break
		desc = desc2
		cells, clusters, desc = cells_from_descriptors(regions, desc)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
