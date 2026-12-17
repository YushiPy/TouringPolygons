// decompose_polygon_with_holes (tpp/nonconvex/decomposition.h). Kept apart from
// decomposition.cpp, which the dashboard's WASM build compiles without the
// exact predicates of solvers/unordered_geometry.cpp.
#include "tpp/nonconvex/decomposition.h"
#include "solvers/unordered_geometry.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tpp {
	namespace {
		using unordered_detail::turn_sign;
		using Point = Vector2;
		bool same(Point a, Point b) { return a.x == b.x && a.y == b.y; }
		// c strictly left of the directed line ab, or left or on it (exact).
		bool left(Point a, Point b, Point c) { return turn_sign(a, b, c) > 0; }
		bool left_on(Point a, Point b, Point c) { return turn_sign(a, b, c) >= 0; }
		bool on_closed_segment(Point a, Point b, Point c) {
			return turn_sign(a, b, c) == 0 && std::min(a.x, b.x) <= c.x && c.x <= std::max(a.x, b.x)
				&& std::min(a.y, b.y) <= c.y && c.y <= std::max(a.y, b.y);
		}
		bool closed_segments_meet(Point a, Point b, Point c, Point d) {
			const int abc = turn_sign(a, b, c), abd = turn_sign(a, b, d), cda = turn_sign(c, d, a), cdb = turn_sign(c, d, b);
			if (abc * abd < 0 && cda * cdb < 0) return true;
			return on_closed_segment(a, b, c) || on_closed_segment(a, b, d) || on_closed_segment(c, d, a) || on_closed_segment(c, d, b);
		}
		// The open segment uv meets the closed segment ab only at u or v.
		bool clear_of(Point u, Point v, Point a, Point b) {
			const bool au = same(a, u), av = same(a, v), bu = same(b, u), bv = same(b, v);
			if ((au && bv) || (av && bu)) return false;  // the same segment
			if (au || av || bu || bv) {
				// One shared endpoint: they also meet elsewhere only if the other
				// endpoint of ab lies on uv, collinear beyond the shared point.
				const Point shared = au || bu ? u : v, other = au || av ? b : a, far = au || bu ? v : u;
				return !(turn_sign(shared, far, other) == 0 && (other - shared).dot(far - shared) > 0);
			}
			return !closed_segments_meet(u, v, a, b);
		}
	}

	std::vector<std::vector<Vector2>> decompose_polygon_with_holes(
		const std::vector<Vector2> &outer, const std::vector<std::vector<Vector2>> &holes) {
		// Rings oriented with the region on their left: the outer polygon
		// counterclockwise, the holes clockwise.
		auto area2 = [](const std::vector<Point> &ring) {
			double area = 0;
			for (size_t i = 0; i < ring.size(); ++i) area += (ring[i] - ring[0]).cross(ring[(i + 1) % ring.size()] - ring[0]);
			return area;
		};
		std::vector<std::vector<Point>> rings{outer};
		rings.insert(rings.end(), holes.begin(), holes.end());
		for (size_t r = 0; r < rings.size(); ++r) {
			if (rings[r].size() < 3 || area2(rings[r]) == 0) throw std::invalid_argument("Polygon with holes: degenerate ring.");
			if ((area2(rings[r]) > 0) != (r == 0)) std::reverse(rings[r].begin(), rings[r].end());
		}
		// Vertices by coordinates; every boundary edge is directed with the region on its left.
		std::vector<Point> vertices;
		std::map<std::pair<double, double>, size_t> index;
		auto id = [&](Point p) {
			const auto [it, inserted] = index.try_emplace({p.x, p.y}, vertices.size());
			if (inserted) vertices.push_back(p);
			return it->second;
		};
		struct Corner { size_t vertex, previous, next; };
		std::vector<Corner> corners;
		std::vector<std::pair<size_t, size_t>> boundary;
		for (const auto &ring : rings) {
			const size_t m = ring.size();
			for (size_t i = 0; i < m; ++i) {
				corners.push_back({id(ring[i]), id(ring[(i + m - 1) % m]), id(ring[(i + 1) % m])});
				boundary.emplace_back(id(ring[i]), id(ring[(i + 1) % m]));
			}
		}
		if (corners.size() != vertices.size()) throw std::invalid_argument("Polygon with holes: repeated vertex.");
		// The direction toward w leaves corner c into the region's interior
		// (O'Rourke's in-cone test, strict).
		auto in_cone = [&](const Corner &c, Point w) {
			const Point a = vertices[c.vertex], previous = vertices[c.previous], next = vertices[c.next];
			if (left_on(a, next, previous)) return left(a, w, previous) && left(w, a, next);
			return !(left_on(a, w, next) && left_on(w, a, previous));
		};
		std::vector<std::pair<size_t, size_t>> candidates;
		for (size_t i = 0; i < corners.size(); ++i) for (size_t j = i + 1; j < corners.size(); ++j)
			candidates.emplace_back(i, j);
		// Shorter diagonals first: any maximal set triangulates; short ones give rounder triangles.
		auto squared = [&](const std::pair<size_t, size_t> &d) {
			return (vertices[corners[d.first].vertex] - vertices[corners[d.second].vertex]).length_squared();
		};
		std::stable_sort(candidates.begin(), candidates.end(), [&](const auto &x, const auto &y) { return squared(x) < squared(y); });
		std::vector<std::pair<size_t, size_t>> diagonals;
		for (const auto &[i, j] : candidates) {
			const size_t u = corners[i].vertex, v = corners[j].vertex;
			const Point pu = vertices[u], pv = vertices[v];
			if (!in_cone(corners[i], pv) || !in_cone(corners[j], pu)) continue;
			bool valid = true;
			for (const auto &[a, b] : boundary) if (!clear_of(pu, pv, vertices[a], vertices[b])) { valid = false; break; }
			for (size_t k = 0; valid && k < diagonals.size(); ++k)
				if (!clear_of(pu, pv, vertices[diagonals[k].first], vertices[diagonals[k].second])) valid = false;
			if (valid) diagonals.emplace_back(u, v);
		}
		// Faces left of the directed edges: after edge a->b, take the first edge
		// out of b clockwise from b->a.
		std::vector<std::vector<size_t>> out(vertices.size());
		std::vector<std::pair<size_t, size_t>> half_edges = boundary;
		for (const auto &[u, v] : diagonals) { half_edges.emplace_back(u, v); half_edges.emplace_back(v, u); }
		// Every neighbor, in both directions, orders the turns around a vertex.
		for (const auto &[a, b] : half_edges) out[a].push_back(b);
		for (const auto &[a, b] : boundary) out[b].push_back(a);
		for (size_t a = 0; a < vertices.size(); ++a) {
			const Point origin = vertices[a];
			auto upper = [&](Point p) { return p.y > origin.y || (p.y == origin.y && p.x > origin.x); };
			std::sort(out[a].begin(), out[a].end(), [&](size_t x, size_t y) {
				const Point p = vertices[x], q = vertices[y];
				if (upper(p) != upper(q)) return upper(p);
				return turn_sign(origin, p, q) > 0;  // counterclockwise angle order
			});
		}
		std::map<std::pair<size_t, size_t>, bool> used;
		for (const auto &edge : half_edges) used[edge] = false;
		std::vector<std::vector<size_t>> faces;
		for (const auto &start : half_edges) {
			if (used.at(start)) continue;
			std::vector<size_t> face;
			auto edge = start;
			for (size_t steps = 0; !used.at(edge); ++steps) {
				if (steps > half_edges.size()) throw std::runtime_error("Polygon with holes: face traversal failed.");
				used[edge] = true;
				face.push_back(edge.first);
				const auto &around = out[edge.second];
				const auto back = std::find(around.begin(), around.end(), edge.first);
				if (back == around.end()) throw std::runtime_error("Polygon with holes: missing twin edge.");
				// Clockwise from b->a is the previous one in counterclockwise order.
				const size_t position = size_t(back - around.begin());
				edge = {edge.second, around[(position + around.size() - 1) % around.size()]};
				if (!used.contains(edge)) throw std::runtime_error("Polygon with holes: a face leaves the region.");
			}
			if (edge != start) throw std::runtime_error("Polygon with holes: open face.");
			faces.push_back(std::move(face));
		}
		double total = 0, expected = 0;
		for (const auto &ring : rings) expected += area2(ring);
		for (const auto &face : faces) {
			if (face.size() != 3 || turn_sign(vertices[face[0]], vertices[face[1]], vertices[face[2]]) <= 0)
				throw std::runtime_error("Polygon with holes: the diagonals did not triangulate it.");
			total += (vertices[face[1]] - vertices[face[0]]).cross(vertices[face[2]] - vertices[face[0]]);
		}
		// An exactly nonoverlapping set of positive triangles inside the region;
		// a missing triangle would leave an area gap far above rounding.
		if (!(std::abs(total - expected) <= 1e-9 * std::max(std::abs(expected), 1e-300)))
			throw std::runtime_error("Polygon with holes: triangles do not cover it.");
		// Hertel and Mehlhorn: remove a diagonal when the union of its two
		// faces is convex (only its two endpoints change their turns).
		auto convex = [&](const std::vector<size_t> &face) {
			for (size_t i = 0; i < face.size(); ++i)
				if (turn_sign(vertices[face[(i + face.size() - 1) % face.size()]], vertices[face[i]], vertices[face[(i + 1) % face.size()]]) < 0)
					return false;
			return true;
		};
		auto find_edge = [&](size_t a, size_t b) -> std::pair<size_t, size_t> {
			for (size_t f = 0; f < faces.size(); ++f)
				for (size_t i = 0; i < faces[f].size(); ++i)
					if (faces[f][i] == a && faces[f][(i + 1) % faces[f].size()] == b) return {f, i};
			throw std::runtime_error("Polygon with holes: missing face edge.");
		};
		for (size_t k = diagonals.size(); k-- > 0;) {  // longest first
			const auto [u, v] = diagonals[k];
			const auto [f, i] = find_edge(u, v);
			const auto [g, j] = find_edge(v, u);
			if (f == g) continue;
			// f = ... u v ..., g = ... v u ...: f from v around to u, then g strictly between u and v.
			std::vector<size_t> merged;
			const size_t fm = faces[f].size(), gm = faces[g].size();
			for (size_t s = 0; s < fm; ++s) merged.push_back(faces[f][(i + 1 + s) % fm]);
			for (size_t s = 2; s < gm; ++s) merged.push_back(faces[g][(j + s) % gm]);
			if (!convex(merged)) continue;
			faces[f] = std::move(merged);
			faces.erase(faces.begin() + g);
		}
		std::vector<std::vector<Vector2>> pieces;
		for (const auto &face : faces) {
			auto &piece = pieces.emplace_back();
			for (auto v : face) piece.push_back(vertices[v]);
		}
		return pieces;
	}
}
