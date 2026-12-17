#pragma once

#include "tpp/geometry/vec2.h"

#include <cstddef>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_map>
#include <vector>

namespace tpp::unordered_detail {
	using Polygon = std::vector<Vector2>;

	struct Contact {
		double distance;
		double position;
		double squared_distance = 0;
		// Closest point of the region found for a positive distance. Any point
		// of the region bounds later distances from above (visit anchors).
		Vector2 polygon_point{};
	};
	struct ContactEdge {
		Vector2 start, end, direction;
		double squared;
		ContactEdge(Vector2 start, Vector2 end);
	};
	struct ContactSegment : ContactEdge {
		Vector2 minimum, maximum;
		ContactSegment(Vector2 start, Vector2 end);
	};
	// Immutable preparation; both overloads below use the same query algorithm.
	struct PreparedContactPolygon {
		Vector2 minimum, maximum;
		std::vector<ContactEdge> edges;
		// From 64 vertices, a strictly convex polygon (by computed turn signs;
		// reversed when clockwise) is queried by SegmentContactCache in
		// O(log m) per segment, with the full scan's arithmetic on the edges
		// that hold its result.
		bool convex = false, reversed = false;
		explicit PreparedContactPolygon(const Polygon &polygon);
	};
	struct PreparedContactPath {
		std::vector<ContactSegment> segments;
		explicit PreparedContactPath(const Polygon &path = {});
		void prepare(const Polygon &path);
	};
	class SegmentContactCache {
		using Key = std::array<uint64_t,4>;
		// Direct-mapped: each (segment, polygon) pair has one slot, and a
		// colliding pair overwrites it. Sized once per search; no allocation
		// per query and no wholesale eviction.
		struct Entry {
			Key segment{};
			size_t polygon = std::numeric_limits<size_t>::max();
			Contact contact{0, 0};
		};
		std::vector<Entry> table_;
        std::vector<const PreparedContactPolygon *> polygons_;
        std::optional<uint64_t> tolerance_bits_;
		void invalidate();
	public:
		size_t queries=0,hits=0;
		// upper_distance, when finite, is an upper bound of the path's
		// distance to the polygon (e.g. path_point_distance to one of its
		// points). Segments whose boxes lie beyond it, with a rounding margin,
		// cannot hold the closest or a touching contact and are skipped; the
		// result is the one of a full scan.
		Contact query(const PreparedContactPath &path,const PreparedContactPolygon &polygon,
			size_t polygon_index,size_t polygon_count,double tolerance,
			double upper_distance=std::numeric_limits<double>::infinity());
	};

	double path_length(const Polygon &path);
	// Exact sign of the turn (b-a) x (c-b): binary64 when it exceeds its a
	// priori error bound, else rational arithmetic.
	int turn_sign(Vector2 a, Vector2 b, Vector2 c);
	// Counterclockwise and strictly convex in exact arithmetic (exact turns).
	Polygon convex_hull(Polygon polygon);
	Contact contact(const Polygon &path, const Polygon &polygon, double tolerance);
	Contact contact(const PreparedContactPath &path, const PreparedContactPolygon &polygon, double tolerance);
	// The polygon counterclockwise and strictly convex, if it is (else nothing).
	std::optional<Polygon> counterclockwise_convex(const Polygon &polygon);
	// Euclidean distance between two counterclockwise strictly convex polygons
	// by GJK, each support an O(log m) binary search: a floating estimate of
	// the distance contact() measures between them, for heuristics only.
	double convex_distance(const Polygon &a, const Polygon &b);
	// Distance from a point to a prepared path, with the projection used by
	// contact(); an upper bound for the path's distance to any region holding it.
	double path_point_distance(const PreparedContactPath &path, Vector2 point);
	enum class PerimeterSamplingWorkModel { AdjacentPairs, AllPairs };
	double perimeter_sampling_work_budget(double log2_complexity);
	std::vector<size_t> choose_perimeter_sample_point_counts(
		const std::vector<Polygon> &polygons, double work_budget,
		PerimeterSamplingWorkModel model);
	Polygon evenly_spaced_perimeter_points(const Polygon &polygon, size_t point_count);
	// Exact one-contact minimization over the polygon boundary, with a feasible
	// preferred point retained when it has the same objective (e.g. pass-through).
	Vector2 best_contact(Vector2 left, Vector2 right, const Polygon &polygon, Vector2 preferred);
	// best_contact for a convex polygon (either orientation) in O(log m) from
	// 64 vertices: membership of either endpoint by a fan binary search, then
	// the loop's candidates on the edges where the line through the endpoints
	// crosses the polygon (when the segment meets it), else around the
	// feature of the last-step map (Dror et al.) of `left` holding `right`.
	// The result is kept only with its certificate: the cost's descent
	// direction is an outward normal there (the point is extreme toward it),
	// or the cost equals the segment length. Otherwise, and below 64
	// vertices, it is best_contact's. For proposals: a nonconvex polygon may
	// get a worse point.
	Vector2 best_contact_convex(Vector2 left, Vector2 right, const Polygon &polygon, Vector2 preferred);

	// A region that is not one simple polygon (docs/algorithms/tspn.md, "Holes
	// and disconnected regions"): the union of its components, each a point, a
	// segment or a counterclockwise simple polygon minus the open interiors of
	// its holes (counterclockwise simple polygons strictly inside it, pairwise
	// disjoint; holes[i] is empty for points and segments). An empty shape
	// stands for the plain polygon kept beside it.
	struct RegionShape {
		std::vector<Polygon> components;
		std::vector<std::vector<Polygon>> holes;
		bool general() const { return !components.empty(); }
	};
	// contact() for a region: the same tolerance semantics, minimized over the
	// components. A path that starts inside a hole meets that component only
	// through the hole's boundary, so its distance is the boundary's.
	Contact region_contact(const Polygon &path, const RegionShape &shape, double tolerance);
	// best_contact over the region (heuristics only): the best component, and a
	// point strictly inside a hole is replaced by the best point of its boundary.
	Vector2 region_best_contact(Vector2 left, Vector2 right, const RegionShape &shape, Vector2 preferred);
	// Convex hull of every component.
	Polygon region_hull(const RegionShape &shape);
	// Convex pieces whose union is exactly the region, each a subset of it:
	// points and segments themselves, the optimal partition of a simple
	// polygon, and decompose_polygon_with_holes for a polygon with holes.
	std::vector<Polygon> region_convex_pieces(const RegionShape &shape);
	// Exact: q lies in the open interior of the simple polygon (either orientation).
	bool strictly_inside(Vector2 q, const Polygon &polygon);
	// Exact tests of a visit (docs/algorithms/tspn.md, "Strict certificate"):
	// the closed segments ab and cd share a point; the path meets the closed
	// region (a point, a segment or a simple polygon); the path meets the
	// region of a shape (some component, minus the open interiors of its
	// holes). Every sign comes from turn_sign, so no tolerance is involved.
	bool segments_meet(Vector2 a, Vector2 b, Vector2 c, Vector2 d);
	bool path_meets_region(const Polygon &path, const Polygon &region);
	bool path_meets_shape(const Polygon &path, const RegionShape &shape);
}
