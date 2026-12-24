#pragma once

#include "tpp/convex/solution.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace tpp::detail {

	// The disjoint cores assume CCW boundaries. Normalize only when necessary;
	// already-CCW inputs retain the existing solver and storage representation.
	inline std::optional<std::vector<std::vector<Vector2>>> normalized_winding(
			const std::vector<std::vector<Vector2>> &polygons) {
		// By the signed area, so that a reversed polygon is never clockwise
		// again: the callers normalize and call themselves. The first nonzero
		// turn, used before 2026-11-20, could stay negative after reversal on a
		// region with repeated vertices (a segment written as [a, b, a]), and
		// the call recursed until the stack overflowed. Zero area (a point or
		// a segment) is left as it is, and so is an area within its rounding
		// error (three nearly collinear vertices): the sum is taken in another
		// order after reversal, and its sign need not flip. The error is bounded
		// by the products, taken from the first vertex: about the origin, a
		// small polygon far away has an error above its own area, and until
		// 2026-12-22 the bound was that of the terms after their cancellation.
		auto clockwise = [](const std::vector<Vector2> &p) {
			double area = 0, magnitude = 0;
			for (size_t j = 1; j + 1 < p.size(); ++j) {
				const Vector2 a = p[j] - p[0], b = p[j + 1] - p[0];
				const double left = a.x * b.y, right = a.y * b.x;
				area += left - right;
				magnitude += std::abs(left) + std::abs(right);
			}
			return area < -double(p.size() + 4) * std::numeric_limits<double>::epsilon() * magnitude;
		};
		std::optional<std::vector<std::vector<Vector2>>> result;
		for (size_t i = 0; i < polygons.size(); ++i) {
			if (!clockwise(polygons[i])) continue;
			if (!result) result = polygons;
			std::reverse((*result)[i].begin(), (*result)[i].end());
		}
		return result;
	}
}
