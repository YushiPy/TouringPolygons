#pragma once

#include "tpp/geometry/common.h"

#include <vector>

namespace tpp {

	std::vector<std::vector<Vector2>> decompose_polygon(const std::vector<Vector2> &polygon);
	// Convex pieces of a simple polygon minus the open interiors of its holes
	// (simple polygons strictly inside it, pairwise disjoint; any orientation).
	// Every piece vertex is an input vertex and the pieces' union is exactly the
	// polygon with holes: a maximal set of noncrossing diagonals, chosen with
	// exact orientation tests, triangulates it, and adjacent pieces are merged
	// while their union stays convex (Hertel and Mehlhorn). Throws if the input
	// violates these assumptions in a way the construction detects.
	std::vector<std::vector<Vector2>> decompose_polygon_with_holes(
		const std::vector<Vector2> &outer, const std::vector<std::vector<Vector2>> &holes);
}

