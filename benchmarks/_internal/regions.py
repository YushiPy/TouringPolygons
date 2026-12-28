"""Regions of the free-order TPP/TSPN with holes or several components.

A plain region stays what it always was: a list of vertices (a point, a
segment or a simple polygon). A region with holes or several components is a
dict ``{"components": [{"outer": [...], "holes": [[...], ...]}, ...]}``: the
union of its components, each a point, a segment or a simple polygon minus the
open interiors of its holes. The contract is docs/algorithms/tspn.md, "Holes
and disconnected regions"; the native solver reads such instances with
``tpp-unordered --regions``.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

Point = tuple[float, float]


def is_general(region: Any) -> bool:
	return isinstance(region, dict)


def make_region(components: Sequence[tuple[Sequence[Point], Sequence[Sequence[Point]]]]) -> Any:
	"""A plain vertex list for one component without holes, else the general form."""
	if len(components) == 1 and not components[0][1]:
		return list(components[0][0])
	return {'components': [{'outer': [list(p) for p in outer], 'holes': [[list(p) for p in hole] for hole in holes]}
		for outer, holes in components]}


def components(region: Any) -> list[tuple[list, list[list]]]:
	"""(outer, holes) for every component; a plain region is one component without holes."""
	if is_general(region):
		return [(component['outer'], list(component.get('holes', []))) for component in region['components']]
	return [(region, [])]


def rings(region: Any) -> list[list]:
	return [ring for outer, holes in components(region) for ring in (outer, *holes)]


def vertex_count(region: Any) -> int:
	return sum(len(ring) for ring in rings(region))


def any_general(regions: Sequence[Any]) -> bool:
	return any(is_general(region) for region in regions)


def hole_count(region: Any) -> int:
	return sum(len(holes) for _, holes in components(region))
