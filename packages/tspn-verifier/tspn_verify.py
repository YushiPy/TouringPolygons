#!/usr/bin/env python3
"""Check a proof that  L <= OPT <= U  for a traveling salesman problem with
polygonal neighborhoods (TSPN).

    tspn_verify.py INSTANCE PROOF [--max-ratio 1.001]

OPT is the length of a shortest closed tour that meets every region. The
program reads the original instance and a proof file, uses only integers (every
input number is a binary64 number, hence an integer over a power of two), and
prints VERIFIED (exit status 0) or REJECTED with the reason (exit status 1). It
imports nothing from the solver and nothing outside Python's standard library.

The file format and the proof that acceptance implies L <= OPT <= U are in
docs/algorithms/tspn-proof-verifier.md. In short:

* U: the proof gives a tour. It must meet every region, and its length,
  rounded up, must be at most U.
* L: the proof gives a tree. A node is a cyclic sequence of regions, each
  either whole or restricted to one of its pieces, and stands for the tours
  that visit them in this order. The children of a node must cover it: a
  missing region is inserted in every gap, or a whole region is replaced by
  each of its pieces. A leaf gives one vector of norm at most one per link,
  and weak duality with these vectors must give a bound of at least L.
"""
import argparse
import gzip
import json
import re
import sys
from collections import Counter
from fractions import Fraction
from math import isqrt


class Rejected(Exception):
    pass


def require(condition, message):
    if not condition:
        raise Rejected(message)


# --- Instance ---------------------------------------------------------------
# A region is a list of components, and a component is a list of rings of
# binary64 points: the outer ring, then its holes. An outer ring with one point
# is a point, with two points a segment.

def ring_of(points):
    ring = [(float(x), float(y)) for x, y in points]
    return ring[:-1] if len(ring) > 1 and ring[0] == ring[-1] else ring


def region_from_wkt(text):
    kind, body = re.fullmatch(r'\s*([A-Za-z]+)\s*(\(.*\))\s*', text, re.S).groups()
    # The coordinates become nested lists: "(1 2, 3 4)" -> [[1,2],[3,4]].
    body = re.sub(r'([^\s(),]+)\s+([^\s(),]+)', r'["\1","\2"]', body)
    nested = json.loads(body.replace('(', '[').replace(')', ']'))
    kind = kind.upper()
    if kind == 'MULTIPOLYGON':
        return [[ring_of(ring) for ring in polygon] for polygon in nested]
    require(kind in ('POLYGON', 'POINT', 'LINESTRING'), f'unsupported geometry {kind}')
    return [[ring_of(ring) for ring in nested]] if kind == 'POLYGON' else [[ring_of(nested)]]


def region_from_json(value):
    if isinstance(value, str):
        return region_from_wkt(value)
    if isinstance(value, dict):
        return [[ring_of(r) for r in (c['outer'], *c.get('holes', []))] for c in value['components']]
    return [[ring_of(value)]]


def read_instance(path):
    """JSON with a list of regions under "regions" or "polygons" (WKT text, a
    vertex list, or {"components": [{"outer": ..., "holes": ...}]}), or the
    plain text that --write-text produces."""
    with open(path) as file:
        text = file.read()
    if text.lstrip()[:1] in '{[':
        data = json.loads(text)
        if isinstance(data, dict):
            data = data['regions'] if 'regions' in data else data['polygons']
        return [region_from_json(value) for value in data]
    words = iter(text.split())

    def ring():
        return ring_of([(next(words), next(words)) for _ in range(int(next(words)))])
    require(next(words) == 'tspn-regions', 'unknown instance format')
    return [[[ring() for _ in range(int(next(words)))] for _ in range(int(next(words)))]
            for _ in range(int(next(words)))]


def write_text(regions, file):
    """The plain text read by tspn_verify.cpp: counts of regions, of the
    components of each region and of the rings of each component, then each
    ring as its number of points and coordinates."""
    print('tspn-regions', len(regions), file=file)
    for region in regions:
        print(len(region), file=file)
        for component in region:
            print(len(component), file=file)
            for ring in component:
                print(len(ring), *(repr(c) for point in ring for c in point), file=file)


# --- Exact plane geometry on integer points -----------------------------------

def turn(a, b, c):
    """Sign of the turn a -> b -> c: positive when c is to the left of ab."""
    d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (d > 0) - (d < 0)


def on_segment(p, a, b):
    return (turn(a, b, p) == 0 and min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= p[1] <= max(a[1], b[1]))


def segments_meet(a, b, c, d):
    """Whether the closed segments ab and cd (possibly points) share a point."""
    if (max(a[0], b[0]) < min(c[0], d[0]) or max(c[0], d[0]) < min(a[0], b[0]) or
            max(a[1], b[1]) < min(c[1], d[1]) or max(c[1], d[1]) < min(a[1], b[1])):
        return False
    return (turn(a, b, c) * turn(a, b, d) < 0 and turn(c, d, a) * turn(c, d, b) < 0
            or on_segment(a, c, d) or on_segment(b, c, d) or on_segment(c, a, b) or on_segment(d, a, b))


def edges(ring):
    return list(zip(ring, ring[1:] + ring[:1]))


def overlap(a, b, c, d):
    """Whether the segments ab and cd share a segment of positive length."""
    return (turn(a, b, c) == 0 == turn(a, b, d)
            and max(min(a, b), min(c, d)) < min(max(a, b), max(c, d)))  # lexicographic order along the line


def inside(p, ring):
    """Whether the closed curve winds around p, a point off it (for a simple
    polygon: whether p is inside)."""
    winding = 0
    for a, b in edges(ring):
        if a[1] <= p[1] < b[1]:
            winding += turn(a, b, p) > 0
        elif b[1] <= p[1] < a[1]:
            winding -= turn(a, b, p) < 0
    return winding != 0


def doubled_area(ring):
    return sum(a[0] * b[1] - a[1] * b[0] for a, b in edges(ring))


def check_component(rings, name):
    """Check that the instance is valid, and return whether the component is
    simple. Holes must be simple, strictly inside a simple outer ring and
    pairwise disjoint. An outer ring without holes may cross or touch itself
    (published data have crossings within rounding errors): it then stands for
    the closure of the points around which it winds. Its edges may not overlap,
    so that every edge has such points on one side."""
    outer = rings[0]
    if len(outer) < 3:
        require(len(rings) == 1 and outer and len(set(outer)) == len(outer), f'{name}: bad point or segment')
        return True
    simple = all(len(ring) >= 3 and len(set(ring)) == len(ring) for ring in rings)
    boundary = sorted(((min(a[0], b[0]), max(a[0], b[0]), r, a, b)
                       for r, ring in enumerate(rings) for a, b in edges(ring)), key=lambda e: e[0])
    active = []
    for left, right, r, a, b in boundary:
        require(a != b, f'{name}: repeated vertex')
        active = [e for e in active if e[1] >= left]
        for _, _, s, c, d in active:
            require(not overlap(a, b, c, d), f'{name}: overlapping edges')
            consecutive = r == s and (a == d or b == c)
            simple = simple and (consecutive or not segments_meet(a, b, c, d))
        active.append((left, right, r, a, b))
    require(simple or len(rings) == 1, f'{name}: its rings are not simple and disjoint')
    for hole in rings[1:]:
        require(inside(hole[0], outer), f'{name}: a hole is outside')
        require(not any(inside(hole[0], other) for other in rings[1:] if other is not hole), f'{name}: nested holes')
    return simple


def tour_meets(tour, component):
    """Whether the closed tour meets the component. All rings belong to it, so
    a tour that misses them lies in one face of their complement."""
    outer = component[0]
    if len(outer) == 1:
        return any(on_segment(outer[0], a, b) for a, b in edges(tour))
    if any(segments_meet(a, b, c, d) for a, b in edges(tour) for ring in component for c, d in edges(ring)):
        return True
    return len(outer) > 2 and inside(tour[0], outer) and not any(inside(tour[0], hole) for hole in component[1:])


def hull(points):
    """Vertices of the convex hull (Andrew's monotone chain)."""
    points = sorted(set(points))
    if len(points) < 3:
        return points
    def chain(sequence):
        stack = []
        for p in sequence:
            while len(stack) > 1 and turn(stack[-2], stack[-1], p) <= 0:
                stack.pop()
            stack.append(p)
        return stack[:-1]
    return chain(points) + chain(reversed(points))


# --- The proof ----------------------------------------------------------------

def binary_places(values):
    """Smallest s such that every value times 2**s is an integer."""
    return max((Fraction(v).denominator.bit_length() - 1 for v in values), default=0)


class Verifier:
    def __init__(self, regions, lines):
        self.lines = iter(lines)
        self.leaves = self.nodes = 0
        self.not_simple = []
        require(self.read(2) == ['tspn-proof', '1'], 'unknown proof format')
        word, lower, upper = self.read(3)
        require(word == 'claim', 'expected claim')
        self.lower, self.upper = float(lower), float(upper)
        word, count = self.read(2)
        require(word == 'tour' and int(count) > 0, 'expected tour')
        tour = [tuple(map(float, self.read(2))) for _ in range(int(count))]
        # Integer coordinates: every coordinate times 2**places.
        numbers = [c for region in regions for component in region for ring in component for p in ring for c in p]
        self.places = binary_places(numbers + [c for p in tour for c in p])
        scale = 1 << self.places
        def exact(points):
            return [(int(Fraction(x) * scale), int(Fraction(y) * scale)) for x, y in points]
        self.regions = [[[exact(ring) for ring in component] for component in region] for region in regions]
        self.tour = exact(tour)

    def read(self, count=None):
        words = next(self.lines, '').split()
        require(words, 'the proof is truncated')
        require(count is None or len(words) == count, f'malformed line: {" ".join(words)[:80]}')
        return words

    def check(self):
        require(len(self.regions) >= 1, 'no regions')
        for r, region in enumerate(self.regions):
            require(region, f'region {r} is empty')
            for c, component in enumerate(region):
                if not check_component(component, f'region {r}, component {c}'):
                    self.not_simple.append(r)
        self.check_tour()
        self.check_tree()
        require(next(self.lines, None) is None, 'text after the end of the proof')

    def check_tour(self):
        for r, region in enumerate(self.regions):
            require(any(tour_meets(self.tour, component) for component in region), f'the tour misses region {r}')
        # Every length is rounded up to a multiple of 2**-(places+64).
        length = 0
        for a, b in edges(self.tour):
            square = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) << 128
            root = isqrt(square)
            length += root + (root * root < square)
        require(Fraction(length, 1 << (self.places + 64)) <= Fraction(self.upper), 'the tour is longer than U')

    def check_tree(self):
        # Points whose convex hull contains each region, and each of its pieces.
        self.whole = [hull([p for component in region for p in component[0]]) for region in self.regions]
        self.pieces = {}
        words = self.read()
        covers = {}
        while words[0] == 'cover':
            r, c, count = map(int, words[1:4])
            component = self.regions[r][c]
            pieces = [list(map(int, self.read())) for _ in range(count)]
            covers[r, c] = self.check_cover(component, set(map(int, words[4:])), pieces, f'region {r}, component {c}')
            words = self.read()
        for r, region in enumerate(self.regions):
            if all(len(component[0]) < 3 or (r, c) in covers for c, component in enumerate(region)):
                self.pieces[r] = [piece for c, component in enumerate(region)
                                  for piece in covers.get((r, c), [component[0]])]
        # A vector (p, q) in the file stands for (p, q) / 2**bits.
        require(words[0] == 'bits' and len(words) == 2 and 0 <= int(words[1]) <= 1000, 'expected bits')
        bits = int(words[1])
        self.disk = 1 << (2 * bits)
        # The dual values below are integers over 2**(places+bits).
        self.unit = 1 << (self.places + bits)
        self.goal = Fraction(self.lower) * self.unit
        self.smallest = None
        words = self.read()
        require(words[0] == 'root', 'expected root')
        if len(self.regions) == 1:  # OPT = 0
            require(self.lower <= 0, 'one region: OPT is zero')
        else:
            # Any tour visits two or three given regions in this cyclic order or
            # in the reverse one, and reversing a tour keeps its length.
            root = list(map(int, words[1:]))
            require(2 <= len(root) <= 3 and len(set(root)) == len(root), 'bad root')
            require(all(0 <= r < len(self.regions) for r in root), 'bad root')
            self.node(root, [False] * len(root), [self.whole[r] for r in root], self.read())
        require(self.read(1) == ['end'], 'expected end')

    def check_cover(self, component, filled, pieces, name):
        """Whether the convex hulls of the pieces, closed polygons given by
        vertex indices, cover the component. The directed edges of the pieces
        must add up to the boundary of the component (outer ring
        counterclockwise, holes clockwise), opposite edges cancelling. Then the
        winding numbers of the pieces around any point off all edges add up to
        that of the boundary, which is not zero in the component, so some piece
        winds around the point. A hole in `filled`
        is left out of the boundary: the pieces cover more."""
        require(len(component[0]) >= 3, f'{name}: needs no cover')
        chain = Counter()
        def add(ring, sign):
            for a, b in edges(ring):
                if a < b:
                    chain[a, b] += sign
                elif b < a:
                    chain[b, a] -= sign
        for i, ring in enumerate(component):
            if i == 0 or i - 1 not in filled:
                counterclockwise = doubled_area(ring) > 0
                add(ring, -1 if counterclockwise == (i == 0) else 1)
        points = [p for ring in component for p in ring]
        require(all(0 <= i < len(points) for piece in pieces for i in piece), f'{name}: bad piece')
        pieces = [[points[i] for i in piece] for piece in pieces]
        for piece in pieces:
            add(piece, 1)
        require(not any(chain.values()), f'{name}: the pieces do not cover it')
        return [hull(piece) for piece in pieces]

    def vectors(self, words):
        """Dual vectors, two integers each, of norm at most one."""
        numbers = list(map(int, words))
        require(len(numbers) % 2 == 0, 'odd number of dual coordinates')
        result = list(zip(numbers[::2], numbers[1::2]))
        require(all(p * p + q * q <= self.disk for p, q in result), 'a dual vector has norm above one')
        return result

    def leaf(self, value):
        self.leaves += 1
        if self.smallest is None or value < self.smallest:
            self.smallest = value
            require(value >= self.goal, 'the dual value of a leaf is below L')

    def node(self, labels, split, sets, words):
        """Check that every tour that visits, in this cyclic order, a point of
        region labels[i] in the convex hull of sets[i], for all i, has length at
        least L. split[i] tells whether sets[i] is a piece. `words` is the
        node's line; the lines of its descendants follow."""
        self.nodes += 1
        k = len(labels)
        kind = words[0]
        given = words[1:] if kind == 'L' else words[2:]
        u = self.vectors(given)
        require(len(u) in ((k,) if kind == 'L' else (0, k)), 'wrong number of dual vectors')
        if u:
            # Vector u[i] belongs to the link from set i to set i+1 (cyclically),
            # and the dual value is the sum of min <u[i-1]-u[i], v> over sets[i].
            terms = [support(sets[i], u[i - 1], u[i]) for i in range(k)]
            total = sum(terms)
        if kind == 'L':
            self.leaf(total)
        elif kind == 'I':
            # Region r is not in the sequence. The tour visits it in some gap.
            r = int(words[1])
            require(0 <= r < len(self.regions) and r not in labels, 'inserted region is already present')
            new = self.whole[r]
            # With two regions, the two gaps give each other's reversals.
            for i in range(1 if k == 2 else k):
                line = self.read()
                if line[0] == 'a':  # a leaf: vectors a, b in place of u[i]
                    require(len(line) == 5 and u, 'malformed short leaf')
                    a, b = self.vectors(line[1:])
                    j = (i + 1) % k
                    self.leaf(total - terms[i] - terms[j] + support(sets[i], u[i - 1], a)
                              + support(new, a, b) + support(sets[j], b, u[j]))
                else:
                    at = i + 1
                    self.node(labels[:at] + [r] + labels[at:], split[:at] + [False] + split[at:],
                              sets[:at] + [new] + sets[at:], line)
        elif kind == 'P':
            # The visited point of the region at position i is in some piece.
            i = int(words[1])
            require(0 <= i < k and not split[i], 'only a whole region is replaced by pieces')
            require(labels[i] in self.pieces, 'the pieces of a region are missing')
            for piece in self.pieces[labels[i]]:
                line = self.read()
                if line[0] == '=':  # a leaf with the vectors of this node
                    require(len(line) == 1 and u, 'malformed short leaf')
                    self.leaf(total - terms[i] + support(piece, u[i - 1], u[i]))
                else:
                    self.node(labels, split[:i] + [True] + split[i + 1:], sets[:i] + [piece] + sets[i + 1:], line)
        else:
            raise Rejected(f'unknown node type {kind[:20]}')


def support(points, before, after):
    """Minimum of <before - after, v> over the points v."""
    p, q = before[0] - after[0], before[1] - after[1]
    return min([p * x + q * y for x, y in points])


def verify(regions, lines, max_ratio=None):
    """The verifier after a successful check; raises Rejected otherwise."""
    try:
        verifier = Verifier(regions, lines)
        verifier.check()
        if max_ratio is not None:
            require(Fraction(verifier.upper) <= Fraction(max_ratio) * Fraction(verifier.lower), 'U / L is above --max-ratio')
        return verifier
    except (ValueError, IndexError, KeyError, OverflowError, StopIteration) as error:
        raise Rejected(f'malformed proof: {error}') from error


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('instance')
    parser.add_argument('proof', nargs='?', help='proof file, possibly .gz')
    parser.add_argument('--max-ratio', help='also require U <= RATIO * L (a decimal, taken exactly)')
    parser.add_argument('--write-text', metavar='FILE', help='write the instance as text for tspn_verify.cpp')
    args = parser.parse_args()
    sys.setrecursionlimit(100000)
    regions = read_instance(args.instance)
    if args.write_text:
        with open(args.write_text, 'w') as file:
            write_text(regions, file)
    if not args.proof:
        return 0
    with (gzip.open if args.proof.endswith('.gz') else open)(args.proof, 'rt') as lines:
        try:
            v = verify(regions, lines, args.max_ratio)
        except Rejected as reason:
            print(f'REJECTED: {reason}')
            return 1
    print(f'VERIFIED: {v.lower!r} <= OPT <= {v.upper!r} ({len(regions)} regions, {v.nodes} nodes, {v.leaves} leaves)')
    if v.not_simple:
        print('regions that are not simple polygons, read by the winding rule:', *v.not_simple)
    if v.smallest is not None:
        print(f'smallest leaf bound: {v.smallest} / {v.unit}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
