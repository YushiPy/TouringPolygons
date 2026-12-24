# Independent verification of TSPN bounds

`packages/tspn-verifier/tspn_verify.py` checks a claim `L <= OPT <= U` for a
TSPN instance (regions and tours as in [`tspn.md`](tspn.md)) from the original
instance and a proof file. It is one Python file, uses only the standard library
and integer arithmetic, and shares no code with the solver. A reader who trusts
it needs to trust nothing about the search, its scaling of the coordinates, its
hulls and decompositions, its oracle or its floating-point bounds.
`tspn_verify.cpp` makes the same checks for large proofs, with GMP and 128-bit
integers. It is a second implementation, and the two are compared on every proof
small enough for Python.

```bash
python3 packages/tspn-verifier/tspn_verify.py instance.json instance.proof.gz --max-ratio 1.001
```

prints `VERIFIED: L <= OPT <= U` and returns 0, or `REJECTED: reason` and 1.

## How a proof is made

`tpp-tspn-proof` receives an instance, a tour and L, and writes the proof. It is
separate from the solver, not a log of its search. With U known, the nodes that
must be expanded are those whose bound is below L, in whatever order. So a
depth-first pass rebuilds the tree with the solver's relaxation, oracle,
decomposition and farthest-region rule, and writes each node as it leaves it.
The solver needs no change, the memory is one path of the tree, and the proof
does not depend on how the tour was found: several threads, the portfolio, a
restored checkpoint or another program. The only hook is
`ConvexCycleFloatOptions::retain_dual`, off by default, which returns the vectors
of the bound that the binary64 oracle proves anyway. A node whose bound reaches L
is a leaf, so no subtree below a sufficient node is written.

The prover is not trusted. It computes its bounds in binary64 with a margin for
rounding, and a mistake gives a rejected proof.

```bash
python3 benchmarks/tpp.py build tpp-unordered tpp-tspn-proof
python3 benchmarks/tpp.py tspn-proof instances.zip --prove-seconds 60 --workers 2
python3 benchmarks/tpp.py tspn-proof --summary
```

solves each instance, proves it, runs both verifiers and keeps everything in
`benchmarks/workspace/experiments/NAME`. L is the smallest number with
`U <= (1 + eps) L`. With `--claim solver` it is the solver's own lower bound
less a relative 1e-6, when that is larger. Small gaps need more `--bits`.

## What is proved

**Input.** Every number is read as the nearest binary64 number, which is a
rational with a power of two as denominator. After multiplication by one common
power of two, all data are integers and every test below is exact, except that
lengths are rounded up.

**Regions.** A component is a point, a segment, or a ring with holes, all closed
sets. The rings of a component with holes must be simple, the holes strictly
inside the outer ring and pairwise disjoint. A component without holes is the
closure of the set of points around which its ring winds (nonzero winding
number). For a simple ring this is the polygon. The verifier accepts rings that
cross or touch themselves, and names them in its output, because two published
instances have them (below). It rejects repeated consecutive vertices and edges
that overlap in a segment. A region is the union of its components. A component
with holes is the outer polygon less the open interiors of its holes. In both
cases every ring belongs to the component: an edge that overlaps no other edge
has winding numbers that differ by one on its two sides, so one of them is not
zero.

**Theorem.** If the verifier accepts, then `L <= OPT <= U`.

*Upper bound.* The tour of the proof meets every region, by the test below, and
its length, each edge rounded up, is at most U.

A closed tour T meets a component if and only if an edge of T meets a ring of it,
or T meets no ring and its first vertex is in the component. The rings belong to
the component. If T misses them, it is connected and lies in one face of their
complement, and a face is either inside the component or disjoint from it. Edges
are intersected with signs of integer determinants, and membership uses the
winding number.

*Nodes.* A node is a cyclic sequence of k >= 2 distinct regions
`R_1, ..., R_k`, each with a finite point set `V_i`. A feasible tour belongs to
the node if it has points `x_1, ..., x_k`, met in this cyclic order, with `x_i` in
`R_i` and in `conv(V_i)`. Let v(N) be the smallest length of the feasible tours
that belong to N, or infinity. The verifier shows `v(N) >= L` for the root by
induction on the tree.

*Leaves.* The proof gives vectors `u_1, ..., u_k` with `|u_i| <= 1`. For a tour
of the node, `|x_{i+1} - x_i| >= <u_i, x_{i+1} - x_i>`. The sum over the cycle,
regrouped by point, is at least the sum of
`min over v in V_i of <u_{i-1} - u_i, v>`, because the minimum of a linear
function over `conv(V_i)` is attained in `V_i`. This number is computed exactly
and must be at least L. The vectors are integers over `2^bits` and their norms
are tested as `p^2 + q^2 <= 4^bits`. They come from rounded directions, and no
correction is needed for the rounding: the bound is that of the written vectors.

*Insertion.* Let r be a region that is not in N. A feasible tour of N visits r at
some point, which lies between two consecutive points `x_i` and `x_{i+1}`. So it
belongs to the child with r inserted in that gap, with `V` the vertices of r. If
k = 2, the two children are reversals of each other as cyclic sequences.
Reversing a tour keeps its length and the regions it visits, so both children
have the same value and one is enough.

*Pieces.* Let `V_i` be the vertices of the whole region `R_i`, and let
`W_1, ..., W_m` be point sets whose convex hulls cover `R_i`. The point `x_i` is
in one of them, so the tour belongs to the child with that `W_j` in place of
`V_i`.

*Coverage.* This is the only geometric fact about a decomposition that the
verifier needs, and it tests neither convexity nor disjointness of the pieces,
nor their containment in the region. Each piece is a closed polygonal curve
through vertices of the component. The verifier adds the directed edges of all
pieces, with opposite edges cancelling, and requires the sum to be exactly the
boundary of the component: the outer ring in one direction and the holes in the
other. The winding number around a point off all edges is a sum over directed
edges. So the winding numbers of the pieces add up to that of the boundary, which
is not zero at a point of the component. Some piece winds around the point, and a
closed curve winds only around points of its convex hull. The points of the
component off all edges are dense in it, and a finite union of convex hulls is
closed, so the hulls cover the component. Points and segments are their own
pieces.

The solver removes holes that no tour needs. The pieces then cover the region
with those holes filled, which contains the region. The proof names them, the
verifier leaves them out of the boundary, and the winding number is still one in
the component. Nothing about the removal needs to be true for soundness. A
wrongly filled hole only weakens the bounds, and the leaves would fail.

*Root.* The root has two or three distinct whole regions. With three, every
feasible tour visits them in the given cyclic order or in its reverse, so
`v(root) = OPT` by the same reversal. Hence `OPT >= L`. With one region,
`OPT = 0`. The verifier reads one line per node, in preorder, and requires the
file to end after the last child, so a missing or extra child is rejected. ∎

The verifier trusts Python's integers, `float` and file reading (or GMP and
the C++ compiler), and that the instance file is the intended one.

## File format

Text, one item per line, optionally compressed with gzip. `u` stands for the
integers `p_1 q_1 ... p_k q_k`, where the vector `(p_i, q_i) / 2^bits` belongs to
the link from position i to position i+1.

```text
tspn-proof 1
claim L U
tour M                      then M lines "x y"
cover R C P [H ...]         pieces of component C of region R; H: holes left out;
                            then P lines with vertex indices (outer ring, then holes)
bits B
root R1 R2 [R3]
<node>
end
```

A node is one line, followed by its children:

| Line | Meaning | Children |
|---|---|---|
| `L u` | leaf | none |
| `I r [u]` | insert region r | one per gap, in order (after position 1, 2, ...); only the first if k = 2 |
| `P i [u]` | replace region at position i (from 0) by its pieces | one per piece, by component and in the order of `cover`; a point or segment component is one piece |
| `a p q p' q'` | leaf, only as a child of `I`: the parent's vectors with that of the split link replaced by these two | none |
| `=` | leaf, only as a child of `P`: the parent's vectors | none |

Most leaves are `a` lines, closed by the insertion bound. With the internal nodes,
a proof takes about 60 bytes per leaf, or 4 to 6 compressed, and an `a` leaf
needs three support evaluations.

Instances are JSON with a list of regions under `polygons` or `regions`: WKT
(`POINT`, `LINESTRING`, `POLYGON`, `MULTIPOLYGON`), vertex lists, or
`{"components": [{"outer": [...], "holes": [...]}]}`. The C++ program reads the
plain text written by `tspn_verify.py --write-text`.

## Results (2026-12-22)

Apple M4 Pro, one thread per program, `--bits 20`, criterion `U <= 1.001 L`,
tours from `tpp-unordered` with its strict certificate. "Leaves" and bytes are
those of the proofs; compressed with gzip.

| Fekete et al., simplified archive | Instances | Verified | Leaves, median / largest | Text, median / largest | Proving time, median / largest |
|---|---:|---:|---:|---:|---:|
| 4 to 20 regions | 264 | 264 | 10 / 339 | 1.6 kB / 20 kB | 0.005 / 0.009 s |
| 21 to 40 | 149 | 149 | 830 / 715,011 | 47 kB / 35 MB | 0.009 / 1.1 s |
| 41 to 60 | 145 | 145 | 36,827 / 222,645,150 | 1.9 MB / 13.3 GB | 0.14 / 606 s |

All 558 proofs were accepted by both programs, with the same smallest leaf bound.
557 of them take 351 MB compressed. The largest, `kuala_lumpur_n060_seed3530`
(case 189), takes 914 MB compressed. It took 512 to 606 s to write, 135 s to check
with the C++ program and 836 s with the Python one, which used 22 MB of memory.
Its tour was not computed here. It is that of a run of 5,363 s of the solver in
October, made exact by the current solver, and the proof starts from this U.
The time to write the proof is therefore not comparable with that of a solve.

Other runs:

- *The solver's own bounds* (`--claim solver --bits 36`): its lower bound less a
  relative 1e-6 was verified on 557 instances, all but case 189. In 497 of
  them it is above the L of the criterion, often equal to the optimum up to 1e-6.
- *Holes.* The 52 instances of the original archive with 136 holes were verified
  twice, with the holes filled and with all of them kept.
- *Several components.* 26 maps of countries (all but the two largest, whose gap
  the solver does not close), with up to 51 regions, were verified, also with
  their holes kept. One has optimum zero.
- *Points and segments.* Of the 235 instances of Birgin and Ertel with at most
  100 regions, the solver closed 209 in 30 s for 1e-3 and for 1e-6. All 209
  were verified for 1e-3 (90 have points or segments, six have optimum zero), and
  208 for 1e-6 with `--bits 44`; the proof of `84fl417` passed the 30 s limit.
  On 2026-12-24 the same programs, with 900 s to solve and 7,200 s to prove, added
  45ts225, 50gil262, 50kroA100, 50rat99 and 100i1500-506 for both values and `84fl417`
  for 1e-6. The total is 214 for 1e-3 and 214 for 1e-6 (1.5 GB and 3.5 GB compressed),
  the same 214 that the solver certifies to 1e-6 in 300 s in the run
  `paper2-dantzig-101a855`, all accepted by both verifiers.
- *Not covered:* the 96 districts of São Paulo, which the solver did not close to
  1e-3 in about 16 minutes; the two largest maps, not tried because earlier runs of 60
  and 30 minutes left gaps of 12% and 4%; and 26 instances of Birgin and Ertel,
  not closed in 30 s.

No bound of the solver was refuted. Two kinds of rejection happened on the way:

1. *Two instances have regions that are not simple polygons*, in the simplified
   archive: region 24 of `warsaw_n040_seed1637` and region 49 of
   `warsaw_n050_seed1842` (counting from 0). Each has two vertices about 1e-13
   apart, and the two edges next to the short edge between them cross. The first
   version of the verifier required simple rings and rejected both. The
   definition of a region above covers them, and their proofs are accepted.
2. *A tour of October missed 11 regions* by up to 9e-15. It was computed before the
   strict certificate, when a tour could miss a region by the tolerance. The
   verifier rejects such tours, and the current solver returns exact ones.

Limits:

- The verifier does not say whether the instance file is the intended one, and it
  reads decimal coordinates as binary64 numbers, as the solver does.
- The prover's margin is about `2^-46` of the diameter per region, plus the
  rounding of the duals. It cannot prove `L = U` for a positive optimum.
- The C++ program needs `__int128` and at most 60 bits per dual coordinate.
- Trees of billions of leaves would take tens of gigabytes. `tspn-proof --stream`
  checks a proof while it is written, without keeping it.
- The prover runs on one thread.
