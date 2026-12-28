# Global TSPN lower bounds beyond region distances (2026-12-22)

Research note for the six instances of Paula's collection still open after the
24 h campaign (80rd400, 89pcb442, 99d493, 100pcb1173, 100pr1002, 100rat783).
Formulation everywhere: closed tour, free cyclic order, no fixed point, regions
exactly as in the files (points, segments, simple polygons, possibly nonconvex
and overlapping). The code is experimental, off by default and outside
`tpp.py`: [`cell_gtsp_bound.py`](../../benchmarks/_internal/cell_gtsp_bound.py).

## 1. Vector multipliers on the entry/exit points: no gain, proved

Give region i an entry point y_i and an exit point z_i in its hull H_i and
dualize z_i = y_i with lambda_i in R^2. The directed arc cost is

```
c_ij(lambda) = min_{z in H_i, y in H_j} |z - y| + <lambda_i, z> - <lambda_j, y>
             = max_{|u| <= 1} ( min_{z in H_i} <u + lambda_i, z> - max_{y in H_j} <u + lambda_j, y> ).
```

The second form (minimax over compact convex sets) shows that any |u| <= 1
gives a rigorous lower bound from vertex supports, nonconvex regions included,
and that lambda needs no norm bound for validity. For a fixed order the best
lambda is the convex touring problem's dual (strong duality). Every tour costs
at least the minimum directed Hamiltonian cycle under c(lambda).

**But this bound never exceeds the TSP over hull distances.** Take a closest
pair a in H_i, b in H_j. Using (a, b) on arc ij and (b, a) on arc ji gives
`c_ij(lambda) + c_ji(lambda) <= 2 d(H_i, H_j)` for every lambda: the linear
terms cancel. For any tour C, c(C) + c(reverse C) <= 2 d(C), so the minimum
directed cycle under c(lambda) is at most min_C d(C), the TSP on hull
distances, for every lambda; lambda = 0 attains it. Assignment, arborescence
and LP versions are weaker still. Reversibility is exactly what kills it: the
Lagrangian dual is the convex relaxation of its subproblem, and the average of
a tour and its reverse satisfies the dualized coupling (exit mass equals entry
mass at each region) while placing the two contacts of a region at different
points. A sampled check on 99d493 (200 random pairs and multipliers) found
`max(c_ij + c_ji - 2d) = 1e-11`. Held–Karp on these distances reached 81% of
the tour on 99d493 and 61.5% on 80rd400
([`tspn-bounds-and-threads-2026-10-14`](../../benchmarks/results-saved/README.md#tspn-bounds-and-threads-2026-10-14)),
so the idea is capped there.

The undirected version (dualize "sum of the two contact points = 2 p_i",
p_i in H_i) is vacuous even for integral edges: the midpoint of two points of
a convex set lies in it.

## 2. Relation to graphs of convex sets

Marcucci's GCS formulation of the TSP (arXiv 2510.20184, built on the
perspective relaxation of Marcucci, Umenberger, Parrilo and Tedrake, SIAM J.
Optim. 2024) is undirected and has, besides the conservation
`sum_{e at v} z_v^e = 2 z_v` (the constraint the vector multipliers dualize),
the perspective constraint `(z_v - z_v^e, 1 - y_e)` in the cone over X_v. For
y_e = 1 the latter forces z_v^e = z_v, which is what Section 1 lacks.
By Sion's minimax theorem, the vector-multiplier bound with a combinatorial
polytope P (assignment, subtour LP, or conv of tours) equals the convex
relaxation with P and conservation only; GCS with the same P is therefore at
least as strong. Measured (prototype LP: hulls by vertex weights, norm by lazy
tangent cuts, DFJ cuts on y; lower bounds on the GCS value): 99d493 90.2% of
the best tour (612 s), 80rd400 79.1% (290 s). Better than Held–Karp, but below
the cell bound below and below our B&B on 80rd400.

## 3. Generalized-TSP LP over boundary cells

**Argument.** If no tour can lie in the interior of a polygon region (checked:
for each polygon some region's bounding box is disjoint from its own), then a
tour T that meets R_i also meets its boundary (T is connected). Choose x_i in
T ∩ ∂R_i; the polygon through the x_i in their order along T is no longer
than T. Cover each boundary by short segments (cells; a point region is one
degenerate cell). The distance between two cells is at most the distance
between any two of their points, so the generalized TSP with one cell per
region and cell-to-cell distances is a lower bound. This is the
Behdani–Smith/Carrabs et al. discretization lower bound for the CETSP,
restricted to boundaries.

**LP** (symmetric GTSP; n >= 3):

```
min sum d_e x_e
x(delta(v)) = 2 y_v               every cell v
y(C_k) = 1                        every region k
x(v : C_k) <= y_v                 lazy: at most one tour neighbour of v in region k
x(delta(union of regions)) >= 2   lazy: subtour cuts on the region graph
0 <= x, y <= 1
```

Columns are priced over all cell pairs; cells the LP visits (y_v > 0) are
halved and the LP re-solved. Refinement can only raise the optimum (merging
halves maps a solution back with no larger cost).

**Certificate** (`certify`). For any row duals with the right signs,
`b.dual + sum_j min(0, rc_j) u_j` is a lower bound (x, y <= 1). Distances used
by the LP are binary64 distances minus 1e-9·max|coordinate|; pairs whose
orientation signs binary64 cannot decide (Shewchuk-type bound) are recomputed
exactly in rationals with the square root rounded down. The margin dominates,
by more than 10^5, the a priori errors of a computed cell endpoint (a few
units of roundoff of the coordinate scale, also after halvings) and of a
binary64 point-segment distance (the clipped parameter error moves the foot
point by O(u·scale)). Reduced costs are evaluated in binary64 with an a priori
bound; every column that is not certainly nonnegative, every y column and the
dual objective are evaluated exactly from the binary64 duals.

## 4. Results

Best tour = shortest valid tour of `paula-long-693aa22`; "B&B" = largest
certified bound of any of our runs (armijo, with discarding, 2026-10-13); the
24 h dantzig runs and their 240–680 s runs end at the same bound within 0.1
point (99d493 81.8%, 80rd400 92.8%, 89pcb442 88.5%, 100pcb1173 88.9%,
100pr1002 88.5%, 100rat783 90.3%). Our B&B's root (one region) is 0. Cell
bound: initial cells 0.2·(tour/n), 8–14 refinement rounds, at most ~3,000–5,000
cells; percentages of the best tour; macOS M4 Pro, one thread. Only the
99d493 value was certified; the others are the LP values of the same code
(the certificate matched the LP value to 1e-11 relative wherever it ran).

| instance | Held–Karp (hull dist.) | GCS (hulls) | cell LP | B&B best |
|---|---:|---:|---:|---:|
| 99d493 | 81.0 | 90.2 | **93.69** (certified, 254 s) | 85.37 |
| 80rd400 | 61.5 | 79.1 | 84.7 | 95.41 |
| 89pcb442 |  |  | 82.5 | 91.90 |
| 100rat783 |  |  | 71.8 | 92.99 |
| 100pcb1173 |  |  | 64.8 | 91.82 |
| 100pr1002 |  |  | 78.7 | 91.58 |

On 99d493 the certified bound is 93.69% of the best tour: the
certified gap falls from 14.63% to **6.31%**. The open instances other than
99d493 have regions much larger than the spacing (mean region perimeter 2.6–4.5×
the tour length per region, against 1.3× on 99d493), and the LP is weak there.

Validation on instances whose optimum is certified (bound as % of the
optimum, certified, at most 8 rounds and 3,000 cells): 75lin105 98.9,
50eil101 93.9, 64lin318 91.7, 88pr439 91.6, 100vm1084 75.2, 81vm1084-9x9 73.0,
72vm1084-8x9 70.8, 100nrw1379 54.6, 100i1000-410 46.6. None exceeds the optimum. A unit test checks four unit squares
(optimum 36) to 1e-6.

## 5. What limits the cell LP

At the optimum almost every region is split: on 80rd400, 71 of 80 regions have
y on several cells (median spread 69 against tour/n = 79) and 182 of 184
support edges are fractional. The LP prices a closed walk that visits each
region twice, at two far-apart cells, with weight 1/2: in large overlapping
regions such a walk is little longer than one tour. Refinement removes the
discretization loss (fixed-order loss at the best tour's order on 99d493:
11.9% with one cell per edge, 1.7% at cell length 10, 0.4% at 2) but the LP
saturates near 93.7% on 99d493 and 84.7% on 80rd400. Node-level GSECs
`x(delta(S)) >= 2 y_v` (S avoids a region) were violated in every round on
80rd400 but did not move the objective in 39 rounds (dual degeneracy); dropped.

## 6. Toward an exact method on 99d493 (2026-12-22/23)

**Independent check.** `cell_bound_check.py` reads the instance file itself
(coordinates as written, decimal strings read as rationals), checks that
every polygon is simple, the no-interior-tour condition, that the dyadic cells
cover every edge and point, the dual signs, and recomputes the Lagrangian value
in integers on the grid 2^-30: distances are bounding-box lower bounds in
binary64 rounded down at every operation, replaced by exact rational distances
with an integer square root wherever the reduced cost would otherwise be
negative. It imports nothing from the producer. On 99d493 (3,221 cells,
2,858 link rows, 30 subtour rows, 12,914 pairs evaluated exactly) it accepts
**93.70% of the best tour, a certified gap of 6.30%**. Refining further, to
4,639 cells (31 rounds, 22 min), it accepts **93.84%, gap 6.16%** (23,885 pairs
exact, 4,290 link rows, 33 subtour rows); the last ten rounds added 0.08
points.

**Measurements** (99d493, % of the best tour; Gurobi results are not
certified and serve only to measure what an exact branch and cut on the same
cells could reach):

| what | result |
|---|---|
| Reduced-cost elimination at 6.3% | 3,221/3,221 cells, 3.94 M/5.11 M cell pairs and 3,713/4,851 region pairs survive |
| Cut families at the root (893 cells) | all 91.09; without link rows 81.01; without subtour rows 89.00; neither 72.41 |
| Node-level subtour cuts x(δ(S)) ≥ 2y_v | violated every round, objective unchanged (80rd400, 39 rounds) |
| Integer optimum on fixed cells (Gurobi) | one cell per edge: LP 83.94, IP 85.28 (182 s); 451 cells: LP 87.58, IP 88.72 |
| Refine the IP's cells and re-solve (Behdani–Smith loop, 900 s per IP) | 85.28, 88.72, 90.80, 91.60, 92.32, 92.85 at 375–755 cells, 52 min; the IP stops closing from the third round |
| GCS consistency on cells (exact MISOCP's relaxation) | one cell per edge: 90.32 (LP 83.94, 3 min); 893 cells: 92.65 (LP 91.09, 28 min) |
| Fixed-order cell bound at the best tour's order (cap of any node LP on these cells) | 88.10 (375 cells), 94.78 (893), 97.68 (3,221) |
| Spatial branching (which half of a region holds the visit), min of the two children | 893 cells: +0.004 to +0.046 points, 7 s; 3,221 cells: +0.000 to +0.027, ~100 s |
| Adjacency branching (forbid / force a region pair) | 893 cells: +0.075 to +0.196 points, 7 s; 3,221 cells: +0.004 to +0.071, ~105 s |

**GCS on cells is an exact model.** Give every cell a contact
`z_v = y_v a_v + t_v (b_v - a_v)`, `0 <= t_v <= y_v`, and every cell pair an
edge copy `p_e^v = x_e a_v + s_e^v (b_v - a_v)` with
`0 <= t_v - s_e^v <= y_v - x_e` and length `>= |p_e^v - p_e^w|`. For integral
x and y both copies at a visited cell equal its contact, so the mixed-integer
conic program is the TSPN itself for any cover of the boundaries by segments
(one cell per edge suffices). Its relaxation removes most of the
discretization loss on coarse cells (+6.4 points) but little on fine cells
(+1.6), because the remaining weakness, the split visit (Section 5), is common
to both.

**Where it stops.** The root LP saturates near 93.7% and refining it further
gains hundredths of a point per thousand cells (below). Every remaining tool
gains far less than the 6.3 points needed: an exact integer solve over fixed
cells adds 1.1–1.4 points; a branching adds at most 0.2 points at 893 cells
and 0.07 at 3,221, so a tree that closes the gap would need tens of levels of
complete binary branching; and even at the optimal order the cell bound of
3,221 root-refined cells is 2.3% below the tour, so the LP cannot prune
partial orders of the existing B&B either (hybrid (a)). With the incumbent,
elimination removes nothing useful at 6.3%; forbidding insertions (hybrid (b))
is valid only at leaves, since a node's adjacencies can still be separated by
later insertions, and needs elimination to work first. Pair or triple bounds
of the B&B as cuts (hybrid (c)) need 2-path variables (n^3 ~ 10^6) and were not
tried.

**80rd400** (B&B 95.41%): one cell per edge LP 68.95, IP 70.20; GCS 74.83;
two Behdani–Smith rounds 78.40 and 80.69 (IP time limit); refined cell LP
84.7. None is competitive there.

## 7. Next steps

1. The split visit is the obstacle for every relaxation tried. A formulation
   whose variables are 2-paths (the region visited between two neighbours,
   with an exact convex cost) would cut it off; its size and pricing are the
   open question.
2. GCS on cells is exact; a branch and bound over it with column generation
   (pricing a cell pair is a two-variable convex problem) would avoid both
   the discretization and the edge count, but its root is no stronger than
   the cell LP on fine cells.
3. Reduced-cost elimination of region pairs against the incumbent needs a
   bound within a few percent of the tour; only 99d493 is near that.
