#pragma once
#include "tpp/convex/cycle_certificate.h"
#include "tpp/convex/hybrid.h"
#include <limits>
#include <functional>
#include <string>

namespace tpp {
// GapClosed: binary64 bounds proved on the input close the requested
// max_gap, without the exact KKT test; it does not assert exact optimality.
// ToleranceReached: boundary_search_width (Algorithm 3.1 with a tolerance)
// ended every piece at width eps without a candidate closing max_gap; the
// contacts are the shortest anchored cycle found, unproved (no lower bound).
// Which boundaries the boundary-anchor search (paper 1, Algorithm 3.1, Step 1)
// searches when the polygons are not pairwise disjoint (pairwise disjoint
// polygons always search the one with fewest vertices). P_i is eligible when
// P_{i-1} or P_{i+1} misses int(P_i) (a segment, without interior, always
// is); by Lemma 3.1 it then has an optimal visit point on its boundary.
// FewestVertices searches the boundary of the eligible polygon with fewest
// vertices (the first in input order on a tie), and every boundary when none
// is eligible; EveryBoundary searches them all. Eligibility is decided with
// exact predicates on the binary64 vertices; rational regions with a vertex
// that is not a binary64 number search every boundary. A point region is not
// a candidate: when there is one, it is the only anchor.
enum class ConvexCycleAnchorChoice { EveryBoundary, FewestVertices };
enum class ConvexCycleStatus { InvalidInput, UnsupportedIntersection, Optimal, FloatingPointLimit, OracleFailure, CertifiedBound, Interrupted, ProposalLimit, GapClosed, ToleranceReached };

struct ConvexCycleTimings {
    // Exclusive work: certification includes checks during rational recovery.
    double construction_seconds = 0;
    double certification_seconds = 0;
    double rational_recovery_seconds = 0;
    // Binary64 stage (max_gap > 0): interval proofs, and the polish's Newton
    // iterations (its proofs count as interval proofs).
    double interval_proof_seconds = 0;
    double polish_seconds = 0;
};

struct ConvexCycleResult {
    ConvexCycleStatus status = ConvexCycleStatus::InvalidInput;
    // One EXACT contact per polygon in original order; closing link is implicit.
    ConvexRationalPolygon contacts;
    // Exact objective: sum_i sqrt(squared_link_lengths[i]).
    // A Euclidean length need not itself be rational.
    std::vector<ConvexRational> squared_link_lengths;
    ConvexCycleCertificateResult certificate;
    std::size_t anchor_polygon = 0;
    std::size_t oracle_calls = 0;
    std::size_t certificate_checks = 0;
    std::size_t certificate_cutoff_skips = 0;
    // Boundary-anchor search: anchored fixed-source solves, how many of them
    // were bisection probes inside an edge (the rest are its vertices or
    // intersection cuts), and closed-form steps tried in the combinatorial
    // type of an anchored cycle. Diagnostics only.
    std::size_t anchored_solves = 0, bisection_probes = 0, closed_form_steps = 0;
    // Experiments of paper 1 (Section 4.3), diagnostics only: pieces of the
    // searched boundaries, those discarded by the subgradient cuts, their
    // ends, the ends whose anchored TPP was solved, and the pieces searched
    // by bisection (with closed-form steps).
    std::size_t pieces = 0, pieces_cut = 0, piece_ends = 0, piece_ends_evaluated = 0, pieces_searched = 0;
    ConvexCycleTimings timings;
    std::string diagnostic;
};

struct ConvexCycleDoubleResult {
    ConvexCycleStatus status = ConvexCycleStatus::InvalidInput;
    std::vector<Vector2> contacts;
    // Bounds on the original input: the lower bound may additionally retain
    // an independently verified rational recovery before contact rounding.
    ConvexCycleCertificateResult certificate;
    std::size_t anchor_polygon = 0;
    std::size_t oracle_calls = 0;
    std::size_t certificate_checks = 0;
    std::size_t certificate_cutoff_skips = 0;
    std::size_t initial_contact_checks = 0, initial_contact_accepts = 0;
    std::size_t certificate_interval_uses = 0;
    std::size_t rational_anchor_recoveries = 0;
    std::size_t rational_cycle_recoveries = 0;
    std::size_t rational_feature_recoveries = 0;
    // Binary64 stage (max_gap > 0): closed by an interval proof of a
    // construction candidate, or by the polish; otherwise the exact path ran.
    bool float_interval_closed = false, float_polish_attempted = false, float_polish_closed = false;
    std::size_t float_candidates = 0, float_newton_iterations = 0, float_barrier_levels = 0;
    ConvexCycleTimings timings;
    std::string diagnostic;
    // A proposal for subsequent solves; never itself a certificate.
    std::vector<int> active_features;
    // Boundary-anchor search, as in ConvexCycleResult (diagnostics): anchored
    // TPPs, bisection probes and closed-form steps of the binary64 search,
    // then those of the rational search when it ran. Kept by Algorithm S4.2
    // of paper 1's supplement only (refine_contacts=false with recovery).
    std::size_t anchored_solves = 0, bisection_probes = 0, closed_form_steps = 0;
    std::size_t rational_anchored_solves = 0, rational_bisection_probes = 0, rational_closed_form_steps = 0;
    // Algorithm S4.2, Step 2.2: binary64 candidates rebuilt from their
    // descriptors in rational arithmetic (each descriptor once per anchor).
    std::size_t descriptor_rebuilds = 0;
    // Experiments of paper 1 (Section 4.3), diagnostics only: pieces of the
    // searched boundaries, those discarded by the subgradient cuts, their
    // ends, the ends whose anchored TPP was solved, and the pieces searched
    // by bisection (with closed-form steps).
    std::size_t pieces = 0, pieces_cut = 0, piece_ends = 0, piece_ends_evaluated = 0, pieces_searched = 0;

    // Algorithm S4.2, Step 2: ends of pieces given the restricted endpoint
    // certificate (endpoint_certificate), and pieces it skipped because an
    // end passed. Diagnostics only.
    std::size_t endpoint_certificates = 0, endpoint_skips = 0;
    // The step of the boundary-anchor method (paper 1, Algorithm S4.2) that
    // returned. 1 is a common point, 2 the binary64 search, 3 the rational
    // search, 0 none or another method.
    int method_step = 0;
    // The exact cycle that passed the exact certificate, when one did, and
    // that certificate. contacts is its binary64 rounding, which need not
    // pass: Optimal still requires the rounded contacts to pass, and
    // otherwise the status is FloatingPointLimit with this exact lower bound.
    ConvexRationalPolygon exact_contacts;
    ConvexCycleCertificateResult exact_certificate;
};

struct ConvexCycleDoubleOptions {
    // Permit rational reconstruction of a feature tuple, anchor, or general
    // cycle after a failed double construction. Every recovery is counted.
    // Set false for a double-only constructor (certificates remain exact).
    bool recover_arithmetic_failures = true;
    // Acceleration only. false, with recover_arithmetic_failures, runs the
    // boundary-anchor method alone (paper 1, Algorithm S4.2), without feature
    // sweeps in any arithmetic: a common point, then the binary64 boundary
    // search, whose anchored TPPs are the binary64 construction of the TPP
    // flow and whose candidates are rebuilt from their descriptors in
    // rational arithmetic and certified exactly, then the same search in
    // rational arithmetic. Pairwise disjoint polygons search one boundary
    // (the polygon with fewest vertices), and others every boundary.
    // method_step and exact_contacts report it. Without recovery, false keeps
    // the binary64 boundary search alone.
    bool refine_contacts = true;
    // Optional B&B cut: stop after an independently certified global lower
    // bound reaches this value. CertifiedBound does not assert optimality.
    double lower_bound_cutoff = std::numeric_limits<double>::infinity();
    // Optional initial proposal, one finite contact per region. It supplies
    // no bound or optimality claim; every constructed cycle is still checked.
    std::vector<Vector2> initial_contacts;
    // Optional per-worker prepared-geometry cache.
    ConvexCycleWorkspace *workspace = nullptr;
    // Optional stable region identifiers for the binary64 stage's cache; see
    // ConvexCycleFloatOptions::region_ids. Ignored unless one per region.
    std::vector<std::uint64_t> region_ids;
    // Canonical CCW feature ids: vertex 2*j, edge 2*j+1, skipped -1, changed -2.
    std::vector<int> initial_features;
    // Export warm-start metadata only when the caller will reuse it.
    bool retain_active_features = false;
    // Try a certified bound before full KKT, and check inherited contacts first.
    bool bound_first = false;
    // Outward binary64 interval filters, with exact predicates on ambiguity.
    bool interval_certificate = false;
    // Run only the finite floating feature proposal, without rational recovery
    // or the complete boundary search. ProposalLimit makes no optimality claim;
    // contacts/bounds, when present, still have an independent certificate.
    // No tolerance enters this constructor; the caller decides how to use bounds.
    bool proposal_only = false;
    // A positive gap first runs tpp_convex_solve_cycle_float_certified: the
    // same binary64 construction, bounds proved in interval arithmetic (each
    // operation rounded to nearest and widened outward by one ulp) and,
    // if needed, an interior-point polish. GapClosed (or CertifiedBound) is
    // returned when U-L <= max_gap (or L >= cutoff); its contacts are proved
    // in their polygons and points, and on a segment they approximate an
    // exact segment point whose cycle U bounds. Otherwise the exact path runs
    // unchanged and keeps the larger proved lower bound. Zero keeps it off.
    double max_gap = 0;
    bool float_polish = true;
    // Algorithm S4.2 (refine_contacts=false with recovery) with a positive
    // max_gap (its Step 2.1): true skips the binary64 stage above (and its
    // sweeps), and the binary64 boundary search returns GapClosed at the
    // first candidate (a closed-form cycle, or an anchored cycle pinned at a
    // vertex) whose certificate bounds, proved with exact predicates on its
    // binary64 contacts, satisfy U-L <= max_gap. Candidates that do not close go on to
    // the exact rebuild, and Step 3 still runs when Step 2 ends open.
    bool boundary_search_gap = false;
    // Paper 1, Algorithm 3.1 with a tolerance eps (Corollary 3.5), for an
    // experiment of the 08/12 draft (its Section 4.4 then), which the
    // submitted paper does not report: with boundary_search_gap and a
    // positive value eps here, the binary64 boundary search bisects each piece
    // of an edge from a to b only until (r-l)|b-a| <= eps/2 (Step 3.3), with
    // midpoints alone (no simplest-rational or geometric probes), and max_gap
    // plays the role of the tour optimality test (a threshold at rounding
    // level). When no candidate closes max_gap, it returns the shortest
    // anchored cycle found (Step 4) with status ToleranceReached, unproved and
    // without the exact path. 0 (the default) leaves the search unchanged.
    double boundary_search_width = 0;
    // The construction of the maps of every anchored TPP (paper 1, note of
    // 09/12): ours (Lazy, the default), Eager, TanJiang, or ours on pairwise
    // disjoint polygons and Tan and Jiang's on the others (TanJiangIntersecting),
    // in binary64 and in the rational recoveries on intersecting polygons.
    ConvexHybridConstruction tpp_construction = ConvexHybridConstruction::Lazy;
    // Algorithm S4.2, Step 2 (the exact path's binary64 search): before
    // bisecting a piece of an anchor edge, rebuild the anchored cycle at each
    // end exactly, with the anchor pinned there, and give it the exact
    // certificate of the cycle problem whose anchor region is the piece. When
    // one passes, the minimum over the piece is at that end: the piece is
    // skipped, and the global certificate decides whether that cycle is the
    // optimum. It changes the search order only; Step 3 is complete. Off by
    // default: with descriptor_pivots it skips almost no piece and costs two
    // exact certificates per bisected piece (docs/algorithms/convex-cycle.md,
    // "Step 2 near vertices"). The binary64-first search of
    // boundary_search_gap does not use it.
    bool endpoint_certificate = false;
    // Algorithm S4.2, Step 2: when the closed form of a binary64 cycle's
    // descriptor puts a reflection beyond its edge, pin that contact at the
    // blocking vertex and close again (at most k pivots, as in the feature
    // sweeps), in the closed-form steps and in the exact rebuilds. A binary64
    // contact next to a vertex often carries an incident edge's feature, and
    // without pivots its piece is bisected to binary64 resolution. Step 3 is
    // unchanged. false restores the earlier descriptors.
    bool descriptor_pivots = true;
    // The closed-form step also tries the anchor straight through its edge
    // (the cycle crossing the edge), not only a reflection on it. false
    // restores the reflection alone.
    bool straight_anchor = true;
    // Evaluate every piece end of a boundary before bisecting any of its
    // pieces. false: edge by edge, ends then bisection (the earlier order).
    bool anchor_ends_first = true;
    // Experiments of paper 1 (Section 4.3): false switches off the
    // subgradient cuts (every piece is searched) or the closed-form steps
    // (bisection alone). Both stay exact; the defaults are the method.
    bool subgradient_cuts = true, closed_form_steps = true;
    // Order of the boundaries without an eligible polygon (experiment, 26/12). 0: that
    // of the input, after one anchored TPP at a vertex of every polygon. 1: the same
    // TPPs, then first the boundaries at which the shortest tour found so far bends.
    // 2: as 1, after a single TPP, at a vertex of the first polygon. 3: as 2, discarding
    // the pieces whose lower bound exceeds the shortest tour so far. 4: as 3, searching
    // the pieces by turns, smallest bound first. 5: as 4, also rebuilding the exact cycle
    // from the geometry of a probe's tour. 6: as 2, with that rebuild alone.
    int boundary_order = 0;
    ConvexCycleAnchorChoice anchor_choice = ConvexCycleAnchorChoice::FewestVertices;
    // Cooperative checkpoints; default standalone solves have no deadline.
    // Interrupted retains only completed certificates; contacts may be empty.
    double max_seconds = std::numeric_limits<double>::infinity();
    std::function<bool()> stop_requested;
};

// The method of the CTPP paper as its experiments run it (paper 1, Section 4,
// tpp-convex-cycle-sequences): the boundary-anchor search alone, without
// feature sweeps or polishing, binary64 first with the rational search only when
// needed (Algorithm S4.2), bounds of binary64 candidates proved in interval
// arithmetic, the eligible anchor, the cuts and the closed-form steps. With
// tolerance = 0 the answer is exact (Optimal, or FloatingPointLimit with exact
// contacts); with tolerance > 0 it is the tolerant mode, the binary64-first
// search stopping when the proved gap is at most the tolerance.
inline ConvexCycleDoubleOptions tpp_convex_cycle_paper_options(double tolerance = 0) {
    ConvexCycleDoubleOptions options;
    options.refine_contacts = false;
    options.float_polish = false;
    options.interval_certificate = true;
    options.max_gap = tolerance;
    options.boundary_search_gap = tolerance > 0;
    return options;
}

// No fixed endpoint, no tolerance or discretization. Input must contain >=2
// closed, positive-area, pairwise disjoint convex polygons. Either winding and
// redundant collinear/closing vertices are accepted. Self-crossing cycles are
// valid; touching, overlapping or nested polygons are unsupported.
// Optimal is returned ONLY after the rational cyclic support certificate passes.
ConvexCycleResult tpp_convex_solve_cycle_disjoint(const ConvexRationalPolygons &polygons);
// Binary64 inputs are interpreted exactly as binary rationals. Output remains
// rational; external() is an explicitly rounded presentation conversion.
ConvexCycleResult tpp_convex_solve_cycle_disjoint(const std::vector<std::vector<Vector2>> &polygons);
// The same search and Dror recurrence instantiated with double. No epsilon
// stopping test. Stops at an exact certificate or representable/stationary
// arithmetic limits. FloatingPointLimit carries a feasible candidate and its
// measured certificate, and never asserts exact optimality. Input validation
// and final certificates remain exact. Rational feature/anchor/whole-cycle
// recovery is explicitly configurable and counted.
ConvexCycleDoubleResult tpp_convex_solve_cycle_disjoint_double(
    const std::vector<std::vector<Vector2>> &polygons,
    const ConvexCycleDoubleOptions &options = {});
struct ConvexCycleOptions {
    // Acceleration only. Disable to exercise the complete boundary-anchor search.
    bool refine_contacts = true;
    ConvexRationalPolygon initial_contacts;
    // Optional independently certified B&B cut, as in the double API.
    // The default infinity requests the exact optimum; CertifiedBound only
    // proves that the global lower bound reaches this threshold.
    double lower_bound_cutoff = std::numeric_limits<double>::infinity();
    bool bound_first = false;
    ConvexCycleAnchorChoice anchor_choice = ConvexCycleAnchorChoice::FewestVertices;
    bool straight_anchor = true, anchor_ends_first = true; // as in ConvexCycleDoubleOptions
    // Experiments of paper 1 (Section 4.3): false switches off the
    // subgradient cuts (every piece is searched) or the closed-form steps
    // (bisection alone). Both stay exact; the defaults are the method.
    bool subgradient_cuts = true, closed_form_steps = true;
    // Order of the boundaries without an eligible polygon (experiment, 26/12). 0: that
    // of the input, after one anchored TPP at a vertex of every polygon. 1: the same
    // TPPs, then first the boundaries at which the shortest tour found so far bends.
    // 2: as 1, after a single TPP, at a vertex of the first polygon. 3: as 2, discarding
    // the pieces whose lower bound exceeds the shortest tour so far. 4: as 3, searching
    // the pieces by turns, smallest bound first. 5: as 4, also rebuilding the exact cycle
    // from the geometry of a probe's tour. 6: as 2, with that rebuild alone.
    int boundary_order = 0;
    // As in ConvexCycleDoubleOptions (rational anchored TPPs on intersecting polygons).
    ConvexHybridConstruction tpp_construction = ConvexHybridConstruction::Lazy;

    double max_seconds = std::numeric_limits<double>::infinity();
    std::function<bool()> stop_requested;
};
// General closed convex regions, including touching, overlap and containment.
// Optimal requires an exact global certificate, including coincident contacts.
// OracleFailure reports a failed fixed-source construction or certificate.
ConvexCycleResult tpp_convex_solve_cycle(const ConvexRationalPolygons &polygons,
    const ConvexCycleOptions &options = {});
ConvexCycleResult tpp_convex_solve_cycle(const std::vector<std::vector<Vector2>> &polygons,
    const ConvexCycleOptions &options = {});
// A cycle proposed in binary64 by another solver, one contact per polygon
// (paper 1, Section 4: the baseline "Gurobi with certification").
// Its descriptor is read as in Step 2.2 of Algorithm S4.2 (Section S4.3 of
// the supplement), rebuilt in rational
// arithmetic, with the block descriptor, the straight passage and pivots at
// vertices, and certified exactly. Optimal only when the exact certificate
// passes; otherwise OracleFailure, and the proposal is not repaired.
struct ConvexCycleProposalResult {
    ConvexCycleStatus status = ConvexCycleStatus::OracleFailure;
    ConvexRationalPolygon exact_contacts;
    ConvexCycleCertificateResult certificate;
    std::size_t rebuilds = 0;
    std::string diagnostic;
};
ConvexCycleProposalResult tpp_convex_certify_cycle_proposal(
    const std::vector<std::vector<Vector2>> &polygons,
    const std::vector<Vector2> &contacts);
ConvexCycleDoubleResult tpp_convex_solve_cycle_double(
    const std::vector<std::vector<Vector2>> &polygons,
    const ConvexCycleDoubleOptions &options = {});
} // namespace tpp
