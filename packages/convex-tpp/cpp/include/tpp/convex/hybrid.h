#pragma once

#include "tpp/geometry/vec2.h"

#include <cstddef>
#include <array>
#include <limits>
#include <vector>

namespace tpp {

class DynamicConvexTppWorkspace;

enum class ConvexHybridMode { SafeCertified, Unchecked };
enum class ConvexHybridBackend { DoubleDisjoint, DoubleIntersection, RationalDisjoint, RationalIntersection };
enum class ConvexFallbackReason {
    None,
    LocatorOrRefoldingException,
    Nonfinite,
    ContactConstruction,
    MembershipOrOrdering,
    LocalOptimality,
    CoincidentContact,
    ShadowMismatch,
    LowerDimensionalRegion
};

// The construction of the maps in the flow: cones on demand (Lazy, ours, the
// default), every cone first (Eager, Dror et al.'s order), every cone first by
// Tan and Jiang's scans (TanJiang, on disjoint and on intersecting polygons),
// or ours on pairwise disjoint polygons and Tan and Jiang's on the others
// (TanJiangIntersecting). It proposes the path at Step 1 in binary64; on
// intersecting polygons, the complete rational construction of Step 3 is Tan
// and Jiang's under TanJiang and TanJiangIntersecting and ours otherwise, and on
// disjoint polygons it is always the cone recurrence. The replay and the
// certificate do not change.
enum class ConvexHybridConstruction { Lazy, Eager, TanJiang, TanJiangIntersecting };

struct ConvexHybridOptions {
    ConvexHybridMode mode = ConvexHybridMode::SafeCertified;
    ConvexHybridConstruction construction = ConvexHybridConstruction::Lazy;
    // A search may return early with a certified dual bound above this value.
    double cutoff = std::numeric_limits<double>::infinity();
    // Optional certified primal-dual gap on the original polygons. Zero keeps
    // the exact-optimality contract; a cutoff may still return a safe bound.
    double max_gap = 0;
    bool shadow_rational = false;
    // Callers requesting only a diagnostic length may skip final contact
    // reconstruction. Safe mode always materializes contacts for certification.
    bool materialize_contacts = true;
    // Diagnostic only: preserve a fully materialized double candidate when
    // certification rejects it and safe mode replaces it with rational output.
    bool retain_rejected_double_candidate = false;
	bool interpolated_zero_dual = false;
    bool retain_binary_dual = false;
    // Experimental: when the interval primal-dual proof is enabled but fails,
    // return before any exact replay or recovery (stopped_after_interval).
    bool stop_after_interval = false;
};

struct ConvexHybridStats {
    bool disjoint = false;
    bool double_attempted = false;
    bool double_certified = false;
    bool interval_bounds_attempted = false;
    bool interval_bounds_certified = false;
    bool interval_bounds_contracted = false;
    bool rational_fallback = false;
    bool filtered_attempted = false;
    bool filtered_certified = false;
    bool touching_disjoint_attempted = false;
    bool touching_disjoint_certified = false;
    bool touching_disjoint_perturbed = false;
    bool rational_disjoint_directional_recovery = false;
    // The rational construction's contacts failed the exact KKT certificate;
    // the bounds are then its certified length and dual, with an open gap.
    bool rational_fallback_unverified = false;
    std::size_t predicate_exact_evaluations = 0;
    // Polygons converted to exact rationals in this call (workspace cache misses).
    std::size_t exact_polygon_preparations = 0;
    std::size_t zero_link_witnesses = 0;
    std::size_t dispatch_pair_queries = 0;
    std::size_t dispatch_pair_cache_hits = 0;
    std::size_t dispatch_pair_exact_checks = 0;
    double dispatch_seconds = 0;
    double bound_evaluation_seconds = 0;
    double proposal_preparation_seconds = 0;
    // Construction time includes the optional filtered directional recovery.
    double double_solver_seconds = 0;
    double contact_materialization_seconds = 0;
    double certificate_seconds = 0;
    double rational_fallback_seconds = 0;
    // Inclusive wall time of the touching-disjoint and filtered recoveries.
    double touching_disjoint_seconds = 0;
    double filtered_seconds = 0;
    // Exact replay, materialization and certificate of a rejected double
    // candidate (intersecting dispatch only); included in their phase totals.
    double rejected_replay_seconds = 0;
    double total_seconds = 0;
};

struct ConvexHybridResult {
    // Exactly one contact per input polygon. Endpoints are never included
    // implicitly and duplicate contacts are retained.
    std::vector<Vector2> contacts;
    // Optional feasible binary disk vectors from the interval dual proposal.
    // They need not attain the returned (possibly exact KKT) lower bound.
    std::vector<Vector2> binary_dual;
    std::vector<Vector2> rejected_double_contacts;
    // Diagnostic certified bounds for the internally exact-replayed candidate.
    // The lower bound is a feasible convex-dual value; the upper bound is its
    // outward-rounded path length.  exact_feasible describes the exported
    // binary64 contacts, whose boundary rounding can differ from the replay.
    double rejected_double_lower_bound = 0;
    double rejected_double_upper_bound = 0;
    bool rejected_double_exact_feasible = false;
    double lower_bound = 0;
    double upper_bound = 0;
    bool cutoff_pruned = false;
    bool stopped_after_interval = false;
    // With stop_after_interval: the binary64 contacts the interval proof tried
    // (one per polygon, not certified), for a caller's own polish.
    std::vector<Vector2> interval_seed;
    ConvexHybridBackend backend = ConvexHybridBackend::DoubleDisjoint;
    ConvexFallbackReason fallback_reason = ConvexFallbackReason::None;
    ConvexHybridStats stats;
};

struct ConvexHybridAggregate {
    std::size_t total_calls = 0;
    std::size_t disjoint_calls = 0;
    std::size_t certified_double_disjoint_calls = 0;
    std::size_t certified_double_intersection_calls = 0;
    std::size_t interval_bound_calls = 0;
    std::size_t interval_contracted_calls = 0;
    std::size_t rational_disjoint_fallbacks = 0;
    std::size_t rational_disjoint_directional_recoveries = 0;
    std::size_t rational_intersection_fallbacks = 0;
    std::size_t unverified_rational_fallbacks = 0;
    std::array<std::size_t,9> fallback_reasons{};
    std::size_t predicate_exact_evaluations = 0;
    std::size_t zero_link_witnesses = 0;
    std::size_t dispatch_pair_queries = 0;
    std::size_t dispatch_pair_cache_hits = 0;
    std::size_t dispatch_pair_exact_checks = 0;
    double dispatch_seconds = 0;
    double bound_evaluation_seconds = 0;
    double proposal_preparation_seconds = 0;
    double double_solver_seconds = 0;
    double contact_materialization_seconds = 0;
    double certificate_seconds = 0;
    double rational_fallback_seconds = 0;
    std::size_t cutoff_pruned_calls = 0;
    std::size_t touching_disjoint_attempts = 0;
    std::size_t touching_disjoint_certified = 0;
    std::size_t filtered_attempts = 0;
    std::size_t filtered_certified = 0;
    double touching_disjoint_seconds = 0;
    double filtered_seconds = 0;
    double rejected_replay_seconds = 0;
    double total_seconds = 0;
};

void reset_convex_hybrid_aggregate();
ConvexHybridAggregate convex_hybrid_aggregate();

ConvexHybridResult tpp_convex_solve_hybrid(
    const Vector2 &start, const Vector2 &target,
    const std::vector<std::vector<Vector2>> &polygons,
    const ConvexHybridOptions &options = {});
ConvexHybridResult tpp_convex_solve_hybrid(
    const Vector2 &start, const Vector2 &target,
    const std::vector<std::vector<Vector2>> &polygons,
    const ConvexHybridOptions &options, DynamicConvexTppWorkspace &workspace);

std::vector<Vector2> tpp_convex_solve_hybrid_safe(
    const Vector2 &start, const Vector2 &target,
    const std::vector<std::vector<Vector2>> &polygons);
double tpp_convex_solve_length_hybrid_safe(
    const Vector2 &start, const Vector2 &target,
    const std::vector<std::vector<Vector2>> &polygons);
std::vector<Vector2> tpp_convex_solve_hybrid_unchecked(
    const Vector2 &start, const Vector2 &target,
    const std::vector<std::vector<Vector2>> &polygons);
double tpp_convex_solve_length_hybrid_unchecked(
    const Vector2 &start, const Vector2 &target,
    const std::vector<std::vector<Vector2>> &polygons);

std::vector<Vector2> reconstruct_convex_polyline(
    const Vector2 &start, const Vector2 &target,
    const std::vector<Vector2> &contacts,
    bool remove_redundant_collinear = true);

const char *to_string(ConvexFallbackReason reason);

namespace detail {
// The construction of the anchored TPPs of the cycle solvers on this thread
// (paper 1, note of 09/12). The cycle solvers set it from their options for
// the duration of a solve; Lazy, the default, is ours.
ConvexHybridConstruction &cycle_tpp_construction();
}

}
