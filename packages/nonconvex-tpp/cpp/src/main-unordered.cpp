#include "tpp/nonconvex/unordered.h"
#include "tpp/convex/hybrid.h"
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <limits>
#include <stdexcept>
#include <string>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#endif

namespace {
	std::atomic_flag interrupted = ATOMIC_FLAG_INIT;

	extern "C" void handle_interrupt(int) {
		interrupted.test_and_set(std::memory_order_relaxed);
	}

	// One JSON line per report on stderr (stdout carries only the final result).
	// The portfolio's two searches report concurrently, so lines are written whole.
	void print_progress(const tpp::UnorderedTppProgress &p) {
		static std::mutex lock;
		std::ostringstream line;
		line.precision(12);
		auto number = [&](const char *name, double value) {
			line << ",\"" << name << "\":";
			if (std::isfinite(value)) line << value;
			else line << "null";
		};
		line << "{\"progress\":1,\"worker\":" << p.worker;
		number("elapsed_seconds", p.elapsed_seconds);
		number("lower_bound", p.lower_bound);
		number("upper_bound", p.upper_bound);
		line << ",\"calls\":" << p.calls << ",\"nodes\":" << p.nodes << ",\"open_nodes\":" << p.open_nodes
			<< ",\"peak_open_nodes\":" << p.peak_open_nodes << ",\"pruned_nodes\":" << p.pruned_nodes
			<< ",\"max_sequence_depth\":" << p.max_sequence_depth << ",\"regions\":" << p.region_count << "}\n";
		const std::scoped_lock guard(lock);
		std::cerr << line.str() << std::flush;
	}

	void json_string(const std::string &value) {
		std::cout << '"';
		for (const char character : value) {
			switch (character) {
				case '"': std::cout << "\\\""; break;
				case '\\': std::cout << "\\\\"; break;
				case '\n': std::cout << "\\n"; break;
				case '\r': std::cout << "\\r"; break;
				case '\t': std::cout << "\\t"; break;
				default: std::cout << character; break;
			}
		}
		std::cout << '"';
	}

	void json_size(size_t value) {
		if (value == std::numeric_limits<size_t>::max()) std::cout << "null";
		else std::cout << value;
	}

	void json_double(double value) {
		if (std::isfinite(value)) std::cout << value;
		else std::cout << "null";
	}

	void json_sizes(const std::vector<size_t> &values) {
		std::cout << '[';
		for (size_t i = 0; i < values.size(); ++i) std::cout << (i ? "," : "") << values[i];
		std::cout << ']';
	}

	void json_path(const std::vector<Vector2> &path) {
		std::cout << '[';
		for (size_t i = 0; i < path.size(); ++i)
			std::cout << (i ? "," : "") << '[' << path[i].x << ',' << path[i].y << ']';
		std::cout << ']';
	}

	void json_trace_event(const tpp::UnorderedTppTraceEvent &event) {
		std::cout << "{\"kind\":";
		json_string(event.kind);
		std::cout << ",\"node\":"; json_size(event.node);
		std::cout << ",\"parent\":"; json_size(event.parent);
		std::cout << ",\"polygon\":"; json_size(event.polygon);
		std::cout << ",\"piece\":"; json_size(event.piece);
		std::cout << ",\"position\":"; json_size(event.position);
		std::cout << ",\"pass\":"; json_size(event.pass);
		std::cout << ",\"sequence\":"; json_sizes(event.sequence);
		std::cout << ",\"order\":"; json_sizes(event.order);
		std::cout << ",\"path\":"; json_path(event.path);
		std::cout << ",\"lower_bound\":"; json_double(event.lower_bound);
		std::cout << ",\"upper_bound\":"; json_double(event.upper_bound);
		std::cout << ",\"length\":"; json_double(event.length);
		std::cout << ",\"pruned\":" << (event.pruned ? "true" : "false");
		std::cout << ",\"source\":"; json_string(event.source);
		std::cout << ",\"reason\":"; json_string(event.reason);
		std::cout << '}';
	}
}

int main(int argc, char **argv) {
	std::signal(SIGINT, handle_interrupt);
	try {
		Vector2 start, target;
		size_t n;
		tpp::UnorderedTppSolveOptions options;
		bool read_initial_path = false;
		bool read_regions = false;
		bool cycle = false;
        bool explicit_strategy = false;
		for (int i = 1; i < argc; ++i) {
			const std::string flag = argv[i];
			if (flag == "--help") {
				std::cout << "Usage: tpp-unordered [--cycle] [--cycle-optimization cache|dual|features|lazy|root|branch|one-tree|learn|memo|bound-first|dual-screen|interval|share-bounds|proposal-bound|primal-starts] [--portfolio | --portfolio-no-sharing | --search-strategy best-bound|dfs-bfs] [--sequence-storage native|packed|deltas] [--threads N] [--absolute-gap N] [--relative-gap N] [--feasibility-tolerance N] [--strict-certificate | --tolerant-certificate] [--oracle-relative-gap N] [--dive-interval N] [--endpoint-sum-root] [--detour-root] [--bidirectional-initial] [--sampled-perimeter-initial] [--convex-initial-refinement] [--initial-path] [--trace] [--oracle-capture FILE [--oracle-capture-every K] [--oracle-capture-min-seconds S]] [--progress-interval SECONDS]\n"
					<< "stdin: sx sy tx ty polygon_count max_calls max_seconds, then each polygon's vertex count and coordinates. With --initial-path, append path point count and coordinates, including endpoints.\n";
				std::cout << "--cycle solves TSPN: input endpoints are ignored; output and any initial path must be closed.\n";
				std::cout << "--regions reads regions with holes or several components: for each region its component count, then for each component its outer vertex count and coordinates, its hole count and each hole's vertex count and coordinates. --no-hole-removal (ablation) keeps the holes that some other region misses, which no tour needs.\n";
				std::cout << "--no-oracle-dispatch-cache repeats exact polygon-pair classification for an ablation.\n";
				std::cout << "--no-oracle-interval-geometry-cache repeats normalized rational-to-double conversion for an ablation.\n";
				std::cout << "--no-prepared-visits repeats polygon/path preparation and contact queries for an ablation.\n";
                std::cout << "TPP ablations: --no-borrow-oracle-geometry, --no-segment-visit-cache, --no-cycle-point-anchor; experimental: --lazy-oracles, --bound-first, --path-dual-reuse, --path-certificate-dual, --path-strong-branching, --multi-insertion-bound (paths and cycles).\n";
				std::cout << "--relocate-initial optimizes insertion slots and contacts in the initial route.\n";
				std::cout << "--primal-ils F spends fraction F of the time on an iterated local search for the initial tour; tuning (defaults in unordered.h): --primal-ils-block L (Or-opt blocks), --primal-ils-reverse, --primal-ils-candidates K (0: all gaps), --primal-ils-swap, --primal-ils-kicks K, --primal-ils-record (record-to-record instead of reheating), --primal-ils-polish F (0: new bests only), --primal-ils-reorder W (exact windows, 0: off), --primal-ils-window W (contact-only polish without reorder), --primal-ils-stagnation N, --primal-ils-seed S.\n";
				std::cout << "--interpolated-zero-dual tries a feasible interpolated dual for short contact blocks.\n";
				std::cout << "--no-float-recovery (ablation) restores the exact replay and rational recoveries after a failed interval proof; by default a binary64 interior-point polish with interval-certified bounds replaces them, and only calls it leaves open use rational arithmetic. --trust-double (diagnostic, unsafe) uses the uncertified binary64 trace length as both oracle bounds, as a numerical solver would.\n";
				std::cout << "--no-cycle-float (ablation) sends every cycle oracle call to the exact path; by default calls with a positive gap first try binary64 bounds proved with directed rounding, from the construction and then an interior-point polish. --no-cycle-polish (ablation) keeps that stage but skips its polish, so the calls the construction does not close go to the exact path. --no-float-degenerate (ablation) sends fixed-endpoint calls with point or segment regions straight to the exact flow; by default they also try that binary64 oracle first. --max-frontier-mib N bounds the best-bound frontier's estimated memory (default 4096, 0 disables): beyond it all but the best-bound quarter drop their paths and proposals (solved again when taken) and the queue stops growing: the search takes its best node and finishes that node's subtree depth first, so it stays complete under the budget. --frontier-overflow discard (the earlier policy, for comparison) instead discards the half with the largest bounds when stripping is not enough, and the smallest discarded bound floors the reported lower bound. --subtree-threads N (best-bound search, --threads 1) hands the frontier to N threads once it fills the budget: each takes the best open node and finishes its subtree depth first, and a busy thread gives its shallowest node to an idle one. --checkpoint FILE saves the open subtrees and the incumbent every --checkpoint-interval seconds (default 600) and at the end, removes the file once the gap closes, and resumes from it when it exists. --no-cycle-binary-insertion (ablation) computes the cyclic insertion screening with exact rationals instead of binary64 directions proved in the unit disk and supports with proved rounding-error bounds.\n";
				return 0;
			}
			if(flag=="--oracle-capture") {
                if(++i>=argc)throw std::invalid_argument("Expected an oracle capture path.");
                options.oracle_capture_file=argv[i];continue;
            }
            if(flag=="--oracle-capture-every"||flag=="--oracle-capture-min-seconds") {
                if(++i>=argc)throw std::invalid_argument("Expected a value after "+flag);
                if(flag=="--oracle-capture-every")options.oracle_capture_every=std::stoull(argv[i]);
                else options.oracle_capture_min_seconds=std::stod(argv[i]);
                continue;
            }
            if (flag == "--sequence-storage") {
                if (++i >= argc) throw std::invalid_argument("Expected a sequence storage mode.");
                const std::string mode = argv[i];
                if (mode == "native") options.sequence_storage = tpp::UnorderedSequenceStorage::Native;
                else if (mode == "packed") options.sequence_storage = tpp::UnorderedSequenceStorage::Packed;
                else if (mode == "deltas") options.sequence_storage = tpp::UnorderedSequenceStorage::Deltas;
                else throw std::invalid_argument("Expected native, packed or deltas.");
                continue;
            }
			if (flag == "--cycle") {cycle = true; continue;}
			if (flag == "--no-oracle-dispatch-cache") {options.oracle_dispatch_cache=false;continue;}
			if (flag == "--no-oracle-interval-geometry-cache") {options.oracle_interval_geometry_cache=false;continue;}
			if (flag == "--borrow-oracle-geometry") {options.oracle_borrow_geometry=true;continue;}
            if (flag == "--no-borrow-oracle-geometry") {options.oracle_borrow_geometry=false;continue;}
            if (flag == "--bound-first") {options.oracle_bound_first=true;continue;}
            if (flag == "--lazy-oracles") {options.lazy_oracles=true;continue;}
            if (flag == "--segment-visit-cache") {options.segment_visit_cache=true;continue;}
            if (flag == "--no-segment-visit-cache") {options.segment_visit_cache=false;continue;}
            if (flag == "--no-cycle-point-anchor") {options.cycle_point_anchor=false;continue;}
            if (flag == "--path-dual-reuse") {options.path_dual_reuse=true;continue;}
            if (flag == "--path-certificate-dual") {options.path_certificate_dual=true;continue;}
            if (flag == "--path-strong-branching") {options.path_strong_branching=true;continue;}
            if (flag == "--no-prepared-visits") {options.prepared_visit_queries=false;continue;}
            if (flag == "--no-visit-upper-bounds") {options.visit_upper_bounds=false;continue;}
			if (flag == "--relocate-initial") {options.relocate_initial_heuristic=true;continue;}
			if (flag == "--primal-ils") {
				if (++i >= argc) throw std::invalid_argument("Expected a time fraction after --primal-ils.");
				options.primal_ils_fraction=std::stod(argv[i]);
				if (!(options.primal_ils_fraction>=0&&options.primal_ils_fraction<1)) throw std::invalid_argument("--primal-ils needs a fraction in [0,1).");
				continue;
			}
			if (flag == "--primal-ils-block" || flag == "--primal-ils-kicks") {
				if (++i >= argc) throw std::invalid_argument("Expected a count after "+flag+".");
				const size_t value=std::stoul(argv[i]);
				if (value==0) throw std::invalid_argument(flag+" needs a positive count.");
				(flag=="--primal-ils-block"?options.primal_ils_block:options.primal_ils_kicks)=value;
				continue;
			}
			if (flag == "--primal-ils-reverse") {options.primal_ils_reverse=true;continue;}
			if (flag == "--primal-ils-reheat") {options.primal_ils_reheat=true;continue;}
			if (flag == "--primal-ils-record") {options.primal_ils_reheat=false;continue;}
			if (flag == "--primal-ils-swap") {options.primal_ils_swap=true;continue;}
			if (flag == "--primal-ils-candidates") {
				if (++i >= argc) throw std::invalid_argument("Expected a count after --primal-ils-candidates.");
				options.primal_ils_candidates=std::stoul(argv[i]);
				continue;
			}
			if (flag == "--primal-ils-seed") {
				if (++i >= argc) throw std::invalid_argument("Expected a seed after --primal-ils-seed.");
				options.primal_ils_seed=std::stoull(argv[i]);
				continue;
			}
			if (flag == "--primal-ils-stagnation") {
				if (++i >= argc) throw std::invalid_argument("Expected a count after --primal-ils-stagnation.");
				options.primal_ils_stagnation=std::stoul(argv[i]);
				continue;
			}
			if (flag == "--primal-ils-reorder") {
				if (++i >= argc) throw std::invalid_argument("Expected a count after --primal-ils-reorder.");
				options.primal_ils_reorder=std::stoul(argv[i]);
				continue;
			}
			if (flag == "--primal-ils-window") {
				if (++i >= argc) throw std::invalid_argument("Expected a count after --primal-ils-window.");
				options.primal_ils_window=std::stoul(argv[i]);
				continue;
			}
			if (flag == "--primal-ils-polish") {
				if (++i >= argc) throw std::invalid_argument("Expected a fraction after --primal-ils-polish.");
				options.primal_ils_polish=std::stod(argv[i]);
				if (!(options.primal_ils_polish>=0)) throw std::invalid_argument("--primal-ils-polish needs a nonnegative fraction.");
				continue;
			}
			if (flag == "--insertion-lookahead") {
				if(++i>=argc)throw std::invalid_argument("Expected a candidate count.");
				options.insertion_lookahead=std::stoul(argv[i]);
				continue;
			}
			if (flag == "--multi-insertion-bound") {options.multi_insertion_bound=true;continue;}
			if (flag == "--parallel-nodes") {options.parallel_nodes=true;continue;}
			if (flag == "--window-lns") {options.window_lns=true;continue;}
			if (flag == "--window-lns-size") {
				if(++i>=argc)throw std::invalid_argument("Expected a window size.");
				options.window_lns_size=std::stoul(argv[i]);
				if(options.window_lns_size<2)throw std::invalid_argument("Window size must be at least 2.");
				continue;
			}
			if (flag == "--window-lns-max-size") {
				if(++i>=argc)throw std::invalid_argument("Expected a window size.");
				options.window_lns_max_size=std::stoul(argv[i]);
				continue;
			}
			if (flag == "--window-lns-fraction") {
				if(++i>=argc)throw std::invalid_argument("Expected a time fraction.");
				options.window_lns_time_fraction=std::stod(argv[i]);
				if(!(options.window_lns_time_fraction>=0&&options.window_lns_time_fraction<=1))throw std::invalid_argument("Fraction must be in [0,1].");
				continue;
			}
			if (flag == "--interpolated-zero-dual") {options.interpolated_zero_dual=true;continue;}
			if (flag == "--float-recovery") {options.float_recovery=true;continue;}
			if (flag == "--no-float-recovery") {options.float_recovery=false;continue;}
			if (flag == "--trust-double") {options.trust_double=true;continue;}
			if (flag == "--cycle-float") {options.cycle_float_oracle=true;continue;}
			if (flag == "--float-degenerate") {options.float_degenerate=true;continue;}
			if (flag == "--no-float-degenerate") {options.float_degenerate=false;continue;}
			if (flag == "--no-cycle-float") {options.cycle_float_oracle=false;continue;}
			if (flag == "--no-cycle-polish") {options.cycle_float_polish=false;continue;}
			if (flag == "--no-cycle-binary-insertion") {options.cycle_binary_insertion=false;continue;}
			if (flag == "--max-frontier-mib") {
				if (++i >= argc) throw std::invalid_argument("Expected a frontier budget in MiB.");
				options.max_frontier_bytes=size_t(std::stoull(argv[i]))<<20;continue;
			}
			if (flag == "--subtree-threads") {
				if (++i >= argc) throw std::invalid_argument("Expected a thread count.");
				options.subtree_threads=size_t(std::stoull(argv[i]));continue;
			}
			if (flag == "--checkpoint") {
				if (++i >= argc) throw std::invalid_argument("Expected a checkpoint file.");
				options.checkpoint_file=argv[i];continue;
			}
			if (flag == "--checkpoint-interval") {
				if (++i >= argc) throw std::invalid_argument("Expected seconds between checkpoints.");
				options.checkpoint_interval_seconds=std::stod(argv[i]);continue;
			}
			if (flag == "--frontier-overflow") {
				if (++i >= argc) throw std::invalid_argument("Expected complete or discard.");
				const std::string mode=argv[i];
				if (mode == "complete") options.frontier_overflow=tpp::UnorderedFrontierOverflow::Complete;
				else if (mode == "discard") options.frontier_overflow=tpp::UnorderedFrontierOverflow::Discard;
				else throw std::invalid_argument("Expected complete or discard.");
				continue;
			}
            if(flag=="--cycle-optimization") {
                if(++i>=argc)throw std::invalid_argument("Expected a cycle optimization.");
                const std::string mode=argv[i];
                if(mode=="cache")options.cycle_cache=true;
                else if(mode=="dual")options.cycle_dual_reuse=true;
                else if(mode=="features")options.cycle_active_features=true;
                else if(mode=="lazy")options.cycle_lazy=true;
                else if(mode=="root")options.cycle_separated_root=true;
                else if(mode=="branch")options.cycle_strong_branching=true;
                else if(mode=="one-tree")options.cycle_one_tree=true;
                else if(mode=="learn")options.cycle_learned_branching=true;
                else if(mode=="memo")options.cycle_memo=true;
                else if(mode=="bound-first")options.cycle_bound_first=true;
                else if(mode=="dual-screen")options.cycle_dual_screen=true;
                else if(mode=="interval")options.cycle_interval_certificate=true;
                else if(mode=="proposal-bound")options.cycle_proposal_bound=true;
                else if(mode=="primal-starts")options.cycle_primal_starts=true;
                else if(mode=="share-bounds")options.cycle_share_bounds=true;
                else throw std::invalid_argument("Unknown cycle optimization: "+mode);
                continue;
            }
            if(flag=="--portfolio" || flag=="--portfolio-no-sharing") {
                options.portfolio=true;
                if(flag=="--portfolio-no-sharing") options.portfolio_share_incumbents=false;
                continue;
            }
            if(flag=="--search-strategy") {
                if(++i>=argc) throw std::invalid_argument("Expected a search strategy.");
                const std::string strategy=argv[i];
                if(strategy=="best-bound") options.search_strategy=tpp::UnorderedSearchStrategy::BestBoundDive;
                else if(strategy=="dfs-bfs") options.search_strategy=tpp::UnorderedSearchStrategy::DfsBfs;
                else throw std::invalid_argument("Expected best-bound or dfs-bfs.");
                explicit_strategy=true;continue;
            }
			if (flag == "--bidirectional-initial") {
				options.bidirectional_initial_heuristic = true;
				continue;
			}
			if (flag == "--sampled-perimeter-initial") {
				options.sampled_perimeter_initial_heuristic = true;
				continue;
			}
			if (flag == "--convex-initial-refinement") {
				options.convex_initial_refinement = true;
				continue;
			}
			if (flag == "--endpoint-sum-root") {
				options.endpoint_sum_root = true;
				continue;
			}
			if (flag == "--detour-root") {
				options.detour_root = true;
				continue;
			}
			if (flag == "--strict-certificate") {
				options.strict_certificate = true;
				continue;
			}
			if (flag == "--tolerant-certificate") {
				options.strict_certificate = false;
				continue;
			}
			if (flag == "--trace") {
				options.trace = true;
				continue;
			}
			if (flag == "--regions") {
				read_regions = true;
				continue;
			}
			if (flag == "--no-hole-removal") {
				options.region_hole_removal = false;
				continue;
			}
			if (flag == "--initial-path") {
				if (read_initial_path) throw std::invalid_argument("Repeated --initial-path.");
				read_initial_path = true;
				continue;
			}
			if (flag == "--dive-interval") {
				if (++i >= argc) throw std::invalid_argument("Expected a value after --dive-interval.");
				const std::string value = argv[i];
				if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
					throw std::invalid_argument("Invalid dive interval: " + value);
				size_t parsed = 0;
				options.dive_interval = std::stoull(value, &parsed);
				if (parsed != value.size()) throw std::invalid_argument("Invalid dive interval: " + value);
				continue;
			}
			if (flag == "--threads") {
				if (++i >= argc) throw std::invalid_argument("Expected a value after --threads.");
				const std::string value = argv[i];
				if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
					throw std::invalid_argument("Invalid thread count: " + value);
				size_t parsed = 0;
				options.threads = std::stoull(value, &parsed);
				if (parsed != value.size() || options.threads == 0
					|| options.threads > static_cast<size_t>(std::numeric_limits<int>::max()))
					throw std::invalid_argument("Invalid thread count: " + value);
				continue;
			}
			if (++i >= argc) throw std::invalid_argument("Expected a value after " + flag);
			size_t parsed = 0;
			const std::string text = argv[i];
			const double value = std::stod(text, &parsed);
			if (parsed != text.size()) throw std::invalid_argument("Invalid numeric option: " + text);
			if (flag == "--absolute-gap") options.absolute_gap = value;
			else if (flag == "--relative-gap") options.relative_gap = value;
			else if (flag == "--feasibility-tolerance") options.feasibility_tolerance = value;
			else if (flag == "--oracle-relative-gap") options.oracle_relative_gap = value;
			else if (flag == "--progress-interval") {
				if (!std::isfinite(value) || value <= 0) throw std::invalid_argument("--progress-interval must be positive.");
				options.progress_interval_seconds = value;
				options.progress = print_progress;
			}
			else throw std::invalid_argument("Unknown option: " + flag);
		}
		if(options.portfolio && explicit_strategy) throw std::invalid_argument("Portfolio selects both strategies; omit --search-strategy.");
		options.stop_requested = [] { return interrupted.test(std::memory_order_relaxed); };
		if (!(std::cin >> start.x >> start.y >> target.x >> target.y >> n >> options.max_calls >> options.max_seconds))
			throw std::invalid_argument("Expected sx sy tx ty polygon_count max_calls max_seconds.");
		auto read_ring = [](std::vector<Vector2> &p) {
			size_t m;
			if (!(std::cin >> m)) throw std::invalid_argument("Expected vertex count.");
			p.resize(m);
			for (auto &v : p) if (!(std::cin >> v.x >> v.y)) throw std::invalid_argument("Expected vertex coordinates.");
		};
		std::vector<std::vector<Vector2>> polygons;
		std::vector<tpp::TspnRegion> regions;
		if (read_regions) {
			regions.resize(n);
			for (auto &region : regions) {
				size_t components;
				if (!(std::cin >> components)) throw std::invalid_argument("Expected component count.");
				region.resize(components);
				for (auto &component : region) {
					read_ring(component.outer);
					size_t holes;
					if (!(std::cin >> holes)) throw std::invalid_argument("Expected hole count.");
					component.holes.resize(holes);
					for (auto &hole : component.holes) read_ring(hole);
				}
			}
		} else {
			polygons.resize(n);
			for (auto &p : polygons) read_ring(p);
		}
		if (read_initial_path) {
			size_t count;
			if (!(std::cin >> count)) throw std::invalid_argument("Expected initial path point count.");
			options.initial_path.emplace(count);
			for (auto &point : *options.initial_path)
				if (!(std::cin >> point.x >> point.y)) throw std::invalid_argument("Expected initial path coordinates.");
		}
		const auto r = read_regions
			? (cycle ? tpp::tpp_nonconvex_tspn_solve_regions(regions, options)
				: tpp::tpp_nonconvex_unordered_solve_regions(start, target, regions, options))
			: (cycle ? tpp::tpp_nonconvex_tspn_solve(polygons, options)
				: tpp::tpp_nonconvex_unordered_solve(start, target, polygons, options));
        size_t process_peak_rss_bytes = 0;
#if defined(__APPLE__) || defined(__linux__)
        rusage usage{};
        if (getrusage(RUSAGE_SELF,&usage)==0) {
            process_peak_rss_bytes=static_cast<size_t>(usage.ru_maxrss);
#ifndef __APPLE__
            process_peak_rss_bytes*=1024;
#endif
        }
#endif
        const char *sequence_storage[] = {"native","packed","deltas"};
		const char *termination[] = {"optimal", "call_limit", "time_limit", "numerical_limit", "portfolio_stopped", "interrupted", "memory_limit"};
		std::cout << std::setprecision(17) << "{\"schema_version\":\"free_order_v1\",\"exact\":" << (r.exact ? "true" : "false")
			<< ",\"mode\":\"" << (cycle?"cycle":"path") << "\""
			<< ",\"termination\":\"" << termination[static_cast<size_t>(r.termination)] << "\""
			<< ",\"lower_bound\":" << r.lower_bound << ",\"upper_bound\":" << r.upper_bound
			<< ",\"initial_lower_bound\":"; json_double(r.initial_lower_bound);
		std::cout << ",\"initial_upper_bound\":"; json_double(r.initial_upper_bound);
		std::cout << ",\"initial_length\":"; json_double(r.initial_length);
		std::cout << ",\"initial_sampling_work_budget\":" << r.initial_sampling_work_budget
			<< ",\"initial_sampled_extra_points\":" << r.initial_sampled_extra_points
			<< ",\"initial_convex_refinement_calls\":" << r.initial_convex_refinement_calls
			<< ",\"initial_convex_refinement_seconds\":" << r.initial_convex_refinement_seconds
			<< ",\"initial_convex_refinement_improved\":" << (r.initial_convex_refinement_improved ? "true" : "false")
			<< ",\"initial_convex_refinement_time_limited\":" << (r.initial_convex_refinement_time_limited ? "true" : "false")
			<< ",\"initial_convex_refinement_error\":";
		json_string(r.initial_convex_refinement_error);
		std::cout << ",\"incumbent_length\":"; json_double(r.incumbent_length);
		std::cout << ",\"first_best_update_length\":"; json_double(r.first_best_update_length);
		std::cout << ",\"final_length\":"; json_double(r.final_length);
		std::cout << ",\"first_incumbent_seconds\":"; json_double(r.first_incumbent_seconds);
		std::cout << ",\"initial_gap_percent\":"; json_double(r.initial_gap_percent);
		std::cout << ",\"final_absolute_gap\":"; json_double(r.final_absolute_gap);
		std::cout << ",\"final_relative_gap\":"; json_double(r.final_relative_gap);
		std::cout
			<< ",\"oracle_profiled_calls\":" << r.oracle_profiled_calls
			<< ",\"oracle_max_call_seconds\":" << r.oracle_max_call_seconds
			<< ",\"oracle_fallback_call_seconds\":" << r.oracle_fallback_call_seconds
			<< ",\"seconds\":" << r.seconds << ",\"threads_per_instance\":" << r.threads
			<< ",\"calls\":" << r.calls << ",\"nodes\":" << r.nodes
			<< ",\"parallel_oracle_calls\":" << r.parallel_oracle_calls
			<< ",\"parallel_oracle_batches\":" << r.parallel_oracle_batches
			<< ",\"relaxation_calls\":" << r.relaxation_calls
			<< ",\"refinement_calls\":" << r.refinement_calls
			<< ",\"complete_order_oracle_calls\":" << r.complete_order_oracle_calls
			<< ",\"complete_piece_oracle_calls\":" << r.complete_piece_oracle_calls
			<< ",\"oracle_cutoff_calls\":" << r.oracle_cutoff_calls
			<< ",\"oracle_dual_cutoff_prunes\":" << r.oracle_dual_cutoff_prunes
			<< ",\"oracle_dispatch_pair_queries\":" << r.oracle_dispatch_pair_queries
			<< ",\"visit_query_evaluations\":" << r.visit_query_evaluations
			<< ",\"visit_query_cache_hits\":" << r.visit_query_cache_hits
            << ",\"segment_visit_queries\":" << r.segment_visit_queries
            << ",\"segment_visit_hits\":" << r.segment_visit_hits
			<< ",\"initial_relocation_moves\":" << r.initial_relocation_moves
			<< ",\"initial_relocation_seconds\":" << r.initial_relocation_seconds
			<< ",\"primal_ils_iterations\":" << r.primal_ils_iterations
			<< ",\"primal_ils_improvements\":" << r.primal_ils_improvements
			<< ",\"primal_ils_seconds\":" << r.primal_ils_seconds
			<< ",\"primal_ils_polish_calls\":" << r.primal_ils_polish_calls
			<< ",\"primal_ils_polish_improvements\":" << r.primal_ils_polish_improvements
			<< ",\"primal_ils_polish_seconds\":" << r.primal_ils_polish_seconds
			<< ",\"primal_ils_reorder_calls\":" << r.primal_ils_reorder_calls
			<< ",\"incumbent_history\":[" << [&] {
				std::ostringstream history;history.precision(17);
				for(size_t i=0;i<r.incumbent_history.size();++i)
					history<<(i?",":"")<<"["<<r.incumbent_history[i].first<<","<<r.incumbent_history[i].second<<"]";
				return history.str();
			}() << "]"
			<< ",\"primal_ils_reorder_improvements\":" << r.primal_ils_reorder_improvements
			<< ",\"primal_ils_reorder_seconds\":" << r.primal_ils_reorder_seconds
			<< ",\"visit_bound_skips\":" << r.visit_bound_skips
			<< ",\"lookahead_candidates\":" << r.lookahead_candidates
			<< ",\"lookahead_prunes\":" << r.lookahead_prunes
			<< ",\"lookahead_changes\":" << r.lookahead_changes
			<< ",\"lookahead_seconds\":" << r.lookahead_seconds
			<< ",\"insertion_bound_calls\":" << r.insertion_bound_calls
			<< ",\"insertion_bound_seconds\":" << r.insertion_bound_seconds
			<< ",\"multi_insertion_calls\":" << r.multi_insertion_calls
			<< ",\"multi_insertion_improvements\":" << r.multi_insertion_improvements
			<< ",\"multi_insertion_prunes\":" << r.multi_insertion_prunes
			<< ",\"multi_insertion_seconds\":" << r.multi_insertion_seconds
			<< ",\"multi_insertion_gain\":" << r.multi_insertion_gain
			<< ",\"window_lns_rounds\":" << r.window_lns_rounds
			<< ",\"window_lns_subproblems\":" << r.window_lns_subproblems
			<< ",\"window_lns_improvements\":" << r.window_lns_improvements
			<< ",\"window_lns_calls\":" << r.window_lns_calls
			<< ",\"window_lns_seconds\":" << r.window_lns_seconds
			<< ",\"window_lns_gain\":" << r.window_lns_gain
			<< ",\"oracle_dispatch_pair_cache_hits\":" << r.oracle_dispatch_pair_cache_hits
			<< ",\"oracle_dispatch_pair_exact_checks\":" << r.oracle_dispatch_pair_exact_checks
			<< ",\"screened_nodes\":" << r.screened_nodes
            << ",\"path_dual_retained\":" << r.path_dual_retained
            << ",\"path_dual_cache_hits\":" << r.path_dual_cache_hits
            << ",\"path_dual_cache_evictions\":" << r.path_dual_cache_evictions
            << ",\"path_dual_screen_children\":" << r.path_dual_screen_children
            << ",\"path_dual_screen_prunes\":" << r.path_dual_screen_prunes
            << ",\"path_dual_peak_bytes\":" << r.path_dual_peak_bytes
            << ",\"path_dual_screen_seconds\":" << r.path_dual_screen_seconds
            << ",\"one_tree_calls\":" << r.one_tree_calls
            << ",\"one_tree_cache_hits\":" << r.one_tree_cache_hits
            << ",\"one_tree_iterations\":" << r.one_tree_iterations
            << ",\"one_tree_distance_queries\":" << r.one_tree_distance_queries
            << ",\"one_tree_improvements\":" << r.one_tree_improvements
            << ",\"one_tree_seconds\":" << r.one_tree_seconds
            << ",\"learned_branch_observations\":" << r.learned_branch_observations
            << ",\"learned_branch_decisions\":" << r.learned_branch_decisions
            << ",\"learned_branch_changes\":" << r.learned_branch_changes
            << ",\"cycle_certificate_interval_uses\":" << r.cycle_certificate_interval_uses
            << ",\"cycle_proposal_calls\":" << r.cycle_proposal_calls
            << ",\"cycle_proposal_accepts\":" << r.cycle_proposal_accepts
            << ",\"cycle_primal_start_candidates\":" << r.cycle_primal_start_candidates
            << ",\"cycle_primal_start_improvements\":" << r.cycle_primal_start_improvements
            << ",\"cycle_dual_screen_children\":" << r.cycle_dual_screen_children
            << ",\"cycle_dual_screen_prunes\":" << r.cycle_dual_screen_prunes
            << ",\"cycle_dual_screen_seconds\":" << r.cycle_dual_screen_seconds
            << ",\"cycle_shared_bound_queries\":" << r.cycle_shared_bound_queries
            << ",\"cycle_shared_bound_hits\":" << r.cycle_shared_bound_hits
            << ",\"cycle_shared_bound_improvements\":" << r.cycle_shared_bound_improvements
            << ",\"cycle_shared_bound_prunes\":" << r.cycle_shared_bound_prunes
            << ",\"cycle_shared_bound_seconds\":" << r.cycle_shared_bound_seconds
            << ",\"cycle_memo_queries\":" << r.cycle_memo_queries
            << ",\"cycle_memo_repeated\":" << r.cycle_memo_repeated
            << ",\"cycle_memo_hits\":" << r.cycle_memo_hits
            << ",\"cycle_certificate_cutoff_skips\":" << r.cycle_certificate_cutoff_skips
            << ",\"cycle_initial_contact_checks\":" << r.cycle_initial_contact_checks
            << ",\"cycle_initial_contact_accepts\":" << r.cycle_initial_contact_accepts
			<< ",\"sibling_bound_prunes\":" << r.sibling_bound_prunes
			<< ",\"partial_states_created\":" << r.partial_states_created
			<< ",\"children_generated\":" << r.children_generated
			<< ",\"children_queued\":" << r.children_queued
			<< ",\"pruned_nodes\":" << r.pruned_nodes
			<< ",\"pruned_states\":" << r.pruned_states
			<< ",\"bound_prunes\":" << r.bound_prunes
			<< ",\"incumbent_prunes\":" << r.incumbent_prunes
			<< ",\"insertion_positions_considered\":" << r.insertion_positions_considered
			<< ",\"insertion_positions_pruned\":" << r.insertion_positions_pruned
			<< ",\"branch_events\":" << r.branch_events
			<< ",\"total_branching\":" << r.total_branching
			<< ",\"max_observed_branching\":" << r.max_observed_branching
			<< ",\"max_sequence_depth\":" << r.max_sequence_depth
			<< ",\"sequence_depth_sum\":" << r.sequence_depth_sum
			<< ",\"sequence_depth_samples\":" << r.sequence_depth_samples
			<< ",\"incumbent_updates\":" << r.incumbent_updates
			<< ",\"best_updates\":" << r.best_updates
			<< ",\"decomposed_polygons\":" << r.decomposed_polygons
			<< ",\"convex_pieces_generated\":" << r.convex_pieces_generated
			<< ",\"convex_pieces_min\":"; json_size(r.convex_pieces_min);
		std::cout << ",\"convex_pieces_max\":" << r.convex_pieces_max
			<< ",\"polygon_vertices_total\":" << r.polygon_vertices_total;
		std::cout << ",\"cycle_point_anchor\":"; json_size(r.cycle_point_anchor);
		std::cout << ",\"polygon_vertices_min\":"; json_size(r.polygon_vertices_min);
		std::cout << ",\"region_holes\":" << r.region_holes << ",\"region_holes_filled\":" << r.region_holes_filled
			<< ",\"general_regions\":" << r.general_regions;
		std::cout << ",\"polygon_vertices_max\":" << r.polygon_vertices_max
			<< ",\"order_space_log2\":" << r.order_space_log2
			<< ",\"mean_branching_factor\":" << (r.branch_events ? static_cast<double>(r.total_branching) / r.branch_events : 0.0)
			<< ",\"mean_sequence_depth\":" << (r.sequence_depth_samples ? static_cast<double>(r.sequence_depth_sum) / r.sequence_depth_samples : 0.0)
			<< ",\"calls_per_expanded_node\":" << (r.nodes ? static_cast<double>(r.calls - r.initial_convex_refinement_calls) / r.nodes : 0.0)
			<< ",\"seconds_per_call\":" << (r.calls ? r.seconds / r.calls : 0.0)
			<< ",\"decomposition_percent\":" << (r.seconds ? 100.0 * r.decomposition_seconds / r.seconds : 0.0)
			<< ",\"search_percent\":" << (r.seconds ? 100.0 * r.search_seconds / r.seconds : 0.0)
			<< ",\"solver_seconds\":" << r.seconds
			<< ",\"bnb_seconds\":" << r.search_seconds
			<< ",\"fallback_calls\":" << r.fallback_calls
			<< ",\"oracle_unverified_fallbacks\":" << r.oracle_unverified_fallbacks
			<< ",\"fallback_geometric_path_invalid_calls\":" << r.fallback_geometric_path_invalid_calls
			<< ",\"fallback_certificate_gap_calls\":" << r.fallback_certificate_gap_calls
			<< ",\"fallback_locator_exception_calls\":" << r.fallback_locator_exception_calls
			<< ",\"fallback_nonfinite_calls\":" << r.fallback_nonfinite_calls
			<< ",\"fallback_contact_construction_calls\":" << r.fallback_contact_construction_calls
			<< ",\"fallback_membership_ordering_calls\":" << r.fallback_membership_ordering_calls
			<< ",\"fallback_local_optimality_calls\":" << r.fallback_local_optimality_calls
			<< ",\"fallback_coincident_contact_calls\":" << r.fallback_coincident_contact_calls
			<< ",\"predicate_exact_evaluations\":" << r.predicate_exact_evaluations
			<< ",\"oracle_interval_bound_calls\":" << r.oracle_interval_bound_calls
			<< ",\"oracle_float_calls\":" << r.oracle_float_calls
			<< ",\"oracle_float_fallbacks\":" << r.oracle_float_fallbacks
			<< ",\"oracle_rational_calls\":" << r.oracle_rational_calls
			<< ",\"cycle_polish_calls\":" << r.cycle_polish_calls
			<< ",\"cycle_polish_newton_iterations\":" << r.cycle_polish_newton_iterations
			<< ",\"oracle_trusted_calls\":" << r.oracle_trusted_calls
			<< ",\"oracle_exact_replay_calls\":" << r.oracle_exact_replay_calls
			<< ",\"oracle_filtered_calls\":" << r.oracle_filtered_calls
			<< ",\"oracle_touching_calls\":" << r.oracle_touching_calls
			<< ",\"rational_membership_predicates\":" << r.rational_membership_predicates
			<< ",\"exact_polygon_preparations\":" << r.exact_polygon_preparations
			<< ",\"oracle_contracted_bound_calls\":" << r.oracle_contracted_bound_calls
			<< ",\"extended_precision_calls\":" << r.extended_precision_calls
			<< ",\"oracle_time_limit_calls\":" << r.oracle_time_limit_calls
			<< ",\"repaired_geometric_path_calls\":" << r.repaired_geometric_path_calls
			<< ",\"insertion_branches\":" << r.insertion_branches << ",\"decomposition_branches\":" << r.decomposition_branches
			<< ",\"peak_queue\":" << r.peak_queue
            << ",\"sequence_storage\":\"" << sequence_storage[static_cast<size_t>(r.sequence_storage)] << "\""
            << ",\"node_index_bits\":" << r.node_index_bits
            << ",\"peak_sequence_storage_bytes\":" << r.peak_sequence_storage_bytes
            << ",\"peak_frontier_node_bytes\":" << r.peak_frontier_node_bytes
            << ",\"peak_frontier_bytes\":" << r.peak_frontier_bytes
            << ",\"frontier_strips\":" << r.frontier_strips
            << ",\"frontier_stripped_nodes\":" << r.frontier_stripped_nodes
            << ",\"frontier_trims\":" << r.frontier_trims
            << ",\"frontier_discarded_nodes\":" << r.frontier_discarded_nodes
            << ",\"frontier_discarded_bound\":" << [&]{std::ostringstream o;o.precision(17);
                if(std::isfinite(r.frontier_discarded_bound))o<<r.frontier_discarded_bound;else o<<"null";return o.str();}()
            << ",\"frontier_completions\":" << r.frontier_completions
            << ",\"frontier_completion_nodes\":" << r.frontier_completion_nodes
            << ",\"peak_completion_stack\":" << r.peak_completion_stack
            << ",\"subtree_threads\":" << r.subtree_threads << ",\"subtree_seeds\":" << r.subtree_seeds
            << ",\"subtree_donations\":" << r.subtree_donations << ",\"subtree_seconds\":" << r.subtree_seconds
            << ",\"checkpoint_writes\":" << r.checkpoint_writes << ",\"checkpoint_resumed\":" << (r.checkpoint_resumed ? "true" : "false")
            << ",\"checkpoint_prior_nodes\":" << r.checkpoint_prior_nodes << ",\"checkpoint_prior_seconds\":" << r.checkpoint_prior_seconds
            << ",\"sequence_history_record_bytes\":" << r.sequence_history_record_bytes
            << ",\"peak_sequence_records\":" << r.peak_sequence_records
            << ",\"sequence_reconstructions\":" << r.sequence_reconstructions
            << ",\"process_peak_rss_bytes\":" << process_peak_rss_bytes
			<< ",\"profile\":{\"timing_semantics\":\"preprocessing, initial_heuristic, search, and finalization are disjoint top-level phases; initial_heuristic includes heuristic_visit_check and the optional initial convex refinement; search includes oracle batch wall time, decomposition, search_visit_check, and exclusive search_maintenance; convex_oracle_seconds sums per-call elapsed time and can exceed wall time when child evaluations run concurrently; convex_oracle_wall_seconds counts each batch once; the other convex_oracle counters sum per-call work; fallback includes its long_double and extended_precision phases; visit_check is the sum across top-level phases and overlaps them\""
			<< ",\"preprocessing_seconds\":" << r.preprocessing_seconds
			<< ",\"initial_heuristic_seconds\":" << r.initial_heuristic_seconds
			<< ",\"initial_convex_refinement_seconds\":" << r.initial_convex_refinement_seconds
			<< ",\"search_seconds\":" << r.search_seconds
			<< ",\"finalization_seconds\":" << r.finalization_seconds
			<< ",\"convex_oracle_seconds\":" << r.convex_oracle_seconds
			<< ",\"convex_oracle_wall_seconds\":" << r.convex_oracle_wall_seconds
            << ",\"cycle_construction_seconds\":" << r.cycle_construction_seconds
            << ",\"cycle_certification_seconds\":" << r.cycle_certification_seconds
            << ",\"cycle_rational_recovery_seconds\":" << r.cycle_rational_recovery_seconds
            << ",\"cycle_interval_proof_seconds\":" << r.cycle_interval_proof_seconds
            << ",\"cycle_polish_seconds\":" << r.cycle_polish_seconds
			<< ",\"convex_geometric_solver_seconds\":" << r.convex_geometric_solver_seconds
			<< ",\"convex_dispatch_seconds\":" << r.convex_dispatch_seconds
			<< ",\"convex_bound_evaluation_seconds\":" << r.convex_bound_evaluation_seconds
			<< ",\"convex_proposal_preparation_seconds\":" << r.convex_proposal_preparation_seconds
			<< ",\"convex_certificate_verification_seconds\":" << r.convex_certificate_verification_seconds
			<< ",\"convex_contact_materialization_seconds\":" << r.convex_contact_materialization_seconds
			<< ",\"convex_fallback_seconds\":" << r.convex_fallback_seconds
			<< ",\"convex_fallback_long_double_seconds\":" << r.convex_fallback_long_double_seconds
			<< ",\"convex_fallback_extended_precision_seconds\":" << r.convex_fallback_extended_precision_seconds
			<< ",\"decomposition_seconds\":" << r.decomposition_seconds
			<< ",\"visit_check_seconds\":" << r.visit_check_seconds
			<< ",\"heuristic_visit_check_seconds\":" << r.heuristic_visit_check_seconds
			<< ",\"search_visit_check_seconds\":" << r.search_visit_check_seconds
			<< ",\"finalization_visit_check_seconds\":" << r.finalization_visit_check_seconds
			<< ",\"search_maintenance_seconds\":" << r.search_maintenance_seconds << "}"
			<< ",\"oracle_call_histogram\":[";
		for(size_t i=0;i<r.oracle_call_histogram.size();++i)std::cout << (i?",":"") << r.oracle_call_histogram[i];
		std::cout << "],\"oracle_seconds_histogram\":[";
		for(size_t i=0;i<r.oracle_seconds_histogram.size();++i)std::cout << (i?",":"") << r.oracle_seconds_histogram[i];
		std::cout << "],\"order\":[";
		for (size_t i = 0; i < r.order.size(); ++i) std::cout << (i ? "," : "") << r.order[i];
		std::cout << "],\"path\":[";
		for (size_t i = 0; i < r.path.size(); ++i) std::cout << (i ? "," : "") << '[' << r.path[i].x << ',' << r.path[i].y << ']';
		std::cout << ']';
        std::cout << ",\"portfolio_workers\":" << r.portfolio_workers
            << ",\"portfolio_winner\":";json_size(r.portfolio_winner);
        std::cout << ",\"portfolio_incumbent_publications\":" << r.portfolio_incumbent_publications
            << ",\"portfolio_incumbent_imports\":" << r.portfolio_incumbent_imports
            << ",\"portfolio_proof_seconds\":" << r.portfolio_proof_seconds
            << ",\"portfolio_join_seconds\":" << r.portfolio_join_seconds
            << ",\"portfolio_runs\":[";
        for(size_t i=0;i<r.portfolio_runs.size();++i) {
            const auto &run=r.portfolio_runs[i];
            if(i)std::cout << ',';
            std::cout << "{\"strategy\":";json_string(run.strategy);
            std::cout << ",\"calls\":" << run.calls << ",\"nodes\":" << run.nodes
                << ",\"incumbent_imports\":" << run.incumbent_imports << ",\"seconds\":" << run.seconds
                << ",\"lower_bound\":";json_double(run.lower_bound);
            std::cout << ",\"upper_bound\":";json_double(run.upper_bound);
            std::cout << ",\"termination\":";json_string(termination[static_cast<size_t>(run.termination)]);
            std::cout << ",\"error\":";json_string(run.error);std::cout << '}';
        }
        std::cout << ']';
		if (options.trace) {
			std::cout << ",\"trace\":[";
			for (size_t i = 0; i < r.trace.size(); ++i) {
				if (i) std::cout << ',';
				json_trace_event(r.trace[i]);
			}
			std::cout << ']';
		}
		std::cout << "}\n";
		// Diagnostic oracle phase counters on stderr; stdout stays unchanged.
		if (std::getenv("TPP_HYBRID_AGGREGATE")) {
			const auto h = tpp::convex_hybrid_aggregate();
			std::cerr << "{\"hybrid_aggregate\":1,\"calls\":" << h.total_calls << ",\"disjoint\":" << h.disjoint_calls
				<< ",\"double_disjoint\":" << h.certified_double_disjoint_calls
				<< ",\"double_intersection\":" << h.certified_double_intersection_calls
				<< ",\"interval\":" << h.interval_bound_calls << ",\"interval_contracted\":" << h.interval_contracted_calls
				<< ",\"cutoff_pruned\":" << h.cutoff_pruned_calls
				<< ",\"touching_attempts\":" << h.touching_disjoint_attempts << ",\"touching_certified\":" << h.touching_disjoint_certified
				<< ",\"filtered_attempts\":" << h.filtered_attempts << ",\"filtered_certified\":" << h.filtered_certified
				<< ",\"rational_disjoint\":" << h.rational_disjoint_fallbacks << ",\"rational_intersection\":" << h.rational_intersection_fallbacks
				<< ",\"fallback_reasons\":[";
			for (size_t i = 0; i < h.fallback_reasons.size(); ++i) std::cerr << (i ? "," : "") << h.fallback_reasons[i];
			std::cerr << "],\"dispatch_s\":" << h.dispatch_seconds << ",\"proposal_s\":" << h.proposal_preparation_seconds
				<< ",\"bound_s\":" << h.bound_evaluation_seconds << ",\"construction_s\":" << h.double_solver_seconds
				<< ",\"materialization_s\":" << h.contact_materialization_seconds << ",\"certificate_s\":" << h.certificate_seconds
				<< ",\"touching_s\":" << h.touching_disjoint_seconds << ",\"filtered_s\":" << h.filtered_seconds << ",\"rejected_replay_s\":" << h.rejected_replay_seconds
				<< ",\"rational_s\":" << h.rational_fallback_seconds << ",\"total_s\":" << h.total_seconds << "}\n";
		}
	} catch (const std::exception &e) {
		std::cerr << e.what() << '\n';
		return 1;
	}
}
