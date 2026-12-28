// Writes a proof of L <= OPT <= U for a TSPN instance and a given tour, for the
// independent verifier in packages/tspn-verifier (statement and file format:
// docs/algorithms/tspn-proof-verifier.md).
//
// It is not a second solver: it finds no tour and has no frontier. With U
// known, the nodes that must be expanded are those whose bound is below L,
// whatever the order, so a depth-first pass rebuilds the tree with the
// solver's own relaxation, oracle, decomposition and branching rule, and writes
// it as it goes. Nothing here is trusted: a wrong bound gives a rejected proof.
//
// Input: the text instance of `tspn_verify.py --write-text`, then L, U, the
// number of tour points and the tour points.
#include "tpp/convex/cycle.h"
#include "tpp/convex/float_oracle.h"
#include "tpp/nonconvex/decomposition.h"
#include "solvers/unordered_geometry.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace tpp;
using namespace tpp::unordered_detail;
using Clock = std::chrono::steady_clock;
constexpr size_t none = std::numeric_limits<size_t>::max();

struct Limit : std::runtime_error { using std::runtime_error::runtime_error; };
struct Failure : std::runtime_error { using std::runtime_error::runtime_error; };

// A dual vector (p, q) / 2^bits, as written.
struct Dual { int64_t p = 0, q = 0; };
struct ConvexSet { Polygon hull, centered; uint64_t id; };
struct Region {
	RegionShape shape;               // holes no tour needs are filled
	Polygon plain;                   // the polygon, when the shape is not general
	ConvexSet whole;
	std::vector<ConvexSet> pieces;   // empty: the region is its convex hull
};
struct Node { std::vector<size_t> region, piece; Polygon contacts; };

struct Options {
	int bits = 20;
	size_t lookahead = 3; // 1 is the solver's rule; 3 gave 11 to 38% fewer leaves on three hard instances
	double max_seconds = INFINITY;
	size_t max_bytes = none;
	bool fill_holes = true;
};

class Prover {
	std::vector<Region> regions;
	Options options;
	double lower, upper, reach = 0, scale, visit_tolerance;
	Vector2 center{};
	uint64_t next_id = 0;
	ConvexCycleWorkspace workspace;
	Clock::time_point began = Clock::now();
	std::string buffer;

	void flush() {
		if (std::fwrite(buffer.data(), 1, buffer.size(), stdout) != buffer.size()) throw std::runtime_error("write error");
		bytes += buffer.size();
		buffer.clear();
		if (bytes > options.max_bytes) throw Limit("size limit");
	}
	void put(int64_t v) { char text[24]; buffer += ' '; buffer.append(text, std::to_chars(text, text + 24, v).ptr); }
	void put(const std::vector<Dual> &u) { for (auto v : u) { put(v.p); put(v.q); } }
	void end_line() { buffer += '\n'; if (buffer.size() > (1 << 20)) flush(); }

	ConvexSet convex_set(const Polygon &points) {
		ConvexSet set{convex_hull(points), {}, next_id++};
		for (auto v : set.hull) set.centered.push_back(v - center);
		return set;
	}
	Dual rounded(Vector2 v) const {
		// Rounding toward zero never lengthens the vector.
		Dual d{int64_t(v.x * scale), int64_t(v.y * scale)};
		const __int128 one = __int128(1) << (2 * options.bits);
		while (__int128(d.p) * d.p + __int128(d.q) * d.q > one) {
			(std::abs(d.p) > std::abs(d.q) ? d.p : d.q) -= (std::abs(d.p) > std::abs(d.q) ? d.p : d.q) > 0 ? 1 : -1;
		}
		return d;
	}
	Dual direction(Vector2 a, Vector2 b, Dual otherwise) const {
		const Vector2 d = b - a;
		const double length = d.length();
		return length > 1e-14 * reach ? rounded(d / length) : otherwise;
	}
	double support(const ConvexSet &set, Dual before, Dual after) const {
		const double p = double(before.p - after.p), q = double(before.q - after.q);
		double value = INFINITY;
		for (auto v : set.centered) value = std::min(value, p * v.x + q * v.y);
		return value / scale;
	}
	const ConvexSet &set_of(const Node &n, size_t i) const {
		const auto &r = regions[n.region[i]];
		return n.piece[i] == none ? r.whole : r.pieces[n.piece[i]];
	}
	// Above every rounding error of the bounds computed here, so that the
	// verifier's exact value reaches L whenever ours does.
	double margin(size_t k) const { return 0x1p-46 * reach * double(k + 4); }

	Contact region_distance(const PreparedContactPath &prepared, const Polygon &path, const Region &r, size_t j) {
		return r.shape.general() ? region_contact(path, r.shape, 0) : contact(prepared, prepared_regions[j], 0);
	}
	std::vector<PreparedContactPolygon> prepared_regions;

	struct Relaxation { Polygon contacts; std::vector<Dual> u; };
	Relaxation solve(const Node &node, double gap) {
		const size_t k = node.region.size();
		std::vector<Polygon> sets;
		std::vector<uint64_t> ids;
		for (size_t i = 0; i < k; ++i) { sets.push_back(set_of(node, i).hull); ids.push_back(set_of(node, i).id); }
		ConvexCycleFloatOptions request;
		request.cutoff = lower + margin(k) + 4 * reach * double(k) / scale;
		request.max_gap = gap;
		request.initial_contacts = node.contacts.empty() ? nullptr : &node.contacts;
		request.workspace = &workspace;
		request.region_ids = &ids;
		request.retain_dual = true;
		auto solved = tpp_convex_solve_cycle_float_certified(sets, request);
		++calls;
		Relaxation out;
		if (solved.contacts.size() != k) {
			++fallbacks;
			ConvexCycleDoubleOptions exact;
			exact.initial_contacts = node.contacts;
			exact.interval_certificate = true;
			auto r = tpp_convex_solve_cycle_double(sets, exact);
			if (r.contacts.size() != k) throw Failure("the oracle returned no cycle: " + r.diagnostic);
			solved.contacts = r.contacts;
		}
		out.contacts = std::move(solved.contacts);
		if (solved.dual.size() == k) for (auto v : solved.dual) out.u.push_back(rounded(v));
		else for (size_t i = 0; i < k; ++i) out.u.push_back(direction(out.contacts[i], out.contacts[(i + 1) % k], {}));
		return out;
	}

	struct Insertion { std::vector<std::pair<Dual, Dual>> duals; Polygon contacts; std::vector<bool> closed; size_t open = 0; double weakest = INFINITY; };
	Insertion insertion(const Node &node, const Relaxation &x, const std::vector<double> &terms, double total, size_t r) {
		const size_t k = node.region.size(), gaps = k == 2 ? 1 : k;
		const auto &set = regions[r].whole;
		Insertion out;
		for (size_t i = 0; i < gaps; ++i) {
			const size_t j = (i + 1) % k;
			const auto p = x.contacts[i], q = x.contacts[j];
			const auto v = best_contact_convex(p, q, set.hull, set.hull.front());
			const double rest = total - terms[i] - terms[j];
			auto value = [&](Dual a, Dual b) {
				return rest + support(set_of(node, i), x.u[(i + k - 1) % k], a) + support(set, a, b) + support(set_of(node, j), b, x.u[j]);
			};
			std::pair<Dual, Dual> best{direction(p, v, x.u[i]), direction(v, q, x.u[i])};
			double bound = value(best.first, best.second);
			const bool closed = bound >= lower + margin(k + 1);
			out.duals.push_back(best);
			out.contacts.push_back(v);
			out.closed.push_back(closed);
			out.open += !closed;
			if (!closed) out.weakest = std::min(out.weakest, bound);
		}
		return out;
	}

	void prove(const Node &node) {
		if (std::chrono::duration<double>(Clock::now() - began).count() > options.max_seconds) throw Limit("time limit");
		++nodes;
		const size_t k = node.region.size();
		max_depth = std::max(max_depth, k);
		double gap = std::max((upper - lower) / 4, 1e-9 * upper), tolerance = visit_tolerance;
		for (int attempt = 0;; ++attempt, gap = 1e-11 * upper, tolerance = 0) {
			const auto x = solve(node, gap);
			std::vector<double> terms;
			double total = 0;
			for (size_t i = 0; i < k; ++i) { terms.push_back(support(set_of(node, i), x.u[(i + k - 1) % k], x.u[i])); total += terms.back(); }
			if (total >= lower + margin(k)) {
				buffer += 'L'; put(x.u); end_line();
				++leaves;
				return;
			}
			// The regions that the relaxed tour misses, farthest first.
			Polygon path = x.contacts;
			path.push_back(path.front());
			const PreparedContactPath prepared(path);
			std::vector<size_t> position(regions.size(), none);
			for (size_t i = 0; i < k; ++i) position[node.region[i]] = i;
			std::vector<std::pair<double, size_t>> missed;
			for (size_t r = 0; r < regions.size(); ++r) {
				if (position[r] != none && (node.piece[position[r]] != none || regions[r].pieces.empty())) continue;
				const double distance = region_distance(prepared, path, regions[r], r).distance;
				if (distance > tolerance) missed.push_back({distance, r});
			}
			if (missed.empty()) {
				if (attempt == 0) continue;
				throw Failure("a tour of length " + std::to_string(path_length(path)) + " with dual value " + std::to_string(total)
					+ " visits every region and L is not proved: L is wrong or too close to the optimum for --bits");
			}
			const size_t kept = std::min(options.lookahead, missed.size());
			std::partial_sort(missed.begin(), missed.begin() + kept, missed.end(), [](auto a, auto b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
			size_t r = missed.front().second;
			if (position[r] == none) {
				auto best = insertion(node, x, terms, total, r);
				for (size_t c = 1; c < kept && best.open; ++c) {
					const size_t other = missed[c].second;
					if (position[other] != none) continue;
					auto candidate = insertion(node, x, terms, total, other);
					if (candidate.open < best.open || (candidate.open == best.open && candidate.weakest > best.weakest)) { best = std::move(candidate); r = other; }
				}
				buffer += 'I'; put(int64_t(r));
				if (best.open < best.closed.size()) put(x.u);
				end_line();
				for (size_t i = 0; i < best.closed.size(); ++i) {
					if (best.closed[i]) {
						buffer += 'a'; put({best.duals[i].first, best.duals[i].second}); end_line();
						++leaves;
						continue;
					}
					Node child{node.region, node.piece, x.contacts};
					child.region.insert(child.region.begin() + i + 1, r);
					child.piece.insert(child.piece.begin() + i + 1, none);
					child.contacts.insert(child.contacts.begin() + i + 1, best.contacts[i]);
					prove(child);
				}
				return;
			}
			const size_t i = position[r];
			std::vector<bool> closed;
			for (const auto &piece : regions[r].pieces)
				closed.push_back(total - terms[i] + support(piece, x.u[(i + k - 1) % k], x.u[i]) >= lower + margin(k));
			buffer += 'P'; put(int64_t(i));
			if (std::find(closed.begin(), closed.end(), true) != closed.end()) put(x.u);
			end_line();
			for (size_t c = 0; c < closed.size(); ++c) {
				if (closed[c]) { buffer += '='; end_line(); ++leaves; continue; }
				Node child{node.region, node.piece, x.contacts};
				child.piece[i] = c;
				const auto &hull = regions[r].pieces[c].hull;
				child.contacts[i] = best_contact_convex(x.contacts[(i + k - 1) % k], x.contacts[(i + 1) % k], hull, hull.front());
				prove(child);
			}
			return;
		}
	}

	// A piece as indices of component vertices, including those in the interior
	// of its edges, so that the edges of neighboring pieces cancel exactly.
	static std::vector<size_t> indices(const Polygon &piece, const Polygon &vertices) {
		std::vector<size_t> out;
		for (size_t i = 0; i < piece.size(); ++i) {
			const auto a = piece[i], b = piece[(i + 1) % piece.size()];
			std::vector<std::pair<double, size_t>> on;
			for (size_t v = 0; v < vertices.size(); ++v) {
				const auto p = vertices[v];
				if (p == a) on.push_back({-1, v});
				else if (p != b && std::min(a.x, b.x) <= p.x && p.x <= std::max(a.x, b.x) && std::min(a.y, b.y) <= p.y
					&& p.y <= std::max(a.y, b.y) && turn_sign(a, b, p) == 0) on.push_back({(p - a).dot(b - a), v});
			}
			std::sort(on.begin(), on.end());
			if (on.empty() || on.front().first != -1) throw Failure("a piece vertex is not an input vertex");
			for (auto [t, v] : on) out.push_back(v);
		}
		return out;
	}

	std::vector<size_t> root() const {
		// The solver's separated root: two far regions and the one farthest from both.
		const size_t n = regions.size();
		if (n <= 3) { std::vector<size_t> all(n); for (size_t i = 0; i < n; ++i) all[i] = i; return all; }
		auto distance = [&](size_t a, size_t b) { return convex_distance(regions[a].whole.hull, regions[b].whole.hull); };
		std::vector<std::vector<double>> d(n, std::vector<double>(n));
		size_t a = 0, b = 1, c = none;
		for (size_t i = 0; i < n; ++i) for (size_t j = 0; j < i; ++j) {
			d[i][j] = d[j][i] = distance(i, j);
			if (d[i][j] >= d[a][b]) { a = i; b = j; }
		}
		for (size_t i = 0; i < n; ++i) if (i != a && i != b && (c == none || d[a][i] + d[b][i] > d[a][c] + d[b][c])) c = i;
		return {a, c, b};
	}

public:
	size_t nodes = 0, leaves = 0, calls = 0, fallbacks = 0, max_depth = 0, bytes = 0;

	Prover(const Options &options, double lower, double upper) : options(options), lower(lower), upper(upper), scale(std::ldexp(1.0, options.bits)) {}

	void run(const std::vector<std::vector<std::vector<Polygon>>> &input, const Polygon &tour) {
		const size_t n = input.size();
		Vector2 low{INFINITY, INFINITY}, high{-INFINITY, -INFINITY};
		struct Box { Vector2 low{INFINITY, INFINITY}, high{-INFINITY, -INFINITY}; };
		auto grow = [](Vector2 &lo, Vector2 &hi, Vector2 v) { lo = {std::min(lo.x, v.x), std::min(lo.y, v.y)}; hi = {std::max(hi.x, v.x), std::max(hi.y, v.y)}; };
		std::vector<Box> boxes(n);
		for (size_t r = 0; r < n; ++r) for (const auto &component : input[r]) for (auto v : component.at(0)) {
			grow(low, high, v);
			grow(boxes[r].low, boxes[r].high, v);
		}
		center = (low + high) * 0.5;
		reach = (high - low).length();
		visit_tolerance = 1e-9 * reach;

		buffer = "tspn-proof 1\n";
		auto number = [&](double v) { char text[40]; buffer += ' '; buffer.append(text, std::to_chars(text, text + 40, v).ptr); };
		buffer += "claim"; number(lower); number(upper); end_line();
		buffer += "tour"; put(int64_t(tour.size())); end_line();
		for (auto v : tour) { number(v.x); number(v.y); end_line(); }
		for (size_t r = 0; r < n; ++r) {
			Region region;
			std::vector<ConvexSet> pieces;
			Polygon points;
			for (size_t c = 0; c < input[r].size(); ++c) {
				const auto &rings = input[r][c];
				const auto &outer = rings[0];
				points.insert(points.end(), outer.begin(), outer.end());
				std::vector<Polygon> holes;
				if (outer.size() < 3) pieces.push_back(convex_set(outer));
				else {
					// A hole is filled when some other region misses its interior
					// (docs/algorithms/tspn.md, "Removing holes no tour needs").
					Polygon vertices = outer;
					std::vector<size_t> filled;
					for (size_t h = 1; h < rings.size(); ++h) {
						vertices.insert(vertices.end(), rings[h].begin(), rings[h].end());
						Box hole;
						for (auto v : rings[h]) grow(hole.low, hole.high, v);
						bool needed = true;
						if (options.fill_holes) for (size_t j = 0; j < n && needed; ++j) if (j != r)
							needed = boxes[j].low.x < hole.high.x && boxes[j].high.x > hole.low.x && boxes[j].low.y < hole.high.y && boxes[j].high.y > hole.low.y;
						if (needed) holes.push_back(rings[h]); else filled.push_back(h - 1);
					}
					const auto parts = holes.empty() ? decompose_polygon(outer) : decompose_polygon_with_holes(outer, holes);
					buffer += "cover"; put(int64_t(r)); put(int64_t(c)); put(int64_t(parts.size()));
					for (auto h : filled) put(int64_t(h));
					end_line();
					for (const auto &part : parts) {
						const auto list = indices(part, vertices);
						buffer += std::to_string(list[0]);
						for (size_t i = 1; i < list.size(); ++i) put(int64_t(list[i]));
						end_line();
						pieces.push_back(convex_set(part));
					}
				}
				auto counterclockwise = [](Polygon p) {
					double area = 0;
					for (size_t i = 0; i < p.size(); ++i) area += (p[i] - p[0]).cross(p[(i + 1) % p.size()] - p[0]);
					if (area < 0) std::reverse(p.begin(), p.end());
					return p;
				};
				region.shape.components.push_back(outer.size() < 3 ? outer : counterclockwise(outer));
				for (auto &hole : holes) hole = counterclockwise(hole);
				region.shape.holes.push_back(holes);
			}
			region.whole = convex_set(points);
			if (region.shape.components.size() == 1 && region.shape.holes[0].empty()) { region.plain = region.shape.components[0]; region.shape = {}; }
			if (pieces.size() > 1) region.pieces = std::move(pieces);
			prepared_regions.emplace_back(region.plain.empty() ? points : region.plain);
			regions.push_back(std::move(region));
		}
		buffer += "bits"; put(int64_t(options.bits)); end_line();
		Node start;
		start.region = root();
		start.piece.assign(start.region.size(), none);
		buffer += "root";
		for (auto r : start.region) put(int64_t(r));
		end_line();
		if (n >= 2) {
			if (lower <= 0) { buffer += 'L'; put(std::vector<Dual>(start.region.size())); end_line(); ++nodes; ++leaves; }
			else prove(start);
		}
		buffer += "end\n";
		flush();
	}
};

template<class T> T read() { T value; if (!(std::cin >> value)) throw std::invalid_argument("Unexpected end of input."); return value; }
Polygon read_ring() {
	Polygon ring(read<size_t>());
	for (auto &v : ring) { v.x = read<double>(); v.y = read<double>(); }
	return ring;
}
}

int main(int argc, char **argv) {
	try {
		Options options;
		for (int i = 1; i < argc; ++i) {
			const std::string flag = argv[i];
			if (flag == "--no-hole-removal") { options.fill_holes = false; continue; }
			if (i + 1 >= argc) throw std::invalid_argument("usage: tpp-tspn-proof [--bits B] [--lookahead K] [--max-seconds S] [--max-mib M] [--no-hole-removal] < input > proof");
			const double value = std::stod(argv[++i]);
			if (flag == "--bits" && value >= 4 && value <= 50) options.bits = int(value);
			else if (flag == "--lookahead" && value >= 1) options.lookahead = size_t(value);
			else if (flag == "--max-seconds") options.max_seconds = value;
			else if (flag == "--max-mib") options.max_bytes = size_t(value * (1 << 20));
			else throw std::invalid_argument("Unknown option or bad value: " + flag);
		}
		std::ios::sync_with_stdio(false);
		if (read<std::string>() != "tspn-regions") throw std::invalid_argument("Expected tspn-regions.");
		std::vector<std::vector<std::vector<Polygon>>> regions(read<size_t>());
		for (auto &region : regions) {
			region.resize(read<size_t>());
			for (auto &component : region) {
				component.resize(read<size_t>());
				for (auto &ring : component) ring = read_ring();
			}
		}
		const double lower = read<double>(), upper = read<double>();
		const auto tour = read_ring();
		Prover prover(options, lower, upper);
		const auto began = Clock::now();
		int status = 0;
		std::string outcome = "complete";
		try { prover.run(regions, tour); }
		catch (const Limit &e) { status = 3; outcome = e.what(); }
		catch (const Failure &e) { status = 2; outcome = e.what(); }
		std::cerr << "{\"outcome\":\"" << outcome << "\",\"nodes\":" << prover.nodes << ",\"leaves\":" << prover.leaves
			<< ",\"calls\":" << prover.calls << ",\"fallbacks\":" << prover.fallbacks << ",\"max_depth\":" << prover.max_depth
			<< ",\"bytes\":" << prover.bytes << ",\"seconds\":" << std::chrono::duration<double>(Clock::now() - began).count() << "}\n";
		return status;
	} catch (const std::exception &e) {
		std::cerr << e.what() << '\n';
		return 1;
	}
}
