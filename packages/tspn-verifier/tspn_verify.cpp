// The checks of tspn_verify.py, compiled, for proofs with many millions of
// leaves. Read that program first: this one follows it function by function,
// with the same names, messages and order. The statement proved is in
// docs/algorithms/tspn-proof-verifier.md.
//
// It needs a 64-bit long and __int128 (GCC or Clang).
//
//   c++ -O2 -std=c++17 tspn_verify.cpp -o tspn_verify -lgmpxx -lgmp
//   python3 tspn_verify.py instance.json --write-text instance.txt
//   gzip -dc instance.proof.gz | ./tspn_verify instance.txt [--max-ratio 1.001]
//
// Geometry uses GMP integers. The supports of the tree use 128-bit integers
// when a bound computed first shows that they cannot overflow, else GMP too.
#include <gmpxx.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Rejected : std::runtime_error { using std::runtime_error::runtime_error; };
static void require(bool condition, const std::string &message) { if (!condition) throw Rejected(message); }

using Integer = mpz_class;
using Rational = mpq_class;
struct Real { double x, y; };
template<class T> struct Vec {
	T x, y;
	bool operator==(const Vec &o) const { return x == o.x && y == o.y; }
	bool operator<(const Vec &o) const { return x < o.x || (x == o.x && y < o.y); }
};
using Point = Vec<Integer>;
using Ring = std::vector<Point>;
using Component = std::vector<Ring>;
using Region = std::vector<Component>;

// --- Input --------------------------------------------------------------------

static double to_double(const std::string &word) {
	char *end = nullptr;
	const double value = std::strtod(word.c_str(), &end);
	require(!word.empty() && *end == 0 && std::isfinite(value), "not a number: " + word);
	return value;
}
static long to_long(const std::string &word) {
	long value = 0;
	const auto [end, error] = std::from_chars(word.data(), word.data() + word.size(), value);
	require(error == std::errc() && end == word.data() + word.size(), "not an integer: " + word);
	return value;
}
static Rational exact(double v) { return Rational(v); } // GMP converts a double exactly

struct RawInstance { std::vector<std::vector<std::vector<std::vector<Real>>>> regions; };
static RawInstance read_instance(const char *path) {
	std::ifstream file(path);
	std::string word;
	auto next = [&] { require(bool(file >> word), "the instance is truncated"); return word; };
	auto count = [&] { const long n = to_long(next()); require(n >= 0, "negative count"); return size_t(n); };
	require(next() == "tspn-regions", "unknown instance format");
	RawInstance out;
	for (size_t r = count(); r-- > 0;) {
		auto &region = out.regions.emplace_back();
		for (size_t c = count(); c-- > 0;) {
			auto &component = region.emplace_back();
			for (size_t h = count(); h-- > 0;) {
				auto &ring = component.emplace_back();
				for (size_t v = count(); v-- > 0;) { const double x = to_double(next()); ring.push_back({x, to_double(next())}); }
				if (ring.size() > 1 && ring[0].x == ring.back().x && ring[0].y == ring.back().y) ring.pop_back();
			}
		}
	}
	return out;
}

// --- Exact plane geometry -------------------------------------------------------

static int turn(const Point &a, const Point &b, const Point &c) {
	return sgn(Integer((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)));
}
static bool on_segment(const Point &p, const Point &a, const Point &b) {
	return turn(a, b, p) == 0 && std::min(a.x, b.x) <= p.x && p.x <= std::max(a.x, b.x)
		&& std::min(a.y, b.y) <= p.y && p.y <= std::max(a.y, b.y);
}
static bool segments_meet(const Point &a, const Point &b, const Point &c, const Point &d) {
	if (std::max(a.x, b.x) < std::min(c.x, d.x) || std::max(c.x, d.x) < std::min(a.x, b.x)
		|| std::max(a.y, b.y) < std::min(c.y, d.y) || std::max(c.y, d.y) < std::min(a.y, b.y)) return false;
	return (turn(a, b, c) * turn(a, b, d) < 0 && turn(c, d, a) * turn(c, d, b) < 0)
		|| on_segment(a, c, d) || on_segment(b, c, d) || on_segment(c, a, b) || on_segment(d, a, b);
}
static const Point &after(const Ring &ring, size_t i) { return ring[(i + 1) % ring.size()]; }
static bool overlap(const Point &a, const Point &b, const Point &c, const Point &d) {
	return turn(a, b, c) == 0 && turn(a, b, d) == 0 && std::max(std::min(a, b), std::min(c, d)) < std::min(std::max(a, b), std::max(c, d));
}
static bool inside(const Point &p, const Ring &ring) {
	long winding = 0;
	for (size_t i = 0; i < ring.size(); ++i) {
		const Point &a = ring[i], &b = after(ring, i);
		if (a.y <= p.y && p.y < b.y) winding += turn(a, b, p) > 0;
		else if (b.y <= p.y && p.y < a.y) winding -= turn(a, b, p) < 0;
	}
	return winding != 0;
}
static Integer doubled_area(const Ring &ring) {
	Integer sum = 0;
	for (size_t i = 0; i < ring.size(); ++i) sum += ring[i].x * after(ring, i).y - ring[i].y * after(ring, i).x;
	return sum;
}
static bool distinct(const Ring &ring) { return std::set<Point>(ring.begin(), ring.end()).size() == ring.size(); }

// Whether the component is simple; an invalid one is rejected.
static bool check_component(const Component &rings, const std::string &name) {
	require(!rings.empty(), name + ": no rings");
	const Ring &outer = rings[0];
	if (outer.size() < 3) {
		require(rings.size() == 1 && !outer.empty() && distinct(outer), name + ": bad point or segment");
		return true;
	}
	struct Edge { size_t ring; const Point *a, *b; const Integer *left, *right; };
	std::vector<Edge> boundary, active;
	bool simple = true;
	for (size_t r = 0; r < rings.size(); ++r) {
		simple = simple && rings[r].size() >= 3 && distinct(rings[r]);
		for (size_t i = 0; i < rings[r].size(); ++i) {
			const Point *a = &rings[r][i], *b = &after(rings[r], i);
			boundary.push_back({r, a, b, a->x < b->x ? &a->x : &b->x, a->x < b->x ? &b->x : &a->x});
		}
	}
	std::sort(boundary.begin(), boundary.end(), [](const Edge &e, const Edge &f) { return *e.left < *f.left; });
	for (const auto &e : boundary) {
		require(!(*e.a == *e.b), name + ": repeated vertex");
		active.erase(std::remove_if(active.begin(), active.end(), [&](const Edge &f) { return *f.right < *e.left; }), active.end());
		for (const auto &f : active) {
			require(!overlap(*e.a, *e.b, *f.a, *f.b), name + ": overlapping edges");
			const bool consecutive = e.ring == f.ring && (*e.a == *f.b || *e.b == *f.a);
			simple = simple && (consecutive || !segments_meet(*e.a, *e.b, *f.a, *f.b));
		}
		active.push_back(e);
	}
	require(simple || rings.size() == 1, name + ": its rings are not simple and disjoint");
	for (size_t h = 1; h < rings.size(); ++h) {
		require(inside(rings[h][0], outer), name + ": a hole is outside");
		for (size_t o = 1; o < rings.size(); ++o) require(o == h || !inside(rings[h][0], rings[o]), name + ": nested holes");
	}
	return simple;
}
static bool tour_meets(const Ring &tour, const Component &component) {
	const Ring &outer = component[0];
	for (size_t i = 0; i < tour.size(); ++i) {
		const Point &a = tour[i], &b = after(tour, i);
		if (outer.size() == 1) { if (on_segment(outer[0], a, b)) return true; continue; }
		for (const auto &ring : component) for (size_t j = 0; j < ring.size(); ++j) if (segments_meet(a, b, ring[j], after(ring, j))) return true;
	}
	if (outer.size() < 3 || !inside(tour[0], outer)) return false;
	for (size_t h = 1; h < component.size(); ++h) if (inside(tour[0], component[h])) return false;
	return true;
}
static Ring hull(Ring points) {
	std::sort(points.begin(), points.end());
	points.erase(std::unique(points.begin(), points.end()), points.end());
	if (points.size() < 3) return points;
	Ring out;
	for (int side = 0; side < 2; ++side) {
		Ring chain;
		for (const auto &p : points) {
			while (chain.size() > 1 && turn(chain[chain.size() - 2], chain.back(), p) <= 0) chain.pop_back();
			chain.push_back(p);
		}
		out.insert(out.end(), chain.begin(), chain.end() - 1);
		std::reverse(points.begin(), points.end());
	}
	return out;
}

// --- The proof ------------------------------------------------------------------

struct Lines {
	std::string line;
	std::vector<std::string> words; // reused for every line
	size_t count = 0;
	std::vector<char> buffer = std::vector<char>(1 << 16);
	size_t at = 0, filled = 0;
	// One line of the standard input (std::getline is several times slower).
	bool get_line() {
		line.clear();
		for (bool any = false;; any = true) {
			if (at == filled) {
				at = 0;
				filled = std::fread(buffer.data(), 1, buffer.size(), stdin);
				if (filled == 0) return any;
			}
			const char *begin = buffer.data() + at, *stop = buffer.data() + filled, *found = std::find(begin, stop, '\n');
			line.append(begin, found);
			at = size_t(found - buffer.data()) + (found != stop);
			if (found != stop) return true;
		}
	}
	bool next() {
		count = 0;
		if (!get_line()) return false;
		for (size_t i = 0; i < line.size();) {
			while (i < line.size() && std::isspace((unsigned char)line[i])) ++i;
			size_t j = i;
			while (j < line.size() && !std::isspace((unsigned char)line[j])) ++j;
			if (j > i) {
				if (count == words.size()) words.emplace_back();
				words[count++].assign(line, i, j - i);
			}
			i = j;
		}
		return true;
	}
	void read(size_t expected = 0) {
		require(next() && count, "the proof is truncated");
		require(!expected || count == expected, "malformed line: " + line.substr(0, 80));
	}
};

struct Dual { long p, q; };
struct Statistics { size_t nodes = 0, leaves = 0; Integer smallest; };

static Integer to_integer(const Integer &v) { return v; }
static Integer to_integer(__int128 v) {
	const bool negative = v < 0;
	const unsigned __int128 u = negative ? -(unsigned __int128)v : (unsigned __int128)v;
	Integer out = (unsigned long)(u >> 64);
	out <<= 64;
	out += (unsigned long)u;
	return negative ? Integer(-out) : out;
}
static void convert(const Integer &v, Integer &out) { out = v; }
static void convert(const Integer &v, __int128 &out) {
	const Integer magnitude = abs(v), high = magnitude >> 64, low = magnitude - (high << 64);
	out = (__int128)(((unsigned __int128)high.get_ui() << 64) | low.get_ui());
	if (v < 0) out = -out;
}

// The tree. Int is __int128 or Integer.
template<class Int> struct Tree {
	using Set = std::vector<Vec<Int>>;
	Lines &lines;
	std::vector<Set> whole;
	std::map<size_t, std::vector<Set>> pieces;
	__int128 disk;
	Int goal; // a leaf value, an integer, must be at least this integer
	Statistics &statistics;
	Int smallest{};

	static Set convert_set(const Ring &ring) {
		Set out(ring.size());
		for (size_t i = 0; i < ring.size(); ++i) { convert(ring[i].x, out[i].x); convert(ring[i].y, out[i].y); }
		return out;
	}
	static Int support(const Set &points, Dual before, Dual after) {
		const Int p = Int(before.p - after.p), q = Int(before.q - after.q);
		Int best = p * points[0].x + q * points[0].y;
		for (size_t i = 1; i < points.size(); ++i) {
			const Int value = p * points[i].x + q * points[i].y;
			if (value < best) best = value;
		}
		return best;
	}
	std::vector<Dual> vectors(size_t from) const {
		require((lines.count - from) % 2 == 0, "odd number of dual coordinates");
		std::vector<Dual> u;
		for (size_t i = from; i < lines.count; i += 2) {
			u.push_back({to_long(lines.words[i]), to_long(lines.words[i + 1])});
			// The first test keeps the squares of the second within 128 bits.
			require(std::max(std::labs(u.back().p / 2), std::labs(u.back().q / 2)) <= (1L << 60) && (__int128)u.back().p * u.back().p + (__int128)u.back().q * u.back().q <= disk, "a dual vector has norm above one");
		}
		return u;
	}
	void leaf(const Int &value) {
		if (statistics.leaves++ == 0 || value < smallest) {
			smallest = value;
			require(value >= goal, "the dual value of a leaf is below L");
		}
	}
	// The line of this node is the current one; its descendants' lines follow.
	void node(const std::vector<size_t> &labels, const std::vector<bool> &split, const std::vector<const Set *> &sets) {
		++statistics.nodes;
		const size_t k = labels.size();
		const std::string kind = lines.words[0];
		require(kind == "L" || kind == "I" || kind == "P", "unknown node type " + kind.substr(0, 20));
		require(kind == "L" || lines.count >= 2, "malformed node");
		const size_t argument = kind == "L" ? 0 : size_t(to_long(lines.words[1]));
		const auto u = vectors(kind == "L" ? 1 : 2);
		require(u.size() == k || (u.empty() && kind != "L"), "wrong number of dual vectors");
		std::vector<Int> terms;
		Int total = 0;
		if (!u.empty()) for (size_t i = 0; i < k; ++i) { terms.push_back(support(*sets[i], u[(i + k - 1) % k], u[i])); total += terms[i]; }
		if (kind == "L") leaf(total);
		else if (kind == "I") {
			const size_t r = argument;
			require(r < whole.size() && std::find(labels.begin(), labels.end(), r) == labels.end(), "inserted region is already present");
			for (size_t i = 0; i < (k == 2 ? 1 : k); ++i) {
				lines.read();
				if (lines.words[0] == "a") {
					require(lines.count == 5 && !u.empty(), "malformed short leaf");
					const auto ab = vectors(1);
					const size_t j = (i + 1) % k;
					leaf(total - terms[i] - terms[j] + support(*sets[i], u[(i + k - 1) % k], ab[0])
						+ support(whole[r], ab[0], ab[1]) + support(*sets[j], ab[1], u[j]));
				} else {
					auto child_labels = labels;
					auto child_split = split;
					auto child_sets = sets;
					child_labels.insert(child_labels.begin() + i + 1, r);
					child_split.insert(child_split.begin() + i + 1, false);
					child_sets.insert(child_sets.begin() + i + 1, &whole[r]);
					node(child_labels, child_split, child_sets);
				}
			}
		} else {
			const size_t i = argument;
			require(i < k && !split[i], "only a whole region is replaced by pieces");
			require(pieces.count(labels[i]), "the pieces of a region are missing");
			for (const auto &piece : pieces.at(labels[i])) {
				lines.read();
				if (lines.words[0] == "=") {
					require(lines.count == 1 && !u.empty(), "malformed short leaf");
					leaf(total - terms[i] + support(piece, u[(i + k - 1) % k], u[i]));
				} else {
					auto child_split = split;
					auto child_sets = sets;
					child_split[i] = true;
					child_sets[i] = &piece;
					node(labels, child_split, child_sets);
				}
			}
		}
	}
	void run(const std::vector<size_t> &root) {
		std::vector<const Set *> sets;
		for (size_t r : root) sets.push_back(&whole[r]);
		node(root, std::vector<bool>(root.size(), false), sets);
		statistics.smallest = to_integer(smallest);
	}
};

struct Verifier {
	Lines lines;
	double lower = 0, upper = 0;
	size_t places = 0;
	std::vector<Region> regions;
	Ring tour;
	std::vector<Ring> whole;
	std::map<size_t, std::vector<Ring>> pieces;
	Statistics statistics;
	Integer unit;
	std::vector<size_t> not_simple;

	Point scaled(Real v) const {
		Rational x = exact(v.x) * Rational(Integer(1) << places), y = exact(v.y) * Rational(Integer(1) << places);
		return {x.get_num(), y.get_num()};
	}
	void check(const RawInstance &instance) {
		lines.read(2);
		require(lines.words[0] == "tspn-proof" && lines.words[1] == "1", "unknown proof format");
		lines.read(3);
		require(lines.words[0] == "claim", "expected claim");
		lower = to_double(lines.words[1]);
		upper = to_double(lines.words[2]);
		lines.read(2);
		const long count = to_long(lines.words[1]);
		require(lines.words[0] == "tour" && count > 0, "expected tour");
		std::vector<Real> points;
		for (long i = 0; i < count; ++i) { lines.read(2); points.push_back({to_double(lines.words[0]), to_double(lines.words[1])}); }
		auto include = [&](Real v) { for (double c : {v.x, v.y}) places = std::max(places, mpz_sizeinbase(exact(c).get_den_mpz_t(), 2) - 1); };
		for (const auto &region : instance.regions) for (const auto &component : region) for (const auto &ring : component) for (Real v : ring) include(v);
		for (Real v : points) include(v);
		for (const auto &region : instance.regions) {
			auto &out = regions.emplace_back();
			for (const auto &component : region) {
				auto &rings = out.emplace_back();
				for (const auto &ring : component) { auto &r = rings.emplace_back(); for (Real v : ring) r.push_back(scaled(v)); }
			}
		}
		for (Real v : points) tour.push_back(scaled(v));
		require(!regions.empty(), "no regions");
		for (size_t r = 0; r < regions.size(); ++r) {
			require(!regions[r].empty(), "region " + std::to_string(r) + " is empty");
			for (size_t c = 0; c < regions[r].size(); ++c) if (!check_component(regions[r][c], name(r, c))) not_simple.push_back(r);
		}
		check_tour();
		check_tree();
		require(!lines.next(), "text after the end of the proof");
	}
	static std::string name(size_t r, size_t c) { return "region " + std::to_string(r) + ", component " + std::to_string(c); }
	void check_tour() {
		for (size_t r = 0; r < regions.size(); ++r)
			require(std::any_of(regions[r].begin(), regions[r].end(), [&](const Component &c) { return tour_meets(tour, c); }), "the tour misses region " + std::to_string(r));
		Integer length = 0;
		for (size_t i = 0; i < tour.size(); ++i) {
			const Point &a = tour[i], &b = after(tour, i);
			const Integer square = ((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y)) << 128, root = sqrt(square);
			length += root;
			if (root * root < square) length += 1;
		}
		require(Rational(length) <= exact(upper) * Rational(Integer(1) << (places + 64)), "the tour is longer than U");
	}
	std::vector<Ring> check_cover(const Component &component, const std::set<long> &filled, const std::vector<std::vector<long>> &indices, const std::string &name) {
		require(component[0].size() >= 3, name + ": needs no cover");
		std::map<std::pair<Point, Point>, long> chain;
		auto add = [&](const Ring &ring, long sign) {
			for (size_t i = 0; i < ring.size(); ++i) {
				const Point &a = ring[i], &b = after(ring, i);
				if (a < b) chain[{a, b}] += sign;
				else if (b < a) chain[{b, a}] -= sign;
			}
		};
		Ring points;
		for (size_t i = 0; i < component.size(); ++i) {
			if (i == 0 || !filled.count(long(i) - 1)) add(component[i], (doubled_area(component[i]) > 0) == (i == 0) ? -1 : 1);
			points.insert(points.end(), component[i].begin(), component[i].end());
		}
		std::vector<Ring> out;
		for (const auto &piece : indices) {
			Ring ring;
			for (long i : piece) { require(i >= 0 && size_t(i) < points.size(), name + ": bad piece"); ring.push_back(points[size_t(i)]); }
			add(ring, 1);
			out.push_back(hull(ring));
		}
		for (const auto &edge : chain) require(edge.second == 0, name + ": the pieces do not cover it");
		return out;
	}
	template<class Int> void run(const std::vector<size_t> &root, long bits, const Integer &goal) {
		Tree<Int> tree{lines, {}, {}, __int128(1) << (2 * bits), Int(0), statistics};
		convert(goal, tree.goal);
		for (const auto &set : whole) tree.whole.push_back(Tree<Int>::convert_set(set));
		for (const auto &[r, list] : pieces) for (const auto &set : list) tree.pieces[r].push_back(Tree<Int>::convert_set(set));
		tree.run(root);
	}
	void check_tree() {
		for (const auto &region : regions) {
			Ring points;
			for (const auto &component : region) points.insert(points.end(), component[0].begin(), component[0].end());
			whole.push_back(hull(points));
		}
		std::map<std::pair<size_t, size_t>, std::vector<Ring>> covers;
		for (lines.read(); lines.words[0] == "cover"; lines.read()) {
			require(lines.count >= 4, "malformed cover");
			const long r = to_long(lines.words[1]), c = to_long(lines.words[2]), count = to_long(lines.words[3]);
			require(r >= 0 && size_t(r) < regions.size() && c >= 0 && size_t(c) < regions[size_t(r)].size(), "malformed cover");
			std::set<long> filled;
			for (size_t i = 4; i < lines.count; ++i) filled.insert(to_long(lines.words[i]));
			std::vector<std::vector<long>> list;
			for (long p = 0; p < count; ++p) {
				lines.read();
				auto &piece = list.emplace_back();
				for (size_t i = 0; i < lines.count; ++i) piece.push_back(to_long(lines.words[i]));
			}
			covers[{size_t(r), size_t(c)}] = check_cover(regions[size_t(r)][size_t(c)], filled, list, name(size_t(r), size_t(c)));
		}
		for (size_t r = 0; r < regions.size(); ++r) {
			std::vector<Ring> all;
			bool complete = true;
			for (size_t c = 0; c < regions[r].size(); ++c) {
				if (const auto found = covers.find({r, c}); found != covers.end()) all.insert(all.end(), found->second.begin(), found->second.end());
				else if (regions[r][c][0].size() < 3) all.push_back(regions[r][c][0]);
				else complete = false;
			}
			if (complete) pieces[r] = all;
		}
		require(lines.words[0] == "bits" && lines.count == 2, "expected bits");
		const long bits = to_long(lines.words[1]);
		require(bits >= 0 && bits <= 60, "bits must be between 0 and 60 (tspn_verify.py takes more)");
		unit = Integer(1) << (places + size_t(bits));
		// The smallest integer at least L * unit.
		const Rational target = exact(lower) * Rational(unit);
		Integer goal;
		mpz_cdiv_q(goal.get_mpz_t(), target.get_num_mpz_t(), target.get_den_mpz_t());
		lines.read();
		require(lines.words[0] == "root", "expected root");
		if (regions.size() == 1) require(lower <= 0, "one region: OPT is zero");
		else {
			std::vector<size_t> root;
			for (size_t i = 1; i < lines.count; ++i) {
				const long r = to_long(lines.words[i]);
				require(r >= 0 && size_t(r) < regions.size() && std::find(root.begin(), root.end(), size_t(r)) == root.end(), "bad root");
				root.push_back(size_t(r));
			}
			require(root.size() == 2 || root.size() == 3, "bad root");
			lines.read();
			// Every sum of the tree has at most n + 3 supports, each at most
			// 4 * 2^bits * (largest coordinate) in absolute value.
			Integer largest = abs(goal);
			for (const auto &set : whole) for (const auto &p : set) largest = std::max(largest, Integer(std::max(Integer(abs(p.x)), Integer(abs(p.y))) << size_t(bits)));
			largest *= 4 * (regions.size() + 3);
			if (mpz_sizeinbase(largest.get_mpz_t(), 2) <= 126) run<__int128>(root, bits, goal);
			else run<Integer>(root, bits, goal);
		}
		lines.read(1);
		require(lines.words[0] == "end", "expected end");
	}
};

// A decimal such as 1.001, exactly.
static Rational decimal(std::string text) {
	const size_t dot = text.find('.');
	Integer denominator = 1;
	if (dot != std::string::npos) {
		for (size_t i = dot + 1; i < text.size(); ++i) denominator *= 10;
		text.erase(dot, 1);
	}
	Rational value(Integer(text), denominator);
	value.canonicalize();
	return value;
}

int main(int argc, char **argv) {
	if (argc != 2 && !(argc == 4 && std::string(argv[2]) == "--max-ratio")) {
		std::cerr << "usage: tspn_verify INSTANCE.txt [--max-ratio R] < proof\n";
		return 2;
	}
	Verifier v;
	try {
		const auto instance = read_instance(argv[1]);
		v.check(instance);
		if (argc == 4) require(exact(v.upper) <= decimal(argv[3]) * exact(v.lower), "U / L is above --max-ratio");
	} catch (const Rejected &reason) {
		std::cout << "REJECTED: " << reason.what() << '\n';
		return 1;
	}
	std::cout.precision(17);
	std::cout << "VERIFIED: " << v.lower << " <= OPT <= " << v.upper << " (" << v.regions.size() << " regions, "
		<< v.statistics.nodes << " nodes, " << v.statistics.leaves << " leaves)\n";
	if (!v.not_simple.empty()) {
		std::cout << "regions that are not simple polygons, read by the winding rule:";
		for (size_t r : v.not_simple) std::cout << ' ' << r;
		std::cout << '\n';
	}
	if (v.statistics.leaves) std::cout << "smallest leaf bound: " << v.statistics.smallest << " / " << v.unit << '\n';
}
