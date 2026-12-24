#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

install_missing=1
full=0

while [[ $# -gt 0 ]]; do
	case "$1" in
		--no-install)
			install_missing=0
			shift
			;;
		--full)
			full=1
			shift
			;;
		-h|--help)
			cat <<'USAGE'
usage: scripts/sanity_check.sh [options]

Builds the solvers and runs their tests in about 7 minutes once the
build is warm (the first build compiles everything and takes longer). Benchmarks are not part
of it: use python3 benchmarks/tpp.py.

Options:
  --no-install  Report missing dependencies (and a missing Python environment)
                instead of installing them.
  --full        Also run the generated convex stress suites (about 25 minutes more).
USAGE
			exit 0
			;;
		*)
			echo "Unknown option: $1" >&2
			exit 2
			;;
	esac
done

have() {
	command -v "$1" >/dev/null 2>&1
}

install_with_homebrew() {
	local packages=("$@")
	if (( ${#packages[@]} == 0 )); then
		return
	fi
	if ! have brew; then
		echo "Missing Homebrew; install these dependencies manually: ${packages[*]}" >&2
		exit 1
	fi
	echo "+ brew install ${packages[*]}"
	brew install "${packages[@]}"
}

# Nothing here is installed with sudo: on Linux the missing system packages are only listed.
report_missing_packages() {
	local packages=("$@")
	if (( ${#packages[@]} == 0 )); then
		return
	fi
	echo "Missing system packages: ${packages[*]}" >&2
	echo "This script never uses sudo. Ask an administrator to install them (on Debian/Ubuntu: sudo apt-get install ${packages[*]})." >&2
	echo "Eigen and Boost headers do not need root: python3 benchmarks/tpp.py build --fetch-deps" >&2
	exit 1
}

ensure_dependencies() {
	local missing=()
	have python3 || missing+=(python3)
	have cmake || missing+=(cmake)
	have c++ || missing+=(cxx)
	have make || missing+=(make)

	if [[ "$(uname -s)" == "Darwin" ]]; then
		if ! have brew || ! brew --prefix libomp >/dev/null 2>&1; then
			missing+=(libomp)
		fi
		for package in eigen boost; do
			if ! have brew || ! brew --prefix "$package" >/dev/null 2>&1; then missing+=("$package"); fi
		done
	else
		# Headers fetched without root by `tpp.py build --fetch-deps`, or named by
		# TPP_EIGEN_INCLUDE_DIR / TPP_BOOST_INCLUDE_DIR, count as much as system packages.
		local candidate eigen_found=0 boost_found=0
		for candidate in /usr/include/eigen3 /usr/local/include/eigen3 "${TPP_EIGEN_INCLUDE_DIR:-}" .cache/deps/eigen/*; do
			if [[ -n "$candidate" && -f "$candidate/Eigen/Core" ]]; then eigen_found=1; fi
		done
		for candidate in /usr/include /usr/local/include "${TPP_BOOST_INCLUDE_DIR:-}" .cache/deps/boost/*; do
			if [[ -n "$candidate" && -f "$candidate/boost/multiprecision/cpp_bin_float.hpp" ]]; then boost_found=1; fi
		done
		(( eigen_found )) || missing+=(eigen)
		(( boost_found )) || missing+=(boost)
		# GCC brings its own OpenMP runtime (libgomp); Clang needs libomp. Ask the compiler.
		if ! printf '#include <omp.h>\nint main() { return omp_get_max_threads() > 0 ? 0 : 1; }\n' \
			| "${CXX:-c++}" -fopenmp -x c++ - -o /dev/null >/dev/null 2>&1; then
			missing+=(libomp)
		fi
	fi

	if (( ${#missing[@]} == 0 )); then
		echo "Dependencies: ok"
		return
	fi

	if (( install_missing == 0 )); then
		echo "Missing dependencies: ${missing[*]}" >&2
		exit 1
	fi

	if [[ "$(uname -s)" == "Darwin" ]]; then
		local brew_packages=()
		for item in "${missing[@]}"; do
			case "$item" in
				python3) brew_packages+=(python) ;;
				cxx|make) ;;
				*) brew_packages+=("$item") ;;
			esac
		done
		install_with_homebrew "${brew_packages[@]}"
	else
		local apt_packages=()
		for item in "${missing[@]}"; do
			case "$item" in
				cxx|make) apt_packages+=(build-essential) ;;
				libomp) apt_packages+=(libomp-dev) ;;
				eigen) apt_packages+=(libeigen3-dev) ;;
				boost) apt_packages+=(libboost-dev) ;;
				*) apt_packages+=("$item") ;;
			esac
		done
		report_missing_packages "${apt_packages[@]}"
	fi
}

run_step() {
	echo
	echo "==> $*"
	local started=$SECONDS
	"$@"
	echo "    ($((SECONDS - started)) s)"
}

unordered_example() {
	.build/tools/bin/tpp-unordered < packages/nonconvex-tpp/cpp/tests/unordered-example.txt >/dev/null
}

# The Python environment of the benchmarks (uv, pinned in uv.lock), which the
# last step runs the tests with.
ensure_python_environment() {
	if [[ -x benchmarks/.venv/bin/python ]]; then
		return
	fi
	if (( install_missing == 0 )); then
		echo "Missing the benchmarks' Python environment (benchmarks/.venv)." >&2
		echo "Run ./scripts/install_dependencies.sh once, or python3 benchmarks/tpp.py setup." >&2
		exit 1
	fi
	run_step python3 benchmarks/tpp.py setup
}

started=$SECONDS
ensure_dependencies
ensure_python_environment

tests=(
	tpp-convex-intersection-tests
	tpp-convex-directional-tests
	tpp-convex-cycle-tests
	tpp-convex-cycle-certificate-tests
	tpp-convex-disk-cycle-tests
	tpp-nonconvex-tests
	tpp-unordered-tests
	tpp-tspn-tests
)

# The last two are for benchmarks/tests: test_cetsp_cli.py and test_tspn_proof.py.
run_step python3 benchmarks/tpp.py build "${tests[@]}" tpp-unordered tpp-convex-cetsp tpp-tspn-proof
for test in "${tests[@]}"; do
	run_step ".build/tools/bin/$test"
done
run_step unordered_example
if (( full )); then
	run_step packages/convex-tpp/cpp/run_generated_tests.sh
else
	run_step packages/convex-tpp/cpp/run_generated_tests.sh --quick
fi
run_step python3 benchmarks/tpp.py generate-suites
# TPP_REQUIRE_NATIVE: a test whose native tool is missing fails rather than skips.
run_step env TPP_REQUIRE_NATIVE=1 benchmarks/.venv/bin/python -m unittest discover -b -s benchmarks/tests

echo
echo "Sanity check passed in $((SECONDS - started)) s."
