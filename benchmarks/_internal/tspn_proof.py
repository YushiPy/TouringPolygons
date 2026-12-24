"""Proofs of L <= OPT <= U for TSPN instances, checked by the independent verifier.

``tpp.py tspn-proof FILE...`` takes, for every instance of the given files (JSON
instances, a JSON with an "instances" list, or a ZIP of JSON instances such as
Fekete et al.'s archive):

1. a tour: tpp-unordered with the options of the reference runs;
2. a proof of the claim L <= OPT <= U, where U is the length bound of that tour
   and L the smallest number with U <= (1 + eps) L, written by tpp-tspn-proof
   and compressed;
3. the verdict of packages/tspn-verifier: the Python verifier on every proof
   up to --python-leaves leaves and the compiled one on every proof. Both must
   agree, including on the smallest leaf bound.

Files stay in workspace/experiments/NAME: instances/, solves/, proofs/ and one
line per attempt in results.jsonl. A new run skips what is verified and retries
the rest, so several runs with growing --prove-seconds go easiest first.
The statement and the format are in docs/algorithms/tspn-proof-verifier.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import math
import re
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Iterator, Sequence
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import native_build
import workspace

VERIFIER = workspace.ROOT / "packages/tspn-verifier"
sys.path.insert(0, str(VERIFIER))
import tspn_verify  # noqa: E402


def compiled_verifier() -> Path:
	"""Build the C++ verifier (only GMP, none of our libraries)."""
	source, binary = VERIFIER / "tspn_verify.cpp", native_build.tool_path("tspn-verify")
	if not binary.exists() or binary.stat().st_mtime < source.stat().st_mtime:
		binary.parent.mkdir(parents=True, exist_ok=True)
		include = next((p for p in ("/opt/homebrew", "/usr/local") if (Path(p) / "include/gmpxx.h").exists()), None)
		paths = [f"-I{include}/include", f"-L{include}/lib"] if include else []
		subprocess.run(["c++", "-O2", "-std=c++17", "-w", *paths, str(source), "-o", str(binary), "-lgmpxx", "-lgmp"], check=True)
	return binary


def instances(path: Path) -> Iterator[tuple[str, str]]:
	"""(name, JSON text) of every instance of a file."""
	if path.suffix == ".zip":
		with zipfile.ZipFile(path) as archive:
			for name in sorted(archive.namelist()):
				if name.endswith(".json"):
					yield Path(name).stem, archive.read(name).decode()
		return
	text = path.read_text()
	data = json.loads(text)
	if isinstance(data, dict) and "instances" in data:
		for item in data["instances"]:
			yield item["name"], json.dumps({"name": item["name"], "polygons": item["polygons"]})
	else:
		yield path.stem, text


def solver_input(regions: list, seconds: float) -> str:
	out = io.StringIO()
	print(0, 0, 0, 0, len(regions), -1, seconds, file=out)
	for region in regions:
		print(len(region), file=out)
		for outer, *holes in region:
			for ring, extra in [(outer, [len(holes)]), *((hole, []) for hole in holes)]:
				print(len(ring), *(repr(c) for p in ring for c in p), *extra, file=out)
	return out.getvalue()


def lower_claim(upper: float, eps: Fraction) -> float:
	"""The smallest binary64 L with U <= (1 + eps) L, exactly."""
	value = float(Fraction(upper) / (1 + eps))
	while Fraction(upper) > (1 + eps) * Fraction(value):
		value = math.nextafter(value, math.inf)
	return value


class Campaign:
	def __init__(self, args: argparse.Namespace):
		self.args = args
		self.eps = Fraction(args.eps)
		self.ratio = str(1 + Decimal(args.eps))
		self.directory = workspace.experiments_dir() / args.name
		for name in ("instances", "solves", "proofs"):
			(self.directory / name).mkdir(parents=True, exist_ok=True)
		self.solver = native_build.ensure_tool("tpp-unordered")
		self.prover = native_build.ensure_tool("tpp-tspn-proof")
		self.verifier = compiled_verifier()
		self.lock = threading.Lock()

	def solve(self, name: str, regions: list) -> dict:
		file = self.directory / "solves" / f"{name}.json"
		if file.exists():
			return json.loads(file.read_text())
		gap = float(self.eps / (1 + self.eps))
		command = [str(self.solver), "--cycle", "--regions", "--absolute-gap", "0", "--relative-gap", repr(gap)]
		for option in ("cache", "features", "root", "interval"):
			command += ["--cycle-optimization", option]
		run = subprocess.run([*command, *self.args.solver_option], input=solver_input(regions, self.args.solve_seconds),
			capture_output=True, text=True, check=False)
		if run.returncode:
			raise RuntimeError(f"tpp-unordered: {run.stderr.strip()[-300:]}")
		data = json.loads(run.stdout)
		result = {key: data.get(key) for key in ("lower_bound", "upper_bound", "exact", "termination", "nodes", "calls", "seconds", "path")}
		file.write_text(json.dumps(result))
		return result

	def attempt(self, name: str, text: str) -> dict:
		row: dict = {"name": name, "bits": self.args.bits}
		instance = self.directory / "instances" / f"{name}.json"
		instance.write_text(text)
		regions = tspn_verify.read_instance(instance)
		plain = instance.with_suffix(".txt")
		with plain.open("w") as file:
			tspn_verify.write_text(regions, file)
		solve = self.solve(name, regions)
		upper = solve["upper_bound"]
		row.update(regions=len(regions), vertices=sum(len(r) for region in regions for c in region for r in c),
			holes=sum(len(c) - 1 for region in regions for c in region), solver_lower=solve["lower_bound"], upper=upper,
			solver_exact=solve["exact"], solver_seconds=solve["seconds"], solver_nodes=solve["nodes"])
		if not solve["exact"]:
			return {**row, "status": "not solved"}
		path = [tuple(p) if isinstance(p, list) else (p["x"], p["y"]) for p in solve["path"]]
		if len(path) > 1 and path[0] == path[-1]:
			path.pop()
		lower = lower_claim(upper, self.eps)
		if self.args.claim == "solver":
			lower = max(lower, solve["lower_bound"] * (1 - 1e-6))
		row["lower"] = lower
		proof = self.directory / "proofs" / f"{name}.proof.gz"
		tour = f"{lower!r} {upper!r} {len(path)} " + " ".join(f"{x!r} {y!r}" for x, y in path)
		command = [str(self.prover), "--bits", str(self.args.bits), "--lookahead", str(self.args.lookahead),
			"--max-seconds", str(self.args.prove_seconds), "--max-mib", str(self.args.max_mib),
			*(["--no-hole-removal"] if self.args.keep_holes else [])]
		# Without --stream the proof is compressed to a file; with it, the
		# compiled verifier reads it as it is written and nothing is kept.
		check = [str(self.verifier), str(plain), "--max-ratio", self.ratio] if self.args.stream else ["gzip", "-6"]
		began = time.monotonic()
		with proof.with_suffix(".tmp").open("wb") as target:
			prover = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
			reader = subprocess.Popen(check, stdin=prover.stdout, stdout=target)
			prover.stdout.close()
			prover.stdin.write((plain.read_text() + tour).encode())
			prover.stdin.close()
			errors = prover.stderr.read().decode().strip()
			prover.wait()
			reader.wait()
		output = Path(target.name)
		row["prove_seconds"] = time.monotonic() - began
		try:
			row["prover"] = json.loads(errors.splitlines()[-1])
		except (json.JSONDecodeError, IndexError):
			row["prover"] = {"outcome": errors[-300:]}
		if self.args.stream:
			row.update(streamed=True, cpp=output.read_text().strip().splitlines())
			output.unlink()
			if prover.returncode == 0:
				return {**row, "status": "verified" if reader.returncode == 0 else "rejected"}
		if prover.returncode:
			output.unlink(missing_ok=True)
			if self.args.stream and prover.returncode < 0:  # the verifier stopped reading
				return {**row, "status": "rejected"}
			return {**row, "status": "limit" if prover.returncode == 3 else "no proof"}
		output.replace(proof)
		row["proof_bytes"] = proof.stat().st_size
		return {**row, **self.verify(instance, plain, proof, row["prover"]["leaves"])}

	def verify(self, instance: Path, plain: Path, proof: Path, leaves: int) -> dict:
		began = time.monotonic()
		unzip = subprocess.Popen(["gzip", "-dc", str(proof)], stdout=subprocess.PIPE)
		compiled = subprocess.run([str(self.verifier), str(plain), "--max-ratio", self.ratio], stdin=unzip.stdout,
			capture_output=True, text=True, check=False)
		unzip.stdout.close()
		unzip.wait()
		outcome = {"cpp": compiled.stdout.strip().splitlines() or [compiled.stderr[-300:]], "cpp_seconds": time.monotonic() - began}
		accepted = [compiled.returncode == 0]
		if leaves <= self.args.python_leaves:
			began = time.monotonic()
			run = subprocess.run([sys.executable, "-I", str(VERIFIER / "tspn_verify.py"), str(instance), str(proof), "--max-ratio", self.ratio],
				capture_output=True, text=True, check=False)
			outcome |= {"python": run.stdout.strip().splitlines() or [run.stderr[-300:]], "python_seconds": time.monotonic() - began}
			accepted.append(run.returncode == 0)
			if len(set(accepted)) > 1 or (accepted[0] and outcome["python"][1:] != outcome["cpp"][1:]):
				return {**outcome, "status": "verifiers disagree"}
		return {**outcome, "status": "verified" if all(accepted) else "rejected"}

	def run_one(self, name: str, text: str) -> dict:
		try:
			row = self.attempt(name, text)
		except Exception as error:  # one bad instance must not end the campaign
			row = {"name": name, "status": "error", "error": f"{type(error).__name__}: {error}"}
		with self.lock:
			with (self.directory / "results.jsonl").open("a") as file:
				file.write(json.dumps(row) + "\n")
			prover = row.get("prover", {})
			print(f"{row['status']:12} {name}  leaves {prover.get('leaves', '-')}  {row.get('proof_bytes', 0) / 1e6:.2f} MB  "
				f"prove {row.get('prove_seconds', 0):.1f} s  C++ {row.get('cpp_seconds', 0):.1f} s  Python {row.get('python_seconds', 0):.1f} s  "
				f"{row.get('error') or (prover.get('outcome') if row['status'] == 'no proof' else '') or ''}", flush=True)
		return row


def latest(directory: Path) -> dict[str, dict]:
	file = directory / "results.jsonl"
	rows = [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []
	return {row["name"]: row for row in rows}


def summarize(directory: Path) -> None:
	rows = latest(directory)
	counts: dict[str, int] = {}
	for row in rows.values():
		counts[row["status"]] = counts.get(row["status"], 0) + 1
	print(", ".join(f"{status}: {count}" for status, count in sorted(counts.items())))
	done = [row for row in rows.values() if row["status"] == "verified"]
	for label, value in (("leaves", lambda r: r["prover"]["leaves"]), ("compressed bytes", lambda r: r.get("proof_bytes")),
			("prove seconds", lambda r: r["prove_seconds"]), ("C++ seconds", lambda r: r.get("cpp_seconds")),
			("Python seconds", lambda r: r.get("python_seconds"))):
		values = sorted(v for v in map(value, done) if v is not None)
		if values:
			print(f"{label}: median {values[len(values) // 2]:.6g}, largest {values[-1]:.6g}, total {sum(values):.6g} ({len(values)} proofs)")


def main(argv: Sequence[str] | None = None) -> int:
	parser = argparse.ArgumentParser(prog="tpp.py tspn-proof", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("inputs", nargs="*", type=Path)
	parser.add_argument("--name", default="tspn-proofs", help="directory in workspace/experiments")
	parser.add_argument("--only", default="", help="regular expression that the instance names must match")
	parser.add_argument("--limit", type=int, help="at most this many instances")
	parser.add_argument("--eps", default="0.001", help="certify U <= (1 + eps) L (default 0.001)")
	parser.add_argument("--claim", choices=("criterion", "solver"), default="criterion",
		help="L is the smallest that meets the criterion, or the solver's own bound less a relative 1e-6")
	parser.add_argument("--bits", type=int, default=20, help="bits of each dual coordinate (more for small eps)")
	parser.add_argument("--lookahead", type=int, default=3, help="farthest missed regions compared at each insertion")
	parser.add_argument("--solve-seconds", type=float, default=300)
	parser.add_argument("--prove-seconds", type=float, default=60)
	parser.add_argument("--max-mib", type=float, default=4096, help="largest uncompressed proof")
	parser.add_argument("--python-leaves", type=float, default=3e6, help="largest proof given to the Python verifier")
	parser.add_argument("--keep-holes", action="store_true", help="prove with every hole, including those no tour needs")
	parser.add_argument("--stream", action="store_true", help="check each proof while it is written, without keeping it (C++ only)")
	parser.add_argument("--workers", type=int, default=1)
	parser.add_argument("--solver-option", action="append", default=[], help="extra tpp-unordered argument (repeatable)")
	parser.add_argument("--summary", action="store_true", help="only summarize the results so far")
	args = parser.parse_args(argv)
	directory = workspace.experiments_dir() / args.name
	if args.summary:
		summarize(directory)
		return 0
	campaign = Campaign(args)
	done = {name for name, row in latest(directory).items() if row["status"] == "verified"}
	todo = [(name, text) for path in args.inputs for name, text in instances(path) if re.search(args.only, name) and name not in done]
	with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
		rows = list(pool.map(lambda item: campaign.run_one(*item), todo[:args.limit]))
	summarize(directory)
	return 1 if any(row["status"] in ("rejected", "verifiers disagree", "error") for row in rows) else 0


if __name__ == "__main__":
	raise SystemExit(main())
