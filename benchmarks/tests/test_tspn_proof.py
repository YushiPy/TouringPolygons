"""The independent TSPN proof verifier: valid proofs, tampered proofs that must be
rejected, and, when the native tools are built, random instances end to end.

Every case runs in the Python verifier and, when it compiles, in the C++ one."""
import copy
import io
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_internal"))
import native_build
import tspn_proof
from tspn_proof import tspn_verify

# A square with a square hole and two points in the hole. The optimal tour goes
# from the points to the boundary of the hole and has length 8; filling the hole
# would give 2.
HOLE = [{"components": [{"outer": [[0, 0], [10, 0], [10, 10], [0, 10]], "holes": [[[1, 1], [9, 1], [9, 9], [1, 9]]]}]},
	[[5, 5]], [[5, 6]]]
HOLE_PROOF = """tspn-proof 1
claim 7.992007992008005 8.000000000000012
tour 3
5 5
5 6
5 9
cover 0 0 4
7 3 0 4
7 6 2 3
6 5 1 2
5 4 0 1
bits 12
root 0 1 2
P 0
L 4064 -508 0 4095 -4064 -508
L 0 -4095 0 4095 0 4095
L -4064 -508 0 4095 4064 -508
L 0 4095 0 4095 0 -4095
end
"""
# An L-shaped polygon, a square, a segment, a square with a separate point, a triangle.
MIXED = [[[0, 0], [10, 0], [10, 1], [1, 1], [1, 10], [0, 10]], [[8, 8], [9, 8], [9, 9], [8, 9]], [[4, 8], [5, 9]],
	{"components": [{"outer": [[20, 0], [21, 0], [21, 1], [20, 1]], "holes": []}, {"outer": [[4, 4]], "holes": []}]},
	[[9, 4], [9.5, 5], [9, 6]]]
MIXED_PROOF = """tspn-proof 1
claim 18.813521813748554 18.832335335562302
tour 5
1 6
4 4
9 6
8 8
4 8
cover 0 0 2
0 1 2 3
0 3 4 5
cover 1 0 1
0 1 2 3
cover 3 0 1
0 1 2 3
cover 4 0 1
0 1 2
bits 12
root 4 1 2
I 3
P 1
L 3728 -1694 -3538 2063 -3885 1295 3276 -2457
L -3803 -1521 2896 2896 -3885 1295 3276 -2457
I 0 -1831 3663 -2330 -3368 -1037 3962 3803 -1521
a -3663 -1831 1831 3663
P 2
L -1323 3876 -1277 -3891 -1135 3935 -1135 3935 3803 -1521
L -1831 3663 -3831 -1447 3733 -1685 0 4095 3803 -1521
P 3
L -1831 3663 -1125 -3938 -1125 -3938 -1125 3938 3803 -1521
L -1831 3663 -2896 -2896 -3408 2272 3408 2272 3803 -1521
P 4
L -1651 3748 -2330 -3368 -1037 3962 1606 -3767 1606 3767
L -1831 3663 -2330 -3368 -1037 3962 -4029 -732 4029 -732
P 3
L -1831 3663 -3885 1295 3614 -1927 -3728 1694
I 0
L -3983 -952 952 3983 -4095 0 0 -4095 4080 354
P 2
L -1295 3885 -1211 -3912 -1211 3912 0 -4095 3803 1521
L -1831 3663 -4095 0 4095 0 0 -4095 3803 1521
P 3
L -1831 3663 -4095 0 0 -4095 0 4095 3803 1521
L -1831 3663 -4095 0 -3408 -2272 3408 -2272 3803 1521
P 4
L -1831 3663 -4095 0 0 -4095 2170 -3473 2170 3473
L -1831 3663 -4095 0 0 -4095 -4029 732 4029 732
end
"""


def compiled() -> Path | None:
	if not shutil.which("c++"):
		return None
	try:
		return tspn_proof.compiled_verifier()
	except subprocess.CalledProcessError:
		return None  # no GMP on this machine


class ProofCase(unittest.TestCase):
	@classmethod
	def setUpClass(cls):
		cls.binary = compiled()

	def verdict(self, instance, proof: str) -> str:
		"""'accepted' or the reason of the rejection; both verifiers must agree."""
		regions = [tspn_verify.region_from_json(region) for region in instance]
		try:
			verifier = tspn_verify.verify(regions, proof.splitlines())
			python, bound = "accepted", f"{verifier.smallest} / {verifier.unit}"
		except tspn_verify.Rejected as reason:
			python, bound = str(reason), None
		if self.binary:
			with tempfile.NamedTemporaryFile("w", suffix=".txt") as file:
				tspn_verify.write_text(regions, file)
				file.flush()
				run = subprocess.run([str(self.binary), file.name], input=proof, capture_output=True, text=True, check=False)
			self.assertEqual(run.returncode == 0, python == "accepted", (python, run.stdout, run.stderr))
			self.assertTrue(run.stdout.startswith(("VERIFIED", "REJECTED")), run.stderr)
			if bound and verifier.leaves:
				self.assertIn(bound, run.stdout)
		return python

	def accepted(self, instance, proof):
		self.assertEqual(self.verdict(instance, proof), "accepted")

	def rejected(self, instance, proof, reason):
		self.assertRegex(self.verdict(instance, proof), reason)


def edit(proof: str, old: str, new: str) -> str:
	assert proof.count(old) == 1, (proof.count(old), old)
	return proof.replace(old, new)


class HandProofTests(ProofCase):
	def test_valid_proofs(self):
		self.accepted(HOLE, HOLE_PROOF)
		self.accepted(MIXED, MIXED_PROOF)

	def test_missing_child(self):
		self.rejected(HOLE, edit(HOLE_PROOF, "L 0 4095 0 4095 0 -4095\n", ""), "malformed|wrong number|unknown node")
		for line in ("a -3663 -1831 1831 3663\n", "L -1831 3663 -3885 1295 3614 -1927 -3728 1694\n"):
			self.rejected(MIXED, edit(MIXED_PROOF, line, ""), ".")
		self.rejected(MIXED, MIXED_PROOF[:MIXED_PROOF.index("P 4\nL -1831")], "truncated")
		self.rejected(MIXED, edit(MIXED_PROOF, "end\n", ""), "truncated")
		self.rejected(MIXED, edit(MIXED_PROOF, "end\n", "end\nL 0 0\n"), "after the end")

	def test_wrong_duals(self):
		self.rejected(HOLE, edit(HOLE_PROOF, "L 0 -4095 0 4095 0 4095", "L 0 -4095 0 4095 0 3095"), "below L")
		self.rejected(MIXED, edit(MIXED_PROOF, "a -3663 -1831 1831 3663", "a 3663 -1831 1831 3663"), "below L")
		self.rejected(MIXED, edit(MIXED_PROOF, "a -3663 -1831 1831 3663", "a -3663 -1831 1831"), "malformed")
		self.rejected(HOLE, edit(HOLE_PROOF, "L 0 4095 0 4095 0 -4095", "L 0 4095 0 4095"), "wrong number")
		# A leaf with inherited vectors below a node that gives none.
		self.rejected(MIXED, edit(MIXED_PROOF, "I 0 -1831 3663 -2330 -3368 -1037 3962 3803 -1521\n", "I 0\n"), "malformed short leaf")

	def test_norm_above_one(self):
		# (4096, 0) has norm one and (4096, 1) a little more; both would raise the bound.
		self.accepted(HOLE, edit(HOLE_PROOF, "L 0 4095 0 4095 0 -4095", "L 0 4096 0 4096 0 -4096"))
		self.rejected(HOLE, edit(HOLE_PROOF, "L 0 4095 0 4095 0 -4095", "L 1 4096 0 4096 0 -4096"), "norm above one")
		self.rejected(HOLE, edit(HOLE_PROOF, "L 0 4095 0 4095 0 -4095", "L 0 9000 0 9000 0 -9000"), "norm above one")
		self.rejected(HOLE, edit(HOLE_PROOF, "L 0 4095 0 4095 0 -4095", f"L {-2**63} {-2**63} 0 4096 0 -4096"), "norm above one")

	def test_wrong_pieces(self):
		self.rejected(HOLE, edit(edit(HOLE_PROOF, "cover 0 0 4", "cover 0 0 3"), "7 3 0 4\n", ""), "do not cover")
		self.rejected(HOLE, edit(HOLE_PROOF, "7 3 0 4", "7 3 0 0"), "do not cover")
		self.rejected(HOLE, edit(HOLE_PROOF, "7 3 0 4", "7 3 0 99"), "bad piece")
		self.rejected(HOLE, edit(HOLE_PROOF, "7 3 0 4", "7 3 0 -4"), "bad piece")
		self.rejected(MIXED, edit(MIXED_PROOF, "0 3 4 5", "0 3 4"), "do not cover")
		self.rejected(HOLE, edit(edit(HOLE_PROOF, "cover 0 0 4", "cover 1 0 0"), "7 3 0 4\n7 6 2 3\n6 5 1 2\n5 4 0 1\n", ""), "needs no cover")
		self.rejected(HOLE, edit(HOLE_PROOF, "cover 0 0 4\n7 3 0 4\n7 6 2 3\n6 5 1 2\n5 4 0 1\n", ""), "missing")
		# Pieces are replaced once: a piece is not split again.
		self.rejected(HOLE, edit(HOLE_PROOF, "L 4064 -508 0 4095 -4064 -508\n", "P 0\n"), "only a whole region")

	def test_holes(self):
		# Leaving the hole out of the boundary is sound but weaker: one piece, the
		# whole square, with which L = 7.99 is false.
		filled = edit(edit(HOLE_PROOF, "cover 0 0 4", "cover 0 0 1 0"), "7 3 0 4\n7 6 2 3\n6 5 1 2\n5 4 0 1\n", "0 1 2 3\n")
		filled = filled[:filled.index("L 4064")]
		self.rejected(HOLE, filled + "L 4064 -508 0 4095 -4064 -508\nend\n", "below L")
		self.accepted(HOLE, edit(filled, "claim 7.992007992008005", "claim 1.99") + "L 0 -4095 0 4095 0 -4095\nend\n")
		self.rejected(HOLE, edit(edit(HOLE_PROOF, "cover 0 0 4", "cover 0 0 1"), "7 3 0 4\n7 6 2 3\n6 5 1 2\n5 4 0 1\n", "0 1 2 3\n"), "do not cover")
		# A tour inside the hole meets the outer polygon but not the region.
		self.rejected(HOLE, edit(HOLE_PROOF, "5 9\n", "5 8.999999999999998\n"), "misses region 0")
		self.accepted([HOLE[0]["components"][0]["outer"], *HOLE[1:]], "tspn-proof 1\nclaim 1.99 2\ntour 2\n5 5\n5 6\n"
			"bits 12\nroot 0 1 2\nL 0 -4095 0 4095 0 -4095\nend\n")

	def test_wrong_tour(self):
		self.rejected(MIXED, edit(MIXED_PROOF, "4 4\n", "4 4.0000000000000009\n"), "misses region 3")
		self.rejected(MIXED, edit(MIXED_PROOF, "18.832335335562302", "18.8323353355622"), "longer than U")
		self.rejected(MIXED, edit(MIXED_PROOF, "tour 5", "tour 4"), ".")

	def test_claim_above_the_bound(self):
		self.rejected(MIXED, edit(MIXED_PROOF, "claim 18.813521813748554", "claim 18.84"), "below L")
		self.rejected(MIXED, edit(MIXED_PROOF, "claim 18.813521813748554", "claim nan"), ".")
		self.rejected(MIXED, edit(MIXED_PROOF, "18.832335335562302", "inf"), ".")

	def test_wrong_instance(self):
		moved = copy.deepcopy(MIXED)
		moved[3]["components"][1]["outer"] = [[4.5, 4.5]]
		self.rejected(moved, MIXED_PROOF, "misses region 3")
		closer = copy.deepcopy(MIXED)
		closer[2] = [[4, 8], [7, 7]]  # same tour, shorter optimum
		self.rejected(closer, MIXED_PROOF, "below L")
		self.rejected(HOLE, MIXED_PROOF, ".")
		self.rejected(MIXED[:4], MIXED_PROOF, ".")
		self.accepted([MIXED[0], MIXED[1], [[4, 8], [5, 9.5]], *MIXED[3:]], MIXED_PROOF)  # still true

	def test_wrong_tree(self):
		self.rejected(MIXED, edit(MIXED_PROOF, "root 4 1 2", "root 4 4 2"), "bad root")
		self.rejected(MIXED, edit(MIXED_PROOF, "root 4 1 2", "root 4 1 2 3"), "bad root")
		self.rejected(MIXED, edit(MIXED_PROOF, "root 4 1 2\nI 3", "root 4 1 2\nI 1"), "already present")
		self.rejected(MIXED, edit(MIXED_PROOF, "root 4 1 2\nI 3", "root 4 1 2\nI 9"), "already present")
		self.rejected(MIXED, edit(MIXED_PROOF, "root 4 1 2\nI 3", "root 4 1 2\nX 3"), "unknown node")

	def test_invalid_instances(self):
		def proof(regions):
			return "tspn-proof 1\nclaim 0 1000\ntour 1\n0 0\nbits 1\n" + ("root 0 1\nL 0 0 0 0\nend\n" if regions > 1 else "root 0\nend\n")
		square = [[0, 0], [4, 0], [4, 4], [0, 4]]
		def holed(*holes, outer=square):
			return [{"components": [{"outer": outer, "holes": list(holes)}]}]
		self.accepted([square], proof(1))
		self.accepted(holed([[1, 1], [2, 1], [1, 2]]), proof(1))
		self.rejected(holed([[1, 1], [5, 1], [1, 2]]), proof(1), "not simple and disjoint")
		self.rejected(holed([[6, 6], [7, 6], [6, 7]]), proof(1), "outside")
		self.rejected(holed([[1, 1], [3, 1], [1, 3]], [[1.2, 1.2], [1.5, 1.2], [1.2, 1.5]]), proof(1), "nested")
		self.rejected(holed([[0, 1], [3, 1], [1, 3]]), proof(1), "not simple and disjoint")
		self.rejected(holed([[1, 1], [2, 1], [1, 2]], outer=[[0, 0], [4, 4], [4, 0], [0, 4]]), proof(1), "not simple")
		self.rejected([[[0, 0], [4, 0], [2, 0], [2, 2]]], proof(1), "overlapping")
		self.rejected([], proof(1), "no regions")

	def test_crossing_ring(self):
		# A bow tie is read as its two triangles.
		tie = [[0, 0], [4, 4], [4, 0], [0, 4]]
		text = "tspn-proof 1\nclaim 0 {}\ntour 2\n{}\n-1 2\nbits 1\nroot 0 1\nL 0 0 0 0\nend\n"
		self.accepted([tie, [[-1, 2]]], text.format(2, "0 2"))
		self.rejected([tie, [[2, 3]]], text.format(100, "2 3").replace("-1 2", "2 3.5"), "misses region 0")
		self.assertFalse(tspn_verify.check_component([[(0, 0), (4, 4), (4, 0), (0, 4)]], ""))

	def test_zero_optimum(self):
		self.accepted([[[0, 0], [2, 0], [0, 2]], [[1, 0], [1, 5]]],
			"tspn-proof 1\nclaim 0 0\ntour 1\n1 1\nbits 1\nroot 0 1\nL 0 0 0 0\nend\n")

	def test_inherited_leaves(self):
		# '=' uses the vectors of its parent with the piece in place of the region.
		instance = [[[0, 0], [3, 0], [3, 1], [1, 1], [1, 3], [0, 3]], [[3, 3]]]
		proof = ("tspn-proof 1\nclaim {} 4\ntour 2\n3 3\n1 3\ncover 0 0 2\n0 1 2 3\n0 3 4 5\nbits 4\n"
			"root 0 1\nP 0 11 11 -11 -11\n=\n=\nend\n")
		self.accepted(instance, proof.format(1.375 * 2))  # 2 * 11/16 * (6 - 4)
		self.rejected(instance, proof.format(2.8), "below L")
		self.rejected(instance, proof.format(2).replace("P 0 11 11 -11 -11", "P 0"), "malformed short leaf")

	def test_large_numbers(self):
		# Coordinates that do not fit the 128-bit path of the C++ verifier.
		instance = [[[1e-30, 0]], [[3e20, 0]]]
		self.accepted(instance, "tspn-proof 1\nclaim 5.9e20 6.0000001e20\ntour 2\n1e-30 0\n3e20 0\nbits 12\nroot 0 1\nL 4096 0 -4096 0\nend\n")
		self.rejected(instance, "tspn-proof 1\nclaim 6.1e20 6.2e20\ntour 2\n1e-30 0\n3e20 0\nbits 12\nroot 0 1\nL 4096 0 -4096 0\nend\n", "below L")

	def test_every_mutation_of_a_number(self):
		"""Change each number of the tree: a proof still accepted must prove the
		same claim, and the claim is true, so only agreement is checked."""
		rng = random.Random(1)
		head, tree = MIXED_PROOF.split("bits 12\n")
		words = tree.split(" ")
		for _ in range(60):
			changed = list(words)
			i = rng.randrange(1, len(changed))
			value = changed[i].split("\n")
			if value[0].lstrip("-").isdigit():
				value[0] = str(-int(value[0]) if rng.random() < .5 else int(value[0]) + rng.randint(-900, 900))
			changed[i] = "\n".join(value)
			self.verdict(MIXED, head + "bits 12\n" + " ".join(changed))


def random_instance(rng: random.Random) -> list:
	def star(x, y, size, count):
		"""A star-shaped polygon with coordinates in multiples of 1/8."""
		angles = sorted(rng.uniform(0, 2 * math.pi) for _ in range(count))
		return [[round((x + size * rng.uniform(.3, 1) * math.cos(a)) * 8) / 8, round((y + size * rng.uniform(.3, 1) * math.sin(a)) * 8) / 8] for a in angles]
	regions = []
	for _ in range(rng.randint(2, 8)):
		x, y = rng.uniform(0, 60), rng.uniform(0, 60)
		kind = rng.random()
		if kind < .15:
			regions.append([[round(x), round(y)]])
		elif kind < .3:
			regions.append([[round(x), round(y)], [round(x) + 5, round(y) - 3]])
		elif kind < .5:
			a, b, r = round(x), round(y), rng.randint(6, 30)
			regions.append({"components": [{"outer": [[a - r, b - r], [a + r, b - r], [a + r, b + r], [a - r, b + r]],
				"holes": [[[a - r + 1, b - r + 1], [a - r + 1, b + r - 1], [a + r - 1, b + r - 1], [a + r - 2, b]]]}]})
		elif kind < .65:
			regions.append({"components": [{"outer": star(x, y, 6, 7), "holes": []}, {"outer": star(60 - x, y, 6, 7), "holes": []},
				{"outer": [[round(y), round(x)]], "holes": []}]})
		else:
			regions.append(star(x, y, 14, rng.randint(5, 12)))
	return regions


@unittest.skipUnless(native_build.tool_path("tpp-tspn-proof").exists() and native_build.tool_path("tpp-unordered").exists(),
	"needs tpp.py build tpp-unordered tpp-tspn-proof")
class EndToEndTests(ProofCase):
	def prove(self, regions: list, options=(), solver=(), eps="0.001") -> tuple[str, dict]:
		solved = subprocess.run([str(native_build.tool_path("tpp-unordered")), "--cycle", "--regions", "--absolute-gap", "0",
			"--relative-gap", str(float(eps) / 2), *solver], input=tspn_proof.solver_input(regions, 60), capture_output=True, text=True, check=True)
		data = json.loads(solved.stdout)
		self.assertTrue(data["exact"])
		path = [tuple(p) if isinstance(p, list) else (p["x"], p["y"]) for p in data["path"]]
		path = path[:-1] if len(path) > 1 else path
		text = io.StringIO()
		tspn_verify.write_text(regions, text)
		lower = tspn_proof.lower_claim(data["upper_bound"], Fraction(eps))
		run = subprocess.run([str(native_build.tool_path("tpp-tspn-proof")), *options], capture_output=True, text=True, check=False,
			input=f"{text.getvalue()}{lower!r} {data['upper_bound']!r} {len(path)} " + " ".join(f"{x!r} {y!r}" for x, y in path))
		self.assertEqual(run.returncode, 0, run.stderr)
		return run.stdout, data

	def test_random_instances(self):
		rng = random.Random(20261222)
		done = 0
		while done < 60:
			instance = random_instance(rng)
			regions = [tspn_verify.region_from_json(region) for region in instance]
			try:
				simple = all(tspn_verify.check_component(component, "") for region in regions for component in region)
			except tspn_verify.Rejected:
				continue
			if not simple:
				continue
			done += 1
			with self.subTest(done=done):
				solver = [(), ("--threads", "2"), ("--no-hole-removal",), ("--portfolio",)][done % 4]
				options = [(), ("--lookahead", "4"), ("--bits", "40"), ("--bits", "30")][done % 4]
				proof, data = self.prove(regions, options, solver, eps="0.001" if done % 3 else "0.00001")
				self.accepted(instance, proof)
				# A lower bound above the tour's length is false and must fail.
				if data["upper_bound"] > 0:
					claim = proof.split("\n")[1].split()
					self.rejected(instance, proof.replace(claim[1], repr(data["upper_bound"] * 1.0001), 1), "below L")


if __name__ == "__main__":
	unittest.main()
