"""Paper 2 campaign: the plan, the selections, the escalation of open instances,
the stop rule of the scaling orders and the refusal of an uncommitted tree."""

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_internal"))

import fekete_reference  # noqa: E402
import gomes_instances  # noqa: E402
import paper2_experiments as paper2  # noqa: E402
import workspace  # noqa: E402


def context(tmp: str, smoke: bool = False) -> paper2.Context:
	args = argparse.Namespace(smoke=smoke, output=tmp, workers=2, natural_earth=None, paula_source=None)
	return paper2.Context(args)


def reference_row(instance: str, repetition: int, solved: bool, seconds: float = 1.0, valid: bool = True) -> dict:
	return {"instance": instance, "repetition": repetition, "root": "ours", "polygons": 5, "status": "ok",
		"solved": solved, "solve_time": seconds, "lower_bound": 1.0, "upper_bound": 1.0 if solved else 2.0,
		"validation": {"valid": valid}}


class PlanTests(unittest.TestCase):
	def test_every_step_of_the_profile_has_a_plan_row(self):
		with tempfile.TemporaryDirectory() as tmp:
			rows = paper2.plan(context(tmp))
		self.assertEqual([row["step"] for row in rows], paper2.STEP_NAMES)
		self.assertTrue(all(row["worst_s"] >= 0 for row in rows))

	def test_plan_prints_without_running_anything(self):
		with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out:
			self.assertEqual(paper2.main(["--profile", "tspn", "--plan", "--output", tmp]), 0)
		self.assertIn("fekete-theirs", out.getvalue())
		self.assertIn("total", out.getvalue())

	def test_makespan_schedules_the_longest_first(self):
		self.assertEqual(paper2.makespan([300] * 16, 8), 600)
		self.assertEqual(paper2.makespan([3600, 1800, 1800, 1800], 2), 3600 + 1800)
		self.assertEqual(paper2.makespan([], 8), 0)


class ProfileTests(unittest.TestCase):
	def test_a_profile_refuses_an_uncommitted_tree(self):
		with patch.object(workspace, "git_state", return_value={"revision": "0" * 40, "dirty": True}):
			with self.assertRaises(SystemExit) as raised:
				paper2.main(["--profile", "tspn", "--foreground"])
		self.assertIn("committed", str(raised.exception))

	def test_smoke_and_plan_accept_an_uncommitted_tree(self):
		with tempfile.TemporaryDirectory() as tmp, \
				patch.object(workspace, "git_state", return_value={"revision": "0" * 40, "dirty": True}), \
				contextlib.redirect_stdout(io.StringIO()):
			self.assertEqual(paper2.main(["--profile", "tspn", "--smoke", "--plan", "--output", tmp]), 0)

	def test_steps_must_be_chosen(self):
		with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
			paper2.parse([])


class GomesTests(unittest.TestCase):
	TEXT = "Small_2_A\n0 0\n10 0\n4 0 0 9 0 9 9 0 9\n2\n3 4 1 6 1 5 3\n4 2 -1 3 -1 3 1 2 1\n"

	def test_the_format_is_read(self):
		item = gomes_instances.parse(self.TEXT)
		self.assertEqual((item["start"], item["target"]), ((0.0, 0.0), (10.0, 0.0)))
		self.assertEqual([len(polygon) for polygon in item["polygons"]], [3, 4])
		with self.assertRaises(ValueError):
			gomes_instances.parse(self.TEXT.replace("3 4 1", "4 4 1"))

	def test_the_validator_needs_the_ends_and_every_polygon(self):
		item = gomes_instances.parse(self.TEXT)
		ends = item["start"], item["target"], item["polygons"]
		self.assertTrue(gomes_instances.validate(*ends, [(0, 0), (4, 1), (10, 0)], 1e-7)["valid"])
		missed = gomes_instances.validate(*ends, [(0, 0), (10, 0)], 1e-7)
		self.assertFalse(missed["valid"])
		self.assertAlmostEqual(missed["max_polygon_distance"], 1.0)
		self.assertFalse(gomes_instances.validate(*ends, [(0, 0), (4, 1), (9, 0)], 1e-7)["valid"])

	def test_the_published_table_is_complete(self):
		self.assertEqual(tuple(gomes_instances.PUBLISHED), gomes_instances.SIZES)
		self.assertEqual(gomes_instances.published(60, "B"), 16061.23)


class SelectionTests(unittest.TestCase):
	def test_samples_are_seeded_and_need_enough_calls(self):
		calls = {f"case{i:03d}": i * 10 for i in range(300)}
		first = paper2.sample_cases(calls, 1000, 60, paper2.ABLATION_SEED)
		self.assertEqual(first, paper2.sample_cases(calls, 1000, 60, paper2.ABLATION_SEED))
		self.assertEqual(len(first), 60)
		self.assertTrue(all(calls[name] >= 1000 for name in first))
		self.assertEqual(paper2.sample_cases({"a": 5}, 1000, 60, 1), [])

	def test_each_ablation_variant_drops_or_adds_one_component(self):
		base = paper2.ABLATION_VARIANTS["C"]
		self.assertEqual(base, list(fekete_reference.OUR_ARGUMENTS))
		self.assertNotIn("cache", paper2.ABLATION_VARIANTS["no-cache"])
		self.assertIn("root", paper2.ABLATION_VARIANTS["no-cache"])
		self.assertNotIn("root", paper2.ABLATION_VARIANTS["no-root"])
		self.assertEqual(len(paper2.ABLATION_VARIANTS["no-root"]), len(base) - 2)
		for variant, flag in (("no-cycle-float", "--no-cycle-float"), ("no-polish", "--no-cycle-polish"),
				("no-binary-insertion", "--no-cycle-binary-insertion")):
			self.assertEqual(paper2.ABLATION_VARIANTS[variant], [*base, flag])

	def test_configurations_carry_their_gap_and_flags(self):
		paula = paper2.configuration("C", eps=1e-6, extra_arguments=("--no-hole-removal",))
		arguments = fekete_reference.our_arguments(paula)
		self.assertEqual(arguments[arguments.index("--relative-gap") + 1], repr(1e-6 / (1 + 1e-6)))
		self.assertEqual(arguments[-1], "--no-hole-removal")
		self.assertEqual(fekete_reference.our_arguments(paper2.configuration("C")), list(fekete_reference.OUR_ARGUMENTS))
		self.assertEqual(paper2.configuration("B").roots, ("OrderRoot",))
		self.assertEqual(paper2.configuration("B").threads, 1)
		self.assertTrue(fekete_reference.criteria(1.0, 1.0000009, 1e-6)["strict"])
		self.assertFalse(fekete_reference.criteria(1.0, 1.000002, 1e-6)["strict"])

	def test_gap_closed_is_the_strict_rule(self):
		self.assertTrue(paper2.gap_closed(1000.0, 1000.5, 1e-3))
		self.assertFalse(paper2.gap_closed(1000.0, 1001.5, 1e-3))
		self.assertTrue(paper2.gap_closed(0.0, 0.0, 1e-3))
		self.assertFalse(paper2.gap_closed(None, 1.0, 1e-3))


class EscalationTests(unittest.TestCase):
	def write(self, directory: Path, rows) -> None:
		directory.mkdir(parents=True)
		(directory / "runs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

	def test_an_instance_is_certified_in_the_first_phase_solved_in_every_repetition(self):
		with tempfile.TemporaryDirectory() as tmp:
			step = Path(tmp)
			self.write(step / "r300", [reference_row("a", r, True, 1 + r) for r in range(3)]
				+ [reference_row("b", 0, True), reference_row("b", 1, False), reference_row("b", 2, True)]
				+ [reference_row("c", r, False) for r in range(3)])
			# The next phase gets what some repetition left open.
			reopened = fekete_reference.unsolved_tasks(step / "r300", 1)
			self.assertEqual(sorted(task.instance for task in reopened), ["b", "c"])
			self.write(step / "r900", [reference_row("b", 0, True, 400), reference_row("c", 0, False)])
			table = paper2.instance_table(step, ["r300", "r900"])
		self.assertEqual(table["a"]["certified_in"], "r300")
		self.assertEqual(table["a"]["r300"]["median_s"], 2)
		self.assertEqual(table["b"]["certified_in"], "r900")
		self.assertIsNone(table["b"]["r300"]["median_s"])
		self.assertIsNone(table["c"]["certified_in"])
		counts = paper2.table_counts(table, ["r300", "r900"])
		self.assertEqual((counts["certified"], counts["open"]), (2, ["c"]))
		self.assertEqual(counts["solved_every_repetition_r300"], 1)

	def test_speedup_uses_instances_both_solve(self):
		ours = {"a": {"r300": {"median_s": 1.0}}, "b": {"r300": {"median_s": 2.0}}, "c": {"r300": {"median_s": None}}}
		theirs = {"a": {"r300": {"median_s": 4.0}}, "b": {"r300": {"median_s": None}}, "c": {"r300": {"median_s": 9.0}}}
		result = paper2.speedup(theirs, ours)
		self.assertEqual((result["both_solved"], result["geometric_mean"]), (1, 4.0))


class ScalingTests(unittest.TestCase):
	def test_an_order_stops_after_two_sizes_that_do_not_certify(self):
		outcomes = {5: True, 10: False, 15: True, 20: False, 25: False, 30: True}
		seen = []

		def fake(context, spec, cpus):
			size = len(spec["polygons"])
			seen.append(size)
			return {"certified": outcomes[size]}

		with tempfile.TemporaryDirectory() as tmp, patch.object(paper2, "solve", fake):
			paper2.scaling_sequence(context(tmp), "x", [[(i, 0)] for i in range(40)], 1, (5, 10, 15, 20, 25, 30),
				1.0, Path(tmp), None)
		self.assertEqual(seen, [5, 10, 15, 20, 25])

	def test_sizes_above_the_instance_are_skipped(self):
		seen = []
		with tempfile.TemporaryDirectory() as tmp, \
				patch.object(paper2, "solve", lambda c, spec, cpus: seen.append(len(spec["polygons"])) or {"certified": True}):
			paper2.scaling_sequence(context(tmp), "x", [[(i, 0)] for i in range(12)], 1, (5, 10, 15), 1.0, Path(tmp), None)
		self.assertEqual(seen, [5, 10])


if __name__ == "__main__":
	unittest.main()
