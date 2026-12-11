"""Paper 1 campaign: the steps of our method alone run without Gurobi, the
corpus comes from the submodule's archive, and --plan prints step times."""

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_internal"))

import fekete_reference  # noqa: E402
import native_build  # noqa: E402
import paper1_experiments  # noqa: E402


class GurobiFreeStepsTests(unittest.TestCase):
	def test_steps_that_need_gurobi_are_refused_without_it(self):
		with patch.object(native_build, "gurobi_home", return_value=None):
			with self.assertRaises(SystemExit) as raised:
				paper1_experiments.main(["--plan", "--only", "cycles"])
		self.assertIn("cycles", str(raised.exception))
		self.assertIn("--only components", str(raised.exception))

	def test_steps_of_our_method_alone_are_accepted_without_gurobi(self):
		steps = ["build", "check", "components", "components-large", "arithmetic", "cycles-constructions", "summary"]
		self.assertTrue(set(steps) <= paper1_experiments.GUROBI_FREE_STEPS)
		argv = ["--plan", *[part for step in steps for part in ("--only", step)]]
		with patch.object(native_build, "gurobi_home", return_value=None), contextlib.redirect_stdout(io.StringIO()):
			self.assertEqual(paper1_experiments.main(argv), 0)

	def test_every_step_of_the_paper_has_a_reference_time(self):
		self.assertEqual(set(paper1_experiments.PROFILES["ctpp"]) - set(paper1_experiments.PAPER_STEP_SECONDS), set())


class CorpusArchiveTests(unittest.TestCase):
	def test_the_submodule_archive_is_used_when_it_matches(self):
		bundled = Path(paper1_experiments.__file__).resolve().parents[2] / "third_party/tspn-socg" \
			/ fekete_reference.INSTANCE_ARCHIVE
		if not bundled.is_file():
			self.skipTest("third_party/tspn-socg is not checked out")
		self.assertEqual(paper1_experiments.corpus_archive(), bundled)

	def test_another_archive_falls_back_to_the_upstream_checkout(self):
		with patch.object(fekete_reference, "INSTANCE_ARCHIVE_SHA256", "0" * 64):
			self.assertEqual(paper1_experiments.corpus_archive(), fekete_reference.instance_archive())


if __name__ == "__main__":
	unittest.main()
