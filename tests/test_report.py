import unittest

from helpers import make_task
from scw.prompts import Prompt
from scw.report import control_sections, empty_retrieval_section, timing_section
from scw.retrieval import METHODS, conditions
from scw.scoring import Score


class ReportTests(unittest.TestCase):
    def test_control_sections(self) -> None:
        def row(task_id: str, condition: str, exact_match: bool) -> Score:
            return Score(task_id, condition, "repoeval-line", exact_match, float(exact_match), exact_match,
                         float(exact_match), failed=False, coverage=None, line_hit=False)

        # unranked-1024 is right on both tasks, so pairing bm25-512 with any budget but its own would show losses.
        scores = [row("a", "bm25-512", True), row("b", "bm25-512", False),
                  row("a", "unranked-512", False), row("b", "unranked-512", False),
                  row("a", "bm25-1024", False), row("b", "bm25-1024", False),
                  row("a", "unranked-1024", True), row("b", "unranked-1024", True)]
        rows = {cells[0]: cells[2:4] for line in control_sections(scores, conditions(METHODS))
                if (cells := line.strip("| ").split(" | "))[0].startswith("bm25-")}
        cases = [
            # name, condition, expected gained and lost
            ("a gain against the control of the same budget", "bm25-512", ["1", "0"]),
            ("losses against the control of the same budget", "bm25-1024", ["0", "2"]),
        ]
        for name, condition, expected in cases:
            with self.subTest(name):
                self.assertEqual(rows[condition], expected)
        self.assertEqual(len(rows), 2, "no row for budgets without scores, none for unranked against itself")

    def test_empty_retrieval_section(self) -> None:
        def prompt(task_id: str, condition: str, retrieved_tokens: int) -> Prompt:
            return Prompt(task_id=task_id, condition=condition, max_tokens=128, text="", prefix_tokens=0,
                          retrieved_tokens=retrieved_tokens, chunks=[])

        def row(task_id: str, condition: str, exact_match: bool) -> Score:
            return Score(task_id, condition, "repoeval-line", exact_match, float(exact_match), exact_match,
                         float(exact_match), failed=False, coverage=None, line_hit=False)

        # DraCo retrieves for a and b at 2,048 and for a alone at 512; c is right without retrieval, so counting it
        # would pull both changes down.
        tasks = [make_task(task_id="a"), make_task(task_id="b"), make_task(task_id="c")]
        prompts = [prompt("a", "draco-512", 10), prompt("b", "draco-512", 0), prompt("c", "draco-512", 0),
                   prompt("a", "draco-2048", 10), prompt("b", "draco-2048", 10), prompt("c", "draco-2048", 0),
                   prompt("a", "bm25-2048", 10), prompt("b", "bm25-2048", 10), prompt("c", "bm25-2048", 10)]
        scores = [row("a", "none", False), row("b", "none", True), row("c", "none", True),
                  row("a", "draco-2048", True), row("b", "draco-2048", True), row("c", "draco-2048", True),
                  row("a", "bm25-2048", False), row("b", "bm25-2048", False), row("c", "bm25-2048", True)]
        lines = empty_retrieval_section(tasks, prompts, scores, conditions(METHODS))
        rows = [line.strip("| ").split(" | ") for line in lines if line.startswith("| repoeval-line")]
        cases = [
            # name, table row, expected cells
            ("empty retrievals per budget; budgets without prompts count none", rows[0],
             ["repoeval-line", "3", "2", "0", "1", "0"]),
            ("changes on the tasks where draco-2048 retrieved something", rows[1],
             ["repoeval-line", "2", "0.500", "+50.0", "-50.0"]),
        ]
        for name, got, expected in cases:
            with self.subTest(name):
                self.assertEqual(got, expected)
        self.assertEqual(len(rows), 2)

    def test_timing_section(self) -> None:
        def prompt(task_id: str, condition: str, index_seconds: float | None, query_seconds: float | None) -> Prompt:
            return Prompt(task_id=task_id, condition=condition, max_tokens=128, text="", prefix_tokens=0,
                          retrieved_tokens=0, chunks=[], index_seconds=index_seconds, query_seconds=query_seconds)

        # Tasks a and b complete the same file (one index), c another; every budget repeats its task's values.
        tasks = [make_task(task_id="a"), make_task(task_id="b"),
                 make_task(task_id="c").model_copy(update={"path": "repo/c.py"})]
        prompts = [prompt("a", "bm25-512", 1.0, 0.001), prompt("a", "bm25-1024", 1.0, 0.001),
                   prompt("b", "bm25-512", 1.0, 0.002), prompt("b", "bm25-1024", 1.0, 0.002),
                   prompt("c", "bm25-512", 3.0, 0.006), prompt("c", "bm25-1024", 3.0, 0.006)]
        cases = [
            # name, prompts, expected table rows (dataset, method, target files, median index ms, tasks,
            # median query ms, total s)
            ("each index and query counted once", prompts,
             [["repoeval-line", "bm25", "2", "2,000.0", "3", "2.0", "4.01"]]),
            ("no section for runs without timings", [prompt("a", "none", None, None)], []),
        ]
        for name, given, expected in cases:
            with self.subTest(name):
                lines = timing_section(tasks, given, conditions(METHODS))
                rows = [line.strip("| ").split(" | ") for line in lines if line.startswith("| repoeval-line")]
                self.assertEqual(rows, expected)
