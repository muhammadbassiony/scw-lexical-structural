import unittest

from scw.scoring import (
    Score,
    by_coverage,
    identifier_match,
    identifiers,
    paired,
    relevance,
    score,
    strip_fence,
    summarise,
)


class ScoringTests(unittest.TestCase):
    def test_score(self) -> None:
        cases = [
            # name, reference, completion, exact match, edit similarity
            ("identical", "x = 1", "x = 1", True, 1.0),
            ("indentation ignored", "    x = 1", "x = 1", True, 1.0),
            ("extra lines after a line target ignored", "x = 1", "x = 1\ny = 2", True, 1.0),
            ("leading blank line ignored", "x = 1", "\nx = 1", True, 1.0),
            ("markdown fence removed", "x = 1", "```python\nx = 1\n```", True, 1.0),
            ("multiline target", "f(\n    a,\n)", "f(\na,\n)\nprint()", True, 1.0),
            ("multiline target cut short", "f(\n    a,\n)", "f(", False, 2 / 7),
            ("one wrong character", "abcd", "abcx", False, 0.75),
            ("empty completion", "x = 1", "", False, 0.0),
            ("pinned: one line, two edits", "    return yaml.safe_load(handle)", "return yaml.load(handle)",
             False, 24 / 29),
            ("pinned: multiline, one wrong name", "f(\n    a,\n    b,\n)", "f(\n  a,\n  c,\n)\nmore()", False, 0.9),
            ("pinned: indented code in a fence", "x = 1", "```python\n    x = 1\n```", True, 1.0),
            ("mid-line reference: the rest of the line", "getcwd()", "getcwd()\nprint(x)", True, 1.0),
            ("mid-line reference: the whole line repeated", "getcwd()", "x = os.getcwd()", False, 8 / 15),
        ]
        for name, reference, completion, exact_match, edit_similarity in cases:
            with self.subTest(name):
                actual_match, actual_similarity, scored = score(reference, completion)
                self.assertEqual(actual_match, exact_match)
                self.assertAlmostEqual(actual_similarity, edit_similarity)
                # The text the report shows as scored must agree with exact match.
                reference_lines = "\n".join(line.strip() for line in reference.splitlines() if line.strip())
                self.assertEqual(scored == reference_lines, exact_match)

    def test_strip_fence(self) -> None:
        cases = [
            ("no fence", "x = 1", "x = 1"),
            ("python fence", "```python\nx = 1\n```", "x = 1"),
            ("bare fence", "```\nx = 1\ny = 2\n```\n", "x = 1\ny = 2"),
            ("unclosed fence from a cut-off answer", "```python\nx = 1", "x = 1"),
            ("fence only", "```", ""),
        ]
        for name, text, expected in cases:
            with self.subTest(name):
                self.assertEqual(strip_fence(text), expected)


    def test_identifiers(self) -> None:
        cases = [
            # name, code, expected names in order
            ("names in order, with repeats", "x = f(x, y.z)", ["x", "f", "x", "y", "z"]),
            ("string contents are not names", 'post(url + "/messages", \'id\')', ["post", "url"]),
            ("keywords are dropped, None too; True and False are kept, as the authors do",
             "if a is not None: return True", ["a", "True"]),
            ("numbers are not names", "x = 2 + 3.5e10", ["x"]),
        ]
        for name, code, expected in cases:
            with self.subTest(name):
                self.assertEqual(identifiers(code), expected)

    def test_identifier_match(self) -> None:
        reference = 'post(self.url + "/messages", message)'
        cases = [
            # name, reference, compared answer lines, expected ID.EM, expected F1
            ("other arguments, the same names", reference, "post(self.url, message)", True, 1.0),
            ("one wrong name", reference, 'send(self.url + "/messages", message)', False, 0.75),
            ("same names in another order", "f(a, b)", "f(b, a)", False, 1.0),
            ("comments are not compared", "x = 1  # set x", "x = 2", True, 1.0),
            ("floor division is not a comment", "x = a // b", "x = a", False, 0.8),
            ("no names in either: ID.EM 1, F1 0, as the authors compute", "1", "2", True, 0.0),
            ("empty answer", reference, "", False, 0.0),
        ]
        for name, expected_reference, compared, expected_match, expected_f1 in cases:
            with self.subTest(name):
                id_exact_match, id_f1 = identifier_match(expected_reference, compared)
                self.assertEqual(id_exact_match, expected_match)
                self.assertAlmostEqual(id_f1, expected_f1)

    def test_relevance(self) -> None:
        reference = "resp = client.post(url)"
        prefix = "client = Client()\nurl = '/messages'\n"
        cases = [
            # name, reference, prefix, retrieved code, expected coverage, expected line hit
            ("half of the names to add are shown", reference, prefix, "def post(self, url):", 0.5, False),
            ("all shown, and the line itself", reference, prefix, "resp = client.post(url)\nreturn resp", 1.0, True),
            ("names only inside a word do not count", reference, prefix, "respond = poster", 0.0, False),
            ("nothing retrieved", reference, prefix, "", 0.0, False),
            ("the prefix already holds every name", "client.post(url)", prefix + "client.post(url)\n",
             "client.post(url)", None, True),
            ("an apostrophe in a comment hides no names", reference,
             "# don't touch this\n" + prefix + "# it's fine\n", "def post(self, url):", 0.5, False),
            ("names only in a prefix comment are still to add", reference, "# call client.post(url)\n",
             "client.post(url)", 0.75, False),
            ("names only in a retrieved comment are not shown", reference, prefix, "# post(url)", 0.0, False),
            ("a line hit is a whole line, not part of one", "return", "", "returned = x", None, False),
            ("a line hit ignores indentation", reference, prefix, "    resp = client.post(url)", 1.0, True),
            # ReccEval: the cursor is inside a line (aamaze/aamaze-0.3.3/aamaze/graphics/app.py).
            ("a name split by the cursor is needed whole", "data_structures()", "self.maze_solver.setup_",
             "    def setup_data_structures(self):", 1.0, False),
            ("half of a split name is not the name", "data_structures()", "self.maze_solver.setup_",
             "data_structures = []", 0.0, False),
            ("a mid-line line hit is the cursor's whole line", "getcwd()", "import os\nx = os.",
             "x = os.getcwd()", 1.0, True),
            ("the rest of a line alone is no line hit", "getcwd()", "import os\nx = os.", "getcwd()", 1.0, False),
        ]
        for name, expected_reference, shown_prefix, retrieved, expected_coverage, expected_hit in cases:
            with self.subTest(name):
                self.assertEqual(relevance(expected_reference, shown_prefix, retrieved),
                                 (expected_coverage, expected_hit))

    def test_summarise_and_paired(self) -> None:
        def row(task_id: str, condition: str, exact_match: bool, edit_similarity: float, failed: bool = False) -> Score:
            return Score(task_id, condition, "repoeval-line", exact_match, edit_similarity, exact_match,
                         edit_similarity, failed, coverage=None, line_hit=False)

        scores = [row("a", "none", True, 1.0), row("b", "none", False, 0.5), row("c", "none", True, 1.0),
                  row("d", "none", False, 0.0, failed=True),
                  row("a", "bm25-512", True, 1.0), row("b", "bm25-512", True, 1.0), row("c", "bm25-512", False, 0.5),
                  row("d", "bm25-512", False, 0.2)]
        summaries = summarise(scores)
        compared = paired(scores)
        cases = [
            # name, actual, expected
            ("one summary per condition and dataset", [(s.condition, s.dataset) for s in summaries],
             [("none", "repoeval-line"), ("bm25-512", "repoeval-line")]),
            ("failed calls are counted", (summaries[0].tasks, summaries[0].failed), (4, 1)),
            ("means include failed calls as zero", (summaries[0].exact_match, summaries[0].edit_similarity),
             (0.5, 0.625)),
            ("only other conditions are paired", [(p.condition, p.dataset) for p in compared],
             [("bm25-512", "repoeval-line")]),
            ("paired flips against the baseline", tuple(compared[0][2:6]), (1, 1, 1, 1)),
            ("mean edit similarity change", round(compared[0].edit_similarity_change, 3), 0.05),
        ]
        for name, actual, expected in cases:
            with self.subTest(name):
                self.assertEqual(actual, expected)

    def test_relevance_summaries(self) -> None:
        def row(task_id: str, coverage: float | None, exact_match: bool, line_hit: bool = False) -> Score:
            return Score(task_id, "bm25-512", "repoeval-line", exact_match, float(exact_match), exact_match,
                         float(exact_match), failed=False, coverage=coverage, line_hit=line_hit)

        scores = [row("a", 0.0, False), row("b", 0.5, True), row("c", 1.0, True, line_hit=True), row("d", 1.0, False),
                  row("e", None, True)]
        summary = summarise(scores)[0]
        bins = {(b.coverage, b.tasks, b.exact_match) for b in by_coverage(scores)}
        cases = [
            # name, actual, expected
            ("coverage averages only the tasks with names to add", summary.coverage, 0.625),
            ("tasks without names to add are counted", summary.without_names_to_add, 1),
            ("line hits are a share of all tasks", summary.line_hits, 0.2),
            ("answers by coverage, without the task that had nothing to add", bins,
             {("none", 1, 0.0), ("partial", 1, 1.0), ("full", 2, 0.5)}),
        ]
        for name, actual, expected in cases:
            with self.subTest(name):
                self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
