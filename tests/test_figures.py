import unittest

import pandas as pd

from scw.figures import Table, axis_top, paired_counts, size_bin


class FiguresTests(unittest.TestCase):
    def test_size_bin(self) -> None:
        cases = [
            # name, characters, expected bin
            ("empty repository", 0, "<48"),
            ("just under the first edge", 47_999, "<48"),
            ("the first edge starts the next bin", 48_000, "48–192"),  # noqa: RUF001 (en dash, as in the labels)
            ("large", 500_000, "192–768"),  # noqa: RUF001
            ("the last edge", 768_000, ">768"),
            ("huge", 40_000_000, ">768"),
        ]
        for name, characters, expected in cases:
            with self.subTest(name):
                self.assertEqual(size_bin(characters), expected)

    def test_paired_counts(self) -> None:
        # Four tasks: right under both, gained, lost, wrong under both.
        scores = pd.DataFrame({
            "task_id": ["a", "b", "c", "d"] * 2,
            "condition": ["none"] * 4 + ["bm25-2048"] * 4,
            "exact_match": [1, 0, 1, 0, 1, 1, 0, 0],
        })
        cases = [
            # Each case: its name, the condition, what it is compared against, and the expected (gained, lost).
            ("against the baseline", "bm25-2048", "none", (1, 1)),
            ("the other way round", "none", "bm25-2048", (1, 1)),
            ("against itself", "none", "none", (0, 0)),
        ]
        for name, condition, against, expected in cases:
            with self.subTest(name):
                self.assertEqual(paired_counts(scores, condition, against), expected)

    def test_axis_top(self) -> None:
        cases = [
            # name, values, expected top
            ("rounds up", [12.0, 46.6], 50),
            ("a multiple of ten stays", [20.0, 40.0], 40),
            ("below ten", [0.0, 3.2], 10),
        ]
        for name, values, expected in cases:
            with self.subTest(name):
                self.assertEqual(axis_top(pd.Series(values)), expected)

    def test_table_latex_header(self) -> None:
        cases = [
            # name, header, expected header line
            ("plain", ["Variant", "Tokens"], "Variant & Tokens \\\\"),
            ("percent is escaped", ["Variant (EM, %)", "A"], "Variant (EM, \\%) & A \\\\"),
        ]
        for name, header, expected in cases:
            with self.subTest(name):
                latex = Table("lr", header, [["x", "1"]]).latex()
                self.assertIn(expected, latex.splitlines())

    def test_table_latex_rows(self) -> None:
        cases = [
            # name, variants, expected body lines between the header's rule and the bottom rule
            ("one method", ["bm25-512", "bm25-1024"],
             ["\\texttt{bm25-512} & 1 \\\\", "\\texttt{bm25-1024} & 1 \\\\"]),
            ("rule between methods", ["none", "bm25-512", "draco-512"],
             ["\\texttt{none} & 1 \\\\", "\\midrule", "\\texttt{bm25-512} & 1 \\\\", "\\midrule",
              "\\texttt{draco-512} & 1 \\\\"]),
        ]
        for name, variants, expected in cases:
            with self.subTest(name):
                lines = Table("lr", ["Variant", "A"], [[variant, "1"] for variant in variants]).latex().splitlines()
                self.assertEqual(lines[4:-2], expected)
