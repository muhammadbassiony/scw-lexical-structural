import unittest

from helpers import PINNED_OTHER_FILES, PINNED_PREFIX, make_task
from scw.retrieval import RETRIEVAL_BUDGETS, BM25Retriever, NoRetrieval, UnrankedRetriever, conditions


class RetrievalTests(unittest.TestCase):
    def test_tokenize(self) -> None:
        cases = [
            ("identifiers and punctuation", "self.foo_bar(x1, 'a-b')", ["self", "foo_bar", "x1", "a", "b"]),
            ("nothing to index", "  ()  \n", []),
        ]
        for name, text, expected in cases:
            with self.subTest(name):
                self.assertEqual(BM25Retriever().tokenize(text), expected)

    def test_make_chunks(self) -> None:
        numbered = "\n".join(f"line{number}" for number in range(BM25Retriever.chunk_size + 2))
        cases = [
            # name, files, expected chunks as (path, first line, last line, number of lines)
            ("short file is one chunk", {"a.py": "x = 1\ny = 2\n"}, [("a.py", 1, 2, 2)]),
            ("blank lines are dropped but keep their numbers", {"a.py": "\nx = 1\n\n\n  \ny = 2\n"},
             [("a.py", 2, 6, 2)]),
            ("long file is cut without overlap", {"a.py": numbered}, [("a.py", 1, 10, 10), ("a.py", 11, 12, 2)]),
            ("file without words gives no chunk", {"a.py": "()\n"}, []),
            ("every file is chunked", {"a.py": "x = 1", "b.py": "y = 2"}, [("a.py", 1, 1, 1), ("b.py", 1, 1, 1)]),
        ]
        for name, files, expected in cases:
            with self.subTest(name):
                chunks = BM25Retriever().make_chunks(files)
                self.assertEqual([(chunk.path, chunk.first_line, chunk.last_line, len(chunk.text.splitlines()))
                                  for chunk in chunks], expected)

    def test_query(self) -> None:
        files = {
            "repo/config.py": "def load_config(path):\n    return read_yaml(path)\n",
            "repo/train.py": "def train(model):\n    model.fit()\n",
            "repo/eval.py": "def evaluate(model):\n    model.score()\n",
        }
        cases = [
            # name, prefix, files, expected paths, best first
            ("most similar chunk first", "config = load_config(path)\n", files,
             ["repo/config.py", "repo/train.py", "repo/eval.py"]),
            ("query follows the end of the prefix", "config = load_config(path)\n" + "model.fit()\n" * 10, files,
             ["repo/train.py", "repo/eval.py", "repo/config.py"]),
            ("repository without other code", "x = 1\n", {}, []),
        ]
        for name, prefix, other_files, expected in cases:
            with self.subTest(name):
                retriever = BM25Retriever()
                chunks = retriever.query(retriever.index(other_files), make_task(prefix=prefix))
                self.assertEqual([chunk.path for chunk in chunks], expected)
                self.assertEqual([chunk.score for chunk in chunks], sorted((c.score for c in chunks), reverse=True))

    def test_pinned_query_and_ranking(self) -> None:
        task = make_task(prefix=PINNED_PREFIX)
        retriever = BM25Retriever()
        self.assertEqual(retriever.query_text(task),
                         "from repo.config import load_config\ndef main(path):\n    config = load_config(path)\n"
                         "    model.fit(config)")
        train = [f"step{number} = model.fit(batch{number})" for number in range(12)]
        chunks = retriever.query(retriever.index(PINNED_OTHER_FILES), task)
        self.assertEqual([(chunk.path, chunk.text) for chunk in chunks], [
            ("repo/utils.py", "def save_config(config, path):\n    yaml.dump(config, open(path, 'w'))"),
            ("repo/config.py", "import yaml\ndef load_config(path):\n    with open(path) as handle:\n"
                               "        return yaml.safe_load(handle)"),
            ("repo/train.py", "\n".join(train[:10])),
            ("repo/train.py", "\n".join(train[10:])),
        ])
        self.assertEqual([(chunk.first_line, chunk.last_line) for chunk in chunks], [(1, 2), (1, 6), (1, 10), (11, 12)])

    def test_query_text(self) -> None:
        last_lines = "".join(f"line{number}\n" for number in range(BM25Retriever.query_length + 3))
        cases = [
            # name, prefix, expected query
            ("short prefix is the whole query", "x = 1\ny = 2\n", "x = 1\ny = 2"),
            ("blank lines do not count", "x = 1\n\n   \ny = 2\n", "x = 1\ny = 2"),
            ("only the last lines", last_lines,
             "\n".join(f"line{number}" for number in range(3, BM25Retriever.query_length + 3))),
        ]
        for name, prefix, expected in cases:
            with self.subTest(name):
                self.assertEqual(BM25Retriever().query_text(make_task(prefix=prefix)), expected)

    def test_unranked(self) -> None:
        many = {f"repo/m{number}.py": f"value{number} = {number}" for number in range(60)}
        cases = [
            # name, files, task ids, expected number of chunks
            ("fewer candidates than the cap: all of them", PINNED_OTHER_FILES, ["a", "b"], 4),
            ("more candidates than the cap: BM25's 50", many, ["a", "b"], BM25Retriever.max_chunks),
            ("repository without other code", {}, ["a"], 0),
        ]
        for name, files, task_ids, expected in cases:
            with self.subTest(name):
                retriever = UnrankedRetriever()
                pool = BM25Retriever().make_chunks(files)
                orders = [retriever.query(retriever.index(files), make_task(task_id=task_id)) for task_id in task_ids]
                for chunks in orders:
                    self.assertEqual(len(chunks), expected)
                    self.assertTrue(set(chunks) <= set(pool), "only BM25's candidates")
                    self.assertEqual(len(set(chunks)), len(chunks), "no chunk twice")
                # The same task always gets the same order, whatever was asked before.
                self.assertEqual(retriever.query(retriever.index(files), make_task(task_id=task_ids[0])), orders[0])
                if expected > 1:
                    self.assertNotEqual(orders[0], orders[1], "another task, another order")

    def test_baseline_retrieves_nothing(self) -> None:
        retriever = NoRetrieval()
        self.assertEqual(retriever.query(retriever.index(PINNED_OTHER_FILES), make_task(prefix=PINNED_PREFIX)), [])

    def test_conditions(self) -> None:
        cases = [
            # name, methods, expected conditions as (name, budget)
            ("the baseline runs once, without a budget", [NoRetrieval()], [("none", 0)]),
            ("a retrieval method runs at every budget", [BM25Retriever()],
             [(f"bm25-{budget}", budget) for budget in RETRIEVAL_BUDGETS]),
            ("the baseline comes first", [NoRetrieval(), BM25Retriever()],
             [("none", 0)] + [(f"bm25-{budget}", budget) for budget in RETRIEVAL_BUDGETS]),
        ]
        for name, methods, expected in cases:
            with self.subTest(name):
                self.assertEqual([(condition.name, condition.budget) for condition in conditions(methods)], expected)


if __name__ == "__main__":
    unittest.main()
