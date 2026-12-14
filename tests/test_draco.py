import unittest

from helpers import make_task
from scw.retrieval import DraCoRetriever

# A small repository. The tests' prefixes call close_order(), whose return type, Receipt, is in the same file;
# Unused is never needed, so it must never be retrieved.
ORDERS = {
    "repo/shop/__init__.py": "",
    "repo/shop/orders.py": ("class Receipt:\n    def total(self):\n        return 1\n\n\n"
                            "class OrderBook:\n    def close_order(self, order_id) -> Receipt:\n"
                            "        return Receipt()\n\n\nclass Unused:\n    pass\n"),
    "repo/shop/tools.py": "def helper(x):\n    return x\n\n\ndef other(x):\n    return x\n",
    "repo/shop/money.py": "def cents(x):\n    return x * 100\n",
}


class DraCoTests(unittest.TestCase):
    def test_module_name(self) -> None:
        cases = [
            # name, path, expected module
            ("file", "repo/pkg/config.py", "repo.pkg.config"),
            ("package", "repo/pkg/__init__.py", "repo.pkg"),
            ("directory", "repo/pkg", "repo.pkg"),
        ]
        for name, path, expected in cases:
            with self.subTest(name):
                self.assertEqual(DraCoRetriever.module_name(path), expected)

    def test_is_module_path(self) -> None:
        cases = [
            # name, path, expected
            ("plain names", "repo/pkg/config.py", True),
            ("hyphens are accepted, as in the authors' walk", "nerfstudio-project_nerfstudio/a.py", True),
            ("hidden directory", "repo/.github/a.py", False),
            ("dot in a file name", "repo/a.b.py", False),
        ]
        for name, path, expected in cases:
            with self.subTest(name):
                self.assertEqual(DraCoRetriever.is_module_path(path), expected)

    def test_parse_project(self) -> None:
        cases = [
            # name, files, expected {module: path}, expected {module: sorted names}; "" is the module's own entry
            ("package lists its submodules and its __init__ definitions",
             {"repo/pkg/__init__.py": "X = 1\n", "repo/pkg/a.py": "def f():\n    pass\n"},
             {"repo": "repo", "repo.pkg": "repo/pkg/__init__.py", "repo.pkg.a": "repo/pkg/a.py"},
             {"repo": ["repo.pkg"], "repo.pkg": ["", "X", "repo.pkg.a"], "repo.pkg.a": ["", "f"]}),
            ("files in a directory that is not a module name are skipped",
             {"repo/.hidden/a.py": "def f():\n    pass\n"}, {}, {}),
        ]
        for name, files, expected_paths, expected_names in cases:
            with self.subTest(name):
                project, paths = DraCoRetriever().parse_project(files)
                self.assertEqual(paths, expected_paths)
                self.assertEqual({module: sorted(names) for module, names in project.items()}, expected_names)

    def test_query(self) -> None:
        cases = [
            # name, prefix, expected chunks as (path, score, defined names in the text)
            ("follows the dataflow to the return type's class",
             "from shop.orders import OrderBook\n\nbook = OrderBook()\nreceipt = book.close_order(1)\n",
             [("repo/shop/orders.py", 1.0, ["Receipt", "OrderBook", "close_order"])]),
            ("imports the last line does not use come after, names imported together in one chunk",
             "from shop.tools import other, helper\nfrom shop.orders import OrderBook\n\n"
             "book = OrderBook()\nreceipt = book.close_order(1)\n",
             [("repo/shop/orders.py", 1.0, ["Receipt", "OrderBook"]),
              ("repo/shop/tools.py", 0.0, ["helper", "other"])]),
            ("other imports in import order: a module imported again after another one is a new chunk",
             "from shop.tools import other\nfrom shop.money import cents\nfrom shop.tools import helper\n"
             "from shop.orders import OrderBook\n\nbook = OrderBook()\nreceipt = book.close_order(1)\n",
             [("repo/shop/orders.py", 1.0, ["Receipt", "OrderBook"]), ("repo/shop/tools.py", 0.0, ["other"]),
              ("repo/shop/money.py", 0.0, ["cents"]), ("repo/shop/tools.py", 0.0, ["helper"])]),
            ("standard library imports retrieve nothing", "import os\n\npath = os.path.join('a', 'b')\n", []),
            ("no imports retrieve nothing", "x = 1\ny = x + 1\n", []),
            ("a prefix the authors' parser cannot read retrieves nothing", "x, as the\n", []),
        ]
        for name, prefix, expected in cases:
            with self.subTest(name):
                retriever = DraCoRetriever()
                chunks = retriever.query(retriever.index(ORDERS), make_task(prefix=prefix))

                # The right files, in the right order, from the right part.
                self.assertEqual([(chunk.path, chunk.score) for chunk in chunks],
                                 [(path, score) for path, score, _ in expected])

                # Each chunk shows the expected definitions and never the unneeded one.
                for chunk, (_, _, names) in zip(chunks, expected, strict=True):
                    for defined in names:
                        self.assertIn(defined, chunk.text)
                    self.assertNotIn("Unused", chunk.text)

    def test_index_reuses_parsed_files(self) -> None:
        cases = [
            # name, files indexed first, files indexed next
            ("same files", ORDERS, ORDERS),
            ("a file changed", ORDERS, {**ORDERS, "repo/shop/money.py": "def euros(x):\n    return x\n"}),
            ("a file added", {path: text for path, text in ORDERS.items() if "money" not in path}, ORDERS),
            ("a file removed", ORDERS, {path: text for path, text in ORDERS.items() if "money" not in path}),
        ]
        for name, first, files in cases:
            with self.subTest(name):
                retriever = DraCoRetriever()
                retriever.index(first)

                # The second index equals one built from scratch.
                self.assertEqual(retriever.index(files).project, DraCoRetriever().index(files).project)

    def test_chunk_lines(self) -> None:
        retriever = DraCoRetriever()
        chunks = retriever.query(retriever.index(ORDERS), make_task(
            prefix="from shop.orders import OrderBook\n\nbook = OrderBook()\nreceipt = book.close_order(1)\n"))

        # Receipt starts on line 1 and close_order, the last definition shown, on line 7.
        self.assertEqual([(chunk.first_line, chunk.last_line) for chunk in chunks], [(1, 7)])
        self.assertFalse(chunks[0].text.startswith("# "), "the path comment is left to the shared formatter")


if __name__ == "__main__":
    unittest.main()
