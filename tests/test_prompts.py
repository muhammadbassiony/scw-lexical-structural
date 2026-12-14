import unittest

from helpers import PINNED_OTHER_FILES, PINNED_PREFIX, make_task, word_tokenizer
from scw.prompts import FRAGMENT, HEADER, PromptBuilder, cut_left, cut_right, format_chunks, retrieved_code
from scw.retrieval import BM25Retriever, Chunk, Condition, NoRetrieval

OTHER_FILE = {"repo/b.py": "def helper(value):\n    return value\n"}


def bm25_chunks(prefix: str, files: dict[str, str]) -> list[Chunk]:
    retriever = BM25Retriever()
    return retriever.query(retriever.index(files), make_task(prefix=prefix))


def condition(budget: int) -> Condition:
    if budget == 0:
        return Condition("none", NoRetrieval(), 0)
    return Condition(f"bm25-{budget}", BM25Retriever(), budget)


class PromptTests(unittest.TestCase):
    def test_cut(self) -> None:
        cases = [
            # name, text, limit, cut, expected
            ("short text kept whole", "a b c", 5, cut_left, "a b c"),
            ("exactly at the limit", "a b c", 3, cut_right, "a b c"),
            ("left keeps the end", "a b\n  c d", 2, cut_left, "c d"),
            ("left keeps whitespace between kept tokens", "a b\n    c", 2, cut_left, "b\n    c"),
            ("right keeps the start", "a b\n  c d", 2, cut_right, "a b"),
            ("empty text", "", 3, cut_left, ""),
            ("a zero limit keeps nothing", "a b c", 0, cut_right, ""),
        ]
        for name, text, limit, cut, expected in cases:
            with self.subTest(name):
                self.assertEqual(cut(word_tokenizer(), text, limit), expected)

    def test_format_chunks(self) -> None:
        cases = [
            ("no chunks, no text", [], ""),
            ("code becomes comments under its path", [Chunk("repo/b.py", 1, 2, "x = 1\n    y = 2")],
             "# Here are some relevant code fragments from other files of the repo:\n\n"
             "# the below code fragment can be found in:\n# repo/b.py\n# x = 1\n#     y = 2\n\n"),
        ]
        for name, chunks, expected in cases:
            with self.subTest(name):
                self.assertEqual(format_chunks(chunks), expected)

    def test_retrieved_code(self) -> None:
        prefix = "x = helper(1)\n"
        chunks = [Chunk("repo/b.py", 1, 2, "def helper(value):\n    # the value as is\n    return value"),
                  Chunk("repo/config.py", 4, 4, "DEBUG = True")]
        formatted = format_chunks(chunks)
        second_path = formatted.rindex(FRAGMENT) + len(FRAGMENT)  # where the second chunk's path line starts
        cases = [
            # name, prompt text, expected code
            ("nothing retrieved", prefix, ""),
            ("header and path lines removed, comment marks dropped", format_chunks(chunks) + "\n" + prefix,
             "def helper(value):\n    # the value as is\n    return value\n\nDEBUG = True\n\n"),
            ("cut inside the line before a path", format_chunks(chunks)[:-40] + "\n" + prefix,
             "def helper(value):\n    # the value as is\n    return value\n\n"),
            ("cut inside a path", format_chunks(chunks)[:-25] + "\n" + prefix,
             "def helper(value):\n    # the value as is\n    return value\n\n"),
            ("cut right after the line before a path", formatted[:second_path] + "\n" + prefix,
             "def helper(value):\n    # the value as is\n    return value\n\n"),
            ("cut right after the # of a path", formatted[:second_path + 1] + "\n" + prefix,
             "def helper(value):\n    # the value as is\n    return value\n\n"),
            ("cut inside code", format_chunks(chunks)[:-6] + "\n" + prefix,
             "def helper(value):\n    # the value as is\n    return value\n\nDEBUG = "),
        ]
        for name, text, expected in cases:
            with self.subTest(name):
                self.assertEqual(retrieved_code(text, prefix), expected)

    def test_build(self) -> None:
        long_prefix = "word " * 30
        cases = [
            # name, prefix, other files, retrieval budget (0 = none), prefix tokens, retrieved tokens
            ("baseline sends only the prefix", "x = helper(1)\n", {}, 0, 3, 0),
            ("baseline cuts a long prefix to its budget", long_prefix, {}, 0, 20, 0),
            ("bm25 puts retrieved code before the prefix", "x = helper(1)\n", OTHER_FILE, 40, 3, 30),
            ("a smaller budget cuts the end of the retrieved code", "x = helper(1)\n", OTHER_FILE, 24, 3, 24),
            ("bm25 with nothing to retrieve equals the baseline", "x = helper(1)\n", {}, 40, 3, 0),
        ]
        for name, prefix, files, budget, prefix_tokens, retrieved_tokens in cases:
            with self.subTest(name):
                task = make_task(prefix=prefix)
                prompt = PromptBuilder(word_tokenizer(), 20).build(task, condition(budget), bm25_chunks(prefix, files))
                self.assertEqual((prompt.prefix_tokens, prompt.retrieved_tokens), (prefix_tokens, retrieved_tokens))
                self.assertEqual("# repo/b.py" in prompt.text, retrieved_tokens > 0)
                # The prompt always ends with the code right before the cursor.
                self.assertTrue(prompt.text.endswith(prefix[-10:]))
                # The expected answer must never reach the model.
                self.assertNotIn("SECRET_ANSWER", prompt.text)
                self.assertEqual(prompt.max_tokens, 128)  # repoeval-line's output limit

    def test_exact_layout(self) -> None:
        # Pins the CrossCodeEval layout character for character; a change here changes every prompt.
        prefix = "def total(items):\n    for item in items:\n"
        files = {"repo/b.py": "TAX = 0.2\n\n\ndef helper(item):\n    return item * TAX\n"}
        cases = [
            # name, other files, retrieval budget (0 = none), expected user message
            ("baseline is the prefix alone", {}, 0, prefix),
            ("bm25: chunks as comments, blank lines dropped, then the prefix", files, 1024, """\
# Here are some relevant code fragments from other files of the repo:

# the below code fragment can be found in:
# repo/b.py
# TAX = 0.2
# def helper(item):
#     return item * TAX


""" + prefix),
        ]
        for name, files, budget, expected in cases:
            with self.subTest(name):
                task = make_task(prefix=prefix)
                builder = PromptBuilder(word_tokenizer(), 2048)
                self.assertEqual(builder.build(task, condition(budget), bm25_chunks(prefix, files)).text, expected)

    def test_pinned_prompts(self) -> None:
        """The exact text sent at fixed budgets, with the prefix cut to its last 6 tokens."""
        prefix = "def main(path):\n    config = load_config(path)\n    model.fit(config)\n"
        everything = HEADER + """\
# the below code fragment can be found in:
# repo/utils.py
# def save_config(config, path):
#     yaml.dump(config, open(path, 'w'))

# the below code fragment can be found in:
# repo/config.py
# import yaml
# def load_config(path):
#     with open(path) as handle:
#         return yaml.safe_load(handle)

# the below code fragment can be found in:
# repo/train.py
""" + "".join(f"# step{number} = model.fit(batch{number})\n" for number in range(10)) + """
# the below code fragment can be found in:
# repo/train.py
# step10 = model.fit(batch10)
# step11 = model.fit(batch11)

"""
        cases = [
            # name, retrieval budget (0 = none), retrieved tokens, expected user message, shown chunks (path, cut)
            ("no retrieval", 0, 0, prefix, []),
            ("cut inside the first header", 15, 15, HEADER + "# the\n" + prefix, [("repo/utils.py", True)]),
            ("cut inside the second chunk's header", 40, 40,
             everything[:everything.index("# repo/config.py") - len(" in:\n")] + "\n" + prefix,
             [("repo/utils.py", False), ("repo/config.py", True)]),
            ("everything fits", 4096, 127, everything + "\n" + prefix,
             [("repo/utils.py", False), ("repo/config.py", False), ("repo/train.py", False),
              ("repo/train.py", False)]),
        ]
        for name, budget, retrieved_tokens, expected, shown in cases:
            with self.subTest(name):
                task = make_task(prefix=PINNED_PREFIX)
                chunks = bm25_chunks(PINNED_PREFIX, PINNED_OTHER_FILES) if budget else []
                prompt = PromptBuilder(word_tokenizer(), 6).build(task, condition(budget), chunks)
                self.assertEqual(prompt.text, expected)
                self.assertEqual((prompt.prefix_tokens, prompt.retrieved_tokens), (6, retrieved_tokens))
                self.assertEqual([(chunk.path, chunk.cut) for chunk in prompt.chunks], shown)


if __name__ == "__main__":
    unittest.main()
