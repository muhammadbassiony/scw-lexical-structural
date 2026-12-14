import csv
import random
import tempfile
import unittest
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

from helpers import PINNED_FILES, PINNED_PREFIX, InMemory, make_task, word_tokenizer
from scw.datasets import RepoSize, Task
from scw.model import Completion, ModelSettings, complete, read_completions
from scw.prompts import Prompt, PromptBuilder
from scw.report import write_report
from scw.retrieval import METHODS, conditions
from scw.run import (
    RunSettings,
    generate,
    prompts_for_target_file,
    repo_size,
    sample_by_repo,
    tasks_per_repo,
    unanswered_prompts,
)

CREATED = datetime(2026, 12, 1, tzinfo=UTC)


def completion(task_id: str, condition: str = "none", text: str = "x = 1", error: str | None = None) -> Completion:
    return Completion(task_id=task_id, condition=condition, created=CREATED, text=text, finish_reason="stop",
                      prompt_tokens=10, completion_tokens=2, reasoning_tokens=0, cost=0.001, provider="Stub",
                      seconds=0.1, error=error)


def prompt(task_id: str, condition: str = "none") -> Prompt:
    return Prompt(task_id=task_id, condition=condition, max_tokens=128, text="import os\n", prefix_tokens=2,
                  retrieved_tokens=0, chunks=[])


def lines(*completions: Completion) -> str:
    return "".join(item.model_dump_json() + "\n" for item in completions)


class UnansweredPromptsTests(unittest.TestCase):
    def test_provider_errors_are_retried_on_resume(self) -> None:
        item = prompt("a")
        settings = ModelSettings(name="m", tokenizer="t", temperature=0, seed=42, system_prompt="s")
        client = Mock()
        for reason, extra, retry in [
            ("error", {}, True), ("stop", {"error": {"message": "upstream failed"}}, True),
            ("length", {}, False), ("stop", {}, False),
        ]:
            with self.subTest(reason=reason, extra=extra):
                choice = Mock(finish_reason=reason, model_extra=extra)
                choice.message.content = "partial"
                usage = Mock(prompt_tokens=3, completion_tokens=1, completion_tokens_details=None,
                             model_extra={"cost": 0.01})
                client.chat.completions.create.return_value = Mock(choices=[choice], usage=usage, model_extra={})
                result = complete(client, settings, item)
                self.assertEqual(unanswered_prompts([item], [result]), [item] if retry else [])
                self.assertEqual((result.cost, result.completion_tokens, result.text), (0.01, 1, "partial"))

    def test_unanswered_prompts(self) -> None:
        prompts = [prompt("a"), prompt("b"), prompt("a", "bm25-512")]
        cases = [
            # name, saved completions, (task, condition) still unanswered
            ("nothing saved", [], [("a", "none"), ("b", "none"), ("a", "bm25-512")]),
            ("a success is done", [completion("a")], [("b", "none"), ("a", "bm25-512")]),
            ("a failure is retried", [completion("a", error="ReadTimeout")],
             [("a", "none"), ("b", "none"), ("a", "bm25-512")]),
            ("a success after a failure is done", [completion("a", error="ReadTimeout"), completion("a")],
             [("b", "none"), ("a", "bm25-512")]),
            ("conditions are separate", [completion("a", "bm25-512")], [("a", "none"), ("b", "none")]),
        ]
        for name, saved, expected in cases:
            with self.subTest(name):
                todo = unanswered_prompts(prompts, saved)
                self.assertEqual([(item.task_id, item.condition) for item in todo], expected)


class SampleTests(unittest.TestCase):
    def test_tasks_per_repo(self) -> None:
        seeds = range(2000)
        cases = [
            # name, tasks per repository, sample, average tasks drawn per repository over many seeds
            ("exactly proportional", {"a": 50, "b": 30, "c": 20}, 10, {"a": 5, "b": 3, "c": 2}),
            ("leftovers by chance, not by size", {"a": 2, "b": 1}, 2, {"a": 4 / 3, "b": 2 / 3}),
            ("a tie is even", {"b": 1, "a": 1}, 1, {"a": 0.5, "b": 0.5}),
            ("a small repository can be drawn", {"a": 98, "b": 1, "c": 1}, 3, {"a": 2.94, "b": 0.03, "c": 0.03}),
            ("only shares below one, as in ReccEval", {"a": 4, "b": 4, "c": 1, "d": 1}, 2,
             {"a": 0.8, "b": 0.8, "c": 0.2, "d": 0.2}),
            ("a sample as large as the dataset takes all", {"a": 3, "b": 1}, 4, {"a": 3, "b": 1}),
            ("a larger sample takes all too", {"a": 3, "b": 1}, 10, {"a": 3, "b": 1}),
        ]
        for name, counts, sample, expected in cases:
            with self.subTest(name):
                total = sum(counts.values())
                drawn = [tasks_per_repo(counts, sample, random.Random(seed)) for seed in seeds]
                for shares in drawn:
                    self.assertEqual(sum(shares.values()), min(sample, total))
                    # Each repository gets the whole part of its share, or one more.
                    self.assertTrue(all(shares[repo] - min(sample, total) * count // total in (0, 1)
                                        for repo, count in counts.items()))
                # On average every repository gets its exact share, so every task has the same chance.
                for repo, share in expected.items():
                    self.assertAlmostEqual(sum(shares[repo] for shares in drawn) / len(seeds), share, delta=0.03)

    def test_sample_by_repo(self) -> None:
        def tasks_in(repos: dict[str, int]) -> list[Task]:
            return [make_task(task_id=f"{repo}:{number}").model_copy(update={"repo": repo})
                    for repo, count in repos.items() for number in range(count)]

        repos = {"a": 60, "b": 30, "c": 10}
        cases = [
            # name, tasks, sample, tasks drawn per repository
            ("proportional to each repository's tasks", tasks_in(repos), 10, {"a": 6, "b": 3, "c": 1}),
            ("the whole dataset when the sample is larger", tasks_in(repos), 500, repos),
        ]
        for name, tasks, sample, expected in cases:
            with self.subTest(name):
                chosen = sample_by_repo(tasks, sample, seed="dataset")
                self.assertEqual(dict(Counter(task.repo for task in chosen)), expected)
                self.assertEqual(chosen, sample_by_repo(tasks, sample, seed="dataset"), "not repeatable")
                self.assertEqual(chosen, [task for task in tasks if task in chosen], "not in the tasks' order")


class RepoSizeTests(unittest.TestCase):
    def test_repo_size(self) -> None:
        cases = [
            # name, files, expected size (the test tokenizer counts whitespace-separated words)
            ("no files", {}, RepoSize(files=0, characters=0, tokens=0)),
            ("two files", {"a.py": "x = 1\n", "b.py": "def f():\n    return 2\n"},
             RepoSize(files=2, characters=6 + 22, tokens=3 + 4)),
        ]
        for name, files, expected in cases:
            with self.subTest(name):
                self.assertEqual(repo_size(files, word_tokenizer()), expected)


class RetrievalTimeTests(unittest.TestCase):
    def test_every_prompt_has_its_method_times(self) -> None:
        """index() runs once per target file and query() once per task, so every budget repeats the same values."""
        dataset = InMemory(PINNED_FILES, includes_target_file=True)
        tasks = [make_task(PINNED_PREFIX, task_id="a"), make_task(PINNED_PREFIX + "    x = 1\n", task_id="b")]
        prompts = list(prompts_for_target_file(dataset, tasks, PromptBuilder(word_tokenizer(), 2048)))
        for method in METHODS:
            with self.subTest(method.name):
                own = [prompt for prompt in prompts if prompt.condition.startswith(method.name)]
                self.assertEqual(len(own), len(tasks) * len(method.budgets))
                index_seconds = {prompt.index_seconds for prompt in own}
                query_seconds = [{prompt.query_seconds for prompt in own if prompt.task_id == task.id}
                                 for task in tasks]
                self.assertEqual([len(index_seconds)] + [len(seconds) for seconds in query_seconds], [1, 1, 1])
                self.assertNotIn(None, index_seconds.union(*query_seconds))


class CompletionsFileTests(unittest.TestCase):
    """Skipping a saved line silently would repeat calls already paid for, or score a task zero."""

    def test_read_completions(self) -> None:
        good = lines(completion("a"), completion("b", error="ReadTimeout"))
        cases = [
            # name, completions.jsonl content (None = no file), task ids read (None = the run stops)
            ("no file yet", None, []),
            ("every line is read, failures too", good, ["a", "b"]),
            ("a line cut off by an interruption is ignored", good + lines(completion("c"))[:30], ["a", "b"]),
            ("an invalid line in the middle stops the run", lines(completion("a")) + "{}\n" + good, None),
        ]
        for name, content, expected in cases:
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "completions.jsonl"
                if content is not None:
                    path.write_text(content)
                if expected is None:
                    with self.assertRaises(SystemExit):
                        read_completions(path)
                else:
                    self.assertEqual([item.task_id for item in read_completions(path)], expected)


class ResumeTests(unittest.TestCase):
    def test_generate_resumes_and_report_reads_the_folder(self) -> None:
        """One run told as a story, not a table: each step depends on the files the previous one left.

        A first attempt with one failed call, a write cut off by Ctrl+C, a resume that makes only the missing
        call, then a report rebuilt from the folder alone."""
        tasks = [make_task(task_id="a"), make_task(task_id="b")]
        names = [condition.name for condition in conditions(METHODS)]
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            settings = RunSettings(created=CREATED, sample=None, prefix_tokens=2048,
                                   model=ModelSettings(name="stub", tokenizer="stub", temperature=0, seed=42,
                                                       system_prompt="Complete the code."))
            (run_dir / "run.json").write_text(settings.model_dump_json())
            (run_dir / "tasks.jsonl").write_text("".join(task.model_dump_json() + "\n" for task in tasks))
            (run_dir / "prompts.jsonl").write_text("".join(prompt(task.id, name).model_dump_json() + "\n"
                                                           for name in names for task in tasks))

            def first_attempt(item: Prompt) -> Completion:
                if (item.task_id, item.condition) == ("b", "none"):
                    return completion("b", error="ReadTimeout")
                return completion(item.task_id, item.condition, text="    SECRET_ANSWER = 1")

            generate(run_dir, first_attempt, workers=3)
            with (run_dir / "completions.jsonl").open("a") as file:
                file.write('{"task_id": "b", "cond')  # interrupted mid-write

            asked = []

            def resumed(item: Prompt) -> Completion:
                asked.append((item.task_id, item.condition))
                return completion(item.task_id, item.condition, text="wrong()")

            generate(run_dir, resumed, workers=3)
            self.assertEqual(asked, [("b", "none")])
            self.assertEqual(len(read_completions(run_dir / "completions.jsonl")), 2 * len(names) + 1)

            write_report(run_dir)
            with (run_dir / "scores.csv").open() as file:
                scores = list(csv.DictReader(file))
            with (run_dir / "summary.csv").open() as file:
                summary = list(csv.DictReader(file))
            self.assertEqual(list(scores[0]), ["task_id", "condition", "method", "budget", "dataset", "exact_match",
                                               "edit_similarity", "id_exact_match", "id_f1", "failed",
                                               "identifier_coverage", "line_hit", "repo_files", "repo_characters",
                                               "repo_tokens"])
            self.assertEqual(list(summary[0]), ["condition", "method", "budget", "dataset", "tasks", "failed",
                                                "exact_match", "edit_similarity", "id_exact_match", "id_f1",
                                                "identifier_coverage", "without_names_to_add", "line_hits",
                                                "input_tokens", "output_tokens", "cost"])
            self.assertEqual([(row["task_id"], row["condition"], row["exact_match"], row["failed"])
                              for row in scores[:2]], [("a", "none", "1", "0"), ("b", "none", "0", "0")])
            # Both attempts at (b, none) count towards what the run cost.
            self.assertEqual(summary[0]["input_tokens"], "30")
            for name in ["report.md", "examples.md"]:
                self.assertTrue((run_dir / name).read_text().startswith("# "), name)


if __name__ == "__main__":
    unittest.main()
