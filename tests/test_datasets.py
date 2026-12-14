import hashlib
import io
import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from helpers import InMemory
from scw.datasets import LongCodeArena, ReccEval, RepoEval, Task, fetch


def repoeval_row(path: list[str], line: int, prompt: str, target: str) -> str:
    return json.dumps({"prompt": prompt, "metadata": {
        "task_id": "repo/0", "ground_truth": target, "fpath_tuple": path,
        "context_start_lineno": 0, "line_no": line}})


class RepoEvalTests(unittest.TestCase):
    def test_tasks_and_repo_files(self) -> None:
        line_rows = [repoeval_row(["repo", "a.py"], 2, "import os\nx = 1", "    y = 2")]
        api_rows = [repoeval_row(["repo", "pkg", "b.py"], 1, "import os", "f(\n    1,\n)"),
                    # A repeated row must not create a second task.
                    repoeval_row(["repo", "pkg", "b.py"], 1, "import os", "f(\n    1,\n)")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "datasets").mkdir()
            (root / "repositories").mkdir()
            with zipfile.ZipFile(root / "datasets/datasets.zip", "w") as archive:
                archive.writestr("line_level_completion_4k_context_codex.test.jsonl", "\n".join(line_rows))
                archive.writestr("api_level_completion_4k_context_codex.test.jsonl", "\n".join(api_rows))
            with zipfile.ZipFile(root / "repositories/line_and_api_level.zip", "w") as archive:
                archive.writestr("repo/a.py", "a = 1\n")
                archive.writestr("repo/pkg/b.py", "b = 2\n")
                archive.writestr("repo/README.md", "not python")
                archive.writestr("repo/binary.py", b"\xff\xfe not utf8")
                archive.writestr("other_repo/c.py", "c = 3\n")
            line, api = RepoEval("line", root), RepoEval("api", root)
            found = [(line, line.tasks()), (api, api.tasks())]

            cases = [
                # dataset, output limit, expected tasks
                ("repoeval-line", 128, [("repoeval-line:repo/a.py:2", "repo/a.py", 2, "import os\nx = 1\n",
                                         "    y = 2")]),
                ("repoeval-api", 512, [("repoeval-api:repo/pkg/b.py:1", "repo/pkg/b.py", 1, "import os\n",
                                        "f(\n    1,\n)")]),
            ]
            for (dataset, tasks), (name, output_tokens, expected) in zip(found, cases, strict=True):
                with self.subTest(name):
                    self.assertEqual((dataset.name, dataset.output_tokens), (name, output_tokens))
                    self.assertEqual(tasks, [Task(id=task_id, dataset=name, repo="repo", path=path, line=line_no,
                                                  snapshot="repo", prefix=prefix, reference=reference)
                                             for task_id, path, line_no, prefix, reference in expected])
                    # Only readable Python files of the snapshot's own repository, keyed like Task.path.
                    files = {"repo/a.py": "a = 1\n", "repo/pkg/b.py": "b = 2\n"}
                    self.assertEqual(dataset.repo_files("repo"), files)
                    # The finished repository already holds the task's own file.
                    self.assertEqual(dataset.whole_repository(tasks[0]), files)


class LongCodeArenaTests(unittest.TestCase):
    def test_tasks_and_repo_files(self) -> None:
        rows = [
            {"repo": "owner__repo",
             "completion_file": {"filename": "pkg/a.py", "content": "import os\nx = 1\n    y = 2\n"},
             "completion_lines": {"inproject": [2, 0], "infile": [1]},
             "repo_snapshot": {"filename": ["pkg/b.py", "README.md"], "content": ["b = 2\n", "not python"]}},
            {"repo": "owner__repo",
             "completion_file": {"filename": "c.py", "content": "z = 3"},
             "completion_lines": {"inproject": [0], "infile": []},
             "repo_snapshot": {"filename": ["pkg/a.py"], "content": ["later snapshot\n"]}},
        ]
        shard = "test-00000-of-00001.parquet"  # the small set's only file
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "small_context").mkdir()
            pq.write_table(pa.Table.from_pylist(rows), Path(directory) / "small_context" / shard)
            dataset = LongCodeArena("small", Path(directory))
            tasks = dataset.tasks()
            files = [(dataset.repo_files(task.snapshot), dataset.whole_repository(task)) for task in tasks]

        first_file = {"pkg/b.py": "b = 2\n", "pkg/a.py": "import os\nx = 1\n    y = 2\n"}
        cases = [
            # id, path, line, prefix, reference, snapshot, files, whole repository (snapshot + completion file);
            # only `inproject` lines, in line order
            (f"lca-inproject-small:{shard}:0:0", "pkg/a.py", 0, "", "import os", f"{shard}:0",
             {"pkg/b.py": "b = 2\n"}, first_file),
            (f"lca-inproject-small:{shard}:0:2", "pkg/a.py", 2, "import os\nx = 1\n", "    y = 2", f"{shard}:0",
             {"pkg/b.py": "b = 2\n"}, first_file),
            (f"lca-inproject-small:{shard}:1:0", "c.py", 0, "", "z = 3", f"{shard}:1",
             {"pkg/a.py": "later snapshot\n"}, {"pkg/a.py": "later snapshot\n", "c.py": "z = 3"}),
        ]
        self.assertEqual(len(tasks), len(cases))
        for task, (task_files, whole), (task_id, path, line, prefix, reference, snapshot, expected_files,
                                         expected_whole) in zip(tasks, files, cases, strict=True):
            with self.subTest(task_id):
                self.assertEqual(task, Task(id=task_id, dataset="lca-inproject-small", repo="owner__repo",
                                            path=path, line=line, snapshot=snapshot, prefix=prefix,
                                            reference=reference))
                self.assertEqual(task_files, expected_files)
                self.assertEqual(whole, expected_whole)

    def test_size_sets(self) -> None:
        """Names and files of each size set; medium has no size in its name."""
        root = "https://huggingface.co/datasets/JetBrains-Research/lca-project-level-code-completion/resolve/" \
               "1cdf62335c3c30b3b887498fdf2127e39e01b785/data"
        cases = [
            # size, name, files, last file's URL
            ("small", "lca-inproject-small", 1, f"{root}/small_context/test-00000-of-00001.parquet"),
            ("medium", "lca-inproject", 2, f"{root}/medium_context/test-00001-of-00002.parquet"),
            ("large", "lca-inproject-large", 6, f"{root}/large_context/test-00005-of-00006.parquet"),
            ("huge", "lca-inproject-huge", 11, f"{root}/huge_context/test-00010-of-00011.parquet"),
        ]
        for size, name, count, last_url in cases:
            with self.subTest(size):
                dataset = LongCodeArena(size)
                downloads = dataset.downloads()
                self.assertEqual(dataset.name, name)
                self.assertEqual(len(downloads), count)
                self.assertEqual(list(downloads.values())[-1], last_url)
                self.assertTrue(all(path.parent == Path(f"datasets/long-code-arena/data/{size}_context")
                                    for path in downloads))

class ReccEvalTests(unittest.TestCase):
    def test_tasks_and_repo_files(self) -> None:
        rows = [
            {"pkg": "pkg", "fpath": "pkg/pkg-1.0/pkg/a.py", "input": "import os\nx = os.", "gt": "getcwd()"},
            # A package folder with several entries is itself the project root.
            {"pkg": "flat", "fpath": "flat/main.py", "input": "y", "gt": " = 2"},
            # A single folder is the root even without a version in its name, as the authors take it.
            {"pkg": "solo", "fpath": "solo/solo/run.py", "input": "go", "gt": "()"},
        ]
        archive_files = {
            "Source_Code/pkg/pkg-1.0/pkg/a.py": b"import os\r\nx = os.getcwd()\r\n",  # Windows line endings
            "Source_Code/pkg/pkg-1.0/pkg/b.py": b"b = 2\n",
            "Source_Code/pkg/pkg-1.0/README.md": b"not python",
            "Source_Code/pkg/pkg-1.0/pkg/binary.py": b"\xff\xfe not utf8",
            "Source_Code/flat/main.py": b"y = 2\n",
            "Source_Code/flat/util.py": b"z = 3\n",
            "Source_Code/solo/solo/run.py": b"go()\n",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "metadata.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            with tarfile.open(root / "Source_Code.tar.gz", "w:gz") as archive:
                for name, data in archive_files.items():
                    member = tarfile.TarInfo(name)
                    member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
            dataset = ReccEval(root)
            tasks = dataset.tasks()
            files = [dataset.repo_files(task.snapshot) for task in tasks]
            other_files = [dataset.other_files(task) for task in tasks]
            whole = [dataset.whole_repository(task) for task in tasks]

        cases = [
            # name, id, repo and snapshot, path, line, prefix, reference, Python files, other files
            ("paths start below the version folder", "recceval:pkg/pkg-1.0/pkg/a.py", "pkg", "pkg/a.py", 1,
             "import os\nx = os.", "getcwd()",
             {"pkg/a.py": "import os\nx = os.getcwd()\n", "pkg/b.py": "b = 2\n"}, {"pkg/b.py": "b = 2\n"}),
            ("several entries: the package folder is the root", "recceval:flat/main.py", "flat", "main.py", 0, "y",
             " = 2", {"main.py": "y = 2\n", "util.py": "z = 3\n"}, {"util.py": "z = 3\n"}),
            ("a single folder is the root", "recceval:solo/solo/run.py", "solo", "run.py", 0, "go", "()",
             {"run.py": "go()\n"}, {}),
        ]
        self.assertEqual(len(tasks), len(cases))
        for task, task_files, task_other_files, task_whole, (
                name, task_id, snapshot, path, line, prefix, reference, expected_files,
                expected_other_files) in zip(tasks, files, other_files, whole, cases, strict=True):
            with self.subTest(name):
                self.assertEqual(task, Task(id=task_id, dataset="recceval", repo=snapshot, path=path, line=line,
                                            snapshot=snapshot, prefix=prefix, reference=reference))
                self.assertEqual(task_files, expected_files)
                self.assertEqual(task_other_files, expected_other_files)
                # The released package already holds the task's own file.
                self.assertEqual(task_whole, expected_files)
                # The cursor splits the target file, line endings made "\n".
                self.assertTrue(task_files[path].startswith(prefix + reference))

        # Both files come from the pinned commit, and download() checks them against their checksums.
        self.assertEqual(dataset.downloads(), {
            root / name: f"https://raw.githubusercontent.com/nju-websoft/DraCo/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/ReccEval/{name}"
            for name in ("metadata.jsonl", "Source_Code.tar.gz")})


class OtherFilesTests(unittest.TestCase):
    def test_other_files_never_hold_the_target_file(self) -> None:
        task = Task(id="t", dataset="in-memory", repo="repo", path="repo/a.py", line=1, snapshot="repo",
                    prefix="import os\n", reference="x = 1")
        cases = [
            # name, dataset includes the target file, repository files, expected other files (None = error)
            ("found, and left out", True, {task.path: "x = 1", "repo/b.py": "y = 2"}, {"repo/b.py": "y = 2"}),
            ("path mismatch is an error", True, {"./" + task.path: "x = 1", "repo/b.py": "y = 2"}, None),
            ("snapshot from before the file was added", False, {"repo/b.py": "y = 2"}, {"repo/b.py": "y = 2"}),
        ]
        for name, includes_target_file, files, expected in cases:
            with self.subTest(name):
                dataset = InMemory(files, includes_target_file)
                if expected is None:
                    with self.assertRaises(ValueError):
                        dataset.other_files(task)
                else:
                    self.assertEqual(dataset.other_files(task), expected)


class FetchTests(unittest.TestCase):
    def test_fetch_never_leaves_a_half_file(self) -> None:
        """A half-written or wrong file would look present and be skipped by the next download."""
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.zip"
            source.write_text("data")
            checksum = hashlib.sha256(b"data").hexdigest()
            cases = [
                # name, url, pinned checksum, expected error, files left in the target directory
                ("finished download is saved under its name", source.as_uri(), None, None, ["a.zip"]),
                ("matching checksum is saved", source.as_uri(), checksum, None, ["a.zip"]),
                ("failed download leaves nothing", (Path(directory) / "missing.zip").as_uri(), None, OSError, []),
                ("checksum mismatch leaves nothing", source.as_uri(), "0" * 64, ValueError, []),
            ]
            for name, url, sha256, error, expected in cases:
                with self.subTest(name):
                    target = Path(directory) / name.replace(" ", "-") / "a.zip"
                    if error:
                        with self.assertRaises(error):
                            fetch(url, target, sha256)
                    else:
                        fetch(url, target, sha256)
                    self.assertEqual(sorted(file.name for file in target.parent.iterdir()), expected)


if __name__ == "__main__":
    unittest.main()
