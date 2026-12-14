"""Datasets: each benchmark read into the same flat Task shape, plus the repository files retrieval may read.

    DATASETS[0].tasks()[0]
    → Task(id="repoeval-line:<repo>/<file>.py:<line>", dataset="repoeval-line", prefix="<file up to the cursor>",
           reference="<the next line>", snapshot="<repo>", …)
    DATASETS[0].other_files(task) → {"<repo>/<other file>.py": "<source>", …}  (never the task's own file)
"""

import hashlib
import json
import os
import tarfile
import urllib.request
import zipfile
from abc import ABC, abstractmethod
from functools import cache, lru_cache
from pathlib import Path
from typing import NamedTuple

import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict

# Pinned revisions, so every run reads the same data.
REPOCODER_URL = "https://raw.githubusercontent.com/microsoft/CodeT/35f54d60b152cc31d134b788e702878ad613d9f7/RepoCoder"
LCA_URL = ("https://huggingface.co/datasets/JetBrains-Research/lca-project-level-code-completion/resolve/"
           "1cdf62335c3c30b3b887498fdf2127e39e01b785/data")
# Parquet files per size set at that revision, data/<size>_context/test-<i>-of-<n>.parquet (Hugging Face file list):
# https://huggingface.co/datasets/JetBrains-Research/lca-project-level-code-completion/tree/1cdf62335c3c30b3b887498fdf2127e39e01b785/data
LCA_SHARD_COUNTS = {"small": 1, "medium": 2, "large": 6, "huge": 11}
RECCEVAL_URL = "https://raw.githubusercontent.com/nju-websoft/DraCo/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/ReccEval"
# Checked after download, so a changed or corrupted release is never read as the pinned one.
RECCEVAL_SHA256 = {
    "metadata.jsonl": "918845d4da2ccd3300181dc5887a53c787eb545d01ea767b9d29ffc05356467a",
    "Source_Code.tar.gz": "d58da39d6dbbd4d8621a2c777155bff7d7a728ff3aa0afb70595b92e01dd2671",
}
PROGRESS_EVERY_BYTES = 50_000_000


class RepoSize(BaseModel):
    """The task's whole repository, its own file included: a property to group results by, never shown to a model."""

    model_config = ConfigDict(extra="forbid")

    files: int  # .py files
    characters: int
    tokens: int  # in the run's model tokenizer, counted as the budgets are


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    dataset: str  # a Dataset.name
    repo: str
    path: str  # the target file
    line: int  # zero-based index of the first target line
    snapshot: str  # which repository state retrieval reads; tasks sharing it share files
    prefix: str  # the target file up to the cursor, uncut
    reference: str  # expected completion
    repo_size: RepoSize | None = None  # None until prepare sets it


class Dataset(ABC):
    """What the rest of the harness needs from a dataset; every dataset subclasses it.

    Every subclass's docstring holds the dataset's data dictionary: source links, where and how the files
    are stored, the shape of a row, and which fields become which `Task` fields."""

    name: str
    output_tokens: int  # the model's output limit for this dataset's tasks
    # Whether repo_files() holds the task's own file: the finished repository (True) or a snapshot from
    # before the file was added (False). other_files() checks it, so a path mismatch cannot pass silently.
    includes_target_file: bool

    @abstractmethod
    def tasks(self) -> list[Task]:
        """Every completion task, in the dataset's own order."""

    @abstractmethod
    def repo_files(self, snapshot: str) -> dict[str, str]:
        """Python files of one repository snapshot, keyed like `Task.path`."""

    @abstractmethod
    def whole_repository(self, task: Task) -> dict[str, str]:
        """The task's repository with its own file complete in it: only measured (RepoSize), never retrieved from."""

    @abstractmethod
    def downloads(self) -> dict[Path, str]:
        """Where every file this dataset reads comes from: local path → pinned URL."""

    def other_files(self, task: Task) -> dict[str, str]:
        """The task's repository without the task's own file: the only files a retrieval method may read.

        The own file is left out of the index, not just the results: its unseen rest (the answer included)
        would otherwise shape the term statistics that rank the other chunks."""
        files = self.repo_files(task.snapshot)
        if self.includes_target_file and task.path not in files:
            # A path that matches no file would leave the answer in the index without any error.
            raise ValueError(f"{task.id}: {task.path} is not among the repository's files")
        return {path: text for path, text in files.items() if path != task.path}


class RepoEval(Dataset):
    """RepoEval line or API completion tasks (RepoCoder, Zhang et al. 2023); one Dataset per kind.

    Source: https://github.com/microsoft/CodeT/tree/35f54d60b152cc31d134b788e702878ad613d9f7/RepoCoder
    Row format: https://github.com/microsoft/CodeT/blob/35f54d60b152cc31d134b788e702878ad613d9f7/RepoCoder/README.md#L72-L84

    Storage:
      datasets.zip → {line,api}_level_completion_4k_context_codex.test.jsonl (1,600 rows each). The 2k/1k and
                     codegen files hold the same tasks with shorter prompts; function_level is another benchmark
                     (function bodies scored by unit tests, other repositories)
      line_and_api_level.zip → <repo>/<path>.py, the 8 finished repositories as plain files, e.g.
                     huggingface_evaluate/, nerfstudio-project_nerfstudio/, pytorch_rl/; line and API share them

    One JSON line:
      prompt: str                  the target file from context_start_lineno up to the target line, without
                                   the newline before it (in-file context only; nothing retrieved)
      metadata:
        task_id: str               "<repo>/<n>"; unique, but 9 API rows repeat another row's file and line
        fpath_tuple: list[str]     ["<repo>", "dir", "file.py"]; joined with "/" it is a path in the repos zip
        line_no: int               zero-based line of the target in that file
        context_start_lineno: int  zero-based first line of `prompt`; later than 0 for 352 of 1,600 line
                                   rows and 510 of 1,600 API rows, so their prompt can miss the file's imports
        ground_truth: str          the expected completion: one line (line), one or more lines (API)

    → Task: id "repoeval-<kind>:<path>:<line_no>", dataset "repoeval-<kind>", path "/".join(fpath_tuple),
      line line_no, prefix prompt + "\\n", reference ground_truth, snapshot fpath_tuple[0] (the repository's folder)."""

    includes_target_file = True

    def __init__(self, kind: str, directory: Path = Path("datasets/repocoder/RepoCoder")) -> None:
        self.kind = kind
        self.name = f"repoeval-{kind}"
        self.output_tokens = 512 if kind == "api" else 128  # API references can span several lines
        self.tasks_zip = directory / "datasets/datasets.zip"
        self.repos_zip = directory / "repositories/line_and_api_level.zip"

    def tasks(self) -> list[Task]:
        with zipfile.ZipFile(self.tasks_zip) as archive:
            rows = archive.read(f"{self.kind}_level_completion_4k_context_codex.test.jsonl").splitlines()
        tasks: dict[str, Task] = {}
        for raw_row in rows:
            row = json.loads(raw_row)
            metadata = row["metadata"]
            path = "/".join(metadata["fpath_tuple"])
            task = Task(
                id=f"{self.name}:{path}:{metadata['line_no']}",
                dataset=self.name,
                repo=metadata["fpath_tuple"][0],
                path=path,
                line=metadata["line_no"],
                snapshot=metadata["fpath_tuple"][0],
                # Authors' data: `prompt` is their in-file context for the no-retrieval
                # baseline. It stops before the newline that precedes the target.
                prefix=row["prompt"] + "\n",
                reference=metadata["ground_truth"],
            )
            # The release repeats a few API tasks; keep the first.
            tasks.setdefault(task.id, task)
        return list(tasks.values())

    def repo_files(self, snapshot: str) -> dict[str, str]:
        return read_repositories(self.repos_zip)[snapshot]

    def whole_repository(self, task: Task) -> dict[str, str]:
        return self.repo_files(task.snapshot)  # the finished repository already holds the task's file

    def downloads(self) -> dict[Path, str]:
        return {self.tasks_zip: f"{REPOCODER_URL}/datasets/datasets.zip",
                self.repos_zip: f"{REPOCODER_URL}/repositories/line_and_api_level.zip"}


@cache
def read_repositories(repos_zip: Path) -> dict[str, dict[str, str]]:
    """Python files of every RepoEval repository, by snapshot (the repository's folder), in archive order."""
    repositories: dict[str, dict[str, str]] = {}
    with zipfile.ZipFile(repos_zip) as archive:
        for name in archive.namelist():
            if not name.endswith(".py"):
                continue
            try:
                source = archive.read(name).decode("utf8")
            except UnicodeDecodeError:
                # Same as the authors' Tools.iterate_repository: skip unreadable files.
                # https://github.com/microsoft/CodeT/blob/35f54d60b152cc31d134b788e702878ad613d9f7/RepoCoder/utils.py#L142-L163
                continue
            repositories.setdefault(name.split("/")[0], {})[name] = source
    return repositories


class LongCodeArena(Dataset):
    """Long Code Arena `inproject` lines of one size set (Bogomolov et al. 2024); one Dataset per size.

    Source: https://huggingface.co/datasets/JetBrains-Research/lca-project-level-code-completion
    Field definitions: https://huggingface.co/datasets/JetBrains-Research/lca-project-level-code-completion/blob/1cdf62335c3c30b3b887498fdf2127e39e01b785/README.md#L300-L315
    Size sets, by the characters of the snapshot's .py files:
    https://huggingface.co/datasets/JetBrains-Research/lca-project-level-code-completion/blob/1cdf62335c3c30b3b887498fdf2127e39e01b785/README.md#L324-L328
      small < 48K, medium 48K to 192K, large 192K to 768K, huge > 768K. Rows / inproject lines: 144 / 95, 224 / 2,236,
      270 / 2,595, 296 / 2,901. Different sets hold different repositories.

    Storage: data/<size>_context/test-<i>-of-<n>.parquet; n is 1, 2, 6 and 11 (LCA_SHARD_COUNTS). Parquet only:
    no plain files on disk. One row is one completion file with many target lines. Every set has the same columns.

    One row:
      repo: str                     "<GitHub user>__<repository>"
      commit_hash: str              the commit that added the completion file
      completion_file:
        filename: str               path of the new .py file in the repository
        content: str                the whole file
      completion_lines: {category: list[int]}
                                    zero-based indices into content.split("\\n"), sampled per category:
        inproject                   uses a function or class from repo_snapshot (the only category we read)
        infile, commited, common, non_informative, random
                                    uses a name from the completion file itself, from the same commit
                                    (key spelt "commited" in the data), a common name such as main/get,
                                    a trivial line, everything else
      repo_snapshot:
        filename: list[str]         every file of the repository before that commit (not only .py);
        content: list[str]          the two lists are parallel
      completion_lines_raw: {category: list[int]}
                                    the same lines before sampling (categories named slightly differently)

    → Task, one per inproject line: id "<name>:<shard>:<row>:<line>", dataset <name> ("lca-inproject" for medium,
      "lca-inproject-<size>" otherwise), path completion_file.filename, prefix the lines before it, reference that
      line, snapshot "<shard>:<row>". The completion file is not in repo_snapshot (includes_target_file = False)."""

    output_tokens = 128
    includes_target_file = False

    def __init__(self, size: str, directory: Path = Path("datasets/long-code-arena/data")) -> None:
        self.size = size
        # Medium has no size in its name: the study's results use this name.
        self.name = "lca-inproject" if size == "medium" else f"lca-inproject-{size}"
        self.directory = directory / f"{size}_context"
        count = LCA_SHARD_COUNTS[size]
        self.shards = [f"test-{index:05}-of-{count:05}.parquet" for index in range(count)]

    def tasks(self) -> list[Task]:
        tasks = []
        # Every expected shard, not whatever is on disk: a missing one stops the run instead of shrinking the dataset.
        for shard in (self.directory / name for name in self.shards):
            # The large `repo_snapshot` column is only read when retrieval asks for it.
            table = pq.read_table(shard, columns=["repo", "completion_file", "completion_lines"])
            for row_index, row in enumerate(table.to_pylist()):
                path = row["completion_file"]["filename"]
                # Authors' convention (lca-baselines, MIT): targets are zero-based indices into content.split('\n').
                # https://github.com/JetBrains-Research/lca-baselines/blob/5b1b5640dda26f405be409413bbda00a0b7b549e/project_level_code_completion/data_classes/datapoint_base.py#L23-L39
                lines = row["completion_file"]["content"].split("\n")
                tasks += [Task(
                    id=f"{self.name}:{shard.name}:{row_index}:{line}",
                    dataset=self.name,
                    repo=row["repo"],
                    path=path,
                    line=line,
                    snapshot=f"{shard.name}:{row_index}",
                    prefix="".join(text + "\n" for text in lines[:line]),
                    reference=lines[line],
                ) for line in sorted(row["completion_lines"]["inproject"])]
        return tasks

    def repo_files(self, snapshot: str) -> dict[str, str]:
        shard, row_index = snapshot.split(":")
        return read_snapshots(self.directory / shard)[int(row_index)]

    def whole_repository(self, task: Task) -> dict[str, str]:
        # The snapshot is from before the commit that added the completion file, so the file is added back whole.
        shard, row_index = task.snapshot.split(":")
        completion_file = read_completion_files(self.directory / shard)[int(row_index)]
        return self.repo_files(task.snapshot) | {task.path: completion_file}

    def downloads(self) -> dict[Path, str]:
        return {self.directory / shard: f"{LCA_URL}/{self.size}_context/{shard}" for shard in self.shards}


# One shard at a time: prepare reads tasks shard by shard, and the large and huge sets hold several GB of code.
@lru_cache(maxsize=1)
def read_snapshots(shard: Path) -> list[dict[str, str]]:
    """Python files of every row's repository in one shard, as it was before the completion file was added."""
    table = pq.read_table(shard, columns=["repo_snapshot"])
    snapshots = []
    for row in table.to_pylist():
        snapshot = row["repo_snapshot"]
        snapshots.append({name: content for name, content in zip(snapshot["filename"], snapshot["content"], strict=True)
                          if name.endswith(".py")})
    return snapshots


@lru_cache(maxsize=1)
def read_completion_files(shard: Path) -> list[str]:
    """Every row's completion file in one shard, whole."""
    table = pq.read_table(shard, columns=["completion_file"])
    return [row["completion_file"]["content"] for row in table.to_pylist()]


class ReccEval(Dataset):
    """ReccEval: the rest of one line in a PyPI package, cut mid-line (DraCo, Cheng et al. 2024).

    Source: https://github.com/nju-websoft/DraCo/tree/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/ReccEval
    Field definitions: https://github.com/nju-websoft/DraCo/blob/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/README.md#L19-L26

    Storage:
      metadata.jsonl → 6,461 rows over 2,635 packages (1 to 10 per package), one row per target file
      Source_Code.tar.gz → Source_Code/<pkg>/..., every package's files as released on PyPI. The authors' project
                     root: a <pkg>/ holding a single folder stands for that folder (2,610 packages, usually
                     <pkg>-<version>/), otherwise <pkg>/ itself (25). 1,087 target files (9,519 files in all) use
                     Windows line endings; read here with "\\n" only

    One JSON line:
      pkg: str                     the package's folder in the archive, e.g. "a13e"
      fpath: str                   the target file, e.g. "a13e/a13e-0.0.1/a13e/plugin.py"; a path in the archive
                                   below Source_Code/
      input: str                   the file from its start up to the cursor, which is always inside a line (after
                                   at least one non-blank character; 1,860 end right after a dot). Line endings "\\n"
      gt: str                      the expected completion: the rest of that line, never a newline

    → Task: id "recceval:<fpath>", dataset "recceval", repo and snapshot pkg, path fpath below the project root
      (e.g. "a13e/plugin.py"), so DraCo's module names match the authors'; line the zero-based line
      holding the cursor, prefix input, reference gt. input + gt is the start of the target file (with "\\n" line
      endings) for every row, and the target file is in the archive (includes_target_file = True)."""

    name = "recceval"
    output_tokens = 128
    includes_target_file = True

    def __init__(self, directory: Path = Path("datasets/recceval")) -> None:
        self.directory = directory
        self.metadata = directory / "metadata.jsonl"
        self.sources = directory / "Source_Code.tar.gz"

    def tasks(self) -> list[Task]:
        packages = read_packages(self.sources)
        tasks = []
        for raw_row in self.metadata.read_text().splitlines():
            row = json.loads(raw_row)
            tasks.append(Task(
                id=f"{self.name}:{row['fpath']}",
                dataset=self.name,
                repo=row["pkg"],
                path=row["fpath"].removeprefix(packages[row["pkg"]].root),
                line=row["input"].count("\n"),
                snapshot=row["pkg"],
                prefix=row["input"],
                reference=row["gt"],
            ))
        return tasks

    def repo_files(self, snapshot: str) -> dict[str, str]:
        return read_packages(self.sources)[snapshot].files

    def whole_repository(self, task: Task) -> dict[str, str]:
        return self.repo_files(task.snapshot)  # the archive already holds the task's file

    def downloads(self) -> dict[Path, str]:
        return {self.directory / name: f"{RECCEVAL_URL}/{name}" for name in RECCEVAL_SHA256}


class Package(NamedTuple):
    """One ReccEval package: where the authors' project root is, and its Python files."""

    root: str  # in the archive below Source_Code/, e.g. "a13e/a13e-0.0.1/"
    files: dict[str, str]  # by path below the root, like `Task.path`


@cache
def read_packages(sources: Path) -> dict[str, Package]:
    """Every ReccEval package, by snapshot (the package's folder)."""
    entries: dict[str, set[str]] = {}  # each package folder's entries; a folder's name ends with "/"
    files: dict[str, dict[str, str]] = {}
    with tarfile.open(sources) as archive:
        for member in archive:
            # Every member tells what the package folder holds, for finding the project root below.
            parts = member.name.removeprefix("Source_Code/").split("/")
            if len(parts) >= 2:
                entries.setdefault(parts[0], set()).add(parts[1] + ("/" if len(parts) > 2 or member.isdir() else ""))

            if not (member.isfile() and member.name.endswith(".py")):
                continue
            file = archive.extractfile(member)
            assert file is not None  # a regular file always has contents
            try:
                source = file.read().decode("utf8")
            except UnicodeDecodeError:
                # 5 files; none is a target. Skipped like RepoEval's unreadable files.
                continue
            # Windows line endings become "\n", as in the metadata, so input + gt is the start of the target file.
            source = source.replace("\r\n", "\n")
            files.setdefault(parts[0], {})[member.name.removeprefix("Source_Code/")] = source

    # The authors' project root: a package folder holding a single folder stands for it, so module names start
    # below <pkg>-<version>/, whose dots no module name may contain.
    # https://github.com/nju-websoft/DraCo/blob/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/src/preprocess.py#L200-L209
    packages = {}
    for package, package_files in files.items():
        only = next(iter(entries[package])) if len(entries[package]) == 1 else ""
        root = f"{package}/{only}" if only.endswith("/") else f"{package}/"
        packages[package] = Package(root, {path.removeprefix(root): source for path, source in package_files.items()})
    return packages



# One dataset per line: comment a line out to leave that dataset out of runs and downloads. Each dataset's sample
# depends only on that dataset, so the others keep theirs.
DATASETS: list[Dataset] = [
    RepoEval("line"),
    RepoEval("api"),
    LongCodeArena("medium"),
    # Left out: only 95 tasks, in the smallest repositories, so it adds little to the size comparison.
    # LongCodeArena("small"),  # noqa: ERA001
    LongCodeArena("large"),
    LongCodeArena("huge"),
    ReccEval(),
]


def tokenizer_file(repo: str) -> Path:
    """Where the tokenizer of a Hugging Face model repository is kept."""
    return Path("tokenizers") / repo / "tokenizer.json"


def download() -> None:
    """Fetch what a fresh checkout is missing: the files of every dataset in DATASETS and the tokenizer named by
    MODEL_TOKENIZER in .env."""
    tokenizer = os.environ["MODEL_TOKENIZER"]
    files = {tokenizer_file(tokenizer): f"https://huggingface.co/{tokenizer}/resolve/main/tokenizer.json"}
    for dataset in DATASETS:
        files |= dataset.downloads()  # both RepoEval datasets name the same two archives
    checksums = {ReccEval().directory / name: sha256 for name, sha256 in RECCEVAL_SHA256.items()}
    missing = 0
    for path, url in files.items():
        if path.exists():
            print(f"Present: {path}")
            continue
        try:
            fetch(url, path, checksums.get(path))
        except (OSError, ValueError) as error:  # network errors, refusals and checksum mismatches
            missing += 1
            print(f"  Failed ({error}). Save it by hand as {path}.")
    if missing:
        raise SystemExit(f"{missing} file(s) still missing; see above.")
    print("Ready: datasets and tokenizer. Next: task run -- --debug")


def fetch(url: str, path: Path, sha256: str | None = None) -> None:
    """
    Save to a temporary name first, so an interrupted download is never mistaken for a finished file. With a
    pinned `sha256`, a file with any other checksum is deleted instead of saved.
    """
    print(f"Downloading {path} from {url}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    printed = 0

    def report(blocks: int, block_size: int, total: int) -> None:
        nonlocal printed
        done = blocks * block_size
        if done - printed >= PROGRESS_EVERY_BYTES:
            printed = done
            print(f"  {done / 1e6:,.0f} of {total / 1e6:,.0f} MB", flush=True)

    try:
        urllib.request.urlretrieve(url, partial, reporthook=report)
    except OSError:
        partial.unlink(missing_ok=True)
        raise

    if sha256 is not None:
        with partial.open("rb") as file:
            found = hashlib.file_digest(file, "sha256").hexdigest()
        if found != sha256:
            partial.unlink()
            raise ValueError(f"checksum {found} is not the pinned {sha256}")
    partial.rename(path)
