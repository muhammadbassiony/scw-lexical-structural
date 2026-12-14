"""
The experiment as stages over one run folder, the only source of truth: prepare → generate → report.

    run_dir = create_run_folder(sample=10, suffix="-debug")  → runs/<UTC time>-debug/run.json
    prepare(run_dir)                                         → tasks.jsonl, prompts.jsonl
    generate(run_dir, ask, workers=8)                        → completions.jsonl (appended; resumable)
"""

import os
import random
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from tokenizers import Tokenizer

from .datasets import DATASETS, Dataset, RepoSize, Task, tokenizer_file
from .model import Completion, ModelSettings, read_completions, run_concurrently
from .prompts import PREFIX_TOKENS, Prompt, PromptBuilder
from .retrieval import METHODS, conditions

DEBUG_SAMPLE = 10  # tasks per dataset
TARGET_FILES_PER_PROGRESS_LINE = 100  # while preparing
REPOSITORIES_PER_PROGRESS_LINE = 50  # while measuring repository sizes
CALLS_PER_PROGRESS_LINE = 10  # while generating; a local model takes about 10 s per call

# Tasks that complete the same file in the same repository state: they share one set of other files.
type TargetFile = tuple[str, str, str]  # (dataset, snapshot, path)


class RunSettings(BaseModel):
    """run.json: written once when the run starts; every later stage reads its settings from here."""

    model_config = ConfigDict(extra="forbid")

    created: datetime
    sample: int | None  # tasks per dataset, spread over its repositories; None = all
    prefix_tokens: int
    model: ModelSettings


def read_run_settings(run_dir: Path) -> RunSettings:
    return RunSettings.model_validate_json((run_dir / "run.json").read_text())


def create_run_folder(sample: int | None, suffix: str) -> Path:
    """A new run folder whose run.json freezes the settings from the code and .env."""
    created = datetime.now(UTC)
    run_dir = Path("runs") / (created.strftime("%Y%m%d-%H%M%S") + suffix)
    run_dir.mkdir(parents=True)
    settings = RunSettings(created=created, sample=sample, prefix_tokens=PREFIX_TOKENS, model=ModelSettings.from_env())
    (run_dir / "run.json").write_text(settings.model_dump_json(indent=2) + "\n")
    return run_dir


# --- Stage 1: prepare -------------------------------------------------------------------------------------------


def tasks_per_repo(counts: dict[str, int], sample: int, chooser: random.Random) -> dict[str, int]:
    """
    Split `sample` over the repositories in proportion to their task counts. Each repository gets the whole part of
    its share, plus one more task with a chance equal to the fraction left over, so every task is equally likely to
    be drawn and no repository is always left out by rounding. The parts add up to `sample`.
    """
    total = sum(counts.values())
    if sample >= total:
        return dict(counts)
    shares = {repo: sample * count // total for repo, count in counts.items()}

    # The leftover tasks, by systematic sampling: walk the repositories in a random order, adding up their leftover
    # fractions (counted in 1/total), and give one more task wherever the sum passes the next of a row of points
    # spaced one task apart, the first at a random spot.
    order = sorted(counts)
    chooser.shuffle(order)
    point = chooser.randrange(total)
    reached = 0
    for repo in order:
        reached += sample * counts[repo] % total
        if reached > point:
            shares[repo] += 1
            point += total
    return shares


def sample_by_repo(tasks: list[Task], sample: int, seed: str) -> list[Task]:
    """
    `sample` random tasks, each repository getting its share (tasks_per_repo), in the tasks' own order. The seed is
    hashed with sha256, as Python's hash() changes between processes, so a dataset's sample depends only on its name.
    """
    positions: defaultdict[str, list[int]] = defaultdict(list)
    for position, task in enumerate(tasks):
        positions[task.repo].append(position)

    chooser = random.Random(int.from_bytes(sha256(seed.encode()).digest()[:8], "big"))
    counts = {repo: len(found) for repo, found in positions.items()}
    chosen = set()
    for repo, count in sorted(tasks_per_repo(counts, sample, chooser).items()):
        chosen.update(chooser.sample(positions[repo], count))
    return [task for position, task in enumerate(tasks) if position in chosen]


def choose_tasks(sample: int | None) -> list[Task]:
    """
    Every task, or a fixed sample of each dataset spread over its repositories: the same for every run of that
    size, and unchanged when another dataset is commented out.

    Samples are not nested: --sample 200 does not contain the debug sample.
    """
    tasks = []
    for dataset in DATASETS:
        try:
            found = dataset.tasks()
        except FileNotFoundError as error:
            raise SystemExit(f"{dataset.name}: {error}. Run: task download, or comment the dataset out in "
                             "DATASETS (datasets.py)") from error
        if not found:
            # A missing dataset would otherwise leave a report that silently covers only the others.
            raise SystemExit(f"{dataset.name}: no tasks found; is it downloaded? Run: task download")
        print(f"{dataset.name}: {len(found):,} tasks")
        if sample is not None:
            found = sample_by_repo(found, sample, seed=dataset.name)
        tasks += found
    return tasks


def group_by_target_file(tasks: list[Task]) -> dict[TargetFile, list[Task]]:
    """Tasks on the same target file see the same other files, so their index is built once."""
    tasks_by_target_file: defaultdict[TargetFile, list[Task]] = defaultdict(list)
    for task in tasks:
        tasks_by_target_file[task.dataset, task.snapshot, task.path].append(task)
    return tasks_by_target_file


def repo_size(files: dict[str, str], tokenizer: Tokenizer) -> RepoSize:
    """Files, characters and model tokens of a repository; tokens counted as PromptBuilder.count counts them."""
    texts = list(files.values())
    encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
    return RepoSize(files=len(texts), characters=sum(len(text) for text in texts),
                    tokens=sum(len(encoding.ids) for encoding in encodings))


def with_repo_sizes(tasks: list[Task], tokenizer: Tokenizer) -> list[Task]:
    """Each task with the size of its whole repository, measured once per snapshot; nothing here reaches a prompt."""
    datasets = {dataset.name: dataset for dataset in DATASETS}
    repositories = list(dict.fromkeys((task.dataset, task.snapshot) for task in tasks))
    sizes: dict[tuple[str, str], RepoSize] = {}
    started = time.monotonic()
    for task in tasks:
        if (task.dataset, task.snapshot) not in sizes:
            files = datasets[task.dataset].whole_repository(task)
            sizes[task.dataset, task.snapshot] = repo_size(files, tokenizer)
            if len(sizes) % REPOSITORIES_PER_PROGRESS_LINE == 0 or len(sizes) == len(repositories):
                print_progress("Repository sizes", len(sizes), len(repositories), started)
    return [task.model_copy(update={"repo_size": sizes[task.dataset, task.snapshot]}) for task in tasks]


def prepare(run_dir: Path) -> None:
    """
    Write tasks.jsonl and every condition's prompts. prompts.jsonl only appears once it is complete,
    so a missing file means "prepare again".
    """
    # Budgets and repository sizes are counted in the model's own tokens.
    settings = read_run_settings(run_dir)
    tokenizer = Tokenizer.from_file(str(tokenizer_file(settings.model.tokenizer)))
    builder = PromptBuilder(tokenizer, settings.prefix_tokens)

    # Tasks for this run, each with its repository's size.
    tasks = with_repo_sizes(choose_tasks(settings.sample), tokenizer)
    (run_dir / "tasks.jsonl").write_text("".join(task.model_dump_json() + "\n" for task in tasks))

    tasks_by_target_file = group_by_target_file(tasks)
    datasets = {dataset.name: dataset for dataset in DATASETS}
    condition_names = ", ".join(condition.name for condition in conditions(METHODS))
    print(f"Prompts for {len(tasks):,} tasks in {len(tasks_by_target_file):,} target files; "
          f"conditions {condition_names}")

    # Written under a temporary name, renamed only when every prompt is in it.
    partial = run_dir / "prompts.jsonl.part"
    started, tasks_done = time.monotonic(), 0
    with partial.open("w") as file:
        for files_done, ((dataset, _, _), same_file_tasks) in enumerate(tasks_by_target_file.items(), start=1):
            for prompt in prompts_for_target_file(datasets[dataset], same_file_tasks, builder):
                file.write(prompt.model_dump_json() + "\n")
            tasks_done += len(same_file_tasks)
            if files_done % TARGET_FILES_PER_PROGRESS_LINE == 0 or files_done == len(tasks_by_target_file):
                print_progress("Prompts", tasks_done, len(tasks), started)
    partial.rename(run_dir / "prompts.jsonl")


def prompts_for_target_file(dataset: Dataset, same_file_tasks: list[Task],
                            builder: PromptBuilder) -> Iterator[Prompt]:
    """
    Every condition's prompt for tasks on one target file: index once per method, query once per task.

    Each prompt records how long its method's index() and query() took. The shared prompt building is not timed: it
    is the same for every method.
    """
    files = dataset.other_files(same_file_tasks[0])  # the same for every task here
    for method in METHODS:
        started = time.perf_counter()
        index = method.index(files)
        index_seconds = time.perf_counter() - started
        for task in same_file_tasks:
            started = time.perf_counter()
            chunks = method.query(index, task)
            seconds = {"index_seconds": index_seconds, "query_seconds": time.perf_counter() - started}

            # The same ranked chunks, cut to each of the method's budgets.
            for condition in conditions([method]):
                yield builder.build(task, condition, chunks).model_copy(update=seconds)


# --- Stage 2: generate ------------------------------------------------------------------------------------------


def unanswered_prompts(prompts: list[Prompt], completions: list[Completion]) -> list[Prompt]:
    """Prompts whose (task, condition) has no successful completion yet: the calls still to make."""
    answered = {(completion.task_id, completion.condition) for completion in completions if completion.error is None}
    return [prompt for prompt in prompts if (prompt.task_id, prompt.condition) not in answered]


def generate(run_dir: Path, ask: Callable[[Prompt], Completion], workers: int) -> None:
    """
    Ask for every unanswered prompt, `workers` calls at a time, appending each answer as it arrives.

    Appending keeps every attempt on disk, so stopping loses at most the calls in flight, and running it again
    continues where it stopped.
    """
    # What is left to do.
    prompts = [Prompt.model_validate_json(line) for line in (run_dir / "prompts.jsonl").read_text().splitlines()]
    path = run_dir / "completions.jsonl"
    todo = unanswered_prompts(prompts, read_completions(path))
    print(f"{len(prompts) - len(todo):,} of {len(prompts):,} prompts already answered; "
          f"{len(todo):,} model calls, {workers} at a time")

    # Calls run in worker threads; only this thread writes the file.
    remove_half_written_last_line(path)
    failed, cost, started = 0, 0.0, time.monotonic()
    with path.open("a") as file:
        for done, completion in enumerate(run_concurrently(ask, todo, workers), start=1):
            file.write(completion.model_dump_json() + "\n")
            file.flush()  # on disk at once, so Ctrl+C cannot lose a finished call

            cost += completion.cost or 0.0
            if completion.error:
                failed += 1
                print(f"  failed {completion.task_id} {completion.condition}: {completion.error[:300]}")
            if done % CALLS_PER_PROGRESS_LINE == 0 or done == len(todo):
                print_progress("Completions", done, len(todo), started, f", {failed} failed, ${cost:.4f}")


def remove_half_written_last_line(path: Path) -> None:
    """A write cut off by an interruption is dropped, so the next answer starts on a line of its own."""
    if path.exists():
        os.truncate(path, path.read_bytes().rfind(b"\n") + 1)


def print_progress(label: str, done: int, total: int, started: float, note: str = "") -> None:
    """A status line, so a long stage is never silent."""
    print(f"{label}: {done:,}/{total:,} ({done / total:.0%}), {(time.monotonic() - started) / 60:.1f} min elapsed"
          f"{note}", flush=True)
