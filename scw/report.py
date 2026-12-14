"""Stage 3: score a run and write its results, from the run folder alone. No model calls, so it can be rerun any time.

    write_report(Path("runs/20261201-101500-debug"))
    → writes scores.csv, summary.csv, report.md and examples.md there; returns the report.md text

The steps: read the folder → keep the last successful answer per (task, condition) → score every pair → write the
CSV files (the paper's figures are drawn from them) → write report.md section by section → write examples.md.
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import NamedTuple

from .datasets import Task
from .model import Completion, read_completions
from .prompts import Prompt, retrieved_code
from .retrieval import METHODS, Condition, conditions
from .run import read_run_settings
from .scoring import (
    COVERAGE_BINS,
    CoverageBin,
    Paired,
    Score,
    Summary,
    by_coverage,
    identifier_match,
    mean,
    paired,
    relevance,
    score,
    summarise,
)

BASELINE = METHODS[0].name  # "none"
# A method → the control for its choice: the same candidates in a random order, compared at each budget.
CONTROL_OF = {"bm25": "unranked"}
# DraCo retrieves nothing when none of the prefix's imports lead to a definition in the repository; its prompt is
# then the baseline's. So its effect is also shown on the tasks where it retrieved something, at one budget, next
# to BM25's on the same tasks.
EMPTY_METHOD = "draco"
EMPTY_BUDGET = 2048
EMPTY_REFERENCE = "bm25"
EXAMPLES_PER_DATASET = 5  # a full run has thousands; a few per dataset are enough to read
PROMPT_TAIL_LINES = 15  # lines before the cursor shown per example
ANSWER_LINES = 10  # lines of each raw answer shown per example

# One saved answer per (task id, condition name).
type Answers = dict[tuple[str, str], Completion]


def write_report(run_dir: Path) -> str:
    """Rescore every task from the saved answers, then rewrite the CSV files, report.md and examples.md."""
    # Read the run folder.
    tasks = [Task.model_validate_json(line) for line in (run_dir / "tasks.jsonl").read_text().splitlines()]
    prompts = [Prompt.model_validate_json(line) for line in (run_dir / "prompts.jsonl").read_text().splitlines()]
    attempts = read_completions(run_dir / "completions.jsonl")
    model_name = read_run_settings(run_dir).model.name
    compared = conditions(METHODS)

    # Score.
    answers = last_successful_answers(attempts)
    scores = score_tasks(tasks, answers, prompts, compared)
    summaries = summarise(scores)

    # Write.
    write_scores_csv(run_dir / "scores.csv", scores, tasks, compared)
    write_summary_csv(run_dir / "summary.csv", summaries, attempts, tasks, compared)
    introduction = report_introduction(run_dir.name, model_name, len(tasks), compared)
    # The last sections read the prompts and calls, not only the scores.
    closing = [*empty_retrieval_section(tasks, prompts, scores, compared), *spend_section(attempts, compared),
               *timing_section(tasks, prompts, compared), *providers_section(attempts)]
    report = report_markdown(introduction, compared, scores, summaries, closing)
    (run_dir / "report.md").write_text(report)
    write_examples(run_dir / "examples.md", tasks, prompts, answers, compared)
    return report


# --- Scoring ------------------------------------------------------------------------------------------------------


def last_successful_answers(attempts: list[Completion]) -> Answers:
    """The answer that counts for each (task, condition): the last call without an error."""
    return {(attempt.task_id, attempt.condition): attempt for attempt in attempts if attempt.error is None}


def score_tasks(tasks: list[Task], answers: Answers, prompts: list[Prompt], compared: list[Condition]) -> list[Score]:
    """
    Every task under every condition: the answer's scores, zero without a successful answer, and the relevance of
    the retrieved code its prompt showed, which does not depend on the answer.
    """
    text_of = {(prompt.task_id, prompt.condition): prompt.text for prompt in prompts}

    scores = []
    for condition in compared:
        for task in tasks:
            answer = answers.get((task.id, condition.name))

            # The answer's scores; all zero when no call succeeded.
            if answer:
                exact_match, edit_similarity, scored = score(task.reference, answer.text)
                id_exact_match, id_f1 = identifier_match(task.reference, scored)
            else:
                exact_match, edit_similarity, id_exact_match, id_f1 = False, 0.0, False, 0.0

            # The retrieved code's relevance. The baseline's prompt is the prefix alone, as every condition shows it.
            prefix = text_of[task.id, BASELINE]
            retrieved = retrieved_code(text_of[task.id, condition.name], prefix)
            coverage, line_hit = relevance(task.reference, prefix, retrieved)

            scores.append(Score(task_id=task.id, condition=condition.name, dataset=task.dataset,
                                exact_match=exact_match, edit_similarity=edit_similarity,
                                id_exact_match=id_exact_match, id_f1=id_f1, failed=answer is None,
                                coverage=coverage, line_hit=line_hit))
    return scores


class Spend(NamedTuple):
    """What a set of model calls used and cost. Every attempt counts, failed and retried ones too."""

    calls: int
    failed: int
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cost: float  # USD; 0 where the server reports none


def spend(attempts: list[Completion]) -> Spend:
    """Totals over the given calls, as the server reported them."""
    return Spend(
        calls=len(attempts),
        failed=sum(attempt.error is not None for attempt in attempts),
        input_tokens=sum(attempt.prompt_tokens for attempt in attempts),
        output_tokens=sum(attempt.completion_tokens for attempt in attempts),
        reasoning_tokens=sum(attempt.reasoning_tokens for attempt in attempts),
        cost=sum(attempt.cost or 0.0 for attempt in attempts),
    )


# --- CSV files ----------------------------------------------------------------------------------------------------


def method_and_budget(compared: list[Condition], name: str) -> tuple[str, int]:
    """A condition's method and budget, from its name: "bm25-1024" → ("bm25", 1024); "none" → ("none", 0)."""
    condition = next(condition for condition in compared if condition.name == name)
    return condition.method.name, condition.budget


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def write_scores_csv(path: Path, scores: list[Score], tasks: list[Task], compared: list[Condition]) -> None:
    """One row per (task, condition), with the size of the task's repository (empty in runs without it)."""
    header = ["task_id", "condition", "method", "budget", "dataset", "exact_match", "edit_similarity",
              "id_exact_match", "id_f1", "failed", "identifier_coverage", "line_hit", "repo_files", "repo_characters",
              "repo_tokens"]
    size_of = {task.id: task.repo_size for task in tasks}
    rows: list[list[object]] = []
    for row in scores:
        size = size_of[row.task_id]
        rows.append([row.task_id, row.condition, *method_and_budget(compared, row.condition), row.dataset,
                     int(row.exact_match), row.edit_similarity, int(row.id_exact_match), row.id_f1, int(row.failed),
                     "" if row.coverage is None else row.coverage, int(row.line_hit),
                     *(["", "", ""] if size is None else [size.files, size.characters, size.tokens])])
    write_csv(path, header, rows)


def write_summary_csv(path: Path, summaries: list[Summary], attempts: list[Completion], tasks: list[Task],
                      compared: list[Condition]) -> None:
    """One row per (condition, dataset): mean scores, and the tokens and cost of every call behind them."""
    header = ["condition", "method", "budget", "dataset", "tasks", "failed", "exact_match", "edit_similarity",
              "id_exact_match", "id_f1", "identifier_coverage", "without_names_to_add", "line_hits", "input_tokens",
              "output_tokens", "cost"]
    dataset_of = {task.id: task.dataset for task in tasks}
    rows: list[list[object]] = []
    for row in summaries:
        used = spend([attempt for attempt in attempts
                      if attempt.condition == row.condition and dataset_of[attempt.task_id] == row.dataset])
        rows.append([row.condition, *method_and_budget(compared, row.condition), row.dataset, row.tasks, row.failed,
                     row.exact_match, row.edit_similarity, row.id_exact_match, row.id_f1, row.coverage,
                     row.without_names_to_add, row.line_hits, used.input_tokens, used.output_tokens, used.cost])
    write_csv(path, header, rows)


# --- report.md ----------------------------------------------------------------------------------------------------


def report_introduction(run_name: str, model_name: str, task_count: int, compared: list[Condition]) -> list[str]:
    """The title and one paragraph saying what was run."""
    names = ", ".join(f"`{condition.name}`" for condition in compared)
    return [f"# Run {run_name}", "",
            f"Model `{model_name}`, {task_count:,} tasks, conditions {names}. A condition is a method at a retrieval "
            "budget in tokens. Per task: [scores.csv](scores.csv); answers: [examples.md](examples.md).", ""]


def report_markdown(introduction: list[str], compared: list[Condition], scores: list[Score],
                    summaries: list[Summary], closing: list[str]) -> str:
    """The whole report.md: the introduction, then one section per table, ending with DraCo's empty retrievals and
    what the run cost."""
    lines = [
        *introduction,
        *scores_section(summaries),
        *relevance_section(summaries),
        *coverage_section(by_coverage(scores)),
        *budget_sections(summaries, compared),
        *paired_section(scores),
        *control_sections(scores, compared),
        *closing,
        "", "Scores are agreement with the reference line(s), ignoring indentation; they do not measure "
        "functional correctness. A task without a successful call scores zero. The relevance proxy reads the "
        "reference, so it compares methods after the fact.",
    ]
    return "\n".join(lines) + "\n"


def markdown_table(header: list[str], rows: list[list[str]]) -> list[str]:
    """A Markdown table as lines: the header, the separator, then one line per row."""
    separator = "|" + "---|" * len(header)
    return ["| " + " | ".join(header) + " |", separator, *("| " + " | ".join(row) + " |" for row in rows)]


def scores_section(summaries: list[Summary]) -> list[str]:
    """Mean EM, ES, ID.EM and identifier F1, and failed tasks, per condition and dataset."""
    header = ["Condition", "Dataset", "Tasks", "Failed", "Exact match", "Edit similarity", "Identifier match",
              "Identifier F1"]
    rows = [[row.condition, row.dataset, str(row.tasks), str(row.failed), f"{row.exact_match:.3f}",
             f"{row.edit_similarity:.3f}", f"{row.id_exact_match:.3f}", f"{row.id_f1:.3f}"] for row in summaries]
    return ["## Scores", "", *markdown_table(header, rows)]


def relevance_section(summaries: list[Summary]) -> list[str]:
    """For each retrieval condition: how much of what the answer needs its retrieved code showed."""
    header = ["Condition", "Dataset", "Tasks with names to add", "Identifier coverage", "Line hits"]
    rows = [[row.condition, row.dataset, str(row.tasks - row.without_names_to_add), f"{row.coverage:.3f}",
             f"{row.line_hits:.3f}"] for row in summaries if row.condition != BASELINE]
    return ["", "## Relevance of the retrieved code", "",
            "Identifier coverage: of the reference's names missing from the prefix, the share the retrieved code "
            "shows, averaged over the tasks with such names. Line hits: the share of tasks whose retrieved code "
            "contains the first reference line.", "", *markdown_table(header, rows)]


def coverage_section(bins: list[CoverageBin]) -> list[str]:
    """For each retrieval condition: how often answers are right when its code showed none, part or all of the
    names to add."""
    # One cell per (condition, dataset, bin): tasks · exact match · identifier match.
    cell_of = {
        (row.condition, row.dataset, row.coverage): f"{row.tasks:,} · {row.exact_match:.3f} · {row.id_exact_match:.3f}"
        for row in bins
    }

    # One row per retrieval condition and dataset, in the order they first appear; the baseline retrieves nothing.
    groups = list(dict.fromkeys((row.condition, row.dataset) for row in bins if row.condition != BASELINE))

    header = ["Condition", "Dataset"] + [f"{name.capitalize()} shown" for name in COVERAGE_BINS]
    rows = [[condition, dataset] + [cell_of[condition, dataset, name] for name in COVERAGE_BINS]
            for condition, dataset in groups]
    return ["", "## Answers by coverage", "",
            "Tasks · exact match · identifier match, for the tasks whose retrieved code showed none, part or all of "
            "the names to add.", "", *markdown_table(header, rows)]


def budget_sections(summaries: list[Summary], compared: list[Condition]) -> list[str]:
    """
    For each retrieval method, its scores across budgets: one row per dataset, one column per budget.
    Budget 0 is the baseline: the same prefix with nothing retrieved.
    """
    summary_of = {(row.condition, row.dataset): row for row in summaries}
    datasets = list(dict.fromkeys(row.dataset for row in summaries))
    lines = []
    for method in METHODS[1:]:
        columns = [BASELINE] + [condition.name for condition in compared if condition.method is method]
        header = ["Dataset", "0"] + [f"{budget:,}" for budget in method.budgets]
        rows = [[dataset] + [f"{summary_of[name, dataset].exact_match:.3f} / "
                             f"{summary_of[name, dataset].edit_similarity:.3f}" for name in columns]
                for dataset in datasets]
        lines += ["", f"## `{method.name}` by retrieval budget", "",
                  "Exact match / edit similarity; budget 0 is the baseline.", "", *markdown_table(header, rows)]
    return lines


def paired_section(scores: list[Score]) -> list[str]:
    """Each condition against the baseline on the same tasks: how many it fixed and broke."""
    return ["", f"## Against `{BASELINE}`, task by task", "", *paired_table(paired(scores, BASELINE), "baseline")]


def control_sections(scores: list[Score], compared: list[Condition]) -> list[str]:
    """Each method against its control at the same budget, on the same tasks: what the method's choice adds."""
    lines = []
    for method, control in CONTROL_OF.items():
        comparisons = []
        for condition in compared:
            if condition.method.name == control:
                chosen = f"{method}-{condition.budget}"
                same_budget = [row for row in scores if row.condition in (condition.name, chosen)]
                comparisons += paired(same_budget, condition.name)
        lines += ["", f"## `{method}` against `{control}` at the same budget, task by task", "",
                  *paired_table(comparisons, control)]
    return lines


def paired_table(comparisons: list[Paired], against: str) -> list[str]:
    """Paired comparisons as a table: how many tasks the condition fixed and broke against the other."""
    header = ["Condition", "Dataset", "Gained (only it right)", f"Lost (only {against} right)", "Both right",
              "Both wrong", "Mean edit similarity change"]
    rows = [[row.condition, row.dataset, str(row.gained), str(row.lost), str(row.both_right), str(row.both_wrong),
             f"{row.edit_similarity_change:+.3f}"] for row in comparisons]
    return markdown_table(header, rows)


def empty_retrieval_section(tasks: list[Task], prompts: list[Prompt], scores: list[Score],
                            compared: list[Condition]) -> list[str]:
    """
    How many tasks DraCo retrieved nothing for, per dataset and budget. Then, at one budget and only on the tasks
    where it retrieved something: the exact-match change against the baseline, for DraCo and for BM25.
    """
    dataset_of = {task.id: task.dataset for task in tasks}
    datasets = list(dict.fromkeys(dataset_of.values()))
    task_counts = Counter(dataset_of.values())

    # Empty retrievals per dataset at every budget.
    names = [condition.name for condition in compared if condition.method.name == EMPTY_METHOD]
    empty = Counter((dataset_of[prompt.task_id], prompt.condition) for prompt in prompts
                    if prompt.retrieved_tokens == 0)
    counts_header = ["Dataset", "Tasks"] + [f"`{name}`" for name in names]
    counts_rows = [[dataset, f"{task_counts[dataset]:,}"] + [f"{empty[dataset, name]:,}" for name in names]
                   for dataset in datasets]

    # Exact-match change in percentage points on the tasks where DraCo retrieved something at the chosen budget.
    chosen, reference = f"{EMPTY_METHOD}-{EMPTY_BUDGET}", f"{EMPTY_REFERENCE}-{EMPTY_BUDGET}"
    retrieved = {prompt.task_id for prompt in prompts if prompt.condition == chosen and prompt.retrieved_tokens > 0}
    exact_match = {(row.task_id, row.condition): row.exact_match for row in scores}
    change_rows = []
    for dataset in datasets:
        kept = [task_id for task_id in retrieved if dataset_of[task_id] == dataset]
        baseline = mean([float(exact_match[task_id, BASELINE]) for task_id in kept])
        change_of = {name: 100 * (mean([float(exact_match[task_id, name]) for task_id in kept]) - baseline)
                     for name in (chosen, reference)}
        change_rows.append([dataset, f"{len(kept):,}", f"{baseline:.3f}", f"{change_of[chosen]:+.1f}",
                            f"{change_of[reference]:+.1f}"])
    change_header = ["Dataset", "Tasks with code retrieved", f"`{BASELINE}` exact match", f"`{chosen}` change",
                     f"`{reference}` change"]

    return ["", f"## Tasks where `{EMPTY_METHOD}` retrieved nothing", "",
            f"`{EMPTY_METHOD}` retrieves nothing when no import in the prefix resolves into the repository, or those "
            f"that do lead to no definition; those tasks get the `{BASELINE}` prompt. Tasks with nothing retrieved, "
            "per dataset and budget:", "",
            *markdown_table(counts_header, counts_rows), "",
            f"Exact-match change against `{BASELINE}` in percentage points, at {EMPTY_BUDGET:,} tokens, on the tasks "
            f"where `{chosen}` retrieved something:", "", *markdown_table(change_header, change_rows)]


def spend_section(attempts: list[Completion], compared: list[Condition]) -> list[str]:
    """Calls, tokens and cost per condition, then for the whole run."""
    used_by = [(condition.name, spend([attempt for attempt in attempts if attempt.condition == condition.name]))
               for condition in compared]
    used_by.append(("All", spend(attempts)))
    header = ["Condition", "Calls", "Failed calls", "Input tokens", "Output tokens", "Reasoning tokens", "Cost"]
    rows = [[name, f"{used.calls:,}", f"{used.failed:,}", f"{used.input_tokens:,}", f"{used.output_tokens:,}",
             f"{used.reasoning_tokens:,}", f"${used.cost:.4f}"] for name, used in used_by]
    return ["", "## Tokens and cost", "",
            "Every attempt counts, failed and retried calls included, as the provider reported them.", "",
            *markdown_table(header, rows)]


def timing_section(tasks: list[Task], prompts: list[Prompt], compared: list[Condition]) -> list[str]:
    """
    Retrieval time per dataset and method: index() once per target file, query() once per task. Every budget's
    prompt repeats the same values, so each is counted once. Empty for runs prepared before timings were saved.
    """
    task_of = {task.id: task for task in tasks}
    index_seconds: defaultdict[tuple[str, str], dict[tuple[str, str], float]] = defaultdict(dict)  # by target file
    query_seconds: defaultdict[tuple[str, str], dict[str, float]] = defaultdict(dict)  # by task
    for prompt in prompts:
        if prompt.index_seconds is None or prompt.query_seconds is None:
            continue
        task = task_of[prompt.task_id]
        group = (task.dataset, method_and_budget(compared, prompt.condition)[0])
        index_seconds[group][task.snapshot, task.path] = prompt.index_seconds
        query_seconds[group][task.id] = prompt.query_seconds
    if not index_seconds:
        return []

    header = ["Dataset", "Method", "Target files", "Median index (ms)", "Tasks", "Median query (ms)", "Total (s)"]
    rows = []
    for group in index_seconds:  # datasets and methods in run order
        indexes, queries = index_seconds[group].values(), query_seconds[group].values()
        rows.append([*group, f"{len(indexes):,}", f"{median(indexes) * 1000:,.1f}", f"{len(queries):,}",
                     f"{median(queries) * 1000:,.1f}", f"{sum(indexes) + sum(queries):,.2f}"])
    return ["", "## Retrieval time", "",
            "Measured in `prepare` on one machine, so compare methods within a run. Shared prompt building is not "
            "included. Per prompt: `index_seconds` and `query_seconds` in prompts.jsonl.", "",
            *markdown_table(header, rows)]


def providers_section(attempts: list[Completion]) -> list[str]:
    """How many calls each provider served: OpenRouter picks one per call, as no provider is pinned."""
    counts = Counter(attempt.provider or "not reported" for attempt in attempts)
    rows = [[provider, f"{calls:,}"] for provider, calls in counts.most_common()]
    return ["", "## Calls per provider", "", *markdown_table(["Provider", "Calls"], rows)]


# --- examples.md --------------------------------------------------------------------------------------------------


def code(text: str) -> str:
    """A Markdown code block; four backticks, so code containing a three-backtick fence cannot end it."""
    return f"````python\n{text}\n````"


def first_lines(text: str, count: int) -> str:
    """The first `count` lines, plus a note of how many more were left out."""
    lines = text.splitlines()
    more = f"\n… ({len(lines) - count} more lines)" if len(lines) > count else ""
    return "\n".join(lines[:count]) + more


def write_examples(path: Path, tasks: list[Task], prompts: list[Prompt], answers: Answers,
                   compared: list[Condition]) -> None:
    """
    The first few tasks per dataset, every condition side by side: the end of the prefix, the expected code, each
    raw answer and the cleaned text that was scored. Contains answers: never model or retrieval input.
    """
    retrieved_tokens = {(prompt.task_id, prompt.condition): prompt.retrieved_tokens for prompt in prompts}
    lines = ["# Examples", "", f"The first {EXAMPLES_PER_DATASET} tasks per dataset. For each condition: the raw "
             f"answer (first {ANSWER_LINES} lines) and the cleaned text that was scored."]
    shown: Counter[str] = Counter()
    for task in tasks:
        shown[task.dataset] += 1
        if shown[task.dataset] > EXAMPLES_PER_DATASET:
            continue

        # The task: where the cursor is and what was expected.
        prompt_tail = "\n".join(task.prefix.splitlines()[-PROMPT_TAIL_LINES:])
        lines += ["", f"## {task.dataset}: `{task.id}`", "", f"`{task.path}`, line {task.line + 1}.", "",
                  f"End of the file before the cursor (last {PROMPT_TAIL_LINES} lines):", "", code(prompt_tail), "",
                  "Expected:", "", code(task.reference)]

        # Each condition's answer.
        for condition in compared:
            answer = answers.get((task.id, condition.name))
            heading = f"### `{condition.name}` ({retrieved_tokens[task.id, condition.name]:,} retrieved tokens)"
            if answer is None:
                lines += ["", heading, "", "No successful call."]
                continue
            exact_match, edit_similarity, scored = score(task.reference, answer.text)
            lines += ["", f"{heading}: exact match {int(exact_match)}, edit similarity {edit_similarity:.2f}", "",
                      "Raw:", "", code(first_lines(answer.text, ANSWER_LINES)), "", "Scored:", "", code(scored)]
    path.write_text("\n".join(lines) + "\n")
