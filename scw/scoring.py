"""The measurement: how close each answer is to the expected code, and how each condition compares with the
baseline. Agreement with the reference, not functional correctness: no code is run.

Four metrics per answer, all on stripped, non-blank lines (indentation ignored), and only on as many answer lines
as the reference has:
- Exact Match (EM): those lines equal the reference's, True or False.
- Edit Similarity (ES): 1 - edit distance / length of the longer text, from 0 (nothing alike) to 1 (identical).
- Identifier match (ID.EM): the names in those lines equal the reference's, in order; identifier F1 is the overlap
  of the two sets of names.

    score("    y = 2", "y = 2\nreturn y")  → (True, 1.0, "y = 2")   the extra line is not compared
    score("abcd", "abcx")                → (False, 0.75, "abcx")  one of four characters differs
    identifier_match("post(url, data)", "send(url, data)")  → (False, 0.67)

And the relevance proxy of each prompt's retrieved code, which reads the reference but not the answer: the share of
the reference's names missing from the prefix that the retrieved code contains, and whether it contains the first
reference line.
"""

import keyword
import re
from collections import Counter, defaultdict
from typing import NamedTuple

import editdistance
from nltk.tokenize import RegexpTokenizer

# --- One answer ---------------------------------------------------------------------------------------------------

# compute_EM and compute_ES are copied from the RepoCoder authors; their logic is unchanged, only type annotations
# and docstrings are added:
# https://github.com/microsoft/CodeT/blob/35f54d60b152cc31d134b788e702878ad613d9f7/RepoCoder/compute_score.py#L9-L33
# Copyright (c) Microsoft Corporation. Licensed under the MIT license.


def compute_EM(target: str, predictions: list[str], passk: int) -> bool:
    """
    Exact match: whether any of the first `passk` predictions has the target's lines, ignoring indentation and
    blank lines. Only as many prediction lines as the target has are compared, so text after them is ignored.
    """
    target_lines = [line.strip() for line in target.splitlines() if line.strip()]
    EM_scores = []
    for prediction in predictions[:passk]:
        prediction_lines = [line.strip() for line in prediction.splitlines() if line.strip()][:len(target_lines)]
        if len(target_lines) != len(prediction_lines):
            EM_scores.append(0)
            continue
        if target_lines == prediction_lines:
            EM_scores.append(1)
            continue
        EM_scores.append(0)
    return any(EM_scores)


def compute_ES(target: str, predictions: list[str], passk: int) -> float:
    """
    Edit similarity: the best of the first `passk` predictions, as 1 - Levenshtein distance / longer length, over
    the same stripped, non-blank lines that compute_EM compares.
    """
    target_lines = [line.strip() for line in target.splitlines() if line.strip()]
    target_str = '\n'.join(target_lines)
    ES_scores = []
    for prediction in predictions[:passk]:
        prediction_lines = [line.strip() for line in prediction.splitlines() if line.strip()][:len(target_lines)]
        prediction_str = '\n'.join(prediction_lines)
        ES_scores.append(
            1 - (editdistance.eval(target_str, prediction_str) / max(len(target_str), len(prediction_str)))
        )
    return max(ES_scores)


def strip_fence(text: str) -> str:
    """
    The answer without a Markdown code fence around it (```python … ```), if it starts with one.

    Our addition: chat models often wrap code in a fence, and an answer cut off at the output limit may lack the
    closing one. A fence after some prose is left alone: the prose is scored as part of the answer.
    """
    lines = text.strip().splitlines()
    if not lines or not lines[0].startswith("```"):
        return text
    lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines)


def compared_text(reference: str, completion: str) -> str:
    """
    The part of an answer the metrics actually compare, for showing in examples.md: fence removed, blank lines
    dropped, lines stripped, and only as many lines as the reference has (the authors' rule).
    """
    reference_lines = [line for line in reference.splitlines() if line.strip()]
    lines = [line.strip() for line in strip_fence(completion).splitlines() if line.strip()]
    return "\n".join(lines[:len(reference_lines)])


def score(reference: str, completion: str) -> tuple[bool, float, str]:
    """(exact match, edit similarity, the cleaned text that was compared) for one answer."""
    code = strip_fence(completion)
    # The authors' metrics with their single-answer setting (passk=1). LCA's own exact match also compares
    # stripped lines, so one metric serves every dataset.
    return (compute_EM(reference, [code], passk=1), compute_ES(reference, [code], passk=1),
            compared_text(reference, completion))


# --- Identifiers: CrossCodeEval's identifier match, and the relevance proxy ------------------------------------

# The authors' identifier extraction and counts; their logic is unchanged, only type annotations and docstrings are
# added, and get_language_keywords keeps only its Python branch:
# https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/scripts/eval_utils.py#L28-L41
# https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/scripts/eval_utils.py#L77-L89
# https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/scripts/keywords/keywordlist.py#L41-L42
# https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/scripts/eval_metric.py#L19-L33
# Copyright Amazon.com, Inc. or its affiliates. Licensed under the Apache License 2.0.
IDENTIFIER_REGEX = re.compile('[_a-zA-Z][_a-zA-Z0-9]*')
string_pattern = r'"([^"\\]*(\\.[^"\\]*)*)"|\'([^\'\\]*(\\.[^\'\\]*)*)\''

code_tokenizer = RegexpTokenizer(r'\w+')


def get_language_keywords(language: str) -> frozenset[str]:  # noqa: ARG001 (the harness only scores Python)
    """Python's keywords, without the True and False literals."""
    return frozenset(k for k in keyword.kwlist if k != 'True' and k != 'False')  # noqa: PLR1714 (unchanged)


def is_identifier(token: str, lang: str | None = None) -> bool:
    """Whether a word is a name: it does not start with a digit and is not a keyword."""
    return True if IDENTIFIER_REGEX.match(token) \
                   and (lang is None or token not in get_language_keywords(lang)) \
        else False  # noqa: SIM210 (the authors' code, unchanged)


def extract_identifiers(source_code: str, lang: str) -> list[str]:
    """The names in some code, in order and with repeats; names inside string literals are not counted."""
    # the main idea is to remove String from a source code
    # then, tokenize the code to get all words and match with identifier regular expression
    # check if it is a language specific keyword, it not, then it is an identifier
    source_code_without_strings = re.sub(string_pattern, '', source_code)
    _ids = [t for t in code_tokenizer.tokenize(source_code_without_strings) if is_identifier(t, lang)]
    return _ids  # noqa: RET504 (the authors' code, unchanged)


def compute_id_match(pred_ids: list[str], target_ids: list[str]) -> tuple[int, int, int]:
    """(names in both, names only in the prediction, names only in the target), each name counted once."""
    pred_ids = list(set(pred_ids))
    target_ids = list(set(target_ids))
    tp = 0
    fp = 0
    fn = 0
    for pid in pred_ids:
        if pid in target_ids:
            tp += 1
        else:
            fp += 1
    for tid in target_ids:
        if tid not in pred_ids:
            fn += 1
    return tp, fp, fn


def remove_comments(code: str) -> str:
    """
    The code without # comments. Our own rule: the authors' remove_comments also cuts at //, a comment in their
    other languages but floor division in Python, so `a // b` would lose `b`.
    https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/scripts/eval_utils.py#L117-L120
    """
    return re.sub(r"#.*", "", code)


def identifiers(code: str) -> list[str]:
    """The names in some Python code, in order and with repeats."""
    return extract_identifiers(code, "python")


def identifier_match(reference: str, compared: str) -> tuple[bool, float]:
    """
    (ID.EM, identifier F1) of the compared answer lines against the reference, comments removed from both.

    ID.EM: the same names in the same order. F1: overlap of the two sets of names, 0 when neither has any.

    The authors' extraction, counts and F1 formula (from their per-task loop), with two differences: comments are
    removed by our remove_comments (no // rule), and we score the compared lines (as many answer lines as the
    reference has, the rule EM and ES use), where the authors first cut the answer to its first statement(s) with
    tree-sitter (postprocess_code_lines). They also report identifier precision and recall, which we leave out.
    https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/scripts/eval_metric.py#L122-L136
    """
    expected = identifiers(remove_comments(reference))
    predicted = identifiers(remove_comments(compared))

    # ID.EM compares the lists, so order and repeats count.
    exact = predicted == expected

    # F1 from the authors' counts: names in both, only in the answer, only in the reference.
    found, wrong, missed = compute_id_match(predicted, expected)
    total = 2 * found + wrong + missed
    f1 = 2 * found / total if total else 0.0

    return exact, f1


def names(code: str) -> set[str]:
    """
    The distinct names in some code, comments removed, read line by line: the authors' string pattern is meant for
    a line or two, and across a whole file an apostrophe (as in "don't") would hide every name up to the next one.
    """
    return {name for line in remove_comments(code).splitlines() for name in identifiers(line)}


def relevance(reference: str, prefix: str, retrieved: str) -> tuple[float | None, bool]:
    """
    (identifier coverage, line hit) of the retrieved code shown in one prompt; the answer is not read.

    Coverage: of the reference's names that the prefix shown does not contain, the share the retrieved code
    contains; None when the prefix already holds every name, as retrieval cannot add one. Line hit: the reference's
    first line, stripped, is a whole line of the retrieved code.

    A cursor inside a line (ReccEval) can split a name, as in "self.maze_solver.setup_" + "data_structures()", so
    the reference is read joined to the prefix: the needed name is setup_data_structures, and the line is the
    cursor's whole line. With the cursor at a line start (RepoEval, LCA) this is the reference alone.
    """
    # Names the answer needs that the prefix does not already show, a name split by the cursor whole.
    before_name = re.sub(r"\w+\Z", "", prefix)  # the prefix without the start of a split name
    needed = names(prefix + reference) - names(before_name)

    # The share of those the retrieved code shows.
    coverage = len(needed & names(retrieved)) / len(needed) if needed else None

    # Whether the reference's first line is one of the retrieved lines, not just part of one.
    cursor_line = prefix.rsplit("\n", 1)[-1] + reference
    first_line = next((line.strip() for line in cursor_line.splitlines() if line.strip()), "")
    line_hit = bool(first_line) and first_line in {line.strip() for line in retrieved.splitlines()}

    return coverage, line_hit


# --- Many answers -------------------------------------------------------------------------------------------------


class Score(NamedTuple):
    """One task under one condition: one row of scores.csv."""

    task_id: str
    condition: str
    dataset: str
    exact_match: bool
    edit_similarity: float
    id_exact_match: bool
    id_f1: float
    failed: bool  # no successful model call; then the four scores above are zero
    coverage: float | None  # of the retrieved code shown, whatever the answer; None: no name to add
    line_hit: bool  # the retrieved code shown contains the first reference line


class Summary(NamedTuple):
    """All tasks of one dataset under one condition: one row of the report's score table."""

    condition: str
    dataset: str
    tasks: int
    failed: int  # tasks without a successful call
    exact_match: float  # mean over all tasks, failed ones counted as zero
    edit_similarity: float  # mean over all tasks, failed ones counted as zero
    id_exact_match: float  # mean over all tasks, failed ones counted as zero
    id_f1: float  # mean over all tasks, failed ones counted as zero
    coverage: float  # mean over the tasks with a name to add
    without_names_to_add: int  # tasks whose prefix already holds every name of the reference
    line_hits: float  # share of all tasks


class Paired(NamedTuple):
    """
    One condition against the baseline on the same tasks of one dataset, by exact match.

    Unlike two means side by side, this shows how many tasks retrieval fixed and how many it broke.
    """

    condition: str
    dataset: str
    gained: int  # only the condition is right
    lost: int  # only the baseline is right
    both_right: int
    both_wrong: int
    edit_similarity_change: float  # mean over tasks of (condition - baseline); above 0 means the condition is closer


def mean(values: list[float]) -> float:
    """The average, or 0 for no values."""
    return sum(values) / len(values) if values else 0.0


def by_condition_and_dataset(scores: list[Score]) -> dict[tuple[str, str], list[Score]]:
    """Scores grouped by (condition, dataset), in the order they first appear."""
    groups: defaultdict[tuple[str, str], list[Score]] = defaultdict(list)
    for row in scores:
        groups[row.condition, row.dataset].append(row)
    return groups


def summarise(scores: list[Score]) -> list[Summary]:
    """One summary per (condition, dataset): task count, failures and mean scores."""
    return [
        Summary(
            condition=condition,
            dataset=dataset,
            tasks=len(rows),
            failed=sum(row.failed for row in rows),
            # The answer's scores.
            exact_match=mean([row.exact_match for row in rows]),
            edit_similarity=mean([row.edit_similarity for row in rows]),
            id_exact_match=mean([row.id_exact_match for row in rows]),
            id_f1=mean([row.id_f1 for row in rows]),
            # The retrieved code's relevance, whatever the answer.
            coverage=mean([row.coverage for row in rows if row.coverage is not None]),
            without_names_to_add=sum(row.coverage is None for row in rows),
            line_hits=mean([row.line_hit for row in rows]),
        )
        for (condition, dataset), rows in by_condition_and_dataset(scores).items()
    ]


def paired(scores: list[Score], baseline: str = "none") -> list[Paired]:
    """Every other (condition, dataset) against the baseline's score on the very same tasks."""
    baseline_by_task = {row.task_id: row for row in scores if row.condition == baseline}
    comparisons = []
    for (condition, dataset), rows in by_condition_and_dataset(scores).items():
        if condition == baseline:
            continue
        # Each task as (baseline's score, this condition's score).
        pairs = [(baseline_by_task[row.task_id], row) for row in rows]
        # How many tasks fall in each (baseline right?, condition right?) cell.
        outcomes = Counter((base.exact_match, other.exact_match) for base, other in pairs)
        comparisons.append(Paired(
            condition=condition,
            dataset=dataset,
            gained=outcomes[False, True],
            lost=outcomes[True, False],
            both_right=outcomes[True, True],
            both_wrong=outcomes[False, False],
            edit_similarity_change=mean([other.edit_similarity - base.edit_similarity for base, other in pairs]),
        ))
    return comparisons


class CoverageBin(NamedTuple):
    """The tasks of one (condition, dataset) whose retrieved code shows none, part or all of the names to add."""

    condition: str
    dataset: str
    coverage: str  # "none", "partial" or "full"
    tasks: int
    exact_match: float
    id_exact_match: float


COVERAGE_BINS = ("none", "partial", "full")


def coverage_bin(coverage: float) -> str:
    """How many of the names to add the retrieved code shows: "none", "partial" or "full"."""
    if coverage == 0:
        return "none"
    return "full" if coverage == 1 else "partial"


def by_coverage(scores: list[Score]) -> list[CoverageBin]:
    """
    How often answers are right when retrieval showed none, part or all of the names the answer needs. Tasks with no
    name to add are left out: retrieval could not help them by showing a name.
    """
    bins = []
    for (condition, dataset), rows in by_condition_and_dataset(scores).items():
        for name in COVERAGE_BINS:
            # A task without coverage (no name to add) falls in no bin.
            matching = [row for row in rows if row.coverage is not None and coverage_bin(row.coverage) == name]

            bins.append(CoverageBin(
                condition=condition,
                dataset=dataset,
                coverage=name,
                tasks=len(matching),
                exact_match=mean([row.exact_match for row in matching]),
                id_exact_match=mean([row.id_exact_match for row in matching]),
            ))
    return bins
