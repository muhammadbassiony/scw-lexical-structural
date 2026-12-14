"""The paper's figures and tables, from a scored run folder alone. No model calls, so it can be rerun any time.

    write_figures(Path("runs/20261208-124240-sample500"))
    → figures/*.pdf (charts, for \\includegraphics), figures/*.tex (tables, for \\input) and figures/tables.md
      (the same tables in Markdown) in the run folder

Reads scores.csv and summary.csv (written by `report`), tasks.jsonl and prompts.jsonl. Datasets are never pooled
for scores: each chart has one panel per dataset; the only exceptions say why in their docstring.
"""

import itertools
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap, LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure

from .report import markdown_table
from .retrieval import METHODS, RETRIEVAL_BUDGETS

BASELINE = METHODS[0].name  # "none"
RETRIEVAL_METHODS = [method.name for method in METHODS[1:]]
FOCUS_BUDGET = 2048  # the middle budget, for the few charts that need one budget per method

# The answer's scores, in percent in every chart and table, with the axis label of each.
METRICS = ["exact_match", "edit_similarity", "id_exact_match", "id_f1"]
LABELS = {
    "exact_match": "Exact match – EM (%)",  # noqa: RUF001 (en dash as in the paper)
    "edit_similarity": "Edit similarity – ES (%)",  # noqa: RUF001 (en dash as in the paper)
    "id_exact_match": "Identifier match – ID.EM (%)",  # noqa: RUF001 (en dash as in the paper)
    "id_f1": "Identifier F1 (%)",
    "identifier_coverage": "Identifier coverage (%)",
}
SHORT = {"exact_match": "EM", "edit_similarity": "ES", "id_exact_match": "ID.EM", "id_f1": "ID F1"}

# Panel order and names in the paper.
DATASET_LABELS = {
    "repoeval-line": "RepoEval line",
    "repoeval-api": "RepoEval API",
    "lca-inproject": "LCA medium",
    "lca-inproject-large": "LCA large",
    "lca-inproject-huge": "LCA huge",
    "recceval": "ReccEval",
}

# One colour and marker per method, the same in every chart; the marker keeps them apart in grey print.
# Colours: the first three categorical slots of the dataviz reference palette, checked for colour blindness.
STYLE = {"bm25": ("#257de0", "o"), "unranked": ("#f47230", "s"), "draco": ("#00b894", "^")}
# A second cue besides colour, for colour-blind readers: a line style per method in line charts, a hatch in bars.
LINE_STYLE = {"bm25": "-", "unranked": ":", "draco": "-."}
HATCH = {BASELINE: "", "bm25": "", "unranked": "///", "draco": "..."}
BASELINE_COLOUR = "#666666"
INK, LIGHT_INK = "#191919", "#ffffff"
GAINED_COLOUR, LOST_COLOUR = "#191919", "#9c9c9c"

# Change against the baseline: red for worse, blue for better, grey for no change, so the sign reads without numbers.
DIVERGING = LinearSegmentedColormap.from_list("change", ["#b8292b", "#ec4647", "#efefef", "#338ced", "#0f4a96"])
# Long Code Arena's repository-size bins, in characters; the retrieval-time chart groups repositories by them.
SIZE_EDGES = [0, 48_000, 192_000, 768_000, math.inf]
SIZE_LABELS = ["<48", "48–192", "192–768", ">768"]  # thousand characters  # noqa: RUF001 (en dash for ranges)

# The repository heatmap only for RepoEval: eight repositories each, where the other datasets have too many to read.
HEATMAP_DATASETS = ["repoeval-line", "repoeval-api"]
HEATMAP_REACH = 30  # colour scale ±30 points, about the largest change; larger ones take the end colour

TEXT_WIDTH_INCHES = 7.0  # a two-column page (IEEEtran); a full-width figure


def write_figures(run_dir: Path) -> list[Path]:
    """Every figure and table of the paper, from one run; returns the files written."""
    # Read the run folder. Scores become percentages, as the paper reports them.
    scores = pd.read_csv(run_dir / "scores.csv")
    summary = pd.read_csv(run_dir / "summary.csv")
    tasks = read_jsonl(run_dir / "tasks.jsonl", ["id", "repo", "snapshot", "path"])
    prompts = read_jsonl(run_dir / "prompts.jsonl", ["task_id", "condition", "retrieved_tokens", "index_seconds",
                                                     "query_seconds"])
    scores = scores.merge(tasks.rename(columns={"id": "task_id"}), on="task_id")
    scores[METRICS] = scores[METRICS] * 100
    summary[[*METRICS, "identifier_coverage"]] = summary[[*METRICS, "identifier_coverage"]] * 100

    mpl.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e5e5e5", "pdf.fonttype": 42})
    out = run_dir / "figures"
    out.mkdir(exist_ok=True)

    charts = {
        "em_by_budget": by_budget(summary, "exact_match", with_baseline=True),
        "gained_lost": gained_and_lost(scores),
        "coverage_by_budget": by_budget(summary, "identifier_coverage", with_baseline=False),
        "em_vs_id_f1": em_against_id_f1(summary),
        "em_vs_cost": em_against_cost(summary),
        "metrics_at_2048": metrics_at_focus(summary),
        "repo_heatmap": repository_heatmap(scores),
        "retrieval_time": retrieval_time(prompts, scores),
    }
    tables = {
        "em_table": scores_table(summary, "exact_match"),
        "es_table": scores_table(summary, "edit_similarity"),
        "cost_table": cost_table(summary, prompts),
    }

    written = []
    for name, figure in charts.items():
        if figure is not None:
            written.append(out / f"{name}.pdf")
            figure.savefig(written[-1], bbox_inches="tight")
    for name, table in tables.items():
        written.append(out / f"{name}.tex")
        written[-1].write_text(table.latex())

    # The same tables as Markdown, to read without compiling.
    written.append(out / "tables.md")
    written[-1].write_text("\n\n".join(f"## {name}\n\n{table.markdown()}" for name, table in tables.items()) + "\n")
    return written


def read_jsonl(path: Path, columns: list[str]) -> pd.DataFrame:
    """Only the named fields of a JSON-lines file; prompts.jsonl holds every prompt's text, which is not needed."""
    with path.open() as source:
        return pd.DataFrame.from_records(
            ({column: row.get(column) for column in columns} for row in map(json.loads, source)), columns=columns
        )


# --- Pure helpers -------------------------------------------------------------------------------------------------


def size_bin(characters: float) -> str:
    """Long Code Arena's size bin of a repository with this many characters."""
    for low, high, label in zip(SIZE_EDGES, SIZE_EDGES[1:], SIZE_LABELS, strict=False):
        if low <= characters < high:
            return label
    raise ValueError(f"no size bin for {characters}")


def paired_counts(scores: pd.DataFrame, condition: str, against: str) -> tuple[int, int]:
    """(gained, lost) of a variant against another on the same tasks of one dataset. Right is any exact match above
    zero, so it works on 0/1 and on percentages."""
    wide = scores.pivot(index="task_id", columns="condition", values="exact_match")
    gained = int(((wide[condition] > 0) & (wide[against] == 0)).sum())
    lost = int(((wide[condition] == 0) & (wide[against] > 0)).sum())
    return gained, lost


def axis_top(values: pd.Series) -> float:
    """The next multiple of ten above the largest value, so an axis fits the data whatever the model."""
    return 10 * math.ceil(values.max() / 10)


# --- Charts -------------------------------------------------------------------------------------------------------


def datasets_in(frame: pd.DataFrame) -> list[str]:
    """The run's datasets in the paper's order."""
    present = set(frame["dataset"])
    return [dataset for dataset in DATASET_LABELS if dataset in present]


def panels(count: int, height: float = 4.2, *, share: bool = False) -> tuple[Figure, list[Axes]]:
    """A full-width figure with up to three panels per row; panels beyond `count` are hidden."""
    columns = min(count, 3)
    rows = math.ceil(count / columns)
    figure = Figure(figsize=(TEXT_WIDTH_INCHES, height * rows / 2), layout="constrained")
    axes = list(figure.subplots(rows, columns, squeeze=False, sharex=share, sharey=share).flat)

    # Shared axes hide the inner panels' tick labels; keep them so every panel reads on its own.
    for ax in axes:
        ax.tick_params(labelbottom=True, labelleft=True)
    for unused in axes[count:]:
        unused.set_visible(False)
    return figure, axes[:count]


def method_legend(figure: Figure, axes: Axes) -> None:
    """One legend for the whole figure, above the panels."""
    handles, labels = axes.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=len(labels), frameon=False)


def annotated_grid(ax: Axes, values: np.ndarray, colours: Colormap, scale: Normalize, text: str) -> None:
    """A heatmap with its value written in every cell, in ink that stays readable on dark cells."""
    ax.imshow(values, cmap=colours, norm=scale, aspect="auto")
    for row, column in np.ndindex(values.shape):
        value = round(float(values[row, column])) + 0  # + 0 turns -0 into 0, so a cell never reads "-0"
        red, green, blue, _ = colours(scale(value))
        dark = 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5
        ax.text(column, row, text.format(value), ha="center", va="center", fontsize=6,
                color=LIGHT_INK if dark else INK)
    ax.grid(visible=False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def budget_axis(axes: Axes) -> None:
    """Budgets on a log-2 axis, labelled as they are named."""
    axes.set_xscale("log", base=2)
    axes.set_xticks(RETRIEVAL_BUDGETS, [f"{budget:,}" for budget in RETRIEVAL_BUDGETS])
    axes.minorticks_off()


def by_budget(summary: pd.DataFrame, column: str, *, with_baseline: bool) -> Figure:
    """A mean score against the retrieval budget: one line per method, one panel per dataset, one scale for all."""
    datasets = datasets_in(summary)
    figure, axes = panels(len(datasets), share=True)
    for ax, dataset in zip(axes, datasets, strict=True):
        rows = summary[summary["dataset"] == dataset]
        if with_baseline:
            baseline = rows.loc[rows["method"] == BASELINE, column].iloc[0]
            ax.axhline(baseline, color=BASELINE_COLOUR, linestyle="--", linewidth=1.5, label=BASELINE)
        for method in RETRIEVAL_METHODS:
            line = rows[rows["method"] == method].sort_values("budget")
            colour, marker = STYLE[method]
            ax.plot(line["budget"], line[column], color=colour, marker=marker, linestyle=LINE_STYLE[method],
                    linewidth=2, markersize=5, label=method)
        budget_axis(ax)
        ax.set_ylim(0, axis_top(summary[column]))
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_xlabel("Retrieval budget (tokens)")
        ax.set_ylabel(LABELS[column])
    method_legend(figure, axes[0])
    return figure


def metrics_at_focus(summary: pd.DataFrame) -> Figure:
    """All four answer scores at the focus budget, the baseline beside each method: do the metrics agree?"""
    datasets = datasets_in(summary)
    figure, axes = panels(len(datasets))
    shown = [BASELINE, *RETRIEVAL_METHODS]
    width = 0.8 / len(shown)
    for ax, dataset in zip(axes, datasets, strict=True):
        rows = summary[summary["dataset"] == dataset]
        for offset, method in enumerate(shown):
            row = rows[(rows["method"] == method) & (rows["budget"].isin([0, FOCUS_BUDGET]))].iloc[0]
            positions = [index + (offset - (len(shown) - 1) / 2) * width for index in range(len(METRICS))]
            colour = BASELINE_COLOUR if method == BASELINE else STYLE[method][0]
            ax.bar(positions, [row[metric] for metric in METRICS], width=width * 0.9, color=colour,
                   hatch=HATCH[method], edgecolor="white", linewidth=0, label=method)
        ax.set_xticks(range(len(METRICS)), [SHORT[metric] for metric in METRICS])
        ax.set_ylim(0, 100)
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_ylabel("Score (%)")
    method_legend(figure, axes[0])
    return figure


def gained_and_lost(scores: pd.DataFrame) -> Figure:
    """Tasks each method turned from wrong to right (right of zero) and right to wrong (left) by exact match, against
    the baseline at the focus budget. One scale for every panel, so bar lengths compare across datasets."""
    datasets = datasets_in(scores)
    counts = {(dataset, method): paired_counts(scores[scores["dataset"] == dataset], f"{method}-{FOCUS_BUDGET}",
                                               BASELINE)
              for dataset in datasets for method in RETRIEVAL_METHODS}
    gain_reach = max(gained for gained, _ in counts.values())
    loss_reach = max(lost for _, lost in counts.values())

    figure, axes = panels(len(datasets), height=3.2, share=True)
    for ax, dataset in zip(axes, datasets, strict=True):
        for position, method in enumerate(RETRIEVAL_METHODS):
            gained, lost = counts[dataset, method]
            ax.barh(position, gained, color=GAINED_COLOUR, height=0.6,
                    label="gained: right only with retrieval" if position == 0 else None)
            ax.barh(position, -lost, color=LOST_COLOUR, height=0.6, hatch="///", edgecolor="white", linewidth=0,
                    label="lost: right only without retrieval" if position == 0 else None)
            ax.text(gained, position, f" +{gained}", va="center")
            ax.text(-lost, position, f"\u2212{lost} ", va="center", ha="right")
        ax.set_xlim(-loss_reach * 2.5, gain_reach * 1.3)  # room for the labels at both ends
        ax.axvline(0, color="#191919", linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_yticks(range(len(RETRIEVAL_METHODS)), RETRIEVAL_METHODS)
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_xlabel("Tasks of 500")
    axes[0].invert_yaxis()  # shared by every panel: the first method on top
    method_legend(figure, axes[0])
    return figure


def em_against_id_f1(summary: pd.DataFrame) -> Figure:
    """
    Exact match against identifier F1, one point per variant, the baseline in grey: does a variant that gets more
    names right (identifier F1) also get more lines exactly right (EM)? Shared axes, so panels compare directly.
    """
    datasets = datasets_in(summary)
    x_top, y_top = axis_top(summary["id_f1"]), axis_top(summary["exact_match"])
    figure, axes = panels(len(datasets), share=True)
    for ax, dataset in zip(axes, datasets, strict=True):
        rows = summary[summary["dataset"] == dataset]
        baseline = rows[rows["method"] == BASELINE]
        ax.scatter(baseline["id_f1"], baseline["exact_match"], color=BASELINE_COLOUR, marker="D", s=30,
                   label=BASELINE, zorder=3)
        for method in RETRIEVAL_METHODS:
            points = rows[rows["method"] == method]
            colour, marker = STYLE[method]
            ax.scatter(points["id_f1"], points["exact_match"], color=colour, marker=marker, s=30, alpha=0.7,
                       edgecolor="white", linewidth=0.5, label=method, zorder=3)
        ax.set_xlim(0, x_top)
        ax.set_ylim(0, y_top)
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_xlabel(LABELS["id_f1"])
        ax.set_ylabel(LABELS["exact_match"])
    method_legend(figure, axes[0])
    return figure


def em_against_cost(summary: pd.DataFrame) -> Figure:
    """
    Exact match against the price per 1,000 tasks, one line per method through its budgets, the baseline in grey:
    how much accuracy each extra dollar buys. Shared axes, so panels compare directly.
    """
    summary = summary.assign(usd_per_1000=summary["cost"] / summary["tasks"] * 1000)
    datasets = datasets_in(summary)
    x_top = 0.05 * math.ceil(summary["usd_per_1000"].max() / 0.05)
    figure, axes = panels(len(datasets), share=True)
    for ax, dataset in zip(axes, datasets, strict=True):
        rows = summary[summary["dataset"] == dataset]
        baseline = rows[rows["method"] == BASELINE]
        ax.scatter(baseline["usd_per_1000"], baseline["exact_match"], color=BASELINE_COLOUR, marker="D", s=30,
                   label=BASELINE, zorder=3)
        for method in RETRIEVAL_METHODS:
            line = rows[rows["method"] == method].sort_values("budget")
            colour, marker = STYLE[method]
            ax.plot(line["usd_per_1000"], line["exact_match"], color=colour, marker=marker,
                    linestyle=LINE_STYLE[method], linewidth=1.5, markersize=5, label=method, zorder=3)
        ax.set_xlim(0, x_top)
        ax.set_ylim(0, axis_top(summary["exact_match"]))
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_xlabel("USD per 1,000 tasks")
        ax.set_ylabel(LABELS["exact_match"])
    method_legend(figure, axes[0])
    return figure


def change_against_baseline(scores: pd.DataFrame) -> pd.DataFrame:
    """The focus budget's rows, each with its change in exact match against the baseline on the same task."""
    baseline = scores[scores["condition"] == BASELINE].set_index("task_id")["exact_match"]
    focus = scores[scores["budget"] == FOCUS_BUDGET]
    return focus.assign(change=focus["exact_match"].to_numpy() - baseline.loc[focus["task_id"]].to_numpy())


def repository_heatmap(scores: pd.DataFrame) -> Figure | None:
    """Change in exact match against the baseline per repository and method, at the focus budget, with the number
    of tasks per repository. None for a run without RepoEval."""
    datasets = [dataset for dataset in HEATMAP_DATASETS if dataset in set(scores["dataset"])]
    if not datasets:
        return None
    figure = Figure(figsize=(TEXT_WIDTH_INCHES, 2.6), layout="constrained")
    axes = list(figure.subplots(1, len(datasets), squeeze=False).flat)
    scale = Normalize(-HEATMAP_REACH, HEATMAP_REACH)  # the same in both panels, so equal colours mean equal changes
    for ax, dataset in zip(axes, datasets, strict=True):
        focus = change_against_baseline(scores[scores["dataset"] == dataset])
        grid = focus.pivot_table(index="repo", columns="method", values="change", aggfunc="mean")[RETRIEVAL_METHODS]
        tasks_per_repo = focus.groupby("repo")["task_id"].nunique()
        annotated_grid(ax, grid.to_numpy(), DIVERGING, scale, "{:+.0f}")
        ax.xaxis.tick_top()
        ax.set_xticks(range(len(RETRIEVAL_METHODS)), RETRIEVAL_METHODS)
        ax.set_yticks(range(len(grid)), [f"{repo.split('_', 1)[-1]} ({tasks_per_repo[repo]})" for repo in grid.index])
        ax.set_xlabel(DATASET_LABELS[dataset])
    figure.colorbar(ScalarMappable(scale, cmap=DIVERGING), ax=axes, label="EM change (points)", shrink=0.8)
    return figure


def retrieval_time(prompts: pd.DataFrame, scores: pd.DataFrame) -> Figure:
    """
    Median index and query time per method, by repository size (Long Code Arena's bins), on one shared time axis.
    All datasets together: these are machine times, not scores, and repository size is what they depend on.
    """
    task_columns = ["dataset", "snapshot", "path", "repo_characters"]
    task_info = scores.drop_duplicates("task_id").set_index("task_id")[task_columns]
    methods = scores.drop_duplicates("condition").set_index("condition")["method"]
    timed = prompts.dropna(subset=["index_seconds"]).join(task_info, on="task_id")
    timed = timed.assign(method=timed["condition"].map(methods), size=timed["repo_characters"].map(size_bin))
    # Every budget repeats a task's times, so one row per (task, method).
    timed = timed[timed["method"] != BASELINE].drop_duplicates(["task_id", "method"])

    figure = Figure(figsize=(TEXT_WIDTH_INCHES, 2.6), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    for ax, column, title in zip(axes, ["index_seconds", "query_seconds"],
                                 ["Index", "Search"],
                                 strict=True):
        index_key = ["dataset", "snapshot", "path", "method"]
        samples = timed.drop_duplicates(index_key) if column == "index_seconds" else timed
        for method in RETRIEVAL_METHODS:
            medians = samples[samples["method"] == method].groupby("size")[column].median() * 1000
            present = [label for label in SIZE_LABELS if label in medians.index]
            colour, marker = STYLE[method]
            ax.plot([SIZE_LABELS.index(label) for label in present], [medians[label] for label in present],
                    color=colour, marker=marker, linestyle=LINE_STYLE[method], linewidth=2, markersize=5,
                    label=method)
        ax.set_yscale("log")
        ax.set_xticks(range(len(SIZE_LABELS)), SIZE_LABELS)
        ax.set_xlabel("Repository size (thousand characters)")
        ax.set_title(title)
    axes[0].set_ylabel("Median time (ms, log scale)")
    method_legend(figure, axes[0])
    return figure


# --- Tables -------------------------------------------------------------------------------------------------------


class Table(NamedTuple):
    """A paper table, written as LaTeX for the paper and as Markdown to read quickly."""

    columns: str  # LaTeX column alignment, e.g. "lrr"
    header: list[str]
    rows: list[list[str]]
    bold: frozenset[tuple[int, int]] = frozenset()  # (row, column) of cells to set in bold

    def latex(self) -> str:
        """A booktabs tabular, ready for \\input inside a table environment; variant names in typewriter, as in the
        text, and a rule between methods."""
        rows = self.styled(lambda cell: f"\\textbf{{{cell}}}")
        header = [cell.replace("%", "\\%") for cell in self.header]  # a bare % would comment out the rest of the line
        lines = [f"\\begin{{tabular}}{{{self.columns}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
        for position, row in enumerate(rows):
            if position > 0 and method_of(rows[position - 1][0]) != method_of(row[0]):
                lines.append("\\midrule")
            lines.append(" & ".join([f"\\texttt{{{row[0]}}}", *row[1:]]) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(lines) + "\n"

    def markdown(self) -> str:
        return "\n".join(markdown_table(self.header, self.styled(lambda cell: f"**{cell}**")))

    def styled(self, bold: Callable[[str], str]) -> list[list[str]]:
        """The rows, with the bold cells written by `bold`."""
        return [[bold(cell) if (r, c) in self.bold else cell for c, cell in enumerate(row)]
                for r, row in enumerate(self.rows)]


def method_of(variant: str) -> str:
    """The method of a variant name: "bm25" for "bm25-1024", "none" for the baseline."""
    return variant.split("-", 1)[0]


def scores_table(summary: pd.DataFrame, metric: str) -> Table:
    """One answer score in percent, one row per variant, one column per dataset; each dataset's best in bold."""
    datasets = datasets_in(summary)
    variants = list(dict.fromkeys(summary["condition"]))
    value = {(variant, dataset): score for variant, dataset, score
             in zip(summary["condition"], summary["dataset"], summary[metric], strict=True)}
    rows = [[variant] + [f"{value[variant, dataset]:.1f}" for dataset in datasets] for variant in variants]

    # Bold every variant that ties for the best printed value.
    best = {dataset: f"{max(value[variant, dataset] for variant in variants):.1f}" for dataset in datasets}
    bold = frozenset((r, c + 1) for r, c in itertools.product(range(len(variants)), range(len(datasets)))
                     if rows[r][c + 1] == best[datasets[c]])
    header = ["Variant"] + [DATASET_LABELS[dataset] for dataset in datasets]  # the metric goes in the caption
    return Table("l" + "r" * len(datasets), header, rows, bold)


def cost_table(summary: pd.DataFrame, prompts: pd.DataFrame) -> Table:
    """Per variant, over all datasets: retrieved and input tokens per task, and cost per 1,000 tasks. Pooled, as
    cost is a property of the run, not a score."""
    totals = summary.groupby("condition", sort=False)[["tasks", "input_tokens", "cost"]].sum()
    retrieved = prompts.groupby("condition")["retrieved_tokens"].mean().to_dict()
    rows = [[str(variant), f"{retrieved[variant]:,.0f}", f"{input_tokens / tasks:,.0f}",
             f"{cost / tasks * 1000:.3f}"]
            for variant, tasks, input_tokens, cost
            in zip(totals.index, totals["tasks"], totals["input_tokens"], totals["cost"], strict=True)]
    return Table("lrrr", ["Variant", "Retrieved tokens", "Input tokens", "USD per 1,000 tasks"], rows)
