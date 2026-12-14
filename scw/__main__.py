"""Command line: python -m scw dry|run|report|figures|download. Each command is one function below; main() picks it.

    python -m scw download          → fetch missing datasets and the tokenizer
    python -m scw dry --debug       → a new run folder with its prompts; no model calls
    python -m scw run --debug       → a new run folder: prepare → generate → report
    python -m scw run runs/<id>     → continue that run
    python -m scw report runs/<id>  → rescore and rewrite the report; no model calls
    python -m scw figures runs/<id> → the paper's figures and tables from a scored run; no model calls
"""

import argparse
import os
from functools import partial
from pathlib import Path

from .datasets import download
from .figures import write_figures
from .model import complete, openai_client
from .report import write_report
from .run import DEBUG_SAMPLE, create_run_folder, generate, prepare, read_run_settings


def parse_args() -> argparse.Namespace:
    """
    The command, then either an existing run folder or the size of a new run (--debug, --sample N, or neither
    for every task). The two cannot be combined, so a continued run always keeps its own sample.
    """
    parser = argparse.ArgumentParser(description="Code completion experiment: every retrieval method at every "
                                                 "budget on the same tasks.")
    parser.add_argument("command", choices=["dry", "run", "report", "figures", "download"],
                        help="dry: build and save the prompts, no model calls; run: also generate and report; "
                             "report: rescore a run from its folder; figures: draw the paper's figures and tables "
                             "from a scored run; download: fetch missing datasets and tokenizer")
    which_run = parser.add_mutually_exclusive_group()
    which_run.add_argument("run_dir", nargs="?", type=Path,
                           help="an existing run folder, e.g. runs/20261201-101500-debug")
    which_run.add_argument("--debug", action="store_true", help=f"a new run on {DEBUG_SAMPLE} tasks per dataset")
    which_run.add_argument("--sample", type=int, metavar="N", help="a new run on N tasks per dataset, e.g. 200")
    args = parser.parse_args()
    if args.command in ("report", "figures") and args.run_dir is None:
        parser.error(f"{args.command} needs a run folder, e.g. runs/20261201-101500-debug")
    return args


def main() -> None:
    args = parse_args()
    if args.command == "download":
        download()
    elif args.command == "report":
        print(write_report(args.run_dir))
    elif args.command == "figures":
        for path in write_figures(args.run_dir):
            print(path)
    elif args.command == "dry":
        dry(open_run(args))
    else:
        run(open_run(args))


def open_run(args: argparse.Namespace) -> Path:
    """The run folder given on the command line, or a new one named after its sample size."""
    if args.run_dir is not None:
        run_dir = args.run_dir
    elif args.debug:
        run_dir = create_run_folder(DEBUG_SAMPLE, suffix="-debug")
    elif args.sample:
        run_dir = create_run_folder(args.sample, suffix=f"-sample{args.sample}")
    else:
        run_dir = create_run_folder(None, suffix="")  # every task
    print(f"Run {run_dir}")
    return run_dir


def prepare_if_needed(run_dir: Path) -> None:
    """prompts.jsonl only exists once prepare finished, so a new or interrupted run prepares (again)."""
    if not (run_dir / "prompts.jsonl").exists():
        prepare(run_dir)


def dry(run_dir: Path) -> None:
    """Stage 1 only: tasks and prompts, to inspect before paying for model calls."""
    prepare_if_needed(run_dir)
    print(f"Dry run: no model calls. Prompts: {run_dir}/prompts.jsonl")


def run(run_dir: Path) -> None:
    """All three stages. Calls already answered are skipped, so this also continues a stopped run."""
    prepare_if_needed(run_dir)

    # ask(prompt) is complete(client, the run's model settings, prompt): the model settings come from run.json,
    # while the server, key and concurrency come from .env.
    ask = partial(complete, openai_client(), read_run_settings(run_dir).model)
    generate(run_dir, ask, workers=int(os.environ["MODEL_CONCURRENCY"]))

    print(write_report(run_dir))
    print(f"Report, CSV files and examples: {run_dir}/. Failed or missing calls are retried by: task run -- {run_dir}")


if __name__ == "__main__":
    main()
