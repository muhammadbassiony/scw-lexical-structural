# Lexical and structural retrieval for repository-level code completion

The harness, paper and results of a study that compares BM25 and DraCo retrieval with no retrieval and an unranked control, at fixed retrieval budgets of 512 to 4,096 tokens, on RepoEval, Long Code Arena and ReccEval with one small model (Gemma 4 26B A4B).
Finding: BM25 helped on every benchmark and, except on ReccEval, gave most of its gain already at the smallest budget, while DraCo helped consistently only on ReccEval.

Paper: [`paper/report.tex`](paper/report.tex). Study outputs: [`results/`](results/). License: [GPL-3.0](LICENSE), because [`scw/draco/`](scw/draco/) is the DraCo authors' GPL-3.0 code.

## The harness

A small script-like harness: read RepoEval, Long Code Arena and ReccEval, ask a chat model behind an OpenAI-compatible API ([OpenRouter](https://openrouter.ai/) for full runs, optionally a local [Ollama](https://ollama.com/) for free debug runs) to continue the code at each task's cursor, and score the answers. Every run compares **all methods on the same tasks**: `none` (file prefix only, the baseline), `bm25` (prefix plus code from other files with similar words), `unranked` (the same candidate code in a random order, the control for BM25's choice) and `draco` (prefix plus the repository definitions the prefix's dataflow leads to) at every **retrieval budget** (512, 1,024, 2,048 and 4,096 tokens), so a run has thirteen *conditions*: `none`, `bm25-512` … `bm25-4096`, `unranked-512` … `unranked-4096`, `draco-512` … `draco-4096`.

A run has three stages, each resumable:

```mermaid
flowchart LR
    ENV[".env: server, key, model,<br/>tokenizer, concurrency"] --> RJ[("run.json<br/>frozen settings")]
    RJ --> P["prepare (local, minutes)<br/>tasks, retrieval, prompts"]
    P --> PJ[("tasks.jsonl<br/>prompts.jsonl")]
    PJ --> G["generate (network, hours)<br/>N calls at a time"]
    G --> CJ[("completions.jsonl<br/>append-only")]
    CJ --> R["report (no model calls)"]
    PJ --> R
    R --> OUT[("scores.csv, summary.csv<br/>report.md, examples.md")]
```

## Setup

1. Install Docker with Compose and [Task](https://taskfile.dev/).
2. Copy [`.env.example`](.env.example) to `.env` (never commit it) and keep one of its two blocks; its comments explain the settings. **OpenRouter**, as in the study: set `OPENAI_API_KEY` to a key **with a spending cap**. **Local Ollama**, free: for debug runs.
3. Run **`task download`**: it fetches every missing dataset file, from pinned revisions, and the latest `MODEL_TOKENIZER` tokenizer (present files are skipped; an interrupted download never leaves a half-written file; ReccEval's files must match their pinned SHA-256 checksums, or they are deleted).

## Commands

| Command | What it does |
|---|---|
| `task download` | Missing datasets and the tokenizer. Once per checkout, and after changing `MODEL_TOKENIZER`. |
| `task dry -- [--debug \| --sample N]` | `prepare` into a new run folder: every prompt of every condition. **No model calls.** |
| `task run -- [--debug \| --sample N]` | `prepare` → `generate` → `report` in a new run folder. |
| `task run -- runs/<id>` | Continue that run: prepares again only if `prompts.jsonl` is missing, makes every call without a successful answer, rewrites the report. Stop it any time with Ctrl+C. |
| `task report -- runs/<id>` | Rescore and rewrite the report from the folder alone; no model calls, no `.env` needed. |
| `task figures -- runs/<id>` | The paper's charts (`figures/*.pdf`) and tables (`figures/*.tex`) from a scored run (after `report`); no model calls. |
| `task test`, `task lint` | Unit tests (no datasets, key or network); ruff and pyright. |

- `--debug` is 10 tasks per dataset (60 with the six default datasets), `--sample N` is N per dataset (500, the study sample); neither means all 17,384 tasks. Each dataset's sample is spread over its repositories in proportion to their task counts and drawn at random within each, seeded by the dataset's name: every run of the same size gets the same tasks, and commenting out one dataset does not change another's sample.
- **Leaving a dataset out:** comment out its line in `DATASETS` (`scw/datasets.py`), as `LongCodeArena("small")` is by default (95 tasks, the smallest repositories). Runs then skip it and `task download` no longer fetches it (RepoEval's archives only once both RepoEval lines are out).
- A resumed run keeps its own settings: the model, tokenizer, sample and prefix length come from its `run.json`, not from `.env`. Only the server address, the key and the concurrency are read again (the same Ollama is `localhost` from the host but `host.docker.internal` from Docker).
- Without Docker, from the repository root: `uv run --env-file .env python -m scw run --debug`.

**How long it takes:** the study run (`--sample 500`, 3,000 tasks × 13 conditions = 39,000 calls) took about 4.1 hours at `MODEL_CONCURRENCY=8` on OpenRouter and cost about $6.25. A `--debug` run (780 calls) took about 8 minutes the same way.

## Outputs

Every new run creates `runs/<UTC timestamp>[-debug | -sampleN]/`:

| File | Contents |
|---|---|
| `run.json` | Frozen settings: creation time, sample size, prefix budget, and the model (name, tokenizer, temperature, generation seed if any, provider, service tier, system prompt). |
| `tasks.jsonl` | One line per task, with `repo_size`: `.py` files, characters and model tokens of its whole repository, its own file included. |
| `prompts.jsonl` | One line per (task, condition): the exact text sent, the output limit, token counts, the chunks shown (path, lines, score, whether the budget cut it), and the method's `index_seconds` (per target file) and `query_seconds` (per task). Written as `.part` and renamed when complete. |
| `completions.jsonl` | One line per model call, appended as it arrives: answer, finish reason, tokens, cost, provider, seconds, error. |
| `scores.csv` | One row per (task, condition): `task_id, condition, method, budget, dataset, exact_match, edit_similarity, id_exact_match, id_f1, failed, identifier_coverage, line_hit, repo_files, repo_characters, repo_tokens` (identifier coverage: the share of the reference's names missing from the prefix that the retrieved code shows, empty when the prefix already holds every name). |
| `summary.csv` | One row per (condition, dataset): tasks, failed, mean EM/ES/ID.EM/identifier F1, identifier coverage, tasks without names to add, line hits, input/output tokens and cost. The paper's figures are drawn from these CSV files (`task figures`). |
| `report.md` | Scores, the budget sweep, a task-by-task comparison with `none`, tokens and cost, retrieval time (median index and query time per dataset and method), calls per provider. |
| `examples.md` | The first 5 tasks per dataset, every condition side by side. **Contains answers.** |
| `figures/` | Written by `task figures`: one PDF per chart, one booktabs `.tex` per table for the paper, and `tables.md` with the same tables in Markdown. |
