"""Turn a task and its retrieved chunks into the exact text sent, inside fixed token budgets.

The layout and truncation follow the CrossCodeEval authors' chat-model setup (Ding et al. 2023),
Copyright Amazon.com, Inc. or its affiliates, Apache License 2.0:
https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/scripts/openai_inference.py

    PromptBuilder(tokenizer, PREFIX_TOKENS).build(task, Condition("bm25-1024", BM25Retriever(), 1024), chunks)
    → Prompt(text="<retrieved code as comments>\n<prefix>", prefix_tokens=812, retrieved_tokens=1024,
             chunks=[ShownChunk(path="repo/config.py", first_line=4, last_line=9, score=7.2, cut=False), …], …)
"""

import re

from pydantic import BaseModel, ConfigDict
from tokenizers import Tokenizer

from .datasets import DATASETS, Task
from .retrieval import Chunk, Condition

# Project-written; the authors' "You are Codex ..." prompt names a model we do not use.
# Why this wording: chat models answered with prose before a code fence, and skipped ahead (e.g. to a new test function
# instead of the next line), both scoring zero. ReccEval's cursors are inside a line whose rest is the reference,
# so an unfinished line must be finished before a new one starts; chat models tend to rewrite that line from its
# start instead, which scores zero. No code example: models copied it into unrelated answers.
SYSTEM_PROMPT = ("Continue the code exactly where it stops. The code may stop in the middle of a line, or even in "
                 "the middle of a name: then reply with only the missing rest of that line, starting from the exact "
                 "character where the code stops, without repeating anything already written. Otherwise start with "
                 "the line that comes next. Reply with only the code that comes next: no explanations, no Markdown, "
                 "and do not repeat the code you were given.")
PREFIX_TOKENS = 2048  # code before the cursor in the file being completed; the same for every method and budget
OUTPUT_TOKENS = {dataset.name: dataset.output_tokens for dataset in DATASETS}

# The authors' format for retrieved code, as Python comments:
# https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/prompt_builder/augment_with_cfc.py#L139-L143
HEADER = "# Here are some relevant code fragments from other files of the repo:\n\n"
FRAGMENT = "# the below code fragment can be found in:\n"  # then the path, then the commented code


class ShownChunk(BaseModel):
    """A retrieved chunk that made it into the prompt, at least in part."""

    model_config = ConfigDict(extra="forbid")

    path: str
    first_line: int  # 1-based
    last_line: int
    score: float
    cut: bool  # the budget cut this chunk short


class Prompt(BaseModel):
    """The full request for one (task, condition): exactly what is sent, and what it holds."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    condition: str
    max_tokens: int  # output limit of the task's dataset
    text: str  # the user message, exactly as sent
    prefix_tokens: int
    retrieved_tokens: int
    chunks: list[ShownChunk]  # best first
    # The method's time for this task in prepare, the same at every budget; None until prepare adds it.
    index_seconds: float | None = None  # index(): once per target file, so shared by that file's tasks
    query_seconds: float | None = None  # query(): once per task


def chunk_block(chunk: Chunk) -> str:
    """One chunk under its path, every line commented out."""
    return (f"{FRAGMENT}# {chunk.path}\n"
            + "\n".join(f"# {line}" for line in chunk.text.strip("\n").splitlines()) + "\n\n")


def format_chunks(chunks: list[Chunk]) -> str:
    """Retrieved code for every method, best first, in the authors' format."""
    if not chunks:
        return ""
    return HEADER + "".join(chunk_block(chunk) for chunk in chunks)


def retrieved_code(text: str, prefix: str) -> str:
    """
    The retrieved code a prompt shows, as code: the prompt's text without the prefix after it (`prefix` is the
    baseline's prompt for the same task, which is the prefix alone), without the format's header and path lines,
    and with each line's comment mark removed. Empty when nothing was retrieved.
    """
    if text == prefix:
        return ""
    block = text.removesuffix("\n" + prefix).removeprefix(HEADER)
    # Each chunk's two label lines; the budget cut can leave the path line empty or partial.
    block = re.sub(f"^{re.escape(FRAGMENT)}.*(\n|$)", "", block, flags=re.MULTILINE)

    # The budget cut can end inside the line before a path, whose words are not code.
    last_line = block.rsplit("\n", 1)[-1]
    if FRAGMENT.startswith(last_line):
        block = block.removesuffix(last_line)
    return re.sub(r"^# ?", "", block, flags=re.MULTILINE)


def shown_chunks(chunks: list[Chunk], kept: int) -> list[ShownChunk]:
    """The chunks that start within the first `kept` characters of format_chunks(chunks)."""
    shown = []
    end = len(HEADER)
    for chunk in chunks:
        start, end = end, end + len(chunk_block(chunk))
        if start >= kept:
            break
        shown.append(ShownChunk(path=chunk.path, first_line=chunk.first_line, last_line=chunk.last_line,
                                score=chunk.score, cut=end > kept))
    return shown


# cut_left and cut_right are adapted from the authors' truncate(); character offsets replace decoding token
# ids, so the kept source text is unchanged:
# https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/scripts/openai_inference.py#L109-L127
def cut_left(tokenizer: Tokenizer, text: str, limit: int) -> str:
    """The last `limit` tokens of the text: the code nearest the cursor matters most."""
    encoding = tokenizer.encode(text, add_special_tokens=False)
    if len(encoding.ids) <= limit:
        return text
    if limit == 0:
        return ""
    return text[encoding.offsets[-limit][0]:]


def cut_right(tokenizer: Tokenizer, text: str, limit: int) -> str:
    """The first `limit` tokens of the text: retrieved code is ordered best first."""
    encoding = tokenizer.encode(text, add_special_tokens=False)
    if len(encoding.ids) <= limit:
        return text
    if limit == 0:
        return ""
    return text[:encoding.offsets[limit - 1][1]]


class PromptBuilder:
    """
    Turns one task and one method's ranked chunks into the exact prompt for one condition.

    One builder serves a whole run: every method and budget goes through the same layout and the same cuts,
    so conditions differ only in what was retrieved. Tokens are counted with the run's model tokenizer.
    """

    def __init__(self, tokenizer: Tokenizer, prefix_tokens: int) -> None:
        self.tokenizer = tokenizer
        self.prefix_tokens = prefix_tokens  # the prefix budget, from run.json

    def count(self, text: str) -> int:
        """Tokens in the text, as the model counts them (no special tokens added)."""
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def build(self, task: Task, condition: Condition, chunks: list[Chunk]) -> Prompt:
        """
        Retrieved code, a newline, then the prefix: the authors' prepare_prompt().

        The prefix keeps its last `prefix_tokens` tokens; the formatted chunks keep their first `condition.budget`
        tokens. With nothing retrieved (the baseline, or a repository without other code) the text is the prefix
        alone. The reference is never read here, so it cannot reach the model.
        https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/scripts/openai_inference.py#L130-L149
        """
        prefix = cut_left(self.tokenizer, task.prefix, self.prefix_tokens)
        retrieved = cut_right(self.tokenizer, format_chunks(chunks), condition.budget)
        return Prompt(
            task_id=task.id,
            condition=condition.name,
            max_tokens=OUTPUT_TOKENS[task.dataset],
            text=retrieved + "\n" + prefix if retrieved else prefix,
            prefix_tokens=self.count(prefix),
            retrieved_tokens=self.count(retrieved),
            chunks=shown_chunks(chunks, len(retrieved)),
        )
