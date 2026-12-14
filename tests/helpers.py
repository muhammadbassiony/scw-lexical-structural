"""Small shared test values; no dataset, tokenizer file or network is needed."""

from pathlib import Path
from typing import override

from tokenizers import Tokenizer, models, pre_tokenizers

from scw.datasets import Dataset, Task


def word_tokenizer() -> Tokenizer:
    """One token per whitespace-separated word."""
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return tokenizer


def make_task(prefix: str = "import os\n", task_id: str = "repoeval-line:repo/a.py:1") -> Task:
    return Task(id=task_id, dataset="repoeval-line", repo="repo", path="repo/a.py", line=1, snapshot="repo",
                prefix=prefix, reference="    SECRET_ANSWER = 1")


# A small repository whose ranking and prompts are pinned in the tests: these values must not change
# when the code that produces them moves.
PINNED_FILES = {
    "repo/a.py": "from repo.config import load_config\n\nSECRET_ANSWER = 1\n",  # the target file
    "repo/config.py": "import yaml\n\n\ndef load_config(path):\n    with open(path) as handle:\n"
                      "        return yaml.safe_load(handle)\n",
    "repo/train.py": "".join(f"step{number} = model.fit(batch{number})\n" for number in range(12)),
    "repo/utils.py": "def save_config(config, path):\n    yaml.dump(config, open(path, 'w'))\n",
}
PINNED_PREFIX = ("from repo.config import load_config\n\n\ndef main(path):\n    config = load_config(path)\n"
                 "    model.fit(config)\n")
# What other_files() leaves for the pinned task: everything but the target file.
PINNED_OTHER_FILES = {path: text for path, text in PINNED_FILES.items() if path != "repo/a.py"}


class InMemory(Dataset):
    """One repository snapshot held in memory."""

    name = "in-memory"
    output_tokens = 128

    def __init__(self, files: dict[str, str], includes_target_file: bool) -> None:
        self.files, self.includes_target_file = files, includes_target_file

    @override
    def tasks(self) -> list[Task]:
        return []

    @override
    def repo_files(self, snapshot: str) -> dict[str, str]:
        return self.files

    @override
    def whole_repository(self, task: Task) -> dict[str, str]:
        return self.files

    @override
    def downloads(self) -> dict[Path, str]:
        return {}
