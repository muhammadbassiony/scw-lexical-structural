# DraCo authors' code (unchanged)

Copied from [nju-websoft/DraCo](https://github.com/nju-websoft/DraCo/tree/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/src) at commit `7d558cd`, under the GNU General Public License v3.0 ([LICENSE](LICENSE)). Do not edit these files: changes belong in `DraCoRetriever` (`../retrieval.py`), so a diff against the commit stays empty.

| File | What it does |
|---|---|
| `pyfile_parse.py` | Parses one repository file into its definitions (modules, classes, functions, variables) and their relations |
| `extract_dataflow.py` | Parses the prefix into a dataflow graph: where each value comes from |
| `graph.py` | Walks that graph (`tGraph`): the variables of the last line back to the imports they depend on |
| `node_prompt.py` | Resolves imports inside the repository, searches definitions depth-first and rebuilds them as code |
| `standard_modules.json` | Python's standard modules, which are never retrieved |

Not copied: `preprocess.py` and `generator.py` (adapted in `DraCoRetriever`), `tokenizer.py` (the harness has its own budget cut), `main.py`, `utils.py` (their settings are class attributes of `DraCoRetriever`), `config.yaml`.
