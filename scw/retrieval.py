"""Retrieval methods: what each one finds for a task in the other files of its repository.

A method indexes the repository's other files once, then answers each task with ranked chunks. Every method's
chunks go through the same formatter and budget cut (prompts.py). The unranked control takes BM25's candidate
chunks in a random order, to show what BM25's choice adds.

    retriever = BM25Retriever()
    retriever.query(retriever.index(dataset.other_files(task)), task)
    → [Chunk(path="repo/config.py", first_line=4, last_line=9, text="def load_config(path):\n…", score=7.2), …]
"""

import copy
import random
import re
from abc import ABC, abstractmethod
from hashlib import sha256
from itertools import groupby
from typing import Any, NamedTuple, override

from rank_bm25 import BM25Okapi

from .datasets import Task
from .draco.extract_dataflow import PythonParser as DataflowParser
from .draco.graph import tGraph
from .draco.node_prompt import projectSearcher
from .draco.pyfile_parse import PythonParser as DefinitionParser

# Every retrieval method runs once per budget (tokens of retrieved code); the baseline retrieves nothing.
RETRIEVAL_BUDGETS = (512, 1024, 2048, 4096)


class Chunk(NamedTuple):
    path: str
    # 1-based lines of the chunk's first and last non-blank lines in its file; for DraCo, whose chunks are rebuilt
    # from definitions, the lines where the first and last shown definitions start
    first_line: int
    last_line: int
    text: str
    score: float = 0.0  # the method's relevance score; set by query()


class Retriever[Index](ABC):
    """What the prompt builder needs from a retrieval method."""

    name: str  # names the method in conditions and reports
    budgets: tuple[int, ...] = RETRIEVAL_BUDGETS

    @abstractmethod
    def index(self, files: dict[str, str]) -> Index:
        """What query() needs from a repository's other files; built once per (repository, target file)."""

    @abstractmethod
    def query(self, index: Index, task: Task) -> list[Chunk]:
        """Chunks for the task, best first; reads only the index and the task."""


class NoRetrieval(Retriever[None]):
    """The baseline: the prompt holds only the file's own prefix."""

    name = "none"
    budgets = (0,)

    @override
    def index(self, files: dict[str, str]) -> None:
        return None

    @override
    def query(self, index: None, task: Task) -> list[Chunk]:
        return []


class BM25Index(NamedTuple):
    chunks: list[Chunk]
    bm25: BM25Okapi | None  # None when the repository has no chunks


class BM25Retriever(Retriever[BM25Index]):
    """The CrossCodeEval authors' recipe (Ding et al. 2023): the repository cut into chunks, ranked by BM25
    against the end of the prefix.

    Adapted from their prompt builder, Copyright Amazon.com, Inc. or its affiliates, Apache License 2.0:
    https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/prompt_builder/augment_with_cfc.py
    """

    name = "bm25"
    # The authors' settings:
    # https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/prompt_builder/augment_with_cfc.py#L25-L27
    chunk_size = 10  # lines per chunk; chunks do not overlap
    query_length = 10  # the last lines of the prefix are the query
    # Their --maximum_cross_file_chunk default; the token budget usually binds first:
    # https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/prompt_builder/augment_with_cfc.py#L357
    max_chunks = 50

    @override
    def index(self, files: dict[str, str]) -> BM25Index:
        chunks = self.make_chunks(files)
        if not chunks:
            return BM25Index(chunks, None)
        # The BM25 implementation the authors call in lexical_ranking:
        # https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/prompt_builder/rerank_utils.py#L51-L54
        return BM25Index(chunks, BM25Okapi([self.tokenize(chunk.text) for chunk in chunks]))

    @override
    def query(self, index: BM25Index, task: Task) -> list[Chunk]:
        if index.bm25 is None:
            return []
        scores = index.bm25.get_scores(self.tokenize(self.query_text(task)))
        ranked = sorted(range(len(index.chunks)), key=lambda position: scores[position], reverse=True)
        return [index.chunks[position]._replace(score=float(scores[position]))
                for position in ranked[:self.max_chunks]]

    def query_text(self, task: Task) -> str:
        """The last non-blank lines of the prefix, the authors' last_n_lines:
        https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/prompt_builder/augment_with_cfc.py#L63-L65
        """
        lines = [line for line in task.prefix.split("\n") if line.strip()]
        return "\n".join(lines[-self.query_length:])

    def make_chunks(self, files: dict[str, str]) -> list[Chunk]:
        """Cut every file into fixed-size chunks of non-blank lines, as in the authors' get_cfc:
        https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/prompt_builder/augment_with_cfc.py#L229-L241
        """
        chunks = []
        for path, content in files.items():
            lines = [(number, line) for number, line in enumerate(content.split("\n"), start=1) if line.strip()]
            for start in range(0, len(lines), self.chunk_size):
                window = lines[start:start + self.chunk_size]
                text = "\n".join(line for _, line in window)
                if self.tokenize(text):
                    chunks.append(Chunk(path, window[0][0], window[-1][0], text))
        return chunks

    def tokenize(self, text: str) -> list[str]:
        """The \\w+ parts of the text: the authors' tokenize_nltk without NLTK's data download.

        For code, NLTK's word split followed by \\w+ gives the same terms as \\w+ alone:
        https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/prompt_builder/utils.py#L20-L26
        """
        return re.findall(r"\w+", text)


class UnrankedRetriever(Retriever[list[Chunk]]):
    """The control for BM25's ranking: the same candidate chunks and cap, in a random order fixed per task.

    It changes only which chunks are chosen, so `bm25` against `unranked` at one budget shows what BM25's choice
    adds over any code from the same repository (RLPG's and RepoBench's random baselines).
    """

    name = "unranked"
    candidates = BM25Retriever()  # the pool: its chunking and its 50-chunk cap

    @override
    def index(self, files: dict[str, str]) -> list[Chunk]:
        return self.candidates.make_chunks(files)

    @override
    def query(self, index: list[Chunk], task: Task) -> list[Chunk]:
        # Seeded from the task id with sha256, as Python's hash() changes between processes: every run and
        # every budget get the same order.
        seed = int.from_bytes(sha256(task.id.encode()).digest()[:8], "big")
        return random.Random(seed).sample(index, min(self.candidates.max_chunks, len(index)))


# One repository as DraCo's parser describes it: module → name → definition. A definition is a dict with its "type"
# ("Module", "Class", "Function" or "Variable"), its code ("def", "body"), its start line ("sline") and its edges
# ("rels", "import"); the full shape is in draco/pyfile_parse.py, astVisiter.get_info().
type Project = dict[str, dict[str, dict[str, Any]]]
type ImportedName = tuple[str, str | None]  # (module, name) as an import statement in the prefix names it


class DraCoIndex(NamedTuple):
    project: Project  # every definition in the repository's other files, edges resolved inside the repository
    searcher: projectSearcher  # the authors' lookups and search over that project
    paths: dict[str, str]  # module → its file or folder, e.g. "repo.pkg.config" → "repo/pkg/config.py"


class DraCoRetriever(Retriever[DraCoIndex]):
    """DraCo (Cheng et al. 2024): follow where the values on the prefix's last line come from, through the prefix's
    imports into the repository, and return the definitions reached there, rebuilt as code.

    Two graphs meet here. index() turns the repository's other files into a graph of definitions (the "context
    graph"). query() turns the prefix into a dataflow graph, walks it back from the last line to the imports it
    depends on, and looks those names up in the context graph.

    The parsers, graphs and search are the authors' code, unchanged, in draco/. This class re-does only their glue:
    preprocess.py becomes index(), Generator.retrieve_prompt in generator.py becomes query(), returning chunks
    instead of a finished prompt. Copyright the DraCo authors, GPL-3.0:
    https://github.com/nju-websoft/DraCo/tree/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83
    """

    name = "draco"

    # The authors' settings (utils.py): no limit on how deep the search goes, whole definitions with their bodies
    # and docstrings, and the dataflow traced from the prefix's last line only.
    # https://github.com/nju-websoft/DraCo/blob/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/src/utils.py#L3-L7
    max_hop = None
    only_def = False
    enable_docstring = True
    last_k_lines = 1

    # Chunk scores: definitions of the dataflow imports (those the last line depends on) rank above those of the
    # prefix's other imports.
    dataflow_score = 1.0
    other_import_score = 0.0

    def __init__(self) -> None:
        self.definitions = DefinitionParser()  # a file → its definitions (draco/pyfile_parse.py)
        self.dataflow = DataflowParser()  # the prefix → its dataflow graph (draco/extract_dataflow.py)

        # The previous index() call's files, path → (text, definitions), so that tree-sitter parses each file once per
        # repository, as the authors do: target files of one repository are indexed one after another, and their
        # file sets differ only in the target file.
        self.parsed: dict[str, tuple[str, dict[str, dict[str, Any]]]] = {}

    # --- index(): the repository's context graph ----------------------------------------------------------------------

    @override
    def index(self, files: dict[str, str]) -> DraCoIndex:
        """
        Every definition in the repository's other files, keeping only the edges that point inside the repository.

        Built once per target file, from Dataset.other_files(), so the target file (and the answer in it) is never
        searched. The authors parse each repository once, target file included: their Generator.set_pyfile means to
        drop it, but compares a file path with module names, so nothing is dropped.
        """
        # Parse every file into its definitions (modules, classes, functions, variables) and their edges.
        project, paths = self.parse_project(files)

        # The authors' searcher holds one repository's definitions and answers lookups on them. It never reads its
        # folder argument, so files held in memory pass an empty one.
        searcher = projectSearcher()
        searcher.set_proj("", project)

        # Point every edge at the definition it names; drop edges that leave the repository.
        self.link_project(searcher, project)
        return DraCoIndex(project, searcher, paths)

    def parse_project(self, files: dict[str, str]) -> tuple[Project, dict[str, str]]:
        """
        Every module's definitions, and each module's path: the authors' projectParser.parse_dir, for files held in
        memory instead of a folder.
        https://github.com/nju-websoft/DraCo/blob/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/src/preprocess.py#L66-L185
        """
        # Like the authors' folder walk, skip files whose folder or file name is not a valid module name.
        paths = [path for path in files if self.is_module_path(path)]
        project: Project = {}
        module_paths: dict[str, str] = {}

        # Every folder is a module that lists its submodules, e.g. "repo.pkg" lists "repo.pkg.config".
        for path in paths:
            parts = path.removesuffix(".py").split("/")
            for depth in range(1, len(parts)):
                directory = ".".join(parts[:depth])
                submodule = self.module_name("/".join(parts[:depth + 1]))
                module_paths.setdefault(directory, "/".join(parts[:depth]))
                if submodule != directory:
                    project.setdefault(directory, {})[submodule] = {"type": "Module", "import": [submodule, None]}

        # Then every file's definitions. A folder's __init__.py adds its definitions to the folder's module; when
        # pkg/__init__.py and pkg.py both exist, __init__.py wins, as in the authors' order.
        parsed: dict[str, tuple[str, dict[str, dict[str, Any]]]] = {}
        for path in sorted(paths, key=lambda path: not path.endswith("/__init__.py")):
            module = self.module_name(path)
            if not module or module_paths.get(module, "").endswith(".py"):
                continue
            module_paths[module] = path

            # Reuse the previous call's parse when the file is unchanged. A copy, because linking edits it in place.
            source = files[path]
            reusable = path in self.parsed and self.parsed[path][0] == source
            parsed[path] = self.parsed[path] if reusable else (source, self.parse_definitions(source))
            project.setdefault(module, {}).update(copy.deepcopy(parsed[path][1]))
        self.parsed = parsed

        # Modules with nothing in them are dropped, as the authors do.
        return {module: names for module, names in project.items() if names}, module_paths

    def parse_definitions(self, source: str) -> dict[str, dict[str, Any]]:
        """One file's definitions: the authors' pyfile_parse PythonParser.parse, given the text instead of a path.
        https://github.com/nju-websoft/DraCo/blob/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/src/pyfile_parse.py#L633-L643
        """
        code = source.encode("utf8")
        visitor = self.definitions.visiter
        visitor.clear()
        visitor.set_code(code)
        visitor.visit_root(self.definitions.parser.parse(code).root_node)
        return visitor.get_info()

    @staticmethod
    def link_project(searcher: projectSearcher, project: Project) -> None:
        """
        Keep only the edges that resolve inside the repository, each pointing at the definition it names: the
        authors' projectParser.retain_project_rels. This unlinks imported library code, such as the standard library
        or installed packages: `import os` stays a definition, but without an edge, so the search never leaves the
        repository. No file or definition is dropped.
        https://github.com/nju-websoft/DraCo/blob/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/src/preprocess.py#L27-L63
        """
        for module, definitions in project.items():
            names = list(definitions)
            for name, info in definitions.items():
                # Edges within the file: assignments, type hints and base classes, e.g. ["Config", None, "Hint"].
                if "rels" in info:
                    info["rels"] = [[*found, kind] for target, kind in info["rels"]
                                    if (found := searcher.name_in_file(target, names, name, info.get("in_class")))]
                    if not info["rels"]:
                        del info["rels"]

                # Edges across files: a name imported from another module of the repository.
                if info["type"] == "Variable" and "import" in info:
                    found = searcher.is_local_import(module, info["import"])
                    if found is None:
                        del info["import"]
                    else:
                        info["import"] = found

    @staticmethod
    def module_name(path: str) -> str:
        """The dotted module of a file path, as the authors name it: "repo/pkg/__init__.py" → "repo.pkg".
        https://github.com/nju-websoft/DraCo/blob/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/src/preprocess.py#L88-L95
        """
        return path.removesuffix(".py").removesuffix("__init__").rstrip("/").replace("/", ".")

    @staticmethod
    def is_module_path(path: str) -> bool:
        """Whether every folder and the file name are names the authors' walk accepts (letters, digits, _ and -).
        https://github.com/nju-websoft/DraCo/blob/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/src/preprocess.py#L66-L85
        """
        return all(re.fullmatch(r"[\w\-]+", part) for part in path.removesuffix(".py").split("/"))

    # --- query(): from the prefix's last line to chunks ---------------------------------------------------------------

    @override
    def query(self, index: DraCoIndex, task: Task) -> list[Chunk]:
        """
        The authors' retrieve_prompt, with the same steps and settings:
        https://github.com/nju-websoft/DraCo/blob/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/src/generator.py#L106-L190

        Only the assembly differs. The authors add the other imports' names one at a time while the prompt still fits
        the model's window, rebuilding the whole text after each one: every module once, all in a single order. Here
        the dataflow imports' chunks come first, then the other imports' in the order the authors add the names, and
        the shared budget cut keeps the first ones. Definitions get the same priority for the space, but a module can
        be split over several chunks and the modules can be in another order.
        """
        module = self.module_name(task.path)

        # Build the prefix's dataflow graph: which value comes from which. The authors' parser returns nothing and
        # keeps the graph as its DFG attribute, read below.
        try:
            self.dataflow.parse(task.prefix)
        except IndexError:
            # The authors' parser fails on prose read as code: 2 of 3,191 RepoEval prefixes start inside a docstring.
            print(f"  DraCo could not parse the prefix of {task.id}; nothing retrieved")
            return []
        graph = tGraph(self.dataflow.DFG)

        # The prefix's imports that point inside the repository; standard-library and third-party imports drop out.
        project_imports = {node for node, leaf in graph.node_dict.items()
                           if leaf.node_type == "import"
                           and index.searcher.is_local_import(module, (leaf.module, leaf.name)) is not None}

        # Dataflow imports: walk back from the variables on the last line to the repository imports they come from.
        last_line = graph.get_last_k_lines(self.last_k_lines)
        reached = graph.get_related_nodes(last_line, reverse=True, limit_assign=True)
        used = set(reached) & project_imports

        # Keep only the nodes on those paths, and carry each import's name along them to get the exact name
        # used, e.g. the import HTTPClientFactory becomes HTTPClientFactory.build.
        on_path = graph.get_related_nodes(last_line, reverse=True, end_nodes=used, limit_assign=True)
        used_names = self.imported_names(graph.get_assign_subgraph(on_path, used))

        # Other imports: every other repository import, with the names assigned from it.
        others = project_imports - used
        reached_from_others = graph.get_related_nodes(others, reverse=False, end_nodes=None, limit_assign=True)
        other_names = self.imported_names(graph.get_assign_subgraph(reached_from_others, others))

        # Dataflow imports in the authors' order: the last import line first. Other imports in the order the authors
        # add them while space is left: the first import line first. Names imported on the same line go
        # alphabetically, so every run builds the same prompt (the authors' code left that to Python's set order,
        # which can change from run to run).
        dataflow_imports = sorted(used_names, key=lambda name: (-used_names[name], name[0], name[1] or ""))
        other_imports = sorted(other_names, key=lambda name: (other_names[name], name[0], name[1] or ""))

        # The dataflow imports' chunks first. `shown` remembers what is already in a chunk, so no definition appears
        # twice.
        shown: dict[str, set[str]] = {}
        chunks = self.definition_chunks(index, self.project_nodes(index.searcher, module, dataflow_imports),
                                        shown, self.dataflow_score)

        # Then the other imports', one step per run of names imported from the same module, e.g.
        # `from .enums import A, B, C` on one line or several. Rebuilt together, they share one chunk per file, as in
        # the authors' single text.
        other_imports = [name for name in other_imports if name not in used_names]
        for _, same_module in groupby(other_imports, key=lambda name: name[0]):
            nodes = self.project_nodes(index.searcher, module, list(same_module))
            chunks += self.definition_chunks(index, nodes, shown, self.other_import_score)
        return chunks

    def definition_chunks(self, index: DraCoIndex, nodes: list[tuple[str, str]], shown: dict[str, set[str]],
                          score: float) -> list[Chunk]:
        """
        Everything the search reaches from these definitions, rebuilt as code, one chunk per module, leaving out
        what an earlier chunk showed: the authors' projectSearcher.get_prompt, returning chunks instead of one text.
        https://github.com/nju-websoft/DraCo/blob/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/src/node_prompt.py#L480-L512
        """
        # Search the context graph from every definition, collecting what is reached in each module.
        reached: dict[str, set[str]] = {}  # module → names reached in it
        edges: dict[str, list[str]] = {}  # module → modules it imports from, for the order below
        order: list[str] = []  # modules in the order the definitions name them
        for module, name in nodes:
            if module not in order:
                order.append(module)
            found, found_edges = index.searcher.depthFirstSearch(module, name, self.max_hop)
            for found_module, found_names in found.items():
                reached.setdefault(found_module, set()).update(found_names)
            for found_module, imported_from in found_edges.items():
                edges.setdefault(found_module, []).extend(imported_from)

        # Leave out what an earlier chunk already showed.
        new = {module: names - shown.get(module, set()) for module, names in reached.items()}
        new = {module: names for module, names in new.items() if names}

        # One chunk per module; a module comes after the modules it imports from.
        chunks = []
        for module in index.searcher.pseudo_topo_sort(set(new), edges, order):
            shown.setdefault(module, set()).update(new[module])

            # Rebuild the module's reached definitions as code. The rebuilt text opens with the module's path as a
            # comment, which is dropped: the shared formatter adds the path itself.
            rebuilt = index.searcher.get_prompt4names(module, new[module], self.only_def, self.enable_docstring) or ""
            text = rebuilt.split("\n", 1)[-1]

            # The chunk's lines in its file: where its first and last definitions start (1-based).
            definitions = index.project[module]
            lines = sorted(definitions[name]["sline"] + 1 for name in new[module] if "sline" in definitions[name])
            chunks.append(Chunk(index.paths[module], lines[0] if lines else 1, lines[-1] if lines else 1, text,
                                score))
        return chunks

    @staticmethod
    def imported_names(subgraph: tGraph) -> dict[ImportedName, int]:
        """
        Each (module, name) that a dataflow subgraph carries from an import, with the line of its earliest import:
        the loops over subgraph.module_info in the authors' retrieve_prompt.
        https://github.com/nju-websoft/DraCo/blob/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/src/generator.py#L136-L145
        """
        names: dict[ImportedName, int] = {}
        for reached in subgraph.module_info.values():
            for module, name, line in reached:
                names[module, name] = min(names.get((module, name), int(line)), int(line))
        return names

    @staticmethod
    def project_nodes(searcher: projectSearcher, module: str, imported: list[ImportedName]) -> list[tuple[str, str]]:
        """
        The repository definitions that imported names point to, without repeats: the authors'
        get_cross_file_nodes. ("pkg.config", "") stands for a whole module.
        https://github.com/nju-websoft/DraCo/blob/7d558cd1da2388a7bf1b8b0a30bc4e6fd47cdf83/src/generator.py#L86-L99
        """
        nodes: list[tuple[str, str]] = []
        for name in imported:
            found = searcher.is_local_import(module, name)
            if found is not None and (found[0], found[1] or "") not in nodes:
                nodes.append((found[0], found[1] or ""))
        return nodes


# Every run compares all of these on the same tasks; the first is the baseline.
METHODS: list[Retriever[Any]] = [NoRetrieval(), BM25Retriever(), UnrankedRetriever(), DraCoRetriever()]


class Condition(NamedTuple):
    """One method at one retrieval budget: one set of prompts and completions."""

    name: str  # "none", or method and budget, e.g. "bm25-1024"
    method: Retriever[Any]
    budget: int  # tokens of retrieved code; 0 retrieves nothing


def conditions(methods: list[Retriever[Any]]) -> list[Condition]:
    """Every method at each of its budgets; the baseline once, as it retrieves nothing."""
    return [Condition(method.name if budget == 0 else f"{method.name}-{budget}", method, budget)
            for method in methods for budget in method.budgets]
