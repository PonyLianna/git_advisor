from collections import Counter, defaultdict
import math
from pathlib import PurePosixPath
import posixpath
import re
import unicodedata
from urllib.parse import unquote, urlsplit

import numpy as np

from git_advisor.core.documents import is_document, read as read_documents
from git_advisor.research.embedding_space import Projection
from git_advisor.core.index import Index
from git_advisor.research.placement import repo_path, under


VERSION = "project-space-v1"
VOCABULARY_LIMIT = 768
STRUCTURE_DIMENSIONS = 64
WEIGHTS = (.76, .50, .28)
STOPWORDS = set("a an and are as at be been but by can for from has have how in is it of on or our "
                "so that the their then they this to use was we were what when where which will with you your "
                "add adding change changes implement include introduce make new update updated".split())
MARKDOWN_LINK = re.compile(r"\[[^\]]+\]\(<?([^\s)>]+)>?(?:\s+[^)]*)?\)")
CODE_REFERENCE = re.compile(r"`([^`]+)`")
RELATION_WEIGHTS = {"CONTAINS": .16, "DOCUMENTS": .55, "REFERENCES": 1.0, "LINKS_TO": .70}


class EmptyProjectSpace(ValueError):
    pass


def _strip_latin_diacritics(text: str) -> str:
    out = []
    for char in text:
        if ord(char) < 0x250:
            decomposed = unicodedata.normalize("NFKD", char)
            out.append("".join(item for item in decomposed if unicodedata.category(item) != "Mn"))
        else:
            out.append(char)
    return "".join(out)


def words(text: str) -> list[str]:
    text = _strip_latin_diacritics(text)
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text).lower()
    return [word for word in re.findall(r"[^\W_]{2,32}", text) if word not in STOPWORDS]


def bucket(text: str, size: int) -> int:
    value = 2166136261
    for byte in text.encode("utf-8"):
        value = ((value ^ byte) * 16777619) & 0xffffffff
    return value % size


def unit(values: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(values))
    return values / length if length else values


def group_directory(path: str, scope: str, depth: int) -> str:
    directory = PurePosixPath(path)
    if scope != "." and not under(str(directory), scope):
        return scope
    prefix = [] if scope == "." else list(PurePosixPath(scope).parts)
    parts = directory.parts[:len(prefix) + depth]
    return "/".join(parts) or "."


def group_path(path: str, scope: str, depth: int) -> str:
    return group_directory(str(PurePosixPath(path).parent), scope, depth)


def reference_path(file: str, target: str, known: set[str]) -> str | None:
    try:
        ref = urlsplit(target)
    except ValueError:
        return None
    if ref.scheme or ref.netloc or not ref.path:
        return None
    path = unquote(ref.path)
    absolute = posixpath.normpath(path.lstrip("/"))
    relative = posixpath.normpath(posixpath.join(posixpath.dirname(file), path))
    options = (absolute,) if path.startswith("/") else (relative, absolute)
    return next((option for option in options if option in known), None)


def document_references(path: str, body: str, known: set[str], symbols: dict[str, set[str]]) -> list[tuple[str, int]]:
    references = set()
    fenced = False
    for number, line in enumerate(body.splitlines(), 1):
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if fenced:
            continue
        for target in MARKDOWN_LINK.findall(line):
            found = reference_path(path, target, known)
            if found and found != path:
                references.add((found, number))
        for target in CODE_REFERENCE.findall(line):
            found = reference_path(path, target, known)
            if not found and len(symbols.get(target, ())) == 1:
                found = next(iter(symbols[target]))
            if found and found != path:
                references.add((found, number))
    return sorted(references)


def build(index: Index, revision: str | None, scope: str = ".", depth: int = 3, *, paths_only: bool = False) -> dict:
    return build_snapshot(index, index.find(revision), scope, depth, paths_only=paths_only)


def build_snapshot(index: Index, row, scope: str, depth: int, *, paths_only: bool = False,
                   encoding: dict | None = None) -> dict:
    if not 1 <= depth <= 8:
        raise ValueError("Use a module depth between 1 and 8.")
    scope = repo_path(scope)
    graph = index.graph(row)
    captured = None if paths_only else read_documents(index.connection, row["sha"])
    all_files = {node.path for node in graph.nodes.values() if node.kind in {"file", "symlink", "submodule"}}
    directories = {node.path for node in graph.nodes.values() if node.kind == "module" and under(node.path, scope)}
    bodies = {path: None for path in all_files if is_document(path)} if captured is None else captured
    files = {path for path in all_files if under(path, scope) and not is_document(path)}
    known = all_files | set(bodies) | directories
    symbols: dict[str, set[str]] = defaultdict(set)
    for node in graph.nodes.values():
        if node.kind not in {"module", "file", "symlink", "submodule"}:
            for symbol in {node.name, node.name.rsplit(".", 1)[-1]}:
                symbols[symbol].add(node.path)
    references = {path: document_references(path, body or "", known, symbols) for path, body in bodies.items()}
    included_docs = {path for path in bodies if under(path, scope)
                     or any(target in files or target in directories for target, _ in references[path])}
    if not files and not included_docs:
        raise EmptyProjectSpace(f"Scope {scope!r} has no indexed files or linked documents.")

    entities: dict[str, dict] = {}
    corpus: dict[str, list[str]] = defaultdict(list)
    links: dict[tuple[str, str, str], dict] = {}

    def connect(source: str, relation: str, target: str, path: str, line: int) -> None:
        if source == target:
            return
        key = (source, relation, target)
        record = links.setdefault(key, {"source": source, "relation": relation, "target": target, "count": 0, "evidence": []})
        record["count"] += 1
        location = {"path": path, "line": line}
        if len(record["evidence"]) < 4 and location not in record["evidence"]:
            record["evidence"].append(location)

    def module(path: str) -> str:
        key = f"module:{path}"
        if key not in entities:
            entities[key] = {"id": key, "kind": "module", "path": path,
                             "name": "Repository root" if path == "." else PurePosixPath(path).name,
                             "files": 0, "documents": 0}
            corpus[key].extend((path, path))
            if path != scope:
                parent = module(str(PurePosixPath(path).parent))
                connect(parent, "CONTAINS", key, path, 1)
        return key

    module_paths = {path: module(group_path(path, scope, depth)) for path in sorted(files)}
    for path, key in module_paths.items():
        entities[key]["files"] += 1
        corpus[key].append(PurePosixPath(path).stem)
    for node in graph.nodes.values():
        if node.path in module_paths and node.kind not in {"file", "module", "symlink", "submodule"}:
            corpus[module_paths[node.path]].append(node.name)
    for edge in graph.edges.values():
        if edge.relation == "CONTAINS":
            continue
        source = module_paths.get(graph.nodes[edge.source].path)
        target = module_paths.get(graph.nodes[edge.target].path)
        if source and target:
            connect(source, edge.relation, target, edge.path, edge.line)

    for path in sorted(included_docs):
        key = f"doc:{path}"
        body = bodies[path] or ""
        heading = re.search(r"^\s*#{1,6}\s+([^\n]+)", body, flags=re.MULTILINE)
        title = heading[1].strip()[:120] if heading else PurePosixPath(path).name
        entities[key] = {"id": key, "kind": "document", "path": path, "name": title, "has_text": bodies[path] is not None}
        corpus[key].extend((path, title, title, body))
        if under(path, scope):
            home = module(group_path(path, scope, depth))
            entities[home]["documents"] += 1
            connect(key, "DOCUMENTS", home, path, 1)
        for target, line in references[path]:
            if target in included_docs:
                connect(key, "LINKS_TO", f"doc:{target}", path, line)
            elif target in module_paths:
                connect(key, "REFERENCES", module_paths[target], path, line)
            elif target in directories:
                connect(key, "REFERENCES", module(group_directory(target, scope, depth)), path, line)

    keys = sorted(entities)
    ordered = [entities[key] for key in keys]
    positions = {key: position for position, key in enumerate(keys)}
    token_counts = [Counter(words("\n".join(corpus[key]))) for key in keys]
    if encoding is None:
        frequency = Counter()
        module_words = set()
        for entity, tokens in zip(ordered, token_counts, strict=True):
            frequency.update(tokens.keys())
            if entity["kind"] == "module":
                module_words.update(tokens)
        common = [token for token, _ in sorted(frequency.items(), key=lambda item: (-item[1], item[0]))]
        core = [token for token in common if token in module_words][:VOCABULARY_LIMIT * 3 // 4]
        core_set = set(core)
        vocabulary = (core + [token for token in common if token not in core_set])[:VOCABULARY_LIMIT]
    else:
        vocabulary = encoding["vocabulary"]
    counts = np.array([[tokens.get(term, 0) for term in vocabulary] for tokens in token_counts], dtype=float)
    idf = (np.log((1 + len(keys)) / (1 + np.count_nonzero(counts, axis=0))) + 1 if encoding is None
           else np.asarray(encoding["idf"]))
    own = np.stack([unit(np.log1p(row) * idf) for row in counts])
    neighbor = np.zeros_like(own)
    topology = np.zeros((len(keys), STRUCTURE_DIMENSIONS))
    for position, entity in enumerate(ordered):
        topology[position, bucket(entity["kind"], STRUCTURE_DIMENSIONS)] = 1
        entity["keywords"] = [word for word, _ in token_counts[position].most_common(12)]
    for link in links.values():
        relation = link["relation"]
        source, target = positions[link["source"]], positions[link["target"]]
        weight = RELATION_WEIGHTS.get(relation, .8) * min(3, math.sqrt(link["count"]))
        neighbor[source] += weight * own[target]
        neighbor[target] += weight * own[source]
        topology[source, bucket(f"out:{relation}:{ordered[target]['kind']}", STRUCTURE_DIMENSIONS)] += weight
        topology[target, bucket(f"in:{relation}:{ordered[source]['kind']}", STRUCTURE_DIMENSIONS)] += weight

    vectors = np.stack([unit(np.concatenate((WEIGHTS[0] * body, WEIGHTS[1] * unit(context), WEIGHTS[2] * unit(structure))))
                        for body, context, structure in zip(own, neighbor, topology, strict=True)])
    if encoding is None:
        projection = Projection.fit(vectors, 3)
    else:
        pca = encoding["projection"]
        projection = Projection(np.asarray(pca["center"]), np.asarray(pca["axes"]), tuple(pca["explained"]))
    for entity, xyz, vector in zip(ordered, projection.transform(vectors), vectors, strict=True):
        entity.update(xyz=xyz.tolist(), vector=vector.tolist())
    return {"schema": VERSION, "revision": row["sha"], "scope": scope, "depth": depth,
            "documents_cached": captured is not None, "text_dimensions": len(vocabulary), "vocabulary": vocabulary,
            "structure_dimensions": STRUCTURE_DIMENSIONS, "weights": WEIGHTS, "stopwords": sorted(STOPWORDS),
            "idf": idf.tolist(), "projection": {"method": "pca", "center": projection.center.tolist(),
                                                 "axes": projection.axes.tolist(), "explained": projection.explained},
            "entities": ordered, "links": sorted(links.values(), key=lambda item: (item["source"], item["relation"], item["target"]))}


def locate(space: dict, intent: str, limit: int = 6) -> dict:
    terms = Counter(words(intent))
    counts = np.asarray([terms.get(term, 0) for term in space["vocabulary"]])
    if not np.any(counts):
        raise ValueError("No indexed terms match that description. Try a symbol, module, or term used in the project.")
    text = unit(np.log1p(counts) * np.asarray(space["idf"]))
    text_weight, context_weight, _ = space["weights"]
    query = unit(np.concatenate((text_weight * text, context_weight * text, np.zeros(space["structure_dimensions"]))))
    model = space["projection"]
    xyz = (np.asarray(model["axes"]) @ (query - np.asarray(model["center"]))).tolist()
    code_exists = any(node["kind"] == "module" and node["files"] for node in space["entities"])
    documentation = bool(set(terms) & {"documentation", "docs", "readme", "changelog"})
    matches = []
    for node in space["entities"]:
        if node["kind"] == "module" and not (node["files"] or (node["documents"] and (documentation or not code_exists))):
            continue
        score = float(np.asarray(node["vector"]) @ query)
        if score > 0:
            matches.append({"id": node["id"], "kind": node["kind"], "path": node["path"], "score": score})
    matches.sort(key=lambda item: (-item["score"], item["path"]))
    return {"schema": VERSION, "revision": space["revision"], "xyz": xyz,
            "placements": [item for item in matches if item["kind"] == "module"][:limit],
            "documents": [item for item in matches if item["kind"] == "document"][:limit]}
