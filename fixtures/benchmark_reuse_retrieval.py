"""Freeze and replay cross-file reuse retrieval on first-parent Python history."""

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.util import resolve_name
import json
from math import log
from pathlib import Path, PurePosixPath
import re
from statistics import mean

from git_advisor.extract import Extractor
from git_advisor.git import Repository, decode
from git_advisor.graph import Graph
from git_advisor.placement import terms
from git_advisor.prospective import write_record
from git_advisor.reuse import ReusePlan, shortlist
from git_advisor.reuse_catalog import MAX_SOURCE_BYTES, callable_records
from git_advisor.reuse_contract import check_invocation


PROJECTS = {
    "flask": ("49943b5a94413a530761350f04e896f76e8d620e", "src/flask", "src", "tests"),
    "httpx": ("e347fb5e93b91f7cf63a575f595f33db8d90fe20", "httpx", "", "tests"),
    "pytest": ("b5b89d99ef8e8b13f50f87e73aefb50eb5b6ada2", "src/_pytest", "src", "testing"),
}
HISTORY = 1000
PER_PROJECT = 25
TOP = 8
SEED = "reuse-retrieval-v3"


def load(path: Path) -> tuple[dict, str]:
    data = path.read_bytes()
    return json.loads(data), sha256(data).hexdigest()


def modules(path: str, root: str) -> tuple[str, str]:
    location = PurePosixPath(path).relative_to(root) if root else PurePosixPath(path)
    parts = location.with_suffix("").parts
    package = ".".join(parts[:-1])
    return (package if parts[-1] == "__init__" else ".".join(parts)), package


def source_scopes(project: str) -> tuple[str, ...]:
    scope = PROJECTS[project][1]
    return (scope, "src/pytest") if project == "pytest" else (scope,)


def qualified(node: ast.expr) -> tuple[str, ...]:
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute) and (owner := qualified(node.value)):
        return (*owner, node.attr)
    return ()


def direct_calls(tree: ast.Module, package: str | None) -> list[tuple[tuple[str, str], ast.Call]]:
    """Witness statically imported calls independently of the graph ranker."""
    imports = defaultdict(set)
    shadowed = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            try:
                module = resolve_name("." * node.level + (node.module or ""), package)
            except ImportError:
                continue
            for item in node.names:
                local = item.asname or item.name
                imports[local].add((module, item.name, (local,)))
        elif isinstance(node, ast.Import):
            for item in node.names:
                parts = tuple(item.name.split("."))
                imported_as = (item.asname,) if item.asname else parts
                imports[imported_as[0]].add((item.name, None, imported_as))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            shadowed.add(node.id)
        elif isinstance(node, ast.arg):
            shadowed.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            shadowed.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            shadowed.add(node.name)
    witnessed = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not (parts := qualified(node.func)) or parts[0] in shadowed:
            continue
        if len(imports[parts[0]]) != 1:
            continue
        module, name, local_parts = next(iter(imports[parts[0]]))
        if parts[:len(local_parts)] != local_parts:
            continue
        suffix = ((name,) if name else ()) + parts[len(local_parts):]
        target = ".".join((module, *suffix[:-1]))
        if suffix:
            witnessed.append(((target, suffix[-1]), node))
    return witnessed


def changed_python(repo: Repository, tip: str, prefixes: tuple[str, ...]) -> dict:
    raw = repo.run("log", "--first-parent", "--diff-merges=first-parent", f"--max-count={HISTORY}",
                   "--format=%x1e%H", "--raw", "--no-abbrev", "--no-renames", "-z", tip)
    by_commit = {}
    for commit in raw.split(b"\x1e")[1:]:
        sha, _, records = commit.partition(b"\0")
        records = records.removeprefix(b"\n").rstrip(b"\0")
        fields = iter(records.split(b"\0")) if records else iter(())
        paths = {}
        for header in fields:
            old_mode, new_mode, before, after, _ = header.split()
            path = decode(next(fields))
            if path.endswith(".py") and path.startswith(prefixes):
                paths[path] = (decode(before) if old_mode in {b":100644", b":100755"} else None,
                               decode(after) if new_mode in {b"100644", b"100755"} else None)
        by_commit[decode(sha)] = paths
    return by_commit


def read_trees(repo: Repository, cache: dict, oids) -> None:
    missing = sorted(set(oids) - cache.keys())
    sizes = repo.blob_sizes(missing)
    readable = [oid for oid in missing if sizes.get(oid, MAX_SOURCE_BYTES + 1) <= MAX_SOURCE_BYTES]
    cache.update(dict.fromkeys(missing))
    for oid, body in repo.blobs(readable).items():
        try:
            cache[oid] = ast.parse(body)
        except (SyntaxError, RecursionError):
            pass


def masked_context(path: str, before: ast.Module, after: ast.Module, call: ast.Call, helper: str) -> str:
    spans = [node for node in ast.walk(after) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             and node.lineno <= call.lineno <= node.end_lineno]
    enclosing = min(spans, key=lambda node: node.end_lineno - node.lineno, default=None)
    parent = [node for node in ast.walk(before) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
              and enclosing is not None and node.name == enclosing.name]
    context = [PurePosixPath(path).stem]
    if len(parent) == 1:
        context.extend((parent[0].name, (ast.get_docstring(parent[0]) or "")[:240]))
    context.extend(node.id if isinstance(node, ast.Name) else node.attr
                   for arg in [*call.args, *(kw.value for kw in call.keywords)] for node in ast.walk(arg)
                   if isinstance(node, (ast.Name, ast.Attribute)))
    context.extend(kw.arg for kw in call.keywords)
    masked = re.sub(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted({helper, qualified(call.func)[-1]}))) + r")(?!\w)",
                    " ", " ".join(context), flags=re.IGNORECASE)
    return " ".join(sorted(terms(masked)))[:1000]


def call_owners(tree: ast.Module) -> dict[ast.Call, tuple[str, ...]]:
    owners = {}

    def walk(node: ast.AST, path: tuple[str, ...]) -> None:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            path = (*path, node.name)
        if isinstance(node, ast.Call):
            owners[node] = path
        for child in ast.iter_child_nodes(node):
            walk(child, path)

    walk(tree, ())
    return owners


def resolve_helper(ref: tuple[str, str], tree_for) -> tuple[str, ast.FunctionDef] | None:
    visited = set()
    while ref not in visited:
        visited.add(ref)
        module, name = ref
        result = tree_for(module)
        if result is None:
            break
        path, tree, package = result
        definitions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                       and node.name == name]
        if len(definitions) == 1 and isinstance(definitions[0], ast.FunctionDef):
            return path, definitions[0]
        aliases = [(node, item) for node in tree.body if isinstance(node, ast.ImportFrom)
                   for item in node.names if (item.asname or item.name) == name]
        if definitions or len(aliases) != 1:
            break
        declaration, item = aliases[0]
        try:
            ref = resolve_name("." * declaration.level + (declaration.module or ""), package), item.name
        except ImportError:
            break
    return None


def transition_cases(repo: Repository, cache: dict, project: str, base: str, child: str,
                     scope: str, root: str, changed: dict) -> list[tuple[dict, dict]]:
    pending = []
    scopes = source_scopes(project)
    package_roots = {PurePosixPath(prefix).name for prefix in scopes}
    for path, (before_oid, after_oid) in changed.items():
        before, after = cache.get(before_oid), cache.get(after_oid)
        if before is None or after is None:
            continue
        package = modules(path, root)[1] if path.startswith(scope + "/") else None
        before_owners, after_owners = call_owners(before), call_owners(after)
        used = {(before_owners[call], ref) for ref, call in direct_calls(before, package)}
        for ref, call in sorted(direct_calls(after, package), key=lambda item: item[1].lineno):
            if ref[0].split(".")[0] not in package_roots:
                continue
            use = after_owners[call], ref
            if use in used or any(isinstance(arg, ast.Starred) for arg in call.args) or any(kw.arg is None for kw in call.keywords):
                continue
            used.add(use)
            pending.append((path, before, after, ref, call))
    if not pending:
        return []

    files = {path: entry.oid for path, entry in repo.files(base, scopes).items()
             if entry.kind == "file" and path.endswith(".py")}
    by_module = defaultdict(list)
    for path in files:
        by_module[modules(path, root)[0]].append(path)
    def tree_for(module: str, successor: bool):
        if len(targets := by_module[module]) != 1:
            return None
        target = targets[0]
        oid = changed[target][1] if successor and target in changed else files[target]
        if oid:
            read_trees(repo, cache, [oid])
            if (tree := cache[oid]) is not None:
                return target, tree, modules(target, root)[1]
        return None

    cases = []
    for path, before, after, ref, call in pending:
        existing = resolve_helper(ref, lambda module: tree_for(module, False))
        observed = resolve_helper(ref, lambda module: tree_for(module, True))
        if not existing or not observed:
            continue
        target, definition = existing
        if target == path or observed[0] != target or ast.dump(observed[1]) != ast.dump(definition):
            continue
        context = masked_context(path, before, after, call, definition.name)
        if not context:
            continue
        case_id = sha256(f"{project}/{child}/{path}/{call.lineno}/{target}/{definition.name}".encode()).hexdigest()[:16]
        request = {"id": case_id, "project": project, "plan": {"revision": base, "anchor": path, "intent": context,
                   "positional": len(call.args), "keywords": sorted(kw.arg for kw in call.keywords), "return_shape": "any"}}
        answer = {"id": case_id, "child": child, "line": call.lineno, "ref": f"{target}::{definition.name}", "blob": files[target]}
        cases.append((request, answer))
    return cases


def freeze(repositories: Path, output: Path) -> None:
    requests, answers, windows = [], [], {}
    for name, (tip, scope, root, tests) in PROJECTS.items():
        repo = Repository(repositories / f"{name}.git", allow_lazy_fetch=False)
        history = repo.history(tip, limit=HISTORY + 1)
        cache, eligible = {}, []
        changes = changed_python(repo, tip, tuple(prefix + "/" for prefix in (*source_scopes(name), tests)))
        oids = sorted({oid for paths in changes.values() for pair in paths.values() for oid in pair if oid})
        for start in range(0, len(oids), 64):
            read_trees(repo, cache, oids[start:start + 64])
        for base, child in zip(history, history[1:]):
            eligible.extend(transition_cases(repo, cache, name, base, child, scope, root, changes[child]))
        chosen, seen_commits, seen_helpers = [], set(), set()
        for request, answer in sorted(eligible, key=lambda pair: sha256((SEED + pair[0]["id"]).encode()).digest()):
            if answer["child"] in seen_commits or answer["ref"] in seen_helpers:
                continue
            chosen.append((request, answer))
            seen_commits.add(answer["child"])
            seen_helpers.add(answer["ref"])
            if len(chosen) == PER_PROJECT:
                break
        requests.extend(request for request, _ in chosen)
        answers.extend(answer for _, answer in chosen)
        windows[name] = {"tip": tip, "first": history[0], "transitions": len(history) - 1,
                         "scope": scope, "test_scope": tests, "eligible_calls": len(eligible), "selected": len(chosen)}
        print(f"{name}: {len(eligible)} eligible calls, {len(chosen)} unique commit/helper cases", flush=True)
    manifest = write_record(output / "requests.json", {"schema": SEED, "seed": SEED, "windows": windows, "requests": requests})
    write_record(output / "labels.json", {"requests_sha256": manifest["sha256"], "answers": answers})


def lexical_scores(query: set[str], cards: list[dict]) -> tuple[dict, dict]:
    documents = [Counter(term for part in (card["name"], card["description"]) for term in terms(part)) for card in cards]
    average = mean(map(lambda doc: sum(doc.values()), documents)) if documents else 1.
    frequency = Counter(term for doc in documents for term in doc)
    idf = {word: log(1 + (len(documents) - frequency[word] + .5) / (frequency[word] + .5)) for word in query}
    jaccard, bm25 = {}, {}
    for card, doc in zip(cards, documents, strict=True):
        ref = card["ref"]
        common = query & doc.keys()
        jaccard[ref] = len(common) / len(query | doc.keys())
        normalization = 1.2 * (.25 + .75 * sum(doc.values()) / average) if average else 1.2
        bm25[ref] = sum(idf[word] * 2.2 * doc[word] / (doc[word] + normalization) for word in sorted(common))
    return jaccard, bm25


def file_pagerank(graph: Graph, anchor: str) -> dict[str, float]:
    weights = defaultdict(Counter)
    for edge in graph.edges.values():
        source, target = graph.nodes[edge.source].path, graph.nodes[edge.target].path
        if edge.relation in {"CALLS", "IMPORTS"} and source != target:
            weights[source][target] += 1
    totals = {source: sum(targets.values()) for source, targets in weights.items()}
    ranks = {anchor: 1.}
    for _ in range(60):
        following = defaultdict(float, {anchor: .15})
        for source, mass in ranks.items():
            if source not in totals:
                following[anchor] += .85 * mass
                continue
            for target, weight in weights[source].items():
                following[target] += .85 * mass * weight / totals[source]
        if sum(abs(following.get(path, 0.) - ranks.get(path, 0.)) for path in ranks.keys() | following.keys()) < 1e-10:
            break
        ranks = following
    return dict(following)


def file_cochanges(repo: Repository, plan: ReusePlan, scopes: tuple[str, ...]) -> Counter:
    raw = repo.run("log", "--first-parent", "--diff-merges=first-parent", "--max-count=100",
                   "--format=%x1e", "--name-only", "--no-renames", "-z", plan.revision, "--", *scopes)
    counts = Counter()
    for commit in raw.split(b"\x1e")[1:]:
        paths = set(decode(commit.removeprefix(b"\0\n")).rstrip("\0").split("\0"))
        if plan.anchor in paths:
            counts.update(paths - {plan.anchor})
    return counts


def predictions(plan: ReusePlan, graph: Graph, cards: list[dict], project: str, cochanges: Counter) -> dict:
    jaccard, bm25 = lexical_scores(terms(plan.intent), cards)
    text = sorted(bm25, key=lambda ref: (-bm25[ref], ref))
    sparse = sorted(jaccard, key=lambda ref: (-jaccard[ref], ref))
    paths = {card["ref"]: card["path"] for card in cards}
    page = file_pagerank(graph, plan.anchor)
    top_files = sorted(bm25, key=lambda ref: (-page.get(paths[ref], 0.), -bm25[ref], ref))
    cochanged = sorted(bm25, key=lambda ref: (-cochanges[paths[ref]], -bm25[ref], ref))
    bound = {card["ref"] for card in cards if check_invocation(card["signature"], plan.positional, plan.keywords).compatible}
    text_matches = [ref for ref in text if bm25[ref] > 0]
    graph_matches = [ref for ref in top_files if page.get(paths[ref], 0.) > 0.]
    page_matches = [ref for ref in top_files if page.get(paths[ref], 0.) > 0. or bm25[ref] > 0.]
    fusion = Counter()
    for order in (text_matches, graph_matches):
        for rank, ref in enumerate((ref for ref in order if ref in bound), 1):
            fusion[ref] += 1 / (60 + rank)
    catalog = {"cards": cards, "python_files": len(set(paths.values())), "skipped_files": []}
    source_only = shortlist(plan, catalog, Graph(), project, plan.revision, [])
    live = shortlist(plan, catalog, graph, project, plan.revision, [])
    return {"jaccard": [ref for ref in sparse if jaccard[ref] > 0][:TOP],
            "bm25": text_matches[:TOP],
            "bm25_binding": [ref for ref in text_matches if ref in bound][:TOP],
            "pagerank": page_matches[:TOP],
            "pagerank_binding": [ref for ref in page_matches if ref in bound][:TOP],
            "cochange": [ref for ref in cochanged if cochanges[paths[ref]] or bm25[ref] > 0][:TOP],
            "fusion_binding": sorted(fusion, key=lambda ref: (-fusion[ref], -bm25[ref], ref))[:TOP],
            "planner_without_graph": [row["ref"] for row in source_only["candidates"]],
            "planner": [row["ref"] for row in live["candidates"]],
            "candidate_count": len(cards), "compatible_refs": sorted(bound), "lexical_matches": text_matches}


def replay(repositories: Path, output: Path) -> None:
    manifest, digest = load(output / "requests.json")
    if manifest.get("schema") != SEED:
        raise ValueError("Replay requires a request set frozen by this benchmark version.")
    rows = []
    for project, (_, scope, _, tests) in PROJECTS.items():
        repo = Repository(repositories / f"{project}.git", allow_lazy_fetch=False)
        extractor = Extractor(repo)
        for request in (row for row in manifest["requests"] if row["project"] == project):
            plan = ReusePlan.from_record(request["plan"])
            files = repo.files(plan.revision, (*source_scopes(project), plan.anchor))
            graph = extractor.build(files, {path: f"file:{path}" for path in files})
            cards = [card for path, entry in sorted(files.items()) if path != plan.anchor
                     and entry.kind == "file" and path.endswith(".py")
                     and isinstance((tree := extractor.python.get(entry.oid)), ast.Module)
                     and len(extractor.blobs[entry.oid]) <= MAX_SOURCE_BYTES for card in callable_records(path, tree)]
            rows.append({"id": request["id"], "project": project}
                        | predictions(plan, graph, cards, project, file_cochanges(repo, plan, (*source_scopes(project), tests))))
        print(f"{project}: replayed {sum(row['project'] == project for row in rows)} sealed requests", flush=True)
    write_record(output / "predictions.json", {"requests_sha256": digest, "rows": rows})


METHODS = ("jaccard", "bm25", "bm25_binding", "pagerank", "pagerank_binding", "cochange", "fusion_binding",
           "planner_without_graph", "planner")


def summarize(rows: list[dict]) -> dict:
    return {method: {"hit_at_1": sum(row[method] == 1 for row in rows),
                     "hit_at_5": sum(0 < row[method] <= 5 for row in rows),
                     "hit_at_8": sum(row[method] > 0 for row in rows),
                     "mrr_at_8": round(mean(1 / row[method] if row[method] else 0. for row in rows), 4)}
            for method in METHODS}


def paired_at_five(rows: list[dict]) -> dict:
    result = {}
    for method in METHODS[:-1]:
        outcomes = Counter(int(0 < row["planner"] <= 5) - int(0 < row[method] <= 5) for row in rows)
        result[method] = {"planner_only": outcomes[1], "control_only": outcomes[-1], "same": outcomes[0]}
    return result


def grade(output: Path) -> None:
    manifest, digest = load(output / "requests.json")
    predictions_record, prediction_digest = load(output / "predictions.json")
    answers, answer_digest = load(output / "labels.json")
    if predictions_record["requests_sha256"] != digest or answers["requests_sha256"] != digest:
        raise ValueError("The predictions and labels must use this frozen request set.")
    expected = {row["id"] for row in manifest["requests"]}
    labels = {answer["id"]: answer for answer in answers["answers"]}
    ranked = {row["id"]: row for row in predictions_record["rows"]}
    if not expected or expected != labels.keys() or expected != ranked.keys():
        raise ValueError("Every frozen request requires a result and a label.")
    rows = []
    for request in manifest["requests"]:
        key = request["id"]
        ref = labels[key]["ref"]
        result = ranked[key]
        ranks = {method: result[method].index(ref) + 1 if ref in result[method] else 0 for method in METHODS}
        rows.append({"id": key, "project": request["project"], "reference": ref, "label_binds": ref in result["compatible_refs"],
                     "label_lexical_match": ref in result["lexical_matches"],
                     "candidate_count": result["candidate_count"]} | ranks)
    summary = summarize(rows)
    by_repo = {name: summarize(group) for name in PROJECTS
               if (group := [row for row in rows if row["project"] == name])}
    print(json.dumps(summary, indent=2), flush=True)
    write_record(output / "report.json", {"schema": SEED, "requests_sha256": digest, "predictions_sha256": prediction_digest,
                 "labels_sha256": answer_digest, "n": len(rows), "summary": summary, "by_repo": by_repo,
                 "paired_at_5": paired_at_five(rows), "cases": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "replay", "grade"))
    parser.add_argument("--repos", type=Path, default=Path(".pilot/python-only-transfer/repos"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "grade":
        grade(args.output)
    else:
        {"freeze": freeze, "replay": replay}[args.phase](args.repos, args.output)
