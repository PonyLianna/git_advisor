"""Rank affected Python modules using paths in the pre-change dependency graph."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fixtures.collateral_edges import assess
from fixtures.local_jepa import SEEDS, infer_anchors
from fixtures.replay_collateral import declarations
from fixtures.replay_local_jepa import Timeline
from fixtures.replay_python_transfer import ArchivedHistory, GitHistory, paired_interval, python_graph
from git_advisor.dependency_paths import Hop, adjacency as file_adjacency, distances_and_paths
from git_advisor.graph import Graph
from git_advisor.index import Index
from git_advisor.jepa import hashed
from git_advisor.project_space import words
from git_advisor.prospective import timestamp, write_record


KINDS = ("file", "function", "class", "table", "endpoint")
RELATIONS = ("IMPORTS", "CALLS", "INHERITS", "REFERENCES", "USES_MODEL", "MAPS_TO", "MOUNTS", "HANDLED_BY", "REQUESTS")
FEATURES = (*KINDS, *RELATIONS)
MODES = ("undirected", "directed", "directed_without_intent", "directed_jepa")
INTENT_GROUPS = {
    "contract": {"interface", "endpoint", "route", "api", "schema", "contract", "signature", "parameter"},
    "internal": {"refactor", "helper", "cleanup", "internal", "simplify", "extract"},
}
TOP_K = 5
EPOCHS = 16


@dataclass
class Context:
    anchors: tuple[str, ...]
    modules: tuple[str, ...]
    state: np.ndarray
    relative: np.ndarray
    orientation: np.ndarray
    intent: np.ndarray
    distances: dict[str, int]
    witnesses: dict[str, tuple[str, Hop]]
    roles: dict[str, str]


@dataclass
class Example:
    name: str
    base: str
    revision: str | None
    intent: str
    context: Context
    affected: frozenset[str] | None
    future: np.ndarray | None = None


def module_state(graph: Graph) -> dict[str, Counter]:
    states = defaultdict(Counter)
    for node in graph.nodes.values():
        if node.path.endswith(".py"):
            states[node.path][node.kind] += 1
    for edge in graph.edges.values():
        if edge.relation != "CONTAINS":
            paths = {graph.nodes[edge.source].path, graph.nodes[edge.target].path}
            for path in paths & states.keys():
                states[path][edge.relation] += 1
    return states


def state_vectors(states: dict, modules: tuple[str, ...]) -> np.ndarray:
    empty = Counter()
    values = [[states.get(path, empty)[feature] for feature in FEATURES] for path in modules]
    return np.log1p(np.asarray(values, dtype=np.float32).reshape(-1, len(FEATURES)))


def adjacency(graph: Graph) -> dict[str, list[Hop]]:
    return file_adjacency(graph, {node.path for node in graph.nodes.values() if node.path.endswith(".py")})


def path_signatures(links: dict, anchors: tuple[str, ...]) -> tuple[dict, dict, dict]:
    plain, oriented, roles = defaultdict(set), defaultdict(set), defaultdict(set)
    for anchor in anchors:
        for hop in links.get(anchor, ()):
            plain[hop.target].add(hop.relation)
            oriented[hop.target].add(f"{hop.direction}:{hop.relation}")
            roles[hop.target].add(hop.direction)
            for other in links.get(hop.target, ()):
                if other.target == anchor:
                    continue
                plain[other.target].add(f"{hop.relation}/{other.relation}")
                oriented[other.target].add(f"{hop.direction}:{hop.relation}/{other.direction}:{other.relation}")
                if hop.direction == other.direction:
                    roles[other.target].add(hop.direction)
    return plain, oriented, {path: "+".join(sorted(directions)) for path, directions in roles.items()}


def context(graph: Graph, intent: str, anchors: tuple[str, ...]) -> Context:
    anchors = tuple(dict.fromkeys(path for path in anchors if path.endswith(".py")))
    states = module_state(graph)
    modules = tuple(sorted(states.keys() - set(anchors)))
    links = adjacency(graph)
    distances, witnesses = distances_and_paths(links, anchors)
    plain, oriented, roles = path_signatures(links, anchors)
    relative = [np.r_[1 / (1 + distances.get(path, np.inf)), np.log1p(len(links.get(path, ()))),
                      hashed(plain.get(path, set()), 32)] for path in modules]
    return Context(anchors, modules, state_vectors(states, modules),
                   np.asarray(relative, dtype=np.float32).reshape(-1, 34),
                   np.asarray([hashed(oriented.get(path, set()), 48) for path in modules], dtype=np.float32).reshape(-1, 48),
                   hashed(set(words(intent)), 48).astype(np.float32), distances, witnesses, roles)


def example(name: str, intent: str, base: str, revision: str | None, before: Graph, after: Graph | None,
            anchors: tuple[str, ...], declared: tuple = (), *, training: bool = False) -> Example:
    query = context(before, intent, anchors)
    observed = None
    future = None
    if after is not None:
        edits = assess(before, after, frozenset(), declared, noncontainment=True)
        observed = edits.residual_paths - set(query.anchors)
        if training:
            future = state_vectors(module_state(after), query.modules)
    return Example(name, base, revision, intent, query, observed, future)


def base_and_outcome(path: Path, saved: dict, revision: str | None) -> tuple[Graph, Graph | None]:
    timeline = Timeline.open(path)
    with timeline.connect() as db:
        index = Index(db)
        base = index.find(saved["base_sha"])
        if sha256(base["graph"].encode()).hexdigest() != saved["base_graph_sha256"]:
            raise ValueError(f"The registered base graph changed in {path}.")
        before = python_graph(index.graph(base))
        if revision is None:
            return before, None
        if (timeline.commits[-1].sha != revision or timeline.commits[-1].parents[:1] != [saved["base_sha"]]
                or timeline.commits[-1].timestamp <= timestamp(saved["captured_at"]).timestamp()):
            raise ValueError(f"The implementation is not a registered post-capture successor in {path}.")
        return before, python_graph(index.graph(index.find(revision)))


def captured_cases(directory: Path) -> list[Example]:
    data = (directory / "forecasts.json").read_bytes()
    saved = json.loads(data)
    manifest = directory / "outcomes.json"
    outcomes = json.loads(manifest.read_bytes()) if manifest.exists() else None
    if outcomes and outcomes["forecast_sha256"] != sha256(data).hexdigest():
        raise ValueError(f"The registered forecast changed in {directory}.")
    results = {row["case_id"]: row for row in outcomes["outcomes"]} if outcomes else {}
    cases = []
    for case in saved["cases"]:
        item = results.get(case["case_id"])
        if outcomes and (not item or not item["passed"]):
            raise ValueError(f"Missing validated outcome for {case['case_id']}.")
        revision = item["revision"] if item else None
        database = directory / (item["index"] if item else "base.sqlite")
        before, after = base_and_outcome(database, saved, revision)
        operations = declarations(case["declared_edges"] + case.get("rule_edges", []))
        cases.append(example(case["case_id"], case["intent"], saved["base_sha"], revision, before, after,
                             tuple(case["planned_paths"]), operations))
    return cases


def inputs(query: Context, mode: str) -> tuple[np.ndarray, np.ndarray]:
    oriented = query.orientation if mode != "undirected" else np.zeros_like(query.orientation)
    intent = query.intent if mode != "directed_without_intent" else np.zeros_like(query.intent)
    action = np.broadcast_to(intent, (len(query.modules), len(intent)))
    return query.state, np.column_stack((query.relative, oriented, action))


def training_batch(rows: list[Example], mode: str) -> tuple:
    arrays = []
    for row in rows:
        state, paths = inputs(row.context, mode)
        target = np.array([path in row.affected for path in row.context.modules], dtype=np.float32)
        if row.future is None or not len(target):
            continue
        # Give each transition equal total weight and its positives half the weight when possible.
        count = target.sum()
        weights = np.where(target > 0, .5 / max(1, count),
                           (.5 if count else 1.) / max(1, len(target) - count))
        if count == len(target):
            weights *= 2
        arrays.append((state, paths, row.future, target, weights))
    if not arrays:
        raise ValueError("No eligible modules in the training histories.")
    return tuple(torch.from_numpy(np.concatenate(parts).astype(np.float32)) for parts in zip(*arrays, strict=True))


class ImpactRanker(nn.Module):
    def __init__(self, path_features: int, state_features: int = len(FEATURES), edge_dimensions: int = 0):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(state_features, 32), nn.GELU(), nn.Linear(32, 16))
        self.teacher = deepcopy(self.encoder).requires_grad_(False)
        self.context = nn.Sequential(nn.Linear(16 + path_features, 48), nn.GELU())
        self.rank = nn.Linear(48, 1)
        self.delta = nn.Linear(48, 16)
        self.edge_delta = nn.Linear(48, edge_dimensions) if edge_dimensions else None

    def forward(self, base, paths):
        hidden = self.context(torch.cat((self.encoder(base), paths), dim=1))
        signed_delta = self.edge_delta(hidden) if self.edge_delta is not None else None
        return self.rank(hidden).squeeze(1), self.delta(hidden), signed_delta


def fit_ranker(batch: tuple, mode: str, seed: int, *, edge_dimensions: int = 0) -> ImpactRanker:
    base, paths, future, target, weights = batch
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 41)
    model = ImpactRanker(paths.shape[1], base.shape[1], edge_dimensions)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    use_jepa = mode == "directed_jepa"
    for _ in range(EPOCHS):
        for rows in torch.randperm(len(base), generator=rng).split(512):
            state, context_rows, w = base[rows], paths[rows], weights[rows]
            logits, delta, signed_delta = model(state, context_rows)
            loss = (F.binary_cross_entropy_with_logits(logits, target[rows], reduction="none") * w).sum() / w.sum()
            if signed_delta is not None:
                observed = future[rows, -edge_dimensions:] - state[:, -edge_dimensions:]
                error = F.smooth_l1_loss(signed_delta, observed, reduction="none")
                moving = observed != 0
                # Keep rare changed buckets visible next to stable buckets.
                changed_error = (error * moving).sum(dim=1) / moving.sum(dim=1).clamp_min(1)
                stable_error = (error * ~moving).sum(dim=1) / (~moving).sum(dim=1).clamp_min(1)
                loss = loss + ((changed_error + stable_error) * w).sum() / w.sum()
            if use_jepa:
                with torch.no_grad():
                    expected = model.teacher(future[rows]) - model.teacher(state)
                loss = loss + ((delta - expected).square().mean(dim=1) * w).sum() / w.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if use_jepa:
                with torch.no_grad():
                    for teacher, student in zip(model.teacher.parameters(), model.encoder.parameters(), strict=True):
                        teacher.lerp_(student, .01)
    return model.eval()


def path_evidence(query: Context, module: str) -> list[dict]:
    path = []
    while module in query.witnesses:
        source, hop = query.witnesses[module]
        path.append({"source": source, **asdict(hop)})
        module = source
    return path[::-1]


def forecast(query: Context, models: dict) -> dict:
    degree = dict(zip(query.modules, query.relative[:, 1], strict=True))
    distance = sorted(query.modules, key=lambda path: (query.distances.get(path, np.inf), -degree[path], path))
    ranks = {"distance": distance[:TOP_K]}
    with torch.no_grad():
        for mode, ensemble in models.items():
            state, paths = map(torch.from_numpy, inputs(query, mode))
            scores = torch.stack([model(state, paths)[0] for model in ensemble]).mean(dim=0).numpy()
            ranks[mode] = sorted(query.modules, key=dict(zip(query.modules, -scores, strict=True)).__getitem__)[:TOP_K]
    return {
        "anchors": query.anchors, "candidate_count": len(query.modules), "rankings": ranks,
        "path_evidence": {path: path_evidence(query, path) for ranked in ranks.values() for path in ranked},
    }


def record_for(case: Example, models: dict) -> dict:
    return {"case_id": case.name, "base": case.base, "intent": case.intent, **forecast(case.context, models)}


def scored(case: Example, prediction: dict) -> dict:
    actual = case.affected
    if actual is None:
        raise ValueError("Scoring requires an observed implementation.")
    tokens = set(words(case.intent))
    groups = [group for group, terms in INTENT_GROUPS.items() if tokens & terms]
    return {
        "case_id": case.name, "revision": case.revision, "affected": sorted(actual),
        "intent_group": groups[0] if len(groups) == 1 else "mixed_or_other",
        "candidate_coverage": len(actual & set(case.context.modules)) / len(actual) if actual else None,
        "roles": {path: case.context.roles.get(path, "other") for path in sorted(actual)},
        "recall_at_5": {name: len(actual.intersection(paths)) / len(actual) if actual else None
                        for name, paths in prediction["rankings"].items()},
    }


def summarize(folds: dict) -> dict:
    movers = {family: [row for row in rows if row["affected"]] for family, rows in folds.items()}
    movers = {family: rows for family, rows in movers.items() if rows}
    if not movers:
        return {}
    metrics = {}
    for model in ("distance", *MODES):
        values = {family: float(np.mean([row["recall_at_5"][model] for row in rows]))
                  for family, rows in movers.items()}
        metrics[model] = {"mean": float(np.mean(list(values.values()))), "per_family": values}
    rng = np.random.default_rng(129)
    differences = []
    for a, b in (("directed", "distance"), ("directed", "undirected"), ("directed", "directed_without_intent"),
                 ("directed_jepa", "directed"), ("directed_jepa", "distance")):
        deltas = [np.array([row["recall_at_5"][a] - row["recall_at_5"][b] for row in rows])
                  for rows in movers.values()]
        differences.append({"models": [a, b], "mean": metrics[a]["mean"] - metrics[b]["mean"],
                            "paired_95": paired_interval(deltas, rng)})
    slices = {}
    for group in INTENT_GROUPS:
        cases = [row for rows in movers.values() for row in rows if row["intent_group"] == group]
        slices[group] = {"movers": len(cases), "affected_roles": dict(Counter(
            role for row in cases for role in row["roles"].values()
        ))}
    return {
        "cases": sum(len(rows) for rows in folds.values()),
        "movers": {family: len(rows) for family, rows in movers.items()},
        "candidate_coverage": float(np.mean([np.mean([row["candidate_coverage"] for row in rows])
                                               for rows in movers.values()])),
        "recall_at_5": metrics, "paired_comparisons": differences, "intent_slices": slices,
    }


def histories(pilot: Path) -> dict:
    root = pilot / "python-only-transfer" / "repos"
    return {
        "fastapi-template": ArchivedHistory(pilot / "fastapi-scale.sqlite"),
        "pythonqepest": ArchivedHistory(pilot / "pythonqepest-experimental.sqlite"),
        "flask": GitHistory(root / "flask.git", ("src/flask", "flask")),
        "httpx": GitHistory(root / "httpx.git", ("httpx",)),
        "pytest": GitHistory(root / "pytest.git", ("src/pytest", "src/_pytest")),
    }


def run(pilot: Path, output: Path) -> dict:
    baseline_path = pilot / "python-only-transfer" / "replay.json"
    baseline_data = baseline_path.read_bytes()
    baseline = json.loads(baseline_data)
    cutoff = int(timestamp(baseline["cutoff"]).timestamp())
    torch.set_num_threads(1)
    training, testing = {}, {}
    for family, source in histories(pilot).items():
        before_cutoff, after_cutoff = source.changes(cutoff)
        chosen = baseline["selection"][family]
        for records, name, use in ((before_cutoff, "train", training), (after_cutoff, "test", testing)):
            lookup = {row.revision: row for row in records}
            use[family] = []
            for sha in chosen[f"{name}_revisions"]:
                case = lookup[sha]
                base, future = source.graphs(case)
                anchors = infer_anchors(base, case.subject)
                use[family].append(example(sha, case.subject, case.base, sha, base, future, anchors,
                                           training=name == "train"))
        saved_anchors = [tuple(row["anchors"]) for row in baseline["results"]["subject"]["folds"][family]["cases"]]
        if [row.context.anchors for row in testing[family]] != saved_anchors:
            raise ValueError(f"The archived historical anchors changed for {family}.")
        print(f"{family}: {len(training[family])} training and {len(testing[family])} test commits", flush=True)

    captured = {
        "pythonqepest": captured_cases(pilot / "collateral-pythonqepest-ixmdp91o"),
        "fastapi-template": captured_cases(pilot / "cross-repository-verified" / "fastapi"),
    }
    public = captured_cases(pilot / "prospective-intake-2026-11-28" / "fastapi")
    historical_predictions, captured_predictions, public_predictions = {}, {}, []
    for family, holdout in testing.items():
        train = [case for other, rows in training.items() if family != other for case in rows]
        models = {}
        for mode in MODES:
            batch = training_batch(train, mode)
            models[mode] = [fit_ranker(batch, mode, seed) for seed in SEEDS]
        historical_predictions[family] = [record_for(case, models) for case in holdout]
        if family in captured:
            captured_predictions[family] = [record_for(case, models) for case in captured[family]]
        if family == "fastapi-template":
            public_predictions = [record_for(case, models) for case in public]
        print(f"{family}: saved rankings for evaluation", flush=True)

    receipt = write_record(output / "forecasts.json", {
        "baseline_sha256": sha256(baseline_data).hexdigest(), "cutoff": baseline["cutoff"], "top_k": TOP_K,
        "historical": historical_predictions, "captured_plans": captured_predictions, "open_plans": public_predictions,
    })
    historical = {family: [scored(case, pred) for case, pred in zip(rows, historical_predictions[family], strict=True)]
                  for family, rows in testing.items()}
    plan_replay = {family: [scored(case, pred) for case, pred in zip(rows, captured_predictions[family], strict=True)]
                   for family, rows in captured.items()}
    return write_record(output / "report.json", {
        "forecast_sha256": receipt["sha256"], "historical": {"scored": historical, **summarize(historical)},
        "captured_plans": {"scored": plan_replay, **summarize(plan_replay)}, "open_plans": len(public),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory.")
    print(json.dumps(run(args.pilot, args.output), indent=2))
