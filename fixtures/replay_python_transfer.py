"""Compare matched local predictors on Python-only held-out repository histories."""

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path, PurePosixPath
import json

import numpy as np
import torch

from fixtures.collateral_edges import assess
from fixtures.local_jepa import LATENT, request, run_models
from fixtures.replay_local_jepa import Timeline, compare_scores
from git_advisor.extract import Extractor, file_lineages
from git_advisor.git import Repository, decode
from git_advisor.graph import Graph
from git_advisor.index import Index
from git_advisor.placement import under
from git_advisor.prospective import timestamp, write_record


MODELS = ("no_change", "frequency", "text_retrieval", "plan_ridge", "local_ridge", "local_supervised", "local_jepa")
METRICS = ("share_tv", "movement_brier", "size_mae")


@dataclass(frozen=True)
class Change:
    base: str
    revision: str
    subject: str
    time: int


def python_graph(graph: Graph) -> Graph:
    keys = {node.id for node in graph.nodes.values() if node.path.endswith(".py")}
    parents = {str(parent) for key in keys for parent in PurePosixPath(graph.nodes[key].path).parents}
    keys.update(node.id for node in graph.nodes.values() if node.kind == "module" and node.path in parents)
    return graph.induced(keys)


class ArchivedHistory:
    def __init__(self, path: Path):
        self.timeline = Timeline.open(path)
        self.identity = str(path)

    def changes(self, cutoff: int) -> tuple[list[Change], list[Change]]:
        train, test = [], []
        last_time = 0
        with self.timeline.connect() as db:
            for position, changes in db.execute("SELECT position, changes FROM git_advisor_snapshots ORDER BY position"):
                commit = self.timeline.commits[position]
                last_time = max(last_time, commit.timestamp)
                if not position or not any(
                    path.endswith(".py") and (not self.timeline.paths or any(under(path, prefix) for prefix in self.timeline.paths))
                    for entry in json.loads(changes) for path in (entry["path"], entry.get("previous_path")) if path
                ):
                    continue
                case = Change(self.timeline.commits[position - 1].sha, commit.sha, commit.subject, commit.timestamp)
                if last_time < cutoff:
                    train.append(case)
                elif commit.timestamp >= cutoff:
                    test.append(case)
        return train, test

    def graphs(self, case: Change) -> tuple[Graph, Graph]:
        with self.timeline.connect() as db:
            index = Index(db)
            return tuple(python_graph(index.graph(index.find(sha))) for sha in (case.base, case.revision))


class GitHistory:
    def __init__(self, path: Path, prefixes: tuple[str, ...]):
        self.repo = Repository(path)
        self.extractor = Extractor(self.repo)
        self.prefixes = prefixes
        self.tip = self.repo.resolve("HEAD")
        self.identity = self.tip

    def changes(self, cutoff: int) -> tuple[list[Change], list[Change]]:
        scopes = [f":(glob){scope}/**/*.py" for scope in self.prefixes]
        eligible = set(decode(self.repo.run(
            "log", "--first-parent", "--full-history", "--format=%H", self.tip, "--", *scopes,
        )).splitlines())
        log = decode(self.repo.run("log", "--first-parent", "--reverse", "--format=%H%x09%P%x09%ct%x09%s", self.tip))
        train, test = [], []
        last_time = 0
        for line in log.splitlines():
            revision, parents, when, subject = line.split("\t", 3)
            when = int(when)
            last_time = max(last_time, when)
            if revision not in eligible or not parents:
                continue
            case = Change(parents.split()[0], revision, subject, when)
            if last_time < cutoff:
                train.append(case)
            elif when >= cutoff:
                test.append(case)
        return train, test

    def graphs(self, case: Change) -> tuple[Graph, Graph]:
        old, new = [
            {path: entry for path, entry in self.repo.files(sha, self.prefixes).items()
             if path.endswith(".py") and entry.kind == "file"}
            for sha in (case.base, case.revision)
        ]
        before_ids = file_lineages(old, {}, [], case.base)
        edits = self.repo.changes(self.repo.commit(case.revision), True)
        after_ids = file_lineages(new, before_ids, edits, case.revision)
        before = self.extractor.build(old, before_ids)
        after = self.extractor.build(new, after_ids)
        # Keep shared parses for the next pair without retaining the entire history in memory.
        current_blobs = {entry.oid for entry in new.values()}
        self.extractor.blobs = {oid: self.extractor.blobs[oid] for oid in current_blobs}
        self.extractor.python = {oid: self.extractor.python[oid] for oid in current_blobs}
        return before, after


def examples(source, cases: list[Change], *, masked_only: bool = False) -> list[dict]:
    records = []
    for case in cases:
        before, after = source.graphs(case)
        if not any(node.kind == "file" for node in before.nodes.values()):
            continue
        variants = {}
        intents = [("masked", "Python change")]
        if not masked_only:
            intents.append(("subject", case.subject))
        for regime, subject in intents:
            context = request(before, subject)
            outcome = assess(before, after, context.paths, (), noncontainment=True)
            variants[regime] = (context, replace(outcome.label, edits=outcome.residual_types))
        records.append({"case": case, "variants": variants})
    return records


def evaluate(corpus: dict, regime: str, family: str, *, latent_width: int = LATENT) -> dict:
    train = [row["variants"][regime] for other, (rows, _) in corpus.items() if other != family for row in rows]
    test = corpus[family][1]
    contexts, labels = map(list, zip(*train, strict=True))
    queries = [row["variants"][regime][0] for row in test]
    forecasts, features, ranks = run_models(contexts, labels, queries, plan_only=True, latent_width=latent_width)
    cases = []
    for i, row in enumerate(test):
        label = row["variants"][regime][1]
        metrics = {}
        for name in MODELS:
            values = forecasts[name][i]
            score = compare_scores(values, features.edits, label)
            if label.edits and score["share_tv"] is None:
                score["share_tv"] = 1.
            metrics[name] = {key: score[key] for key in METRICS}
        cases.append(asdict(row["case"]) | {
            "anchors": queries[i].anchors, "observed_types": dict(label.edits), "metrics": metrics,
            "forecasts": {name: values[i].tolist() for name, values in forecasts.items()},
        })
    return {"train_cases": len(train), "train_movers": sum(bool(x.edits) for x in labels), "cases": cases,
            "edge_types": features.edits, "encoder_ranks": ranks}


def paired_interval(deltas: list[np.ndarray], rng: np.random.Generator) -> list[float]:
    samples = []
    for values in deltas:
        # Resample consecutive groups together to preserve some history dependence.
        blocks = np.array_split(values, max(1, (len(values) + 7) // 8))
        pick = rng.integers(0, len(blocks), size=(4000, len(blocks)))
        sums = np.array([block.sum() for block in blocks])
        counts = np.array([len(block) for block in blocks])
        samples.append(sums[pick].sum(axis=1) / counts[pick].sum(axis=1))
    return np.quantile(np.mean(samples, axis=0), [.025, .975]).tolist()


def summarize(folds: dict) -> dict:
    rng = np.random.default_rng(129)
    averaged = {name: {} for name in MODELS}
    difference = {}
    for field in METRICS:
        pairs = {
            family: [row["metrics"] for row in fold["cases"] if row["metrics"]["local_jepa"][field] is not None]
            for family, fold in folds.items()
        }
        pairs = {family: rows for family, rows in pairs.items() if rows}
        for model in MODELS:
            values = {family: float(np.mean([row[model][field] for row in rows])) for family, rows in pairs.items()}
            averaged[model][field] = {"mean": float(np.mean(list(values.values()))) if values else None,
                                      "per_family": values}
        if not pairs:
            difference[field] = {"mean": None, "paired_95": None, "scored_cases": 0}
            continue
        deltas = [np.array([row["local_jepa"][field] - row["local_supervised"][field] for row in rows])
                  for rows in pairs.values()]
        difference[field] = {"mean": averaged["local_jepa"][field]["mean"] - averaged["local_supervised"][field]["mean"],
                             "paired_95": paired_interval(deltas, rng), "scored_cases": sum(map(len, pairs.values()))}
    return {"equal_family_metrics": averaged, "jepa_minus_supervised": difference}


def replay(sources: dict, cutoff: str, train_limit: int, test_limit: int, output: Path) -> dict:
    if len(sources) < 2 or min(train_limit, test_limit) < 1 or output.exists():
        raise ValueError("Use at least two families, positive limits, and a new output file.")
    torch.set_num_threads(1)
    rng = np.random.default_rng(708)
    boundary = int(timestamp(cutoff).timestamp())
    corpus, selection = {}, {}
    for family, source in sources.items():
        train, test = source.changes(boundary)
        selected = sorted(rng.choice(len(test), min(len(test), test_limit), replace=False))
        rows = examples(source, train[-train_limit:]), examples(source, [test[i] for i in selected])
        if not rows[1]:
            raise ValueError(f"{family} has no eligible Python holdout cases.")
        corpus[family] = rows
        selection[family] = {
            "identity": source.identity, "eligible_train": len(train), "eligible_test": len(test),
            "train_revisions": [row["case"].revision for row in rows[0]],
            "test_revisions": [row["case"].revision for row in rows[1]],
        }
        print(f"{family}: {len(rows[0])} training and {len(rows[1])} holdout cases", flush=True)
    results = {}
    for regime in ("subject", "masked"):
        folds = {}
        for family in corpus:
            folds[family] = evaluate(corpus, regime, family)
            print(f"{regime}, held out {family}", flush=True)
        results[regime] = {"folds": folds, **summarize(folds)}
    return write_record(output, {"schema": "python-transfer-replay-v1", "cutoff": cutoff, "selection": selection,
                                 "target": "signed non-containment Python graph edits", "results": results})


def compare_scale(sources: dict, baseline: Path, train_limit: int, latent_width: int, output: Path) -> dict:
    raw = baseline.read_bytes()
    saved = json.loads(raw)
    selection = saved["selection"]
    if (saved["schema"] != "python-transfer-replay-v1" or sources.keys() != selection.keys()
            or train_limit <= max(len(item["train_revisions"]) for item in selection.values())
            or latent_width <= LATENT or output.exists()):
        raise ValueError("Use the baseline repository set, larger capacity and history limits, and a new output file.")
    torch.set_num_threads(1)
    boundary = int(timestamp(saved["cutoff"]).timestamp())
    base_folds = saved["results"]["masked"]["folds"]
    small, large = {}, {}
    training_revisions = {}
    for family, registered in selection.items():
        source = sources[family]
        if source.identity != registered["identity"]:
            raise ValueError(f"The source identity for {family} changed since the baseline.")
        train, test = source.changes(boundary)
        eligible = {case.revision: case for case in test}
        expanded = examples(source, train[-train_limit:], masked_only=True)
        observed = examples(source, [eligible[sha] for sha in registered["test_revisions"]], masked_only=True)
        if [(row["case"].revision, row["variants"]["masked"][0].anchors, row["variants"]["masked"][1].edits)
                for row in observed] != [
                    (row["revision"], tuple(row["anchors"]), row["observed_types"]) for row in base_folds[family]["cases"]
                ]:
            raise ValueError(f"The baseline outcomes or anchors for {family} changed.")
        old_revisions = set(registered["train_revisions"])
        original = [row for row in expanded if row["case"].revision in old_revisions]
        if [row["case"].revision for row in original] != registered["train_revisions"]:
            raise ValueError(f"The expanded archive does not contain the baseline training cohort for {family}.")
        small[family], large[family] = (original, observed), (expanded, observed)
        training_revisions[family] = [row["case"].revision for row in expanded]
        print(f"{family}: {len(original)} original and {len(expanded)} expanded training cases", flush=True)

    variants = {}
    for name, corpus, width in (("more_history", large, LATENT), ("wider_latent", small, latent_width)):
        folds = {}
        for family in corpus:
            folds[family] = evaluate(corpus, "masked", family, latent_width=width)
            print(f"{name}, held out {family}", flush=True)
        paired = {}
        rng = np.random.default_rng(129)
        for model in ("local_supervised", "local_jepa"):
            changes = [
                np.array([case["metrics"][model]["share_tv"] - old["metrics"][model]["share_tv"]
                          for case, old in zip(fold["cases"], base_folds[family]["cases"], strict=True)
                          if old["observed_types"]])
                for family, fold in folds.items() if any(row["observed_types"] for row in fold["cases"])
            ]
            paired[model] = {"share_tv": float(np.mean([d.mean() for d in changes])),
                             "paired_95": paired_interval(changes, rng)}
        variants[name] = {"latent_width": width, "folds": folds, **summarize(folds), "change_from_baseline": paired}
    return write_record(output, {"schema": "python-transfer-scaling-v1", "baseline_sha256": sha256(raw).hexdigest(),
                                 "cutoff": saved["cutoff"], "regime": "masked", "expanded_training": training_revisions,
                                 "variants": variants})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="append", nargs=2, default=[], metavar=("FAMILY", "INDEX"))
    parser.add_argument("--git", action="append", nargs="+", default=[], metavar="FAMILY_REPO_PATHS")
    parser.add_argument("--cutoff", default="2024-01-01T00:00:00Z")
    parser.add_argument("--train-limit", type=int, default=120)
    parser.add_argument("--test-limit", type=int, default=100)
    parser.add_argument("--scale-baseline", type=Path,
                        help="Use this saved replay to compare larger training history and latent width separately.")
    parser.add_argument("--scaled-width", type=int, default=48,
                        help="Latent width for the wider model in the scaling comparison.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(len(spec) < 3 for spec in args.git):
        parser.error("Each --git takes a family, a repository path, and one or more Python roots.")
    histories = {family: ArchivedHistory(Path(path)) for family, path in args.archive}
    histories.update({family: GitHistory(Path(path), tuple(roots)) for family, path, *roots in args.git})
    if len(histories) != len(args.archive) + len(args.git):
        parser.error("Use a unique label for each repository family.")
    if args.scale_baseline:
        result = compare_scale(histories, args.scale_baseline, args.train_limit, args.scaled_width, args.output)
    else:
        result = replay(histories, args.cutoff, args.train_limit, args.test_limit, args.output)
    print(json.dumps(result, indent=2))
