from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import blake2b
import json
from math import isfinite
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from git_advisor.core.graph import DIMENSIONS, ENCODER_VERSION, Graph, embed, embedding_delta
from git_advisor.core.index import Index
from git_advisor.research.jepa_data import Action, Attachment, Transition, index_identity, plans_by_revision, transitions
from git_advisor.research.placement import Anchor, Proposal, Resolver, cosine, evaluate, projected_delta, required_text, terms


MODEL_VERSION = "action-residual-v1"
TAG_DIMENSIONS = 32
TEXT_DIMENSIONS = 96
STRUCTURE_DIMENSIONS = 96
INPUT_DIMENSIONS = 1 + DIMENSIONS + TAG_DIMENSIONS + TEXT_DIMENSIONS + STRUCTURE_DIMENSIONS
TOP_K = 5


def normalize(vector: np.ndarray) -> np.ndarray:
    return vector / max(1.0, float(np.linalg.norm(vector)))


def hashed(features: set[str], size: int) -> np.ndarray:
    output = np.zeros(size)
    for feature in sorted(features):
        digest = int.from_bytes(blake2b(feature.encode(), digest_size=8).digest(), "big")
        output[digest % size] += 1 if digest >> 63 == 0 else -1
    return normalize(output)


def features(state: list[int], action: Action, variant: str = "conditioned") -> np.ndarray:
    counts = np.asarray(state, dtype=float)
    graph = normalize(np.sign(counts) * np.log1p(np.abs(counts)))
    tag = {action.label} if variant != "state_only" else set()
    text = terms(action.intent) if variant == "conditioned" else set()
    structure = set()
    if variant == "conditioned":
        if action.kind:
            structure.add(f"kind:{action.kind}")
        structure.update(f"component:{word}" for word in terms(action.component))
        if action.anchor is not None:
            structure.update(f"anchor:{word}" for word in terms(f"{action.anchor.name} {action.anchor.path}"))
            structure.add(f"anchor_kind:{action.anchor.kind}")
        for relation, node in action.dependencies:
            structure.add(f"dependency:{relation}:{node.kind}")
            structure.update(f"target:{word}" for word in terms(f"{node.name} {node.path}"))
        for contract in action.contracts:
            structure.update(f"contract:{word}" for word in terms(contract))
    return np.concatenate(([1.0], graph, hashed(tag, TAG_DIMENSIONS), hashed(text, TEXT_DIMENSIONS),
                           hashed(structure, STRUCTURE_DIMENSIONS)))


def attachment_keys(link: Attachment, graph: Graph) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return (("kind", link.direction, link.relation, graph.nodes[link.target].kind),
            ("node", link.direction, link.relation, link.target))


def outcomes(rows: list[Transition], labels: list[tuple[str, ...]]) -> np.ndarray:
    positions = {label: column for column, label in enumerate(labels, DIMENSIONS)}
    output = np.zeros((len(rows), DIMENSIONS + len(labels)))
    for offset, row in enumerate(rows):
        output[offset, :DIMENSIONS] = row.delta
        for link in row.attachments:
            for key in attachment_keys(link, row.before):
                output[offset, positions[key]] = 1.0
    return output


def fit(inputs: np.ndarray, targets: np.ndarray, penalty: float) -> np.ndarray:
    if inputs.shape[0] < inputs.shape[1]:
        gram = inputs @ inputs.T
        return inputs.T @ np.linalg.solve(gram + penalty * np.eye(len(gram)), targets)
    gram = inputs.T @ inputs
    return np.linalg.solve(gram + penalty * np.eye(len(gram)), inputs.T @ targets)


def shuffled_actions(rows: list[Transition]) -> tuple[list[Action], int]:
    groups = defaultdict(list)
    actions = [row.action for row in rows]
    for offset, action in enumerate(actions):
        area = str(PurePosixPath(action.anchor.path).parent) if action.anchor is not None else ""
        groups[action.label, area].append(offset)
    shuffled = actions.copy()
    for group in groups.values():
        for before, after in zip(group, group[1:] + group[:1], strict=True):
            shuffled[before] = actions[after]
    count = sum(a != b for a, b in zip(actions, shuffled, strict=True))
    return shuffled, count


def rank_links(graph: Graph, action: Action, labels: list[tuple[str, ...]],
               scores: np.ndarray, limit: int = TOP_K, *, use_intent: bool = True) -> list[tuple[Attachment, float]]:
    signals = dict(zip(labels, scores, strict=True))
    signatures = defaultdict(list)
    for level, direction, relation, kind in labels:
        key = (level, direction, relation, kind)
        if level == "kind" and signals[key] > 0:
            signatures[kind].append((direction, relation, signals[key]))

    declared = action.declared()
    query = terms(f"{action.intent} {action.component}") if use_intent else set()
    candidates = []
    for node in graph.nodes.values():
        for direction, relation, prior in signatures.get(node.kind, ()):
            link = Attachment(direction, relation, node.id)
            if link in declared:
                continue
            exact = signals.get(("node", direction, relation, node.id), 0.0)
            score = float(.65 * prior + .35 * max(0.0, exact))
            topic = len(query & terms(f"{node.name} {node.path}"))
            candidates.append((link, score, topic))
    candidates.sort(key=lambda item: (-item[1], -item[2], item[0]))
    return [(link, score) for link, score, _ in candidates[:limit]]


def metrics(rows: list[Transition], predictions: np.ndarray, labels: list[tuple[str, ...]], name: str) -> dict:
    residuals = np.asarray([row.delta for row in rows], dtype=float)
    differences = predictions[:, :DIMENSIONS] - residuals
    nonzero = np.any(residuals, axis=1)
    recalls = []
    for row, prediction in zip(rows, predictions, strict=True):
        if row.attachments:
            ranked = rank_links(row.before, row.action, labels, prediction[DIMENSIONS:],
                                use_intent=name not in {"state_only", "tag_only"})
            found = row.attachments & {link for link, _ in ranked}
            recalls.append(len(found) / len(row.attachments))
    return {"delta_rmse": float(np.sqrt(np.mean(differences ** 2))),
            "nonzero_delta_rmse": float(np.sqrt(np.mean(differences[nonzero] ** 2))) if nonzero.any() else None,
            "attachment_recall_at_5": sum(recalls) / len(recalls) if recalls else None}


@dataclass(frozen=True)
class Predictor:
    metadata: dict
    weights: np.ndarray

    @property
    def labels(self) -> list[tuple[str, ...]]:
        return [tuple(item) for item in self.metadata["attachment_labels"]]

    def predict(self, state: list[int], action: Action) -> np.ndarray:
        return features(state, action) @ self.weights

    def validate(self, index: Index, position: int) -> None:
        if self.metadata["index"] != index_identity(index):
            raise ValueError("This predictor was trained on a different indexed timeline or source scope.")
        trained = index.find(self.metadata["trained_through"])
        if trained["position"] > position:
            raise ValueError("The selected base commit is earlier than the predictor's training cutoff.")


def fit_holdout(training: list[Transition], holdout: list[Transition],
                penalty: float) -> tuple[np.ndarray, list[tuple[str, ...]], dict[str, np.ndarray], dict]:
    labels = sorted({key for row in training for link in row.attachments for key in attachment_keys(link, row.before)})
    targets = outcomes(training, labels)
    test_input = np.stack([features(row.state, row.action) for row in holdout])
    matrix = np.stack([features(row.state, row.action) for row in training])
    weights = fit(matrix, targets, penalty)
    similarities = np.stack([normalize(row) for row in test_input]) @ np.stack([normalize(row) for row in matrix]).T
    predictions = {"no_change": np.zeros((len(holdout), targets.shape[1])),
                   "conditioned": test_input @ weights,
                   "retrieval": targets[np.argmax(similarities, axis=1)]}
    for variant in ("state_only", "tag_only"):
        control = np.stack([features(row.state, row.action, variant) for row in training])
        test_control = np.stack([features(row.state, row.action, variant) for row in holdout])
        predictions[variant] = test_control @ fit(control, targets, penalty)
    shuffled, changed = shuffled_actions(training)
    if changed:
        control = np.stack([features(row.state, action) for row, action in zip(training, shuffled, strict=True)])
        predictions["shuffled_actions"] = test_input @ fit(control, targets, penalty)

    label_set = set(labels)
    observed = sum(len(row.attachments) for row in holdout)
    covered = sum(attachment_keys(link, row.before)[0] in label_set for row in holdout for link in row.attachments)
    evaluation = {
        "training_samples": len(training), "holdout_samples": len(holdout),
        "training_provenance": dict(Counter(row.action.provenance for row in training)),
        "holdout_provenance": dict(Counter(row.action.provenance for row in holdout)),
        "holdout_from": holdout[0].revision, "holdout_through": holdout[-1].revision,
        "nonzero_holdout_deltas": sum(any(row.delta) for row in holdout),
        "holdout_transitions_with_attachments": sum(bool(row.attachments) for row in holdout),
        "holdout_attachment_coverage": covered / observed if observed else None,
        "shuffled_training_actions": changed,
        "controls": {name: metrics(holdout, prediction, labels, name) for name, prediction in predictions.items()},
        "plan_ranking": None,
    }
    return weights, labels, predictions, evaluation


def train(index: Index, through: str | None, scope: str, plans: list[dict],
          fraction: float = .25, penalty: float = 1.0, *, cutoff: str | None = None) -> Predictor:
    if not isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("The holdout fraction must be between zero and one.")
    if not isfinite(penalty) or penalty <= 0:
        raise ValueError("The ridge penalty must be positive and finite.")
    rows = transitions(index, through, scope, plans_by_revision(index, plans))
    if len(rows) < 2 or not any(row.before.nodes for row in rows):
        raise ValueError("Training needs at least three indexed commits with a graph in the selected scope.")
    boundary = max(1, min(len(rows) - 1, int(len(rows) * (1 - fraction))))
    if cutoff is not None:
        position = index.find(cutoff)["position"]
        boundary = sum(row.position <= position for row in rows)
        if not 0 < boundary < len(rows):
            raise ValueError("The training cutoff must reserve at least one transition on each side.")
    training, holdout = rows[:boundary], rows[boundary:]
    weights, labels, _, evaluation = fit_holdout(training, holdout, penalty)
    metadata = {"model": MODEL_VERSION, "encoder": ENCODER_VERSION, "index": index_identity(index),
                "scope": scope, "trained_through": training[-1].revision,
                "attachment_labels": labels, "penalty": penalty, "evaluation": evaluation}
    return Predictor(metadata, weights)


def save(model: Predictor, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="wb", dir=destination.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        with temporary.open("wb") as output:
            np.savez_compressed(output, weights=model.weights, metadata=np.array(json.dumps(model.metadata)))
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def load(path: Path) -> Predictor:
    try:
        with np.load(path, allow_pickle=False) as model:
            metadata = json.loads(model["metadata"].item())
            weights = model["weights"]
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
        raise ValueError(f"Could not read predictor artifact {path.name!r}.") from error
    if not isinstance(metadata, dict) or metadata.get("model") != MODEL_VERSION or metadata.get("encoder") != ENCODER_VERSION:
        raise ValueError("This predictor uses an incompatible model or graph encoder version.")
    labels = metadata.get("attachment_labels")
    if not isinstance(labels, list) or any(not isinstance(label, list) or len(label) != 4 for label in labels):
        raise ValueError("The predictor has invalid attachment labels.")
    if (weights.shape != (INPUT_DIMENSIONS, DIMENSIONS + len(labels))
            or not np.issubdtype(weights.dtype, np.floating) or not np.isfinite(weights).all()):
        raise ValueError("The predictor has invalid weights.")
    return Predictor(metadata, weights)


def forecast(index: Index, revision: str | None, proposal: Proposal, model: Predictor,
             placement: dict | None = None) -> dict:
    row = index.find(revision)
    model.validate(index, row["position"])
    graph = index.graph(row, model.metadata["scope"])
    baseline = placement if placement is not None else evaluate(index, row["sha"], proposal)
    resolver = Resolver(graph)
    dependencies = []
    unresolved_dependencies = []
    for dependency in proposal.dependencies:
        matches = resolver.find(dependency.target)
        if len(matches) == 1:
            dependencies.append((dependency, matches[0]))
        else:
            unresolved_dependencies.append(asdict(dependency))
    state = embed(graph)
    candidates = []
    for candidate in baseline["candidates"]:
        anchor = graph.nodes.get(candidate["anchor"]["id"]) if candidate["anchor"] else None
        if anchor is None or candidate["blocked"]:
            reason = "The placement has a rule conflict." if candidate["blocked"] else "The candidate has no anchor in the model scope."
            candidates.append({"candidate": candidate["candidate"], "status": "unavailable", "reason": reason})
            continue
        action = Action(proposal.action, proposal.intent, proposal.component_type, proposal.kind, anchor,
                        tuple((dependency.relation, target) for dependency, target in dependencies),
                        proposal.contracts, "proposed_plan")
        output = model.predict(state, action)
        delta = output[:DIMENSIONS].tolist()
        expected = projected_delta(graph, Anchor.from_node(graph, anchor), proposal, dependencies)
        links = rank_links(graph, action, model.labels, output[DIMENSIONS:])
        candidates.append({
            "candidate": candidate["candidate"], "status": "available",
            "delta": delta, "predicted_after": [before + change for before, change in zip(state, delta, strict=True)],
            "delta_norm": float(np.linalg.norm(delta)), "plan_alignment": cosine(delta, expected),
            "attachments": [asdict(link) | {"node": asdict(graph.nodes[link.target]), "score": score,
                                          "provenance": "inferred"} for link, score in links],
            "declared_links": [asdict(link) | {"node": asdict(graph.nodes[link.target]), "provenance": "declared"}
                               for link in sorted(action.declared())],
        })
    return {"status": "available", "advisory": True, "revision": row["sha"], "scope": model.metadata["scope"],
            "model": MODEL_VERSION, "encoder": ENCODER_VERSION, "trained_through": model.metadata["trained_through"],
            "evaluation": model.metadata["evaluation"], "unresolved_dependencies": unresolved_dependencies,
            "candidates": candidates}


def plan_choice(ranked: list[tuple[str, float]], accepted: list[str]) -> dict:
    if not ranked:
        return {"status": "no_score", "leaders": [], "scores": {}}
    best = max(score for _, score in ranked)
    leaders = [candidate for candidate, score in ranked if abs(score - best) <= 1e-8]
    status = "tie" if len(leaders) > 1 else "correct" if leaders[0] in accepted else "incorrect"
    return {"status": status, "leaders": leaders, "scores": dict(ranked)}


def evaluate_plans(index: Index, cases: list[dict], model: Predictor) -> dict:
    from git_advisor.research.direction import similarity

    if not cases:
        raise ValueError("Supply at least one labeled feature case.")
    training_tip = index.find(model.metadata["trained_through"])["position"]
    test_tip = index.find(model.metadata["evaluation"]["holdout_through"])["position"]
    results, seen = [], set()
    for case in cases:
        revision = required_text(case.get("revision"), "a base revision for each labeled plan group")
        row = index.find(revision)
        if not training_tip <= row["position"] < test_tip:
            raise ValueError("Each labeled plan must have its base before an observed transition in the holdout period.")
        observed = index.connection.execute("SELECT * FROM git_advisor_snapshots WHERE position = ?", (row["position"] + 1,)).fetchone()
        parents = json.loads(observed["commit_record"])["parents"]
        if not parents or parents[0] != row["sha"]:
            raise ValueError("Each case needs its observed commit immediately after its base on the indexed timeline.")
        if "observed" in case and index.find(required_text(case["observed"], "an observed commit"))["sha"] != observed["sha"]:
            raise ValueError("The observed commit must be the indexed first-parent successor of the case base.")
        if "observed" in case and observed["sha"] in seen:
            raise ValueError("Use one labeled feature case per observed transition.")
        seen.add(observed["sha"])
        proposal = Proposal.parse(case.get("proposal"))
        accepted = case.get("acceptable")
        if (not isinstance(accepted, list) or not accepted or not all(isinstance(item, str) for item in accepted)
                or not set(accepted) <= set(proposal.candidates)):
            raise ValueError("Each labeled plan needs one or more acceptable candidates named exactly as in the proposal.")
        accepted = list(dict.fromkeys(accepted))
        baseline = evaluate(index, row["sha"], proposal)
        prediction = forecast(index, row["sha"], proposal, model, baseline)
        eligible = [candidate for candidate in baseline["candidates"] if candidate["anchor"] and not candidate["blocked"]]
        available = [candidate for candidate in prediction["candidates"] if candidate["status"] == "available"]
        scores = {
            "historical_placement": [(candidate["candidate"], candidate["score"]) for candidate in eligible
                                     if candidate["score"] is not None],
            "path_overlap": [(candidate["candidate"], candidate["controls"]["path_overlap"]) for candidate in eligible
                             if candidate["controls"]["path_overlap"] is not None],
            "architecture_direction": [(candidate["candidate"], candidate["architecture_direction"]["score"])
                                       for candidate in eligible if candidate["architecture_direction"]["score"] is not None],
            "forecast_alignment": [(candidate["candidate"], candidate["plan_alignment"])
                                   for candidate in available if candidate["plan_alignment"] > 0],
        }

        scope = model.metadata["scope"]
        actual, magnitude = embedding_delta(embed(index.graph(observed, scope)), embed(index.graph(row, scope)))
        deltas = np.asarray([candidate["delta"] for candidate in available])
        max_difference = max((float(np.linalg.norm(a - b)) for offset, a in enumerate(deltas) for b in deltas[offset + 1:]), default=None)
        truth = dict(enumerate(actual))
        outcomes = {candidate["candidate"]: {
            "rmse": float(np.sqrt(np.mean((delta - actual) ** 2))),
            "direction_cosine": similarity(dict(enumerate(delta)), truth),
        } for candidate, delta in zip(available, deltas, strict=True)}
        accepted_errors = [outcomes[name]["rmse"] for name in accepted if name in outcomes]
        no_change = float(magnitude / np.sqrt(DIMENSIONS))
        accepted_rmse = sum(accepted_errors) / len(accepted_errors) if len(accepted_errors) == len(accepted) else None
        if accepted_rmse is None:
            comparison = "no_score"
        elif abs(accepted_rmse - no_change) <= 1e-8:
            comparison = "tie"
        else:
            comparison = "lower_error" if accepted_rmse < no_change else "higher_error"
        results.append({"case": case.get("id", observed["sha"][:7]), "base": row["sha"], "observed": observed["sha"],
                        "intent_source": case.get("intent_source", {"kind": "unspecified"}),
                        "label_source": case.get("label_source", {"kind": "unspecified"}), "acceptable": accepted,
                        "rankings": {name: plan_choice(ranked, accepted) for name, ranked in scores.items()},
                        "observed_delta_norm": magnitude, "no_change_rmse": no_change,
                        "max_candidate_delta_distance": max_difference, "forecast_outcomes": outcomes,
                        "unavailable_forecasts": {candidate["candidate"]: candidate["reason"] for candidate in prediction["candidates"]
                                                  if candidate["status"] != "available"},
                        "acceptable_forecast_rmse": accepted_rmse, "forecast_vs_no_change": comparison})

    methods = {}
    for name in results[0]["rankings"]:
        counts = Counter(result["rankings"][name]["status"] for result in results)
        methods[name] = {status: counts[status] for status in ("correct", "incorrect", "tie", "no_score")}
    original = ("historical_placement", "forecast_alignment")
    outcomes = Counter(case["forecast_vs_no_change"] for case in results)
    return {"labeled_groups": len(results),
            "top_1_acceptable": {name: methods[name]["correct"] / len(results) for name in original},
            "ties_or_no_score": {name: methods[name]["tie"] + methods[name]["no_score"] for name in original},
            "methods": methods, "forecast_vs_no_change": {status: outcomes[status] for status in ("lower_error", "higher_error", "tie", "no_score")},
            "identical_candidate_forecasts": sum(
                case["max_candidate_delta_distance"] is not None and case["max_candidate_delta_distance"] <= 1e-8 for case in results
            ), "cases": results}


def benchmark_plans(index: Index, cases: list[dict], plans: list[dict], scope: str, penalty: float) -> dict:
    if not cases or any("observed" not in case for case in cases):
        raise ValueError("A feature benchmark needs labeled cases with pinned base and observed revisions.")
    bases = [index.find(required_text(case.get("revision"), "a base revision for each labeled plan group")) for case in cases]
    cutoff = min(bases, key=lambda row: row["position"])
    last = max(bases, key=lambda row: row["position"])
    through = index.connection.execute("SELECT sha FROM git_advisor_snapshots WHERE position = ?", (last["position"] + 1,)).fetchone()
    if through is None:
        raise ValueError("The latest feature case needs an observed successor in the index.")
    action_revisions = plans_by_revision(index, plans)
    if any(index.find(sha)["position"] > cutoff["position"] for sha in action_revisions):
        raise ValueError("Each supplied training action must land at or before the first evaluation base.")
    model = train(index, through["sha"], scope, plans, penalty=penalty, cutoff=cutoff["sha"])
    return {"model": MODEL_VERSION, "encoder": ENCODER_VERSION, "scope": scope,
            "trained_through": model.metadata["trained_through"], "training": model.metadata["evaluation"]["training_provenance"],
            "plan_ranking": evaluate_plans(index, cases, model)}
