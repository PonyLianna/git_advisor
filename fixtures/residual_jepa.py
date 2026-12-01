"""Train an action-conditioned JEPA and a matched supervised control on graph residuals."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch.nn import functional as F

from fixtures.benchmark_residual_transfer import CUTOFF, PROJECTS, counts, history, pair_graphs, read, signed_counts
from fixtures.local_jepa import EMA, SEEDS, LocalJEPA, local_state
from fixtures.temporal_models import effective_rank, tensor
from git_advisor.extract import Extractor
from git_advisor.git import Repository
from git_advisor.graph_actions import footprint, parse_operation
from git_advisor.llm_review import save
from git_advisor.prospective import timestamp


METHOD = "local-temporal-jepa-residual-v1"
EPOCHS = 50


def build_states(training: dict, repos: Path) -> dict:
    states = {}
    for family, (tip, scope, *_) in PROJECTS.items():
        repo = Repository(repos / f"{family}.git", allow_lazy_fetch=False)
        transitions, _ = history(repo, tip, scope)
        rows = [row["observed"] for row in training["rows"] if row["observed"]["family"] == family]
        wanted = {row["child"]: row["base"] for row in rows}
        extractor = Extractor(repo)
        for base, child, paths in transitions:
            if child not in wanted:
                continue
            if wanted[child] != base or repo.commit(child).timestamp >= CUTOFF.timestamp():
                raise ValueError(f"History changed for {family}/{child}.")
            before, after = pair_graphs(repo, extractor, scope, base, paths)
            selected = frozenset(paths)
            states[child] = {"parent": local_state(before, selected), "future": local_state(after, selected)}
        if not wanted.keys() <= states.keys():
            raise ValueError(f"Missing sealed training transitions for {family}.")
        print(f"{family}: reconstructed {len(wanted)} training transitions", flush=True)
    return states


def action_vector(needed: Counter, fields: list, budget: int) -> list[float]:
    return [float(np.log1p(needed[tuple(field)])) for field in fields] + [float(np.log1p(budget))]


def training_arrays(rows: list, states: dict, masks: list[Counter]) -> tuple[dict, tuple]:
    features = sorted({kind for state in states.values() for side in ("parent", "future") for kind in state[side]})
    fields = sorted({key for mask in masks for key in mask})
    parent, future, action, targets, transition_ids = [], [], [], [], []
    for row in rows:
        available = counts(row["extent"])
        child = row["child"]
        for needed in masks:
            if needed <= available:
                parent.append([states[child]["parent"].get(key, 0) for key in features])
                future.append([states[child]["future"].get(key, 0) for key in features])
                action.append(action_vector(needed, fields, row["file_count"]))
                targets.append(row["total"] - sum(needed.values()))
                transition_ids.append(child)
    x, y = np.log1p(parent), np.log1p(future)
    center = np.concatenate((x, y)).mean(axis=0)
    scale = np.maximum(1., np.concatenate((x, y)).std(axis=0))
    transform = {"features": features, "fields": [list(field) for field in fields], "center": center.tolist(),
                 "scale": scale.tolist(), "maximum": max(targets), "examples": len(targets),
                 "labeled_transitions": len(set(transition_ids)), "declared_masks": len(masks)}
    return transform, (tensor((x - center) / scale), tensor((y - center) / scale), tensor(np.array(action)),
                       tensor(np.log1p(targets)))


def fit_head(arrays: tuple, seed: int, temporal: bool) -> tuple[dict, float]:
    x, y, actions, labels = arrays
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1000)
    model = LocalJEPA(x.shape[1], actions.shape[1], 0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    for _ in range(EPOCHS):
        for selection in torch.randperm(len(x), generator=rng).split(48):
            parent = x[selection]
            masked = parent * (torch.rand(parent.shape, generator=rng) >= .20)
            latent, scores, displacement = model.predict(masked, actions[selection])
            target = labels[selection]
            size_loss = F.l1_loss(scores[:, 1], target)
            movement = F.binary_cross_entropy_with_logits(scores[:, 0], (target > 0).float())
            variance = .1 * F.relu(.25 - (latent.var(dim=0, unbiased=False) + 1.e-4).sqrt()).mean()
            loss = size_loss + .25 * movement + variance
            if temporal:
                loss += F.mse_loss(displacement, model.target_delta(parent, y[selection]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if temporal:
                with torch.no_grad():
                    for teacher, student in zip(model.teacher.parameters(), model.encoder.parameters(), strict=True):
                        teacher.lerp_(student, 1 - EMA)
    with torch.no_grad():
        rank = effective_rank(model.encoder(x).numpy())
    return model.state_dict(), float(rank)


def train(output: Path, history_dir: Path, repos: Path) -> None:
    torch.set_num_threads(2)
    history_data, train_sha = read(history_dir / "training.json")
    window, _ = read(history_dir / "requests.json")
    if train_sha != window["training_sha256"] or timestamp(window["cutoff"]) != CUTOFF:
        raise ValueError("Use the original sealed chronological corpus.")
    if (output / "model.json").exists():
        raise ValueError("Use a new directory for another model.")
    masks = [counts(row) for row in sorted({tuple(tuple(field) for field in item["request"]["footprint"])
                                          for item in history_data["rows"] if item["request"] is not None})]
    # Include simple combinations observed before cutoff so the model can learn multi-operation declarations.
    additions = [mask for mask in masks if all(key[0] == "add" for key in mask)]
    extra = {tuple(tuple(field) for field in signed_counts(left + right)) for left in additions for right in additions}
    masks.extend(counts(row) for row in sorted(extra) if counts(row) not in masks)
    states = build_states(history_data, repos)
    outputs, details = {}, {}
    for family in PROJECTS:
        rows = [row["observed"] for row in history_data["rows"] if row["observed"]["family"] == family]
        transform, arrays = training_arrays(rows, {row["child"]: states[row["child"]] for row in rows}, masks)
        model_data = {"transform": transform}
        ranks = {}
        for method in ("supervised", "jepa"):
            fitted = [fit_head(arrays, seed, method == "jepa") for seed in SEEDS]
            model_data[method], ranks[method] = map(list, zip(*fitted, strict=True))
        outputs[family] = model_data
        details[family] = {key: transform[key] for key in ("examples", "labeled_transitions", "declared_masks")}
        details[family]["rank"] = ranks
        print(f"{family}: {transform['examples']} conditional examples", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    weights = output / "weights.pt"
    with weights.open("xb") as destination:
        torch.save(outputs, destination)
    save(output / "model.json", {"method": METHOD, "training_sha256": train_sha, "cutoff": CUTOFF.isoformat(),
                                 "weights_sha256": sha256(weights.read_bytes()).hexdigest(), "seeds": SEEDS,
                                 "epochs": EPOCHS, "families": details, "torch": str(torch.__version__)})


def load_model(folder: Path) -> tuple[dict, dict]:
    meta, _ = read(folder / "model.json")
    weights = folder / "weights.pt"
    if meta["method"] != METHOD or sha256(weights.read_bytes()).hexdigest() != meta["weights_sha256"]:
        raise ValueError("The residual JEPA checkpoint differs from its training record.")
    return meta, torch.load(weights, map_location="cpu", weights_only=True)


def estimate(model_data: dict, graph, plan: dict, *, methods=("jepa", "supervised")) -> dict:
    transform = model_data["transform"]
    state = local_state(graph, frozenset(plan["paths"]))
    needed = footprint(tuple(parse_operation(row["operation"]) for row in plan["projected"]["facts"]))
    known = {tuple(field) for field in transform["fields"]}
    if needed.keys() - known:
        return {"status": "unsupported_operation_type"}
    x = (np.log1p([state[kind] for kind in transform["features"]]) - transform["center"]) / transform["scale"]
    action = action_vector(needed, transform["fields"], len(plan["paths"]))
    parent, inputs = tensor(x[np.newaxis, :]), tensor(np.array([action]))
    estimates = {}
    with torch.no_grad():
        for method in methods:
            values = []
            for checkpoint in model_data[method]:
                model = LocalJEPA(parent.shape[1], inputs.shape[1], 0)
                model.load_state_dict(checkpoint)
                _, scores, _ = model.predict(parent, inputs)
                values.append(float(scores[0, 1].clamp(0., float(np.log1p(transform["maximum"]))).expm1()))
            estimates[method] = round(median(values), 2)
    return {"status": "available", **estimates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history", type=Path, default=Path(".pilot/residual-transfer-2024"))
    parser.add_argument("--repos", type=Path, default=Path(".pilot/python-only-transfer/repos"))
    args = parser.parse_args()
    train(args.output, args.history, args.repos)
