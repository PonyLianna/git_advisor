"""Action-conditioned local graph forecasting models for the offline pilot."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fixtures.temporal_models import effective_rank, tensor
from git_advisor.graph import Graph
from git_advisor.impact_hurdle import TextHistory, nearest
from git_advisor.jepa import fit, hashed
from git_advisor.project_space import words


SEEDS = (11, 29, 47)
EPOCHS = 60
ANCHOR_LIMIT = 3
NEIGHBOR_LIMIT = 12
LATENT = 16
EMA = .99


@dataclass(frozen=True)
class Request:
    intent: str
    anchors: tuple[str, ...]
    paths: frozenset[str]
    state: Counter
    operations: tuple[str, ...] = ()

    @property
    def action(self) -> str:
        return " ".join((self.intent, *self.operations))

    @property
    def text(self) -> str:
        return " ".join((self.action, *self.anchors))


@dataclass(frozen=True)
class Label:
    state: Counter
    edits: Counter
    global_edges: int


def infer_anchors(graph: Graph, intent: str) -> tuple[str, ...]:
    files = {node.path for node in graph.nodes.values() if node.kind == "file"}
    query = set(words(intent))
    matches = {path: set(words(path)) & query for path in files}
    degree = Counter()
    for node in graph.nodes.values():
        if node.path in matches:
            matches[node.path].update(set(words(node.name)) & query)
            degree[node.path] += 1
    return tuple(sorted(files, key=lambda path: (-len(matches[path]), -degree[path], path))[:ANCHOR_LIMIT])


def local_edges(graph: Graph, paths: frozenset[str]) -> dict[tuple, str]:
    selected = {}
    for key, edge in graph.edges.items():
        left = graph.nodes[edge.source]
        right = graph.nodes[edge.target]
        if left.path in paths or right.path in paths:
            selected[key] = f"{left.kind} {edge.relation} {right.kind}"
    return selected


def local_state(graph: Graph, paths: frozenset[str]) -> Counter:
    state = Counter("node " + node.kind for node in graph.nodes.values() if node.path in paths)
    state.update("edge " + label for label in local_edges(graph, paths).values())
    return state


def request(graph: Graph, intent: str, anchors: tuple[str, ...] = ()) -> Request:
    anchors = anchors or infer_anchors(graph, intent)
    paths = frozenset(anchors)
    neighbors = Counter()
    for edge in graph.edges.values():
        if edge.relation == "CONTAINS":
            continue
        left = graph.nodes[edge.source].path
        right = graph.nodes[edge.target].path
        if (left in paths) != (right in paths):
            neighbors[right if left in paths else left] += 1
    boundary = sorted(neighbors, key=lambda path: (-neighbors[path], path))[:NEIGHBOR_LIMIT]
    scope = paths.union(boundary)
    return Request(intent, anchors, scope, local_state(graph, scope))


def observed(before: Graph, after: Graph, paths: frozenset[str]) -> Label:
    old = local_edges(before, paths)
    new = local_edges(after, paths)
    # Compare exact endpoint IDs first, then aggregate the changed facts by signed edge type.
    edits = Counter("add " + new[key] for key in new.keys() - before.edges.keys())
    edits.update("remove " + old[key] for key in old.keys() - after.edges.keys())
    global_edges = len(before.edges.keys() ^ after.edges.keys())
    return Label(local_state(after, paths), edits, global_edges)


def probabilities(scores: np.ndarray, prior: np.ndarray) -> np.ndarray:
    scores = np.maximum(scores, 0.)
    total = scores.sum(axis=1, keepdims=True)
    return np.divide(scores, total, out=np.broadcast_to(prior, scores.shape).copy(), where=total > 0)


def model_result(gate: np.ndarray, size: np.ndarray, shares: np.ndarray) -> np.ndarray:
    return np.column_stack((gate, size, shares))


@dataclass(frozen=True)
class Features:
    states: tuple[str, ...]
    edits: tuple[str, ...]
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, parents: list[Request], labels: list[Label]) -> "Features":
        rows = [case.state for case in parents] + [label.state for label in labels]
        states = tuple(sorted({kind for row in rows for kind in row}))
        edits = tuple(sorted({kind for label in labels for kind in label.edits}))
        values = np.log1p([[row[kind] for kind in states] for row in rows])
        return cls(states, edits, values.mean(axis=0), np.maximum(1., values.std(axis=0)))

    def encode(self, rows: list[Counter]) -> np.ndarray:
        values = np.log1p([[row[kind] for kind in self.states] for row in rows])
        return (values - self.center) / self.scale

    def targets(self, labels: list[Label]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        counts = np.array([[label.edits[kind] for kind in self.edits] for label in labels], dtype=float)
        size = counts.sum(axis=1)
        shares = counts / np.maximum(1., size)[:, None]
        return size > 0, size, shares


def action_inputs(cases: list[Request]) -> np.ndarray:
    return np.stack([np.concatenate((hashed(set(words(case.action)), 96), hashed(set(words(" ".join(case.anchors))), 48)))
                     for case in cases])


class LocalJEPA(nn.Module):
    def __init__(self, features: int, actions: int, edits: int, *, latent_width: int = LATENT):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(features, 64), nn.GELU(), nn.Linear(64, latent_width))
        self.teacher = deepcopy(self.encoder).requires_grad_(False)
        self.context = nn.Sequential(nn.Linear(latent_width + actions, 64), nn.GELU())
        self.readout = nn.Linear(64, 2 + edits)
        self.residual = nn.Linear(64, latent_width)

    def predict(self, parent, action):
        context = self.encoder(parent)
        hidden = self.context(torch.cat((context, action), dim=1))
        return context, self.readout(hidden), self.residual(hidden)

    @torch.no_grad()
    def target_delta(self, parent, future):
        states = self.teacher(torch.stack((parent, future), dim=1))
        return states[:, 1] - states[:, 0]


def learn(x, y, actions, targets, query, query_actions, seed: int, *,
          use_jepa: bool, latent_width: int = LATENT) -> tuple[np.ndarray, float]:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1000)
    movement, sizes, shares = targets
    model = LocalJEPA(x.shape[1], actions.shape[1], shares.shape[1], latent_width=latent_width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    parent, future, training_actions = tensor(x), tensor(y), tensor(actions)
    active, sizes_log, fractions = torch.from_numpy(movement), tensor(np.log1p(sizes)), tensor(shares)
    for _ in range(EPOCHS):
        for rows in torch.randperm(len(x), generator=rng).split(48):
            past = parent[rows]
            keep = torch.rand(past.shape, generator=rng) >= .20
            latent, scores, residual = model.predict(past * keep, training_actions[rows])
            selected = active[rows]
            movement_loss = F.binary_cross_entropy_with_logits(scores[:, 0], selected.float())
            conditional_loss = scores.sum() * 0.
            if selected.any():
                conditional = scores[selected]
                size_loss = F.smooth_l1_loss(conditional[:, 1], sizes_log[rows][selected])
                share_loss = -(fractions[rows][selected] * F.log_softmax(conditional[:, 2:], dim=1)).sum(dim=1).mean()
                conditional_loss = size_loss + share_loss
            variance = .1 * F.relu(.25 - (latent.var(dim=0, unbiased=False) + 1.e-4).sqrt()).mean()
            loss = movement_loss + conditional_loss + variance
            if use_jepa:
                loss = loss + F.mse_loss(residual, model.target_delta(past, future[rows]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if use_jepa:
                with torch.no_grad():
                    for teacher, student in zip(model.teacher.parameters(), model.encoder.parameters(), strict=True):
                        teacher.lerp_(student, 1 - EMA)
    model.eval()
    with torch.no_grad():
        _, scores, _ = model.predict(tensor(query), tensor(query_actions))
        gate = scores[:, 0].sigmoid().numpy()
        counts = scores[:, 1].clamp(0., float(np.log1p(sizes.max()))).expm1().numpy()
        distribution = scores[:, 2:].softmax(dim=1).numpy()
        rank = effective_rank(model.encoder(parent).numpy())
    return model_result(gate, counts, distribution), rank


def run_models(training: list[Request], labels: list[Label], queries: list[Request], *,
               plan_only: bool = False, latent_width: int = LATENT) -> tuple[dict, Features, dict]:
    structure = Features.fit(training, labels)
    x = structure.encode([item.state for item in training])
    y = structure.encode([label.state for label in labels])
    query = structure.encode([item.state for item in queries])
    actions, query_actions = action_inputs(training), action_inputs(queries)
    moving, size, shares = structure.targets(labels)
    if not moving.any():
        raise ValueError("The training history has no local relationship edits.")
    prior = float((moving.sum() + 1) / (len(moving) + 2))
    mean_size, mean_shares = float(size[moving].mean()), shares[moving].mean(axis=0)

    no_change = np.zeros((len(queries), 2 + len(structure.edits)))
    history = np.broadcast_to(np.r_[prior, mean_size, mean_shares], no_change.shape)
    text = TextHistory([item.text for item in training])
    estimates = []
    for item in queries:
        similarity = text.similarities(item.text)
        order = nearest(similarity)
        close = order[:5]
        positive = [i for i in order if moving[i]][:5]
        gate = (prior + sum(similarity[i] for i in close if moving[i])) / (1 + sum(similarity[i] for i in close))
        weights = np.array([similarity[i] for i in positive])
        counts = (mean_size + weights @ size[positive]) / (1 + weights.sum())
        distribution = (mean_shares + weights @ shares[positive]) / (1 + weights.sum())
        estimates.append(np.r_[gate, counts, distribution])

    target = np.column_stack((np.log1p(size), shares))

    def ridge_prediction(inputs: np.ndarray, queries: np.ndarray) -> np.ndarray:
        gate = np.clip(queries @ fit(inputs, moving.astype(float), 1.), 0., 1.)
        values = queries @ fit(inputs[moving], target[moving], 1.)
        counts = np.expm1(np.clip(values[:, 0], 0., np.log1p(size.max())))
        return model_result(gate, counts, probabilities(values[:, 1:], mean_shares))

    inputs = np.column_stack((np.ones(len(x)), x, actions))
    query_inputs = np.column_stack((np.ones(len(query)), query, query_actions))
    forecasts = {"no_change": no_change, "frequency": history, "text_retrieval": np.stack(estimates),
                 "local_ridge": ridge_prediction(inputs, query_inputs)}
    if plan_only:
        forecasts["plan_ridge"] = ridge_prediction(np.column_stack((np.ones(len(x)), actions)),
                                                   np.column_stack((np.ones(len(query)), query_actions)))
    ranks = {}
    for use_jepa in (False, True):
        method = "local_jepa" if use_jepa else "local_supervised"
        for seed in SEEDS:
            key = f"{method}_{seed}"
            forecasts[key], ranks[key] = learn(x, y, actions, (moving, size, shares), query, query_actions, seed,
                                               use_jepa=use_jepa, latent_width=latent_width)
        forecasts[method] = np.mean([forecasts[f"{method}_{seed}"] for seed in SEEDS], axis=0)
    return forecasts, structure, ranks
