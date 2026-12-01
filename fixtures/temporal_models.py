"""Offline models for the ordered-history experiment."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from git_advisor.jepa import fit


HORIZONS = (1, 5, 20)
LOOKBACK = 4
SEEDS = (11, 29, 47)
EPOCHS = 60
LATENT = 16
WIDTH = 64
EMA = .99


def motif_space(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


@dataclass(frozen=True)
class Coordinates:
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, training: np.ndarray) -> "Coordinates":
        values = motif_space(training)
        return cls(values.mean(axis=0), np.maximum(1., values.std(axis=0)))

    def encode(self, values: np.ndarray) -> np.ndarray:
        return (motif_space(values) - self.center) / self.scale


@dataclass(frozen=True)
class Whitening:
    center: np.ndarray
    basis: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Whitening":
        center = values.mean(axis=0)
        _, singular, basis = np.linalg.svd(values - center, full_matrices=False)
        spread = singular[:32] / np.sqrt(len(values))
        return cls(center, basis[:32].T, np.maximum(spread, max(.01 * spread[0], 1.e-8)))

    def encode(self, values: np.ndarray) -> np.ndarray:
        return (values - self.center) @ self.basis / self.scale


def permutations(cases: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random((cases, LOOKBACK)).argsort(axis=1)


def ridge_inputs(context: np.ndarray, actions: np.ndarray, mode: str, order: np.ndarray) -> np.ndarray:
    parent = context[:, -1]
    velocity = np.diff(context, axis=1)
    if mode == "shuffled":
        velocity = np.take_along_axis(velocity, order[:, :, None], axis=1)
    elif mode == "parent":
        velocity = np.zeros_like(velocity)
    # Scaling the history block distributes its weight across the lags.
    return np.column_stack((np.ones(len(parent)), parent, actions, velocity.reshape(len(parent), -1) / np.sqrt(LOOKBACK)))


def baselines(train: np.ndarray, future: np.ndarray, train_actions: np.ndarray,
              context: np.ndarray, actions: np.ndarray) -> dict[str, np.ndarray]:
    velocity = np.diff(context, axis=1)
    horizon = np.asarray(HORIZONS)[None, :, None]
    output = {"persistence": np.zeros((len(context), len(HORIZONS), context.shape[-1])),
              "last_velocity": horizon * velocity[:, -1:, :], "mean_velocity": horizon * velocity.mean(axis=1, keepdims=True)}
    target = future - train[:, -1:, :]
    for mode in ("parent", "ordered", "shuffled"):
        source = ridge_inputs(train, train_actions, mode, permutations(len(train), 421))
        query = ridge_inputs(context, actions, mode, permutations(len(context), 722))
        output["ridge_" + mode] = (query @ fit(source, target.reshape(len(source), -1), 1.)).reshape(output["persistence"].shape)
    return output


class TemporalJEPA(nn.Module):
    def __init__(self, dimension: int, actions: int):
        super().__init__()
        self.online = nn.Sequential(nn.Linear(dimension, WIDTH), nn.GELU(), nn.Linear(WIDTH, LATENT))
        self.target = deepcopy(self.online).requires_grad_(False)
        self.predictor = nn.Sequential(nn.Linear(LATENT * (1 + LOOKBACK) + actions, WIDTH),
                                       nn.GELU(), nn.Linear(WIDTH, LATENT * len(HORIZONS)))

    def predict(self, context, actions, mode: str, order, *, residual_target: bool = False):
        states = self.online(context)
        parent = states[:, -1]
        velocity = states.diff(dim=1)
        if mode == "shuffled":
            velocity = torch.gather(velocity, 1, order[:, :, None].expand(-1, -1, LATENT))
        elif mode == "parent":
            velocity = torch.zeros_like(velocity)
        inputs = torch.cat((parent, actions, velocity.flatten(1) / np.sqrt(LOOKBACK)), dim=-1)
        increment = self.predictor(inputs).reshape(len(parent), len(HORIZONS), LATENT)
        return increment if residual_target else parent[:, None, :] + increment

    def target_displacement(self, parent, future):
        # Use one target-encoder pass for both endpoints of the displacement.
        encoded = self.target(torch.cat((parent[:, None, :], future), dim=1))
        return encoded[:, 1:, :] - encoded[:, :1, :]


def tensor(values: np.ndarray):
    return torch.from_numpy(np.asarray(values, dtype=np.float32))


def effective_rank(embedding: np.ndarray) -> float:
    values = np.asarray(embedding, dtype=float)
    singular = np.linalg.svd(values - values.mean(axis=0), compute_uv=False)
    if not len(singular) or singular[0] == 0:
        return 0.
    power = (singular / singular[0]) ** 2
    positive = power[power > 0]
    probabilities = positive / positive.sum()
    return float(np.exp(-np.sum(probabilities * np.log(probabilities))))


@dataclass
class FittedJEPA:
    network: TemporalJEPA
    decoder: np.ndarray
    mode: str
    seed: int
    rank: float
    whitening: Whitening | None
    residual_target: bool

    @torch.no_grad()
    def forecast(self, context: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = tensor(self.whitening.encode(context) if self.whitening is not None else context)
        parent = self.network.target(x[:, -1]).numpy()[:, None, :]
        order = torch.from_numpy(permutations(len(x), self.seed + 2000))
        estimate = self.network.predict(x, tensor(actions), self.mode, order, residual_target=self.residual_target).numpy()
        latent = parent + estimate if self.residual_target else estimate
        increment = estimate if self.residual_target else latent - parent
        return increment @ self.decoder, latent, parent

    @torch.no_grad()
    def targets(self, future: np.ndarray) -> np.ndarray:
        encoded = self.whitening.encode(future) if self.whitening is not None else future
        return self.network.target(tensor(encoded)).numpy()


def train_jepa(train: np.ndarray, future: np.ndarray, actions: np.ndarray, mode: str, seed: int,
               whitening: Whitening | None = None, *, residual_target: bool = False) -> FittedJEPA:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1000)
    before = whitening.encode(train) if whitening is not None else train
    after = whitening.encode(future) if whitening is not None else future
    floor, variance_weight, correlation_weight = (1., 5., 6.) if whitening is not None else (.5, 2., 1.)
    network = TemporalJEPA(before.shape[-1], actions.shape[-1])
    optimizer = torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.001)
    x, y, a = tensor(before), tensor(after), tensor(actions)
    order = torch.from_numpy(permutations(len(x), seed + 3000))
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(x), generator=rng).split(64):
            context = x[batch]
            # Preserve matching visible coordinates at every time in a window.
            keep = torch.rand((len(batch), 1, x.shape[-1]), generator=rng) >= .20
            predicted = network.predict(context * keep, a[batch], mode, order[batch], residual_target=residual_target)
            with torch.no_grad():
                observed = (network.target_displacement(context[:, -1], y[batch]) if residual_target
                            else network.target(y[batch]))
            online = network.online(context[:, -1])
            centered = online - online.mean(dim=0)
            covariance = centered.T @ centered / max(1, len(batch) - 1)
            spread = (covariance.diag() + 1.e-4).sqrt()
            correlation = covariance / (spread[:, None] * spread[None, :])
            off_diagonal = correlation - correlation.diag().diag()
            regularization = variance_weight * F.relu(floor - spread).mean() + correlation_weight * off_diagonal.square().mean()
            loss = F.mse_loss(predicted, observed) + regularization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for teacher, student in zip(network.target.parameters(), network.online.parameters(), strict=True):
                    teacher.lerp_(student, 1 - EMA)

    network.eval()
    with torch.no_grad():
        parent = network.target(x[:, -1]).numpy()
        latent_delta = (network.target_displacement(x[:, -1], y).numpy() if residual_target
                        else network.target(y).numpy() - parent[:, None, :])
    # Fit a common-space decoder to observed training deltas only. It has no intercept,
    # so a zero latent displacement decodes to persistence in motif space.
    decoder = fit(latent_delta.reshape(-1, LATENT), (future - train[:, -1:, :]).reshape(-1, train.shape[-1]), 1.)
    return FittedJEPA(network, decoder, mode, seed, effective_rank(parent), whitening, residual_target)
