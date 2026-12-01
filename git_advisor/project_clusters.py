from collections import Counter
from math import ceil, cos, isqrt, log2, pi
from statistics import median
from time import perf_counter

import numpy as np


VERSION = "project-clusters-v1"
HIERARCHY = {"CONTAINS", "DOCUMENTS"}


def matrix(space: dict) -> np.ndarray:
    if not isinstance(space, dict) or space.get("schema") != "project-space-v1":
        raise ValueError("Choose a saved Project Graph space.")
    entities = space.get("entities", [])
    if not isinstance(entities, list) or len(entities) < 2 or not all(isinstance(entity, dict)
            and isinstance(entity.get("id"), str) for entity in entities):
        raise ValueError("A project space needs at least two distinct entities to group.")
    if len({entity["id"] for entity in entities}) != len(entities):
        raise ValueError("A project space needs at least two distinct entities to group.")
    values = np.asarray([entity.get("vector") for entity in entities], dtype=np.float32)
    if values.ndim != 2 or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError("Clustering needs finite, equal-length embedding vectors.")
    return values


def nearest(values: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return np.argmin(np.sum(centers * centers, axis=1) - 2 * (values @ centers.T), axis=1)


def statistics(values: np.ndarray, labels: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(labels, minlength=k)
    sums = np.zeros((k, values.shape[1]), dtype=np.float64)
    for cluster in np.flatnonzero(counts):
        sums[cluster] = values[labels == cluster].sum(axis=0, dtype=np.float64)
    return counts, sums


def emean_parameters(n: int, k: int, epochs: int) -> tuple[int, float]:
    # Equations 6–7 and the default batch law in Bessa et al., arXiv:2611.09501.
    batch = min(n, 2 ** max(0, round(log2(.035 * k ** .13 * n ** .88 * epochs ** .81))))
    step = min(float(np.nextafter(1., 0.)), .824 * k ** -.46 * batch ** .90 * n ** -.45 * epochs ** -.11)
    return batch, step


def revive(counts: np.ndarray, sums: np.ndarray, rng: np.random.Generator) -> None:
    dead = np.flatnonzero(counts < .1 * counts.mean())
    if not dead.size:
        return
    live = np.flatnonzero(counts >= .1 * counts.mean())
    # Appendix H uses alternating perturbations of magnitude BF16 epsilon.
    perturbation = np.where(np.arange(sums.shape[1]) % 2, -1. / 128, 1. / 128)
    for offset in range(0, len(dead), len(live)):
        slots = dead[offset:offset + len(live)]
        probability = counts[live] / counts[live].sum()
        donors = rng.choice(live, len(slots), replace=False, p=probability)
        halves = sums[donors] / 2
        counts[donors] *= .5
        counts[slots] = counts[donors]
        sums[slots] = halves * (1 + perturbation)
        sums[donors] = halves * (1 - perturbation)


def emeans(values: np.ndarray, initial: np.ndarray, rng: np.random.Generator, epochs: int = 5) -> np.ndarray:
    n, k = len(values), len(initial)
    batch, peak = emean_parameters(n, k, epochs)
    steps = epochs * ceil(n / batch)
    counts = np.full(k, 1e-10)
    sums = counts[:, None] * initial
    last = np.empty(n, dtype=int)
    update = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for offset in range(0, n, batch):
            rows = order[offset:offset + batch]
            sample = values[rows]
            centers = (sums / counts[:, None]).astype(values.dtype)
            labels = nearest(sample, centers)
            added_counts, added_sums = statistics(sample, labels, k)
            step = peak * (.1 + .45 * (1 + cos(pi * update / max(1, steps - 1))))
            counts = (1 - step) * counts + step * added_counts
            sums = (1 - step) * sums + step * added_sums
            if epoch == epochs - 1:
                last[rows] = labels
            update += 1
            if update % 5 == 0:
                revive(counts, sums, rng)
    centers = sums / counts[:, None]
    final_counts, final_sums = statistics(values, last, k)
    active = final_counts > 0
    centers[active] = final_sums[active] / final_counts[active, None]
    return centers.astype(values.dtype)


def lloyd(values: np.ndarray, initial: np.ndarray, epochs: int = 25) -> np.ndarray:
    centers = initial.copy()
    previous = None
    for _ in range(epochs):
        labels = nearest(values, centers)
        if previous is not None and np.array_equal(previous, labels):
            break
        counts, sums = statistics(values, labels, len(initial))
        occupied = counts > 0
        centers[occupied] = sums[occupied] / counts[occupied, None]
        if not occupied.all():
            error = np.sum((values - centers[labels]) ** 2, axis=1)
            farthest = np.argsort(-error, kind="stable")[:np.count_nonzero(~occupied)]
            centers[~occupied] = values[farthest]
        previous = labels
    return centers


def report_links(space: dict, groups: dict[str, int] | dict[str, str]) -> dict:
    counts = {"all": [0, 0], "module_dependencies": [0, 0], "document_references": [0, 0]}
    for link in space["links"]:
        if link["relation"] in HIERARCHY:
            continue
        left, right = link["source"], link["target"]
        kind = "document_references" if left.startswith("doc:") or right.startswith("doc:") else "module_dependencies"
        same = int(groups[left] == groups[right])
        for counter in (counts["all"], counts[kind]):
            counter[0] += same
            counter[1] += 1
    return {kind: {"inside": inside, "crossing": total - inside, "total": total}
            for kind, (inside, total) in counts.items()}


def describe(space: dict, values: np.ndarray, centers: np.ndarray, k: int, seed: int) -> dict:
    chosen = nearest(values, centers)
    entities = space["entities"]
    partitions = sorted((np.flatnonzero(chosen == centroid) for centroid in np.unique(chosen)),
                        key=lambda members: (-len(members), entities[int(members[0])]["id"]))
    vocabulary = Counter(word for entity in entities for word in set(entity["keywords"]))
    all_groups, assignment = [], {}
    for group_id, members in enumerate(partitions, 1):
        counts = Counter(entities[index]["kind"] for index in members)
        terms = Counter(word for index in members for word in set(entities[index]["keywords"]))
        ranked = sorted(terms, key=lambda word: (-(terms[word] * np.log1p(len(entities) / vocabulary[word])), word))
        center = centers[chosen[members[0]]]
        order = members[np.argsort(np.sum((values[members] - center) ** 2, axis=1), kind="stable")]
        for index in members:
            assignment[entities[index]["id"]] = group_id
        all_groups.append({"id": group_id, "label": " · ".join(ranked[:3]) or f"Group {group_id}",
                           "modules": counts["module"], "documents": counts["document"],
                           "representatives": [entities[index]["id"] for index in order[:3]]})
    return {"schema": VERSION, "algorithm": "e-means", "revision": space["revision"], "scope": space["scope"],
            "depth": space["depth"], "documents_cached": space["documents_cached"], "k": k, "seed": seed,
            "groups": all_groups, "assignment": assignment, "links": report_links(space, assignment)}


def cluster(space: dict, k: int | None = None, seed: int = 7) -> dict:
    values = matrix(space)
    if k is None:
        k = min(12, max(2, isqrt(len(values))))
    if not 2 <= k <= len(values):
        raise ValueError(f"Choose a cluster count between 2 and {len(values)}.")
    rng = np.random.default_rng(seed)
    initial = values[rng.choice(len(values), k, replace=False)]
    return describe(space, values, emeans(values, initial, rng), k, seed)


def benchmark(space: dict, cluster_counts: list[int]) -> dict:
    values = matrix(space)
    rng = np.random.default_rng(2026)
    training, holdout = [], []
    for kind in ("module", "document"):
        source = rng.permutation([offset for offset, node in enumerate(space["entities"]) if node["kind"] == kind])
        boundary = max(1, int(.8 * len(source)))
        training.extend(source[:boundary])
        holdout.extend(source[boundary:])
    if not holdout:
        raise ValueError("The benchmark needs a holdout. Use a larger project space.")
    seen, test = values[training], values[holdout]
    runs = []
    for k in cluster_counts:
        if not 2 <= k <= len(seen):
            raise ValueError(f"Benchmark cluster counts must be between 2 and {len(seen)}.")
        for seed in (3, 7, 19, 43, 71):
            rng = np.random.default_rng(seed)
            initial = seen[rng.choice(len(seen), k, replace=False)]
            for name, fit in (("e-means@5", lambda: emeans(seen, initial, rng)),
                              ("Lloyd@5", lambda: lloyd(seen, initial, 5)), ("Lloyd@25", lambda: lloyd(seen, initial, 25))):
                start = perf_counter()
                centers = fit()
                elapsed = perf_counter() - start
                chosen = nearest(test, centers)
                mse = float(np.mean(np.sum((test - centers[chosen]) ** 2, axis=1)))
                runs.append({"algorithm": name, "k": k, "seed": seed, "holdout_mse": mse, "fit_seconds": elapsed})
    rows = []
    for k in cluster_counts:
        for name in ("e-means@5", "Lloyd@5", "Lloyd@25"):
            sample = [run for run in runs if run["k"] == k and run["algorithm"] == name]
            rows.append({"k": k, "algorithm": name, "median_holdout_mse": median(run["holdout_mse"] for run in sample),
                         "median_fit_seconds": median(run["fit_seconds"] for run in sample)})
    folders = {node["id"]: node["path"].split("/", 1)[0] for node in space["entities"]}
    return {"training": len(seen), "holdout": len(test), "seeds": 5, "results": rows,
            "top_level_folders": len(set(folders.values())), "folder_links": report_links(space, folders)}
