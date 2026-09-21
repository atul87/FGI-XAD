"""
src/data/partitioning.py
─────────────────────────────────────────────────────────────────────────────
Federated client data partitioning for FGI-XAD.

Three strategies
----------------
IID (``iid_partition``)
    Uniform random assignment.  Each client receives an approximately equal
    share of the data with the same label distribution as the full training
    set.  Used as the simplest federation baseline.

Non-IID Dirichlet (``non_iid_dirichlet_partition``)
    Uses a Dirichlet distribution (concentration parameter α) to create
    heterogeneous label distributions across clients.  Smaller α → more
    heterogeneous.  Matches the standard FL research benchmark.

Attack-subset (``attack_subset_partition``)
    Each client sees a distinct subset of attack types plus a shared pool
    of benign traffic.  This simulates the real-world scenario where
    different network segments (power, water, industrial) are exposed to
    different attack profiles.

All partitioners
    - Return a list of ``ClientPartition`` objects.
    - Save partition metadata JSON so experiments are reproducible.
    - Never expose client data to other clients (index arrays only).

Usage
-----
    partitions = iid_partition(X_train, y_train, num_clients=5, seed=42)
    for i, part in enumerate(partitions):
        X_client = X_train[part.indices]
        y_client = y_train[part.indices]
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class ClientPartition:
    """Metadata for a single federated client's data partition.

    Attributes
    ----------
    client_id:
        Zero-based integer identifier.
    indices:
        Array of row indices into the full training set.
    strategy:
        Partitioning strategy name (``"iid"``, ``"dirichlet"``, ``"attack_subset"``).
    label_distribution:
        Mapping of label integer → count for this client's partition.
    n_samples:
        Number of training samples assigned to this client.
    """

    client_id: int
    indices: list[int]
    strategy: str
    label_distribution: dict[str, int] = field(default_factory=dict)
    n_samples: int = 0

    def __post_init__(self) -> None:
        self.n_samples = len(self.indices)


def _compute_label_dist(y: np.ndarray, indices: list[int]) -> dict[str, int]:
    """Return label → count for the given index subset."""
    labels = y[indices]
    unique, counts = np.unique(labels, return_counts=True)
    return {str(int(u)): int(c) for u, c in zip(unique, counts)}


def _save_partitions(
    partitions: list[ClientPartition],
    output_dir: str | Path,
    strategy: str,
) -> None:
    """Write partition metadata and index arrays to disk."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Metadata JSON (human-readable, no large arrays)
    meta = {
        "strategy": strategy,
        "num_clients": len(partitions),
        "clients": [
            {
                "client_id": p.client_id,
                "n_samples": p.n_samples,
                "label_distribution": p.label_distribution,
            }
            for p in partitions
        ],
    }
    with open(out / f"{strategy}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Save index arrays as .npy for fast reloading
    for part in partitions:
        np.save(out / f"{strategy}_client_{part.client_id}_indices.npy", np.array(part.indices))

    log.info(
        "Partitions saved",
        extra={"strategy": strategy, "dir": str(out), "num_clients": len(partitions)},
    )


# ── IID partitioning ───────────────────────────────────────────────────────────


def iid_partition(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int = 5,
    seed: int = 42,
    output_dir: str | Path | None = None,
) -> list[ClientPartition]:
    """Uniform IID partition of training data across federated clients.

    Parameters
    ----------
    X:
        Training feature array (used for shape; not split here — indices are).
    y:
        Training label array, shape ``(n_samples,)``.
    num_clients:
        Number of federated clients.
    seed:
        Random seed for reproducibility.
    output_dir:
        If provided, save partition metadata and index arrays here.

    Returns
    -------
    list[ClientPartition]
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    all_indices = rng.permutation(n).tolist()

    chunk_size = n // num_clients
    partitions: list[ClientPartition] = []

    for cid in range(num_clients):
        start = cid * chunk_size
        end = start + chunk_size if cid < num_clients - 1 else n
        client_indices = all_indices[start:end]
        part = ClientPartition(
            client_id=cid,
            indices=client_indices,
            strategy="iid",
            label_distribution=_compute_label_dist(y, client_indices),
        )
        partitions.append(part)

    log.info(
        "IID partitions created",
        extra={
            "num_clients": num_clients,
            "sizes": [p.n_samples for p in partitions],
        },
    )
    if output_dir:
        _save_partitions(partitions, output_dir, "iid")
    return partitions


# ── Non-IID Dirichlet partitioning ─────────────────────────────────────────────


def non_iid_dirichlet_partition(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int = 5,
    alpha: float = 0.5,
    seed: int = 42,
    output_dir: str | Path | None = None,
    min_samples_per_client: int = 10,
) -> list[ClientPartition]:
    """Dirichlet-based non-IID partition.

    Each class is distributed across clients according to a Dirichlet(α)
    draw.  Low α (e.g. 0.1) creates highly skewed distributions; α ≥ 10
    approaches IID.

    Parameters
    ----------
    X:
        Training feature array (shape only).
    y:
        Training labels.
    num_clients:
        Number of federated clients.
    alpha:
        Dirichlet concentration parameter.
    seed:
        Random seed.
    output_dir:
        If provided, save metadata and indices.
    min_samples_per_client:
        Each client is guaranteed at least this many samples (prevents
        degenerate empty clients).

    Returns
    -------
    list[ClientPartition]
    """
    rng = np.random.default_rng(seed)
    unique_classes = np.unique(y)
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    for cls in unique_classes:
        cls_indices = np.where(y == cls)[0].tolist()
        rng.shuffle(cls_indices)  # type: ignore[arg-type]

        # Sample proportions from Dirichlet
        proportions = rng.dirichlet(np.full(num_clients, alpha))
        # Convert to counts, ensuring at least one sample per client
        counts = (proportions * len(cls_indices)).astype(int)
        # Distribute remainder
        remainder = len(cls_indices) - counts.sum()
        for i in range(remainder):
            counts[i % num_clients] += 1

        pos = 0
        for cid in range(num_clients):
            n_assign = counts[cid]
            client_indices[cid].extend(cls_indices[pos: pos + n_assign])
            pos += n_assign

    # Guarantee minimum samples per client.
    # With very small α, rounding can produce clients with 0 samples.
    # Redistribute: steal one sample at a time from the largest client.
    for _ in range(len(y)):  # bounded loop
        empty_clients = [cid for cid, idx in enumerate(client_indices) if len(idx) < min_samples_per_client]
        if not empty_clients:
            break
        largest_cid = max(range(len(client_indices)), key=lambda c: len(client_indices[c]))
        if len(client_indices[largest_cid]) <= min_samples_per_client:
            log.warning("Not enough samples to guarantee minimum per client; some clients may be under-sampled.")
            break
        for empty_cid in empty_clients:
            if client_indices[largest_cid]:
                stolen = client_indices[largest_cid].pop()
                client_indices[empty_cid].append(stolen)
                log.debug(
                    "Redistributed sample to under-sampled client",
                    extra={"from": largest_cid, "to": empty_cid},
                )

    partitions: list[ClientPartition] = []
    for cid, indices in enumerate(client_indices):
        if len(indices) < min_samples_per_client:
            log.warning(
                "Client still has fewer than minimum samples after redistribution",
                extra={"client_id": cid, "n_samples": len(indices), "min": min_samples_per_client},
            )
        part = ClientPartition(
            client_id=cid,
            indices=indices,
            strategy="dirichlet",
            label_distribution=_compute_label_dist(y, indices),
        )
        partitions.append(part)

    log.info(
        "Dirichlet non-IID partitions created",
        extra={
            "num_clients": num_clients,
            "alpha": alpha,
            "sizes": [p.n_samples for p in partitions],
            "label_distributions": [p.label_distribution for p in partitions],
        },
    )
    if output_dir:
        _save_partitions(partitions, output_dir, "dirichlet")
    return partitions


# ── Attack-subset partitioning ─────────────────────────────────────────────────


def attack_subset_partition(
    X: np.ndarray,
    y: np.ndarray,
    y_multiclass: np.ndarray,
    attack_label_map: dict[int, str],
    num_clients: int = 5,
    seed: int = 42,
    output_dir: str | Path | None = None,
) -> list[ClientPartition]:
    """Assign each client a distinct subset of attack types.

    This simulates the real-world scenario where different infrastructure
    segments are exposed to different attack categories.  Benign traffic is
    distributed uniformly across all clients.

    Parameters
    ----------
    X:
        Training feature array.
    y:
        Binary labels (0 = benign, 1 = attack) for stratification.
    y_multiclass:
        Multiclass labels where each integer corresponds to a specific attack
        type (and 0 = benign).  Must be the same length as ``y``.
    attack_label_map:
        Dict mapping multiclass integer code → human-readable attack name.
        Example: ``{1: "DoS", 2: "PortScan", 3: "BruteForce"}``.
    num_clients:
        Number of federated clients.
    seed:
        Random seed.
    output_dir:
        If provided, save metadata and indices.

    Returns
    -------
    list[ClientPartition]
    """
    rng = np.random.default_rng(seed)

    # Separate benign and per-attack indices
    benign_indices = np.where(y_multiclass == 0)[0].tolist()
    attack_codes = sorted([c for c in np.unique(y_multiclass) if c != 0])

    if not attack_codes:
        log.warning("No attack samples found; falling back to IID partition.")
        return iid_partition(X, y, num_clients=num_clients, seed=seed, output_dir=output_dir)

    rng.shuffle(benign_indices)  # type: ignore[arg-type]

    # Assign attacks round-robin to clients
    client_attack_map: dict[int, list[int]] = {cid: [] for cid in range(num_clients)}
    for i, code in enumerate(attack_codes):
        client_attack_map[i % num_clients].append(code)

    # Distribute benign uniformly
    benign_per_client = len(benign_indices) // num_clients
    client_indices: list[list[int]] = []

    for cid in range(num_clients):
        # Benign slice
        benign_slice = benign_indices[cid * benign_per_client: (cid + 1) * benign_per_client]
        # All attack indices for this client's assigned attack codes
        attack_slice: list[int] = []
        for code in client_attack_map[cid]:
            attack_slice.extend(np.where(y_multiclass == code)[0].tolist())
        client_indices.append(benign_slice + attack_slice)

    partitions = []
    for cid, indices in enumerate(client_indices):
        assigned_names = [attack_label_map.get(c, str(c)) for c in client_attack_map[cid]]
        part = ClientPartition(
            client_id=cid,
            indices=indices,
            strategy="attack_subset",
            label_distribution=_compute_label_dist(y, indices),
        )
        log.debug(
            "Client attack assignment",
            extra={"client_id": cid, "attacks": assigned_names, "n_samples": len(indices)},
        )
        partitions.append(part)

    log.info(
        "Attack-subset partitions created",
        extra={
            "num_clients": num_clients,
            "sizes": [p.n_samples for p in partitions],
        },
    )
    if output_dir:
        _save_partitions(partitions, output_dir, "attack_subset")
    return partitions


def load_partition_indices(
    partition_dir: str | Path,
    strategy: str,
    client_id: int,
) -> np.ndarray:
    """Load a saved client index array from disk.

    Parameters
    ----------
    partition_dir:
        Directory containing the saved ``.npy`` files.
    strategy:
        One of ``"iid"``, ``"dirichlet"``, ``"attack_subset"``.
    client_id:
        Zero-based client index.

    Returns
    -------
    np.ndarray
        Integer array of training-set row indices for this client.
    """
    path = Path(partition_dir) / f"{strategy}_client_{client_id}_indices.npy"
    if not path.exists():
        raise FileNotFoundError(f"Partition file not found: {path}")
    return np.load(path)
