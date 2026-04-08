"""
molecule_db.py — chemistry-informed synthetic molecule benchmark.

This module builds a deterministic 500-molecule synthetic library with
realistic descriptor relationships inspired by medicinal chemistry heuristics
(Lipinski/Veber-style priors), while remaining lightweight and fully local.
"""

import numpy as np
import pandas as pd
import hashlib
from sklearn.neighbors import NearestNeighbors
from typing import Dict, List

_DB = None
_NEIGHBORS = None
_OPTIMAL = None

def get_db():
    global _DB, _NEIGHBORS, _OPTIMAL
    if _DB is None:
        _DB, _NEIGHBORS, _OPTIMAL = _build()
    return _DB, _NEIGHBORS, _OPTIMAL

def _build(n=500, seed=42):
    from server.tasks import TASKS
    rng = np.random.default_rng(seed)

    # Descriptor priors (controlled synthetic, chemistry-informed ranges)
    mw = rng.normal(380, 60, n).clip(200, 600)
    logp = rng.normal(2.8, 1.2, n).clip(-1, 6)
    hbd = rng.integers(0, 6, n).astype(float)
    hba = rng.integers(0, 11, n).astype(float)
    sa = rng.normal(3.5, 1.0, n).clip(1, 10)

    # Target-specific SAR-shaped binding landscapes.
    kinase = (
        np.exp(-((mw - 400) ** 2) / (2 * 40 ** 2))
        * np.exp(-((logp - 3.0) ** 2) / (2 * 1.3 ** 2))
        * np.exp(-0.2 * hbd)
        * (1 - (sa - 1) / 9 * 0.2)
    )
    kinase = np.clip(kinase + rng.normal(0, 0.04, n), 0, 1)

    protease = (
        np.exp(-((mw - 450) ** 2) / (2 * 70 ** 2))
        * np.exp(-((logp - 2.0) ** 2) / (2 * 1.2 ** 2))
        * np.exp(-((hba - 6) ** 2) / (2 * 4.0))
        * (1 - (sa - 1) / 9 * 0.25)
    )
    protease = np.clip(protease + rng.normal(0, 0.05, n), 0, 1)

    gpcr = (
        np.exp(-((mw - 340) ** 2) / (2 * 45 ** 2))
        * np.exp(-((logp - 3.5) ** 2) / (2 * 0.6 ** 2))
        * np.exp(-0.7 * hbd)
    )
    gpcr = np.clip(gpcr + rng.normal(0, 0.06, n), 0, 1)

    # ADMET-style trends with correlated descriptor effects.
    tox = np.clip(
        0.08
        + 0.05 * np.clip(logp - 3, 0, 3)
        + 0.0002 * np.clip(mw - 400, 0, 200)
        + rng.normal(0, 0.04, n),
        0,
        1,
    )

    sol = np.clip(
        0.92
        - 0.12 * np.clip(logp, 0, 5)
        - 0.0003 * np.clip(mw - 300, 0, 300)
        + rng.normal(0, 0.06, n),
        0,
        1,
    )

    ids = [f"mol_{i:03d}" for i in range(n)]
    df = pd.DataFrame({
        "molecule_id": ids,
        "binding_kinase": kinase.round(3),
        "binding_protease": protease.round(3),
        "binding_gpcr": gpcr.round(3),
        "toxicity": tox.round(3),
        "solubility": sol.round(3),
        "molecular_weight": mw.round(1),
        "logp": logp.round(2),
        "hbd": hbd.astype(int),
        "hba": hba.astype(int),
        "sa_score": sa.round(2),
    }).set_index("molecule_id")

    # Precompute nearest neighbors (6 results, drop self = 5 neighbors)
    feature_cols = [
        "binding_kinase",
        "binding_protease",
        "binding_gpcr",
        "toxicity",
        "solubility",
    ]
    X = df[feature_cols].values
    nbrs = NearestNeighbors(n_neighbors=6, metric="euclidean").fit(X)
    _, indices = nbrs.kneighbors(X)
    mol_ids = df.index.tolist()
    neighbor_map = {
        mol_ids[i]: [mol_ids[j] for j in indices[i][1:6]]
        for i in range(len(mol_ids))
    }

    # Precompute optimal molecule per task — CRITICAL for normalized scoring
    optimal = {}
    for task_key, task in TASKS.items():
        scores = df.apply(
            lambda r: task["score_fn"](
                r[task["target_col"]], r["toxicity"], r["solubility"]
            ), axis=1
        )
        best_mol = scores.idxmax()
        optimal[task_key] = {
            "molecule_id": best_mol,
            "score": float(scores.max()),
        }

    return df, neighbor_map, optimal

def get_scores(molecule_id: str, target_col: str) -> Dict[str, float]:
    db, _, _ = get_db()
    if molecule_id not in db.index:
        return {"binding": 0.0, "toxicity": 1.0, "solubility": 0.0}
    row = db.loc[molecule_id]
    return {
        "binding": float(row[target_col]),
        "toxicity": float(row["toxicity"]),
        "solubility": float(row["solubility"]),
    }


def get_descriptors(molecule_id: str) -> Dict[str, float]:
    db, _, _ = get_db()
    if molecule_id not in db.index:
        return {}
    row = db.loc[molecule_id]
    return {
        "molecular_weight": float(row["molecular_weight"]),
        "logp": float(row["logp"]),
        "hbd": float(row["hbd"]),
        "hba": float(row["hba"]),
        "sa_score": float(row["sa_score"]),
    }

def get_neighbors(molecule_id: str) -> List[str]:
    _, neighbor_map, _ = get_db()
    return neighbor_map.get(molecule_id, [])

def get_optimal(task_key: str) -> Dict:
    _, _, optimal = get_db()
    return optimal.get(task_key, {"molecule_id": "mol_000", "score": 1.0})

def random_mol(seed: int | None = None, namespace: str = "") -> str:
    db, _, _ = get_db()
    if seed is None:
        return db.sample(1).index[0]

    # Deterministic pick for reproducible baselines across processes.
    key = f"{namespace}:{seed}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    idx = int.from_bytes(digest, byteorder="big") % len(db)
    return db.index[idx]

def mol_exists(molecule_id: str) -> bool:
    db, _, _ = get_db()
    return molecule_id in db.index
