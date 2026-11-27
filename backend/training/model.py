"""Item-item co-enrollment collaborative filtering, fitted only on past events.

This is real collaborative filtering (learned interaction statistics), not a
supervised ranker. Its optimization target is co-enrollment similarity, not
course usefulness or skill improvement.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from scipy.sparse import csr_matrix


@dataclass
class ItemCF:
    item_ids: list[str]
    popularity: np.ndarray
    similarity: csr_matrix
    train_cutoff: str
    shrinkage: float

    def recommend(self, seen: set[str], k: int = 5) -> list[str]:
        if k < 1:
            raise ValueError("k must be positive")
        lookup = {cid: index for index, cid in enumerate(self.item_ids)}
        seen_indices = [lookup[cid] for cid in seen if cid in lookup]
        scores = np.zeros(len(self.item_ids), dtype=np.float64)
        if seen_indices:
            scores = np.asarray(self.similarity[seen_indices].sum(axis=0)).ravel()
        # If no warm-item neighbor evidence exists, fall back to popularity.
        order = sorted((i for i, cid in enumerate(self.item_ids) if cid not in seen),
                       key=lambda i: (-float(scores[i]), -int(self.popularity[i]), self.item_ids[i]))
        return [self.item_ids[i] for i in order[:k]]


def fit_item_cf(events: list, train_cutoff: datetime, shrinkage: float = 10.0,
                max_neighbors: int = 100) -> ItemCF:
    if shrinkage < 0 or max_neighbors < 1:
        raise ValueError("shrinkage must be >=0 and max_neighbors must be >=1")
    train = [e for e in events if e.occurred_at <= train_cutoff]
    if not train:
        raise ValueError("No training events before cutoff")
    users = sorted({e.learner_id for e in train})
    items = sorted({e.course_id for e in train})
    uindex = {uid: i for i, uid in enumerate(users)}
    iindex = {cid: i for i, cid in enumerate(items)}
    pairs = sorted({(uindex[e.learner_id], iindex[e.course_id]) for e in train})
    data = np.ones(len(pairs), dtype=np.float32)
    matrix = csr_matrix((data, ([u for u, _ in pairs], [i for _, i in pairs])),
                        shape=(len(users), len(items)), dtype=np.float32)
    freq = np.asarray(matrix.sum(axis=0)).ravel().astype(np.int64)
    co = (matrix.T @ matrix).tocsr()
    co.setdiag(0)
    co.eliminate_zeros()
    # Shrunk cosine; a 1-off co-enrollment gets less weight than repeat evidence.
    data_out = []
    indices_out = []
    indptr_out = [0]
    for i in range(co.shape[0]):
        start, end = co.indptr[i], co.indptr[i + 1]
        idx = co.indices[start:end]
        raw = co.data[start:end].astype(np.float64)
        values = raw / (np.sqrt(freq[i] * freq[idx]) + shrinkage)
        if len(idx) > max_neighbors:
            keep = np.argsort(-values, kind="stable")[:max_neighbors]
            idx, values = idx[keep], values[keep]
        # CSR construction requires sorted column indices for predictable results.
        ordered = np.argsort(idx)
        indices_out.extend(idx[ordered].tolist())
        data_out.extend(values[ordered].tolist())
        indptr_out.append(len(indices_out))
    similarity = csr_matrix((np.asarray(data_out, dtype=np.float32),
                             np.asarray(indices_out, dtype=np.int32),
                             np.asarray(indptr_out, dtype=np.int32)),
                            shape=(len(items), len(items)))
    return ItemCF(item_ids=items, popularity=freq, similarity=similarity,
                  train_cutoff=train_cutoff.isoformat(), shrinkage=shrinkage)
