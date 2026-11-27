"""Frozen-model, chronological offline test of a course co-enrollment CF model.

Uses separate validation/test windows. Model and popularity priors are fitted
on <=train cutoff; test learner history may include validation-period events,
never test-period events. Positive labels are *future first enrollments*, not
completions. Only train-observed items can enter this model's catalog; unknown
future items are counted and excluded rather than silently passed to the model.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from evaluation.pipeline import ndcg_at_k, precision_at_k, recall_at_k
from .model import ItemCF, fit_item_cf


@dataclass(frozen=True)
class Enrollment:
    learner_id: str
    course_id: str
    occurred_at: datetime


def parse_ts(raw: str) -> datetime:
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp: {raw!r}") from exc
    if not dt.tzinfo or dt.utcoffset() is None:
        raise ValueError(f"Timestamp requires an explicit UTC offset: {raw!r}")
    return dt.astimezone(timezone.utc)


def load_events(path: Path) -> list[Enrollment]:
    dedup = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"learner_id", "course_id", "occurred_at"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Expected CSV columns: learner_id, course_id, occurred_at")
        for rownum, row in enumerate(reader, 2):
            uid, cid = row["learner_id"].strip(), row["course_id"].strip()
            if not uid or not cid:
                raise ValueError(f"Row {rownum}: empty learner or course ID")
            ts = parse_ts(row["occurred_at"])
            key = (uid, cid)
            if key not in dedup or ts < dedup[key]:
                dedup[key] = ts
    return sorted((Enrollment(uid, cid, ts) for (uid, cid), ts in dedup.items()),
                  key=lambda e: (e.occurred_at, e.learner_id, e.course_id))


def cutoffs(events: list[Enrollment], train_frac: float = 0.65,
            valid_frac: float = 0.82) -> tuple[datetime, datetime]:
    if not 0 < train_frac < valid_frac < 1:
        raise ValueError("Need 0 < train_frac < valid_frac < 1")
    if len(events) < 10:
        raise ValueError("Too few events for chronological splitting")
    ordered = sorted(e.occurred_at for e in events)
    train_end = ordered[max(0, int(len(ordered) * train_frac) - 1)]
    valid_end = ordered[max(0, int(len(ordered) * valid_frac) - 1)]
    if not train_end < valid_end < ordered[-1]:
        raise ValueError("Insufficient distinct dates for chronological train/val/test windows")
    return train_end, valid_end


def baseline(popularity: dict[str, int], seen: set[str], k: int) -> list[str]:
    return [cid for cid, _ in sorted(popularity.items(), key=lambda x: (-x[1], x[0]))
            if cid not in seen][:k]


def _metrics(predictions: list, catalog_size: int, k: int) -> dict:
    """Macro-average Top-K metrics for people with known-item positives only.

    Cold-user buckets refer to missing *training-catalog* history; they do not
    evaluate new-course cold start. Unobserved courses are not negatives.
    """
    if not predictions:
        metrics = {
            "evaluable_users": 0, "precision_at_k": None, "recall_at_k": None,
            "ndcg_at_k": None, "catalog_coverage": None,
            "p50_latency_ms": None, "p95_latency_ms": None,
        }
    else:
        metrics = {
            name: round(mean(p[key] for p in predictions), 5)
            for name, key in (("precision_at_k", "precision"),
                              ("recall_at_k", "recall"),
                              ("ndcg_at_k", "ndcg"))
        }
        times = np.asarray([p["elapsed_ms"] for p in predictions])
        metrics.update({
            "evaluable_users": len(predictions),
            "catalog_coverage": round(
                len({cid for p in predictions for cid in p["ranked"]}) / catalog_size, 5
            ) if catalog_size else None,
            "p50_latency_ms": round(float(np.percentile(times, 50)), 3),
            "p95_latency_ms": round(float(np.percentile(times, 95)), 3),
        })
    for cold in (False, True):
        subset = [p for p in predictions if p["cold"] == cold]
        prefix = "cold" if cold else "warm"
        metrics[f"{prefix}_users"] = len(subset)
        for key in ("precision", "recall", "ndcg"):
            metrics[f"{prefix}_user_{key}_at_k"] = (
                round(mean(p[key] for p in subset), 5) if subset else None
            )
    return metrics


def evaluate_window(events: list[Enrollment], model: ItemCF, cutoff: datetime,
                    end: datetime, k: int) -> dict:
    all_history = defaultdict(set)
    current_pos = defaultdict(set)
    for event in events:
        if event.occurred_at <= cutoff:
            all_history[event.learner_id].add(event.course_id)
        elif event.occurred_at <= end:
            current_pos[event.learner_id].add(event.course_id)
    available = set(model.item_ids)
    pop = dict(zip(model.item_ids, model.popularity.tolist()))
    preds = {"popularity": [], "item_cf": []}
    cold_count = warm_count = 0
    # These excluded events are not silently interpreted as wrong predictions:
    # the train-frozen model simply has no vector for a new catalog item.
    excluded_unknown = excluded_seen = total_positives = known_positives = 0
    distinct_unknown_items: set[str] = set()
    users_with_unknown = users_only_unknown = 0
    for uid, future in current_pos.items():
        seen = all_history[uid]
        total_positives += len(future)
        excluded_seen += len(future & seen)
        novel = future - seen
        eligible = novel & available
        unseen_catalog = novel - available
        known_positives += len(eligible)
        excluded_unknown += len(unseen_catalog)
        distinct_unknown_items.update(unseen_catalog)
        users_with_unknown += bool(unseen_catalog)
        if not eligible:
            users_only_unknown += bool(unseen_catalog)
            continue
        cold = not bool(seen & available)
        cold_count += int(cold)
        warm_count += int(not cold)
        for method in preds:
            start = perf_counter()
            ranked = (baseline(pop, seen, k) if method == "popularity"
                      else model.recommend(seen, k))
            latency = (perf_counter() - start) * 1000
            preds[method].append({
                "ranked": ranked,
                "precision": precision_at_k(ranked, eligible, k),
                "recall": recall_at_k(ranked, eligible, k),
                "ndcg": ndcg_at_k(ranked, eligible, k),
                "elapsed_ms": latency,
                "cold": cold,
            })
    first_enrollments = known_positives + excluded_unknown
    return {
        "cutoff": cutoff.isoformat(), "end": end.isoformat(),
        "total_future_first_enrollments": total_positives,
        "excluded_unknown_catalog_positives": excluded_unknown,
        "excluded_already_seen_positives": excluded_seen,
        "evaluable_users": warm_count + cold_count,
        "warm_users": warm_count, "cold_users": cold_count,
        "candidate_catalog_size": len(available),
        "catalog_eligibility": {
            "positive_events_in_training_catalog": known_positives,
            "positive_events_new_to_training_catalog": excluded_unknown,
            "new_item_positive_fraction": round(excluded_unknown / first_enrollments, 5)
            if first_enrollments else None,
            "distinct_future_new_course_ids": len(distinct_unknown_items),
            "users_with_any_new_item_positive": users_with_unknown,
            "users_with_only_new_item_positives": users_only_unknown,
            "users_with_future_first_enrollments": len(current_pos),
            "users_evaluable_on_training_catalog": warm_count + cold_count,
            "new_item_recommendation_evaluated": False,
            "note": "NDCG/Recall headline metrics CONDITION on train-known course positives; "
                    "new-item positives (and users with only new-item positives) are excluded. "
                    "A content-based fallback cannot be measured without item metadata.",
        },
        "methods": {name: _metrics(rows, len(available), k) for name, rows in preds.items()},
    }


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def run_experiment(events: list[Enrollment], *, train_end: datetime | None = None,
                   valid_end: datetime | None = None, k: int = 5,
                   shrinkage: float = 10.0, max_neighbors: int = 100,
                   source: str = "synthetic_fixture") -> tuple[ItemCF, dict]:
    if k <= 0:
        raise ValueError("k must be positive")
    if not events:
        raise ValueError("No enrollment records supplied")
    events = sorted(events, key=lambda e: (e.occurred_at, e.learner_id, e.course_id))
    if (train_end is None) != (valid_end is None):
        raise ValueError("Specify both cutoff dates or neither")
    if train_end is None:
        train_end, valid_end = cutoffs(events)
    assert valid_end is not None
    if not train_end < valid_end < events[-1].occurred_at:
        raise ValueError("Cutoffs must satisfy train < validation < final event")
    train = [e for e in events if e.occurred_at <= train_end]
    if len(train) < 2 or len({e.course_id for e in train}) < 2:
        raise ValueError("Insufficient historical training evidence")
    model = fit_item_cf(events, train_end, shrinkage, max_neighbors)
    val = evaluate_window(events, model, train_end, valid_end, k)
    test = evaluate_window(events, model, valid_end, events[-1].occurred_at, k)
    source_labels = {
        "synthetic_fixture": "Synthetic fixture for code smoke test; NOT real outcomes",
        "operator_supplied_mooccubex": "Operator-declared MOOCCubeX enrollments; source not independently authenticated",
    }
    if source not in source_labels:
        raise ValueError("Unrecognized source provenance label")
    return model, {
        "schema_version": "1.1", "status": "offline_cf_research_only", "source": source,
        "source_description": source_labels[source], "is_real_learning_outcome": False,
        "signal": "first course enrollment, not course success, assessment, or exposure",
        "model": "item-item collaborative filtering: shrunken co-enrollment cosine (no supervised ranker)",
        "model_cutoff": train_end.isoformat(), "validation_cutoff": valid_end.isoformat(),
        "training_events": len(train), "training_users": len({e.learner_id for e in train}),
        "training_catalog_size": len(model.item_ids),
        "hyperparameters": {"k": k, "shrinkage": shrinkage, "max_neighbors": max_neighbors},
        "protocol": {
            "train_fit": "only events <= model cutoff",
            "validation_history": "only events <= model cutoff",
            "test_history": "only events <= validation cutoff; model still frozen at training cutoff",
            "known_item_catalog": "training-observed courses; novel future courses excluded and separately counted; headline metrics are conditional on known items",
            "eligible_relevance": "future first enrollments of a user in training-observed courses",
            "no_exposure_logs": "unobserved candidates are not certified negative feedback",
            "new_course_cold_start": "NOT measured: no new-course content metadata in enrollment-only dataset",
            "no_course_publication_times": "train-observed item is proxy for availability, not proof",
            "latency": "in-process ranking only; does not include API or persistence",
            "parameter_selection": "fixed values; test never used for model selection",
            "source_compatibility": "separate IDs from SkillTrellis synthetic 19-course catalog; NOT serving dashboard",
        },
        "windows": {"validation": val, "test": test},
    }
