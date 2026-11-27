"""Leakage-aware chronological offline replay for small, static catalog recommenders.

This pipeline uses the same RecommendationEngine as the demo API. It builds
learner states from profile baselines and events observable at each cutoff.
Only future *completions* that were already prerequisite-eligible at cutoff
count as evaluable positives. The shipped benchmark is explicitly synthetic.

NOTE: Course content and prerequisites are assumed to have existed unchanged
for the entire replay. Do not use this with a changing catalog without adding
course publication and catalog-version events.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from app.recommender import RecommendationEngine

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG = BACKEND_DIR / "data" / "catalog.json"
DEFAULT_PROFILES = BACKEND_DIR / "data" / "evaluation" / "profiles.synthetic.json"
DEFAULT_EVENTS = BACKEND_DIR / "data" / "evaluation" / "events.synthetic.csv"
DEFAULT_REPORT = BACKEND_DIR / "reports" / "evaluation_synthetic.json"
DEFAULT_TRAIN_END = "2026-01-31T23:59:59Z"
DEFAULT_VALID_END = "2026-02-28T23:59:59Z"
DEFAULT_TEST_END = "2026-03-31T23:59:59Z"
METHODS = ("popularity", "content_only", "content_plus_skill_gap")


@dataclass(frozen=True)
class Record:
    id: int
    learner_id: str
    occurred_at: datetime
    event_type: str
    course_id: str | None = None
    skill: str | None = None
    numeric_value: float | None = None
    text_value: str | None = None


def parse_datetime(value: str) -> datetime:
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Bad ISO-8601 datetime: {value!r}") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"Timezone is required to prevent ambiguous event order: {value!r}")
    return dt.astimezone(timezone.utc)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(profiles_path: Path, events_path: Path, catalog_path: Path):
    profiles_raw = json.loads(profiles_path.read_text(encoding="utf-8"))
    catalog_raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(profiles_raw, list) or not isinstance(catalog_raw, list) or not catalog_raw:
        raise ValueError("Profiles and catalog must be nonempty JSON lists")
    courses = [SimpleNamespace(**course) for course in catalog_raw]
    course_ids = {c.id for c in courses}
    if len(course_ids) != len(courses):
        raise ValueError("Duplicate catalog course IDs")
    all_skills = {s for c in courses for s in (*c.skills, *c.prerequisites)}
    profiles: dict[str, dict] = {}
    for p in profiles_raw:
        uid = p["learner_id"]
        if uid in profiles:
            raise ValueError(f"Duplicate learner profile: {uid}")
        created = parse_datetime(p["created_at"])
        initial = p["initial_skills"]
        if not p.get("goal") or not isinstance(initial, dict):
            raise ValueError(f"Missing goal or initial skills for {uid}")
        for s, v in initial.items():
            if s not in all_skills or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 100:
                raise ValueError(f"Invalid initial skill {s!r}={v!r} for {uid}")
        profiles[uid] = {**p, "created_at_parsed": created}

    events: list[Record] = []
    with events_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"learner_id", "occurred_at", "event_type", "course_id", "skill", "numeric_value", "text_value"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV missing required columns: {sorted(required - set(reader.fieldnames or []))}")
        for number, raw in enumerate(reader, start=2):
            uid = raw["learner_id"]
            if uid not in profiles:
                raise ValueError(f"Line {number}: unknown learner {uid}")
            ts = parse_datetime(raw["occurred_at"])
            if ts < profiles[uid]["created_at_parsed"]:
                raise ValueError(f"Line {number}: event predates learner creation")
            kind = raw["event_type"]
            if kind not in {"completed", "assessment", "feedback"}:
                raise ValueError(f"Line {number}: unsupported event type {kind}")
            course_id = raw["course_id"] or None
            skill = raw["skill"] or None
            value = None
            if kind in {"completed", "feedback"} and course_id not in course_ids:
                raise ValueError(f"Line {number}: unknown course {course_id}")
            if kind == "assessment":
                if skill not in all_skills or not raw["numeric_value"]:
                    raise ValueError(f"Line {number}: assessment needs catalog skill and score")
                value = float(raw["numeric_value"])
                if not math.isfinite(value) or not 0 <= value <= 100:
                    raise ValueError(f"Line {number}: score outside [0,100]")
            if kind == "feedback" and raw["text_value"] not in {"helpful", "not_interested"}:
                raise ValueError(f"Line {number}: invalid feedback value")
            events.append(Record(number, uid, ts, kind, course_id, skill, value,
                                 raw["text_value"] or None))
    events.sort(key=lambda e: (e.occurred_at, e.id))
    seen_completions = set()
    for e in events:
        if e.event_type == "completed":
            key = (e.learner_id, e.course_id)
            if key in seen_completions:
                raise ValueError(f"Repeated completion event for {key}")
            seen_completions.add(key)
    return profiles, courses, events


def state_at(profile: dict, events: list[Record], cutoff: datetime) -> tuple[SimpleNamespace, list[Record]]:
    """Replay only earlier events. Never use current mutable demo DB snapshots."""
    user_events = [e for e in events if e.learner_id == profile["learner_id"] and e.occurred_at <= cutoff]
    skills = dict(profile["initial_skills"])
    completed = []
    for e in user_events:
        if e.event_type == "assessment":
            skills[e.skill] = e.numeric_value
        elif e.event_type == "completed":
            completed.append(e.course_id)
    learner = SimpleNamespace(id=profile["learner_id"], goal=profile["goal"], skills=skills,
                              completed=completed, recent_topics=list(profile.get("recent_topics", [])))
    return learner, user_events


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, cid in enumerate(ranked[:k]) if cid in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def diversity(ranked: list[str], course_index: dict[str, int], similarity_matrix: np.ndarray) -> float | None:
    indices = [course_index[cid] for cid in ranked if cid in course_index]
    if len(indices) < 2:
        return None
    dissimilarity = [1 - float(similarity_matrix[a, b]) for i, a in enumerate(indices)
                     for b in indices[i + 1:]]
    return float(mean(dissimilarity))


def percentile(values: list[float], p: int) -> float | None:
    return round(float(np.percentile(values, p)), 3) if values else None


def content_only_rank(engine: RecommendationEngine, learner: SimpleNamespace,
                      history: list[Record]) -> list[str]:
    """Pure TF-IDF relevance after shared hard rules, without skill-gap scoring."""
    weak = [skill for skill, score in learner.skills.items() if score < 65]
    query = " ".join([learner.goal, *weak, *learner.recent_topics])
    similarities = cosine_similarity(engine.vectorizer.transform([query]), engine.vectors)[0]
    latest_feedback = {e.course_id: e.text_value for e in history if e.event_type == "feedback"}
    eligible = []
    for index, course in enumerate(engine.courses):
        if course.id in learner.completed or latest_feedback.get(course.id) == "not_interested":
            continue
        if RecommendationEngine.missing_prerequisites(course, learner.skills):
            continue
        eligible.append((float(similarities[index]), course.id))
    eligible.sort(key=lambda p: (-p[0], p[1]))
    return [cid for _score, cid in eligible]


def evaluate_window(profiles: dict, courses: list, events: list[Record], engine: RecommendationEngine,
                    start: datetime, stop: datetime, k: int) -> dict:
    """Evaluate next-window first completions against strictly historical features."""
    course_lookup = {c.id: c for c in courses}
    course_index = {c.id: i for i, c in enumerate(courses)}
    sim_matrix = cosine_similarity(engine.vectors)
    active_profiles = [p for p in profiles.values() if p["created_at_parsed"] <= start]
    user_states = {p["learner_id"]: state_at(p, events, start) for p in active_profiles}
    # Popularity observes completions only through the cutoff. No future labels.
    train_learners = [s[0] for s in user_states.values()]

    samples = []
    ignored_ineligible = 0
    ignored_completed = 0
    users_without_eligible_labels = 0
    for p in active_profiles:
        uid = p["learner_id"]
        learner, history = user_states[uid]
        future = {e.course_id for e in events if e.learner_id == uid and e.event_type == "completed"
                  and start < e.occurred_at <= stop}
        eligible_labels = set()
        for cid in future:
            if cid in learner.completed:
                ignored_completed += 1
            elif RecommendationEngine.missing_prerequisites(course_lookup[cid], learner.skills):
                ignored_ineligible += 1
            else:
                eligible_labels.add(cid)
        if not eligible_labels:
            users_without_eligible_labels += 1
            continue
        eligible_catalog = {c.id for c in courses if c.id not in learner.completed
                            and not RecommendationEngine.missing_prerequisites(c, learner.skills)}
        samples.append((learner, history, eligible_labels, eligible_catalog))

    results = {}
    for method in METHODS:
        metrics: dict[str, list[float]] = {x: [] for x in ("precision", "recall", "ndcg", "candidate_recall")}
        times = []
        diversities = []
        exposed = set()
        available = set()
        cold_metrics: dict[str, list[float]] = {"recall": [], "ndcg": []}
        for learner, history, positives, eligible in samples:
            available |= eligible
            t0 = perf_counter()
            if method == "popularity":
                full = engine.popularity_baseline(learner, train_learners, k=len(courses))
                candidate_ids = [row["course_id"] for row in full]
            elif method == "content_only":
                candidate_ids = content_only_rank(engine, learner, history)
            else:
                full = engine.recommend(learner, history, k=len(courses))["recommendations"]
                candidate_ids = [row["course_id"] for row in full]
            elapsed_ms = (perf_counter() - t0) * 1000
            ranked = candidate_ids[:k]
            times.append(elapsed_ms)
            exposed.update(ranked)
            for metric, fn in (("precision", precision_at_k), ("recall", recall_at_k), ("ndcg", ndcg_at_k)):
                metrics[metric].append(fn(ranked, positives, k))
            metrics["candidate_recall"].append(len(set(candidate_ids) & positives) / len(positives))
            d = diversity(ranked, course_index, sim_matrix)
            if d is not None:
                diversities.append(d)
            if not learner.completed:
                cold_metrics["recall"].append(recall_at_k(ranked, positives, k))
                cold_metrics["ndcg"].append(ndcg_at_k(ranked, positives, k))

        results[method] = {
            "precision_at_k": round(mean(metrics["precision"]), 5) if samples else None,
            "recall_at_k": round(mean(metrics["recall"]), 5) if samples else None,
            "ndcg_at_k": round(mean(metrics["ndcg"]), 5) if samples else None,
            "candidate_recall": round(mean(metrics["candidate_recall"]), 5) if samples else None,
            "catalog_coverage": round(len(exposed & available) / len(available), 5) if available else None,
            "intra_list_diversity": round(mean(diversities), 5) if diversities else None,
            "p50_latency_ms": percentile(times, 50),
            "p95_latency_ms": percentile(times, 95),
            "cold_start": {"users": len(cold_metrics["recall"]),
                           "recall_at_k": round(mean(cold_metrics["recall"]), 5) if cold_metrics["recall"] else None,
                           "ndcg_at_k": round(mean(cold_metrics["ndcg"]), 5) if cold_metrics["ndcg"] else None},
        }

    return {"window_start_exclusive": start.isoformat(), "window_end_inclusive": stop.isoformat(),
            "evaluated_learners": len(samples), "available_learners": len(active_profiles),
            "excluded_future_positives_not_eligible_at_cutoff": ignored_ineligible,
            "excluded_future_positives_previously_completed": ignored_completed,
            "users_without_eligible_future_completions": users_without_eligible_labels,
            "methods": results}


def build_report(profiles_path: Path = DEFAULT_PROFILES, events_path: Path = DEFAULT_EVENTS,
                 catalog_path: Path = DEFAULT_CATALOG,
                 train_end: str = DEFAULT_TRAIN_END, valid_end: str = DEFAULT_VALID_END,
                 test_end: str = DEFAULT_TEST_END, k: int = 5) -> dict:
    paths = [Path(p).resolve() for p in (profiles_path, events_path, catalog_path)]
    if k < 1 or k > 20:
        raise ValueError("k must be 1-20")
    train, valid, test = [parse_datetime(d) for d in (train_end, valid_end, test_end)]
    if not train < valid < test:
        raise ValueError("Require train_end < validation_end < test_end")
    profiles, courses, events = load_inputs(*paths)
    engine = RecommendationEngine(courses)
    is_fixture = paths[0] == DEFAULT_PROFILES.resolve() and paths[1] == DEFAULT_EVENTS.resolve()
    report = {
        "schema_version": "1.0",
        "status": "synthetic_fixture_evaluated" if is_fixture else "unverified_external_dataset_evaluated",
        "data_origin": "synthetic_evaluation_fixture" if is_fixture else "unverified_external_dataset",
        "is_real_platform_outcome": False,
        "headline_warning": "Synthetic fixture metrics test the evaluation pipeline; they do not establish real recommendation quality or learning improvements."
            if is_fixture else "Externally supplied input has not been verified for consent, licensing, representativeness, or authentic outcome labels.",
        "model_description": "Popularity snapshot, pure TF-IDF content-only with hard eligibility rules, and live TF-IDF + fixed skill-gap policy; no learned ranker.",
        "k": k,
        "input_counts": {"profiles": len(profiles), "events": len(events), "courses": len(courses)},
        "input_hashes_sha256": {"profiles": sha256(paths[0]), "events": sha256(paths[1]), "catalog": sha256(paths[2])},
        "protocol": {
            "split": "global chronology, two next-window holdouts (validation, test)",
            "signals": "future first completions only; no impression/non-click negatives inferred",
            "features": "goals and initial skills known at profile creation; assessment/completion/feedback replayed only through window start",
            "eligible_labels": "future completions whose prerequisites were met at window start",
            "latency": "local in-process rank computation only; excludes HTTP, DB and cold startup",
            "catalog_assumption": "all courses and prerequisite definitions frozen for the entire benchmark; no item publication timestamps",
            "tuning": "none; fixed v1 model weights; test window not used for tuning",
            "candidate_definition": "all courses surviving each method's candidate eligibility and relevance filtering before top-K",
        },
        "windows": {
            "validation": evaluate_window(profiles, courses, events, engine, train, valid, k),
            "test": evaluate_window(profiles, courses, events, engine, valid, test, k),
        },
    }
    return report


def write_report(report: dict, output: Path = DEFAULT_REPORT) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output


def read_report(path: Path = DEFAULT_REPORT) -> dict | None:
    """No hidden recompute on API requests; stale hash check prevents false freshness."""
    path = Path(path)
    if not path.exists():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    for name, expected in report.get("input_hashes_sha256", {}).items():
        source = {"catalog": DEFAULT_CATALOG, "profiles": DEFAULT_PROFILES,
                  "events": DEFAULT_EVENTS}.get(name)
        if source is not None and source.exists() and sha256(source) != expected:
            # An externally supplied report might reference different files; only check
            # hashes against our fixed fixture report.
            if report.get("data_origin") == "synthetic_evaluation_fixture":
                return None
    return report
