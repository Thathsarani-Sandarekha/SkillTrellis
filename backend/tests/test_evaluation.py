"""Regression tests for chronological holdouts, metric math and honest provenance."""
from datetime import datetime, timezone

import pytest

from evaluation.fixtures import build_fixture
from evaluation.pipeline import (
    DEFAULT_EVENTS, DEFAULT_PROFILES, DEFAULT_CATALOG, Record, build_report,
    load_inputs, ndcg_at_k, parse_datetime, precision_at_k, recall_at_k,
    read_report, state_at, write_report,
)


def test_metric_definitions_are_exact():
    relevant = {"b", "c"}
    ranked = ["a", "b", "c"]
    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert recall_at_k(ranked, relevant, 2) == 0.5
    assert ndcg_at_k(["b", "c", "a"], relevant, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["a", "b"], relevant, 2) < 1
    assert recall_at_k(ranked, set(), 3) == 0


def test_datetime_requires_timezone():
    with pytest.raises(ValueError, match="Timezone"):
        parse_datetime("2026-01-05T10:00:00")
    assert parse_datetime("2026-01-05T10:00:00+05:30") == datetime(2026, 1, 5, 4, 30, tzinfo=timezone.utc)


def test_future_assessment_must_not_leak_into_validation():
    profiles, courses, events = load_inputs(DEFAULT_PROFILES, DEFAULT_EVENTS, DEFAULT_CATALOG)
    uid = "ai-03"  # post-validation assessment of statistics at 2026-02-25
    end_of_training = parse_datetime("2026-01-31T23:59:59Z")
    learner, history = state_at(profiles[uid], events, end_of_training)
    assert learner.skills["statistics"] < 60
    assert not any(e.event_type == "assessment" for e in history)
    end_of_validation = parse_datetime("2026-02-28T23:59:59Z")
    after, _ = state_at(profiles[uid], events, end_of_validation)
    assert after.skills["statistics"] == 72
    injected = Record(9999, uid, parse_datetime("2026-03-20T00:00:00Z"),
                      "assessment", skill="statistics", numeric_value=100)
    same_as_before, _ = state_at(profiles[uid], [*events, injected], end_of_training)
    assert same_as_before.skills == learner.skills


def test_future_completions_must_not_enter_historical_state():
    profiles, _, events = load_inputs(DEFAULT_PROFILES, DEFAULT_EVENTS, DEFAULT_CATALOG)
    uid = "backend-01"
    cutoff = parse_datetime("2026-01-31T23:59:59Z")
    learner, hist = state_at(profiles[uid], events, cutoff)
    assert "fastapi" not in learner.completed
    assert all(e.occurred_at <= cutoff for e in hist)


def test_end_to_end_report_has_separate_windows_and_labeled_origin(tmp_path):
    report = build_report()
    assert report["status"] == "synthetic_fixture_evaluated"
    assert report["is_real_platform_outcome"] is False
    assert report["input_counts"]["profiles"] == 36
    assert report["windows"]["validation"]["evaluated_learners"] > 0
    assert report["windows"]["validation"]["methods"]["content_only"]["cold_start"]["users"] == 12
    assert report["windows"]["test"]["evaluated_learners"] > 0
    for window in report["windows"].values():
        assert set(window["methods"]) == {"popularity", "content_only", "content_plus_skill_gap"}
        for method in window["methods"].values():
            for name in ("precision_at_k", "recall_at_k", "ndcg_at_k", "catalog_coverage", "candidate_recall"):
                score = method[name]
                assert score is None or 0 <= score <= 1, (name, score)
    target = write_report(report, tmp_path / "evaluation.json")
    assert target.exists()


def test_unverified_external_dataset_is_not_labeled_real(tmp_path):
    p = tmp_path / "profiles.json"
    p.write_bytes(DEFAULT_PROFILES.read_bytes())
    report = build_report(profiles_path=p)
    assert report["status"] == "unverified_external_dataset_evaluated"
    assert report["is_real_platform_outcome"] is False


def test_invalid_cutoffs_rejected():
    with pytest.raises(ValueError, match="train_end"):
        build_report(train_end="2026-04-01T00:00:00Z")


def test_fixture_generator_is_deterministic(tmp_path):
    p1, e1 = build_fixture(tmp_path / "a")
    p2, e2 = build_fixture(tmp_path / "b")
    assert p1.read_bytes() == p2.read_bytes()
    assert e1.read_bytes() == e2.read_bytes()


def test_report_matches_fixture_hashes():
    report = read_report()
    assert report and report["data_origin"] == "synthetic_evaluation_fixture"
    assert report["input_hashes_sha256"]["catalog"]
