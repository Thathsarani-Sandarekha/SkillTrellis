"""source adaptation, training cutoff isolation and honest provenance."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone

import joblib
import pytest

from training.experiment import Enrollment, evaluate_window, load_events, parse_ts, run_experiment
from training.fixture import write_fixture
from training.model import fit_item_cf
from training.prepare import convert, include_user, normalize_timestamp, stream_objects


def test_prepare_streams_json_array_and_jsonl_and_omits_demographics(tmp_path):
    profiles = [
        {"id": "U_1", "name": "Do not export", "year_of_birth": "1992",
         "course_order": ["C_1", "C_2", "C_1"],
         "enroll_time": ["2017-01-01 10:00:00", "2017-01-02 12:00:00", "2017-01-03 00:00:00"]},
        {"id": "U_2", "course_order": ["C_2"], "enroll_time": ["2017-01-05 00:00:00"]},
    ]
    for format_name in ["array", "ndjson"]:
        src = tmp_path / f"users_{format_name}.json"
        if format_name == "array":
            src.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
        else:
            src.write_text("\n".join(map(json.dumps, profiles)), encoding="utf-8")
        assert len(list(stream_objects(src))) == 2
        out = tmp_path / f"out_{format_name}.csv"
        meta = convert(src, out, sample_fraction=1.0, salt="secure-test-salt")
        assert meta["counts"]["written_enrollments"] == 3
        assert meta["counts"]["duplicate_user_course"] == 1
        contents = out.read_text(encoding="utf-8")
        assert "Do not export" not in contents and "U_1" not in contents
        assert "2017-01-01T10:00:00Z" in contents
        assert len(load_events(out)) == 3
        assert out.with_suffix(".csv.metadata.json").exists()


def test_prepare_keeps_integer_course_ids_from_real_mooccubex(tmp_path):
    # Real MOOCCubeX course_order values are integers, unlike our first fixture.
    profiles = [{
        "id": "U_numeric",
        "course_order": [102, 203, 102, "304", True, None],
        "enroll_time": [
            "2017-01-01 08:00:00", "2017-01-02 09:00:00",
            "2017-01-03 10:00:00", "2017-01-04 11:00:00",
            "2017-01-05 12:00:00", "2017-01-06 13:00:00",
        ],
    }]
    src = tmp_path / "numeric_courses.json"
    src.write_text(json.dumps(profiles), encoding="utf-8")
    out = tmp_path / "numeric_courses.csv"
    meta = convert(src, out, sample_fraction=1.0, salt="private-unit-test-salt")
    rows = list(csv.DictReader(out.open(encoding="utf-8", newline="")))
    assert meta["counts"]["written_enrollments"] == 3
    assert meta["counts"]["duplicate_user_course"] == 1
    assert {r["course_id"] for r in rows} == {"102", "203", "304"}
    assert all(r["learner_id"].startswith("learner_") for r in rows)
    assert rows[0]["course_id"] == "102"
    assert rows[0]["occurred_at"] == "2017-01-01T08:00:00Z"


def test_deterministic_sampling_is_order_independent():
    ids = [f"U_{x}" for x in range(200)]
    a = {uid for uid in ids if include_user(uid, 0.13, "sample")}
    b = {uid for uid in reversed(ids) if include_user(uid, 0.13, "sample")}
    assert a == b and 0 < len(a) < len(ids)
    with pytest.raises(ValueError, match="sample_fraction"):
        include_user("U_1", 1.5, "sample")
    assert normalize_timestamp("2025-01-01T00:00:00+05:30") == "2024-12-31T18:30:00Z"


def test_training_filters_future_interactions_without_lookahead():
    cutoff = parse_ts("2025-01-31T23:59:59Z")
    hist = [
        Enrollment("a", "python", parse_ts("2025-01-03T00:00:00Z")),
        Enrollment("a", "sql", parse_ts("2025-01-04T00:00:00Z")),
        Enrollment("b", "python", parse_ts("2025-01-05T00:00:00Z")),
        Enrollment("b", "ml", parse_ts("2025-01-06T00:00:00Z")),
    ]
    future = [Enrollment("a", "ml", parse_ts("2025-03-01T00:00:00Z"))]
    m1 = fit_item_cf(hist, cutoff)
    m2 = fit_item_cf(hist + future, cutoff)
    assert m1.item_ids == m2.item_ids
    assert (m1.similarity != m2.similarity).nnz == 0
    assert m1.recommend({"python"}, 3) == m2.recommend({"python"}, 3)


def test_cold_start_uses_popularity_and_excludes_seen():
    cutoff = parse_ts("2025-01-31T23:59:59Z")
    events = [Enrollment("u1", "a", cutoff), Enrollment("u2", "a", cutoff),
              Enrollment("u3", "b", cutoff), Enrollment("u4", "c", cutoff)]
    model = fit_item_cf(events, cutoff)
    assert model.recommend(set(), 3) == ["a", "b", "c"]
    assert "a" not in model.recommend({"a"}, 3)
    with pytest.raises(ValueError):
        model.recommend(set(), 0)


def test_actual_offline_training_smoke_and_joblib_roundtrip(tmp_path):
    events_file = write_fixture(tmp_path / "synthetic.csv")
    events = load_events(events_file)
    train_end = parse_ts("2025-01-31T23:59:59Z")
    valid_end = parse_ts("2025-02-28T23:59:59Z")
    model, report = run_experiment(events, train_end=train_end, valid_end=valid_end)
    assert report["source"] == "synthetic_fixture"
    assert report["is_real_learning_outcome"] is False
    assert report["training_catalog_size"] == 15
    assert report["windows"]["validation"]["evaluable_users"] == 90
    assert report["windows"]["test"]["evaluable_users"] == 90
    for window in report["windows"].values():
        assert set(window["methods"]) == {"popularity", "item_cf"}
        for scores in window["methods"].values():
            assert 0 <= scores["ndcg_at_k"] <= 1
    file = tmp_path / "model.joblib"
    joblib.dump(model, file)
    restored = joblib.load(file)
    assert restored.recommend({"python", "sql"}) == model.recommend({"python", "sql"})


def test_unknown_future_catalog_items_counted_as_excluded(tmp_path):
    cutoff = parse_ts("2025-01-31T00:00:00Z")
    valid_end = parse_ts("2025-02-28T00:00:00Z")
    events = [Enrollment("a", "known", cutoff), Enrollment("b", "other", cutoff),
              Enrollment("a", "never_before_seen", parse_ts("2025-02-02T00:00:00Z")),
              Enrollment("a", "other", parse_ts("2025-02-03T00:00:00Z"))]
    m = fit_item_cf(events, cutoff)
    result = evaluate_window(events, m, cutoff, valid_end, 5)
    assert result["excluded_unknown_catalog_positives"] == 1
    assert result["evaluable_users"] == 1


def test_invalid_timestamp_and_weak_splits_rejected(tmp_path):
    p = tmp_path / "events.csv"
    p.write_text("learner_id,course_id,occurred_at\nu,c,2025-01-01 00:00:00\n")
    with pytest.raises(ValueError, match="UTC offset"):
        load_events(p)
    assert parse_ts("2025-01-01T00:00:00+00:00") == datetime(2025, 1, 1, tzinfo=timezone.utc)


# cold-start coverage and reproducible artifact provenance.
def test_cold_item_exclusions_and_cold_learner_cohort_are_explicit():
    from training.experiment import evaluate_window
    cut = parse_ts("2025-01-31T00:00:00Z")
    end = parse_ts("2025-02-28T00:00:00Z")
    e = [
        Enrollment("a", "known_a", parse_ts("2025-01-01T00:00:00Z")),
        Enrollment("b", "known_b", parse_ts("2025-01-02T00:00:00Z")),
        Enrollment("b", "known_a", parse_ts("2025-01-03T00:00:00Z")),
        Enrollment("a", "brand_new_1", parse_ts("2025-02-01T00:00:00Z")),
        Enrollment("fresh", "known_b", parse_ts("2025-02-02T00:00:00Z")),
        Enrollment("only_new", "brand_new_2", parse_ts("2025-02-03T00:00:00Z")),
    ]
    m = fit_item_cf(e, cut)
    w = evaluate_window(e, m, cut, end, 2)
    audit = w["catalog_eligibility"]
    assert w["excluded_unknown_catalog_positives"] == 2
    assert audit["positive_events_in_training_catalog"] == 1
    assert audit["new_item_positive_fraction"] == pytest.approx(2 / 3, abs=1e-5)
    assert audit["distinct_future_new_course_ids"] == 2
    assert audit["users_with_only_new_item_positives"] == 2
    assert audit["users_with_future_first_enrollments"] == 3
    assert w["evaluable_users"] == 1
    assert w["cold_users"] == 1 and w["warm_users"] == 0
    assert audit["new_item_recommendation_evaluated"] is False
    for name in ("popularity", "item_cf"):
        assert w["methods"][name]["cold_users"] == 1
        assert w["methods"][name]["warm_user_ndcg_at_k"] is None
        assert w["methods"][name]["cold_user_recall_at_k"] is not None


def test_cold_start_no_eligible_positives_is_null_not_zero():
    from training.experiment import evaluate_window
    cut = parse_ts("2025-01-31T00:00:00Z")
    end = parse_ts("2025-02-28T00:00:00Z")
    e = [
        Enrollment("a", "a", parse_ts("2025-01-01T00:00:00Z")),
        Enrollment("b", "b", parse_ts("2025-01-02T00:00:00Z")),
        Enrollment("future", "new", parse_ts("2025-02-01T00:00:00Z")),
    ]
    w = evaluate_window(e, fit_item_cf(e, cut), cut, end, 5)
    assert w["evaluable_users"] == 0
    assert w["methods"]["item_cf"]["ndcg_at_k"] is None
    assert w["catalog_eligibility"]["new_item_positive_fraction"] == 1.0


def test_version_and_catalog_audit_are_safe_and_deterministic(tmp_path):
    from training.artifacts import version_for_run, catalog_overlap
    options = dict(input_sha256="a" * 64, train_end="2025-01-31", valid_end="2025-02-28",
                   k=5, shrinkage=10., max_neighbors=100)
    v = version_for_run(**options)
    assert v == version_for_run(**options)
    assert v != version_for_run(**{**options, "shrinkage": 11.})
    catalog = tmp_path / "catalog.json"
    catalog.write_text('[{"id":"demo_a"},{"id":"demo_b"}]', encoding="utf-8")
    audit = catalog_overlap(["mooc_1", "mooc_2"], catalog)
    assert audit["shared_course_ids"] == 0
    assert audit["serving_ready"] is False
    assert audit["status"] == "offline_only_identifiers_disjoint"
    audit_partial = catalog_overlap(["demo_a", "mooc_2"], catalog)
    assert audit_partial["shared_course_ids"] == 1
    assert audit_partial["serving_ready"] is False
    with pytest.raises(ValueError, match="Course catalog"):
        catalog.write_text('{"id":1}', encoding="utf-8")
        catalog_overlap([], catalog)


def test_training_cli_writes_hash_checked_manifest(tmp_path, monkeypatch):
    import sys
    from training.run import main
    from training.experiment import sha256_file
    src = write_fixture(tmp_path / "events.csv")
    model = tmp_path / "item_cf.joblib"
    report_file = tmp_path / "cf_experiment.json"
    monkeypatch.setattr(sys, "argv", [
        "training.run", "--events", str(src), "--origin", "synthetic_fixture",
        "--train-end", "2025-01-31T23:59:59Z",
        "--valid-end", "2025-02-28T23:59:59Z",
        "--output", str(report_file), "--model-path", str(model),
    ])
    main()
    manifest = json.loads(model.with_suffix(".manifest.json").read_text())
    report = json.loads(report_file.read_text())
    assert manifest["model_version"] == report["model_version"]
    assert manifest["artifact_sha256"] == sha256_file(model)
    assert manifest["report_sha256"] == sha256_file(report_file)
    assert manifest["input_sha256"] == sha256_file(src)
    assert manifest["serving_status"] == "offline_research_only_not_deployed"
    assert report["serving_compatibility"]["serving_ready"] is False
    assert report["windows"]["validation"]["catalog_eligibility"]["new_item_positive_fraction"] == 0
