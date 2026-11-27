"""transparent recommendations, reversible feedback and safe local demo reset."""
from __future__ import annotations


def recs(client, learner="maya"):
    return client.get(f"/api/v1/recommendations/{learner}?k=20").json()


def test_skill_targets_split_without_changing_prerequisite_rules(client):
    path = client.get("/api/v1/learners/maya/learning-path").json()
    target = {item["skill"]: item for item in path["skill_targets"]}
    assert target["python"]["gap"] == 0
    assert target["statistics"]["gap"] > 0
    ml = next(step for step in path["steps"] if step["course_id"] == "ml-foundations")
    assert ml["status"] == "locked"
    assert "statistics" in ml["unlock_actions"][0]
    assert "30" in ml["unlock_actions"][0]
    assert "60" in ml["unlock_actions"][0]
    assert path["path_origin"].startswith("curated")


def test_rank_breakdown_is_grounded_and_not_claimed_trained(client):
    item = recs(client)["recommendations"][0]
    factors = item["ranking_details"]
    assert factors["tfidf_similarity_weight"] == 0.75
    assert factors["skill_gap_weight"] == 0.25
    assert factors["prerequisites_satisfied"] is True
    assert factors["feedback_boost"] == 0
    assert factors["target_skills"]
    assert all("assessed" in s for s in factors["target_skills"])
    predicted = 0.75 * item["model_similarity"] + 0.25 * item["skill_gap_priority"]
    assert abs(predicted - item["score"]) < 0.00003
    assert item["score_origin"] == "tfidf_similarity_plus_fixed_business_weights"


def test_feedback_helpful_adds_fixed_boost_and_clear_reverses(client):
    item = recs(client)["recommendations"][0]
    cid = item["course_id"]
    base_score = item["score"]
    for _ in range(2):
        response = client.post("/api/v1/learners/maya/feedback", json={"course_id": cid, "feedback": "helpful"})
        assert response.status_code == 200
        assert response.json()["ranking_retrained"] is False
    boosted = next(item for item in recs(client)["recommendations"] if item["course_id"] == cid)
    assert abs(boosted["score"] - base_score - 0.03) < 0.00002
    assert boosted["ranking_details"]["preference"] == "helpful"
    current = client.get("/api/v1/learners/maya/preferences").json()["preferences"]
    assert current == [{"course_id": cid, "title": item["title"], "feedback": "helpful"}]
    assert client.post("/api/v1/learners/maya/feedback", json={"course_id": cid, "feedback": "clear"}).status_code == 200
    restored = next(item for item in recs(client)["recommendations"] if item["course_id"] == cid)
    assert restored["score"] == base_score
    assert client.get("/api/v1/learners/maya/preferences").json()["preferences"] == []
    events = client.get("/api/v1/learners/maya/activity").json()
    assert sum(event["event_type"] == "feedback" for event in events) == 2


def test_hidden_course_is_reversible_without_model_retraining(client):
    cid = recs(client)["recommendations"][0]["course_id"]
    client.post("/api/v1/learners/maya/feedback", json={"course_id": cid, "feedback": "not_interested"})
    assert cid not in {item["course_id"] for item in recs(client)["recommendations"]}
    assert client.get("/api/v1/learners/maya/preferences").json()["preferences"][0]["feedback"] == "not_interested"
    client.post("/api/v1/learners/maya/feedback", json={"course_id": cid, "feedback": "clear"})
    assert cid in {item["course_id"] for item in recs(client)["recommendations"]}


def test_demo_reset_default_disabled(client):
    response = client.post("/api/v1/learners/maya/demo-reset")
    assert response.status_code == 403


def test_demo_reset_restores_only_selected_seed_profile(client, monkeypatch):
    monkeypatch.setenv("SKILLTRELLIS_ENABLE_DEMO_RESET", "1")
    initial_maya = client.get("/api/v1/learners/maya").json()
    initial_jordan = client.get("/api/v1/learners/jordan").json()
    client.post("/api/v1/learners/maya/career-goal", json={"track_id": "cloud-engineer"})
    client.post("/api/v1/learners/maya/assessments", json={"skill": "statistics", "score": 80})
    client.post("/api/v1/learners/maya/completions", json={"course_id": "sql-basics"})
    client.post("/api/v1/learners/maya/feedback", json={"course_id": "cloud-intro", "feedback": "not_interested"})
    client.post("/api/v1/learners/jordan/assessments", json={"skill": "aws", "score": 55})
    changed_jordan = client.get("/api/v1/learners/jordan").json()
    assert changed_jordan != initial_jordan
    assert client.get("/api/v1/learners/maya/activity").json()
    response = client.post("/api/v1/learners/maya/demo-reset")
    assert response.status_code == 200
    assert response.json()["reset"] is True
    assert client.get("/api/v1/learners/maya").json() == initial_maya
    assert client.get("/api/v1/learners/maya/activity").json() == []
    assert client.get("/api/v1/learners/maya/preferences").json()["preferences"] == []
    assert client.get("/api/v1/learners/jordan").json() == changed_jordan
    assert client.post("/api/v1/learners/unknown/demo-reset").status_code == 404
