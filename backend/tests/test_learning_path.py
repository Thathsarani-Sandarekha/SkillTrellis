"""learner journey, onboarding, and deterministic path tests."""


def test_career_tracks_are_explicit_and_supported(client):
    response = client.get("/api/v1/career-tracks")
    assert response.status_code == 200
    names = {track["id"] for track in response.json()}
    assert {"ai-engineer", "cloud-engineer", "data-analyst", "backend-developer"} <= names


def test_initial_paths_are_distinct_and_explain_prerequisites(client):
    maya = client.get("/api/v1/learners/maya/learning-path").json()
    jordan = client.get("/api/v1/learners/jordan/learning-path").json()
    assert maya["track_title"] == "AI Engineer"
    assert jordan["track_title"] == "Cloud Engineer"
    assert {step["course_id"] for step in maya["steps"]} != {step["course_id"] for step in jordan["steps"]}
    assert "curated" in maya["path_origin"]
    assert "tfidf" in maya["ranking_origin"]
    assert maya["data_origin"] == "synthetic_demo_only"
    ml = next(step for step in maya["steps"] if step["course_id"] == "ml-foundations")
    assert ml["status"] == "locked"
    assert any(p["skill"] == "statistics" for p in ml["missing_prerequisites"])
    assert ml["recommendation_rank"] is None
    assert maya["progress_percent"] == round(100 * maya["completed_steps"] / maya["total_steps"], 1)


def test_skill_reassessment_unlocks_existing_course(client):
    before = client.get("/api/v1/learners/maya/learning-path").json()
    assert next(step for step in before["steps"] if step["course_id"] == "ml-foundations")["status"] == "locked"
    assert client.post("/api/v1/learners/maya/assessments", json={"skill": "statistics", "score": 75}).status_code == 200
    after = client.get("/api/v1/learners/maya/learning-path").json()
    course = next(step for step in after["steps"] if step["course_id"] == "ml-foundations")
    assert course["status"] == "ready"
    assert not course["missing_prerequisites"]
    assert course["recommendation_rank"] is not None


def test_goal_change_preserves_learning_and_is_idempotent(client):
    before = client.get("/api/v1/learners/maya").json()
    new = client.post("/api/v1/learners/maya/career-goal", json={"track_id": "cloud-engineer"})
    assert new.status_code == 200
    profile = new.json()
    assert profile["completed"] == before["completed"]
    assert profile["skills"] == before["skills"]
    assert profile["recent_topics"] == []
    path = client.get("/api/v1/learners/maya/learning-path").json()
    assert path["track_id"] == "cloud-engineer"
    assert any(step["course_id"] == "cloud-intro" for step in path["steps"])
    events = client.get("/api/v1/learners/maya/activity").json()
    assert sum(event["event_type"] == "goal_changed" for event in events) == 1
    assert client.post("/api/v1/learners/maya/career-goal", json={"track_id": "cloud-engineer"}).status_code == 200
    events = client.get("/api/v1/learners/maya/activity").json()
    assert sum(event["event_type"] == "goal_changed" for event in events) == 1
    assert client.post("/api/v1/learners/maya/career-goal", json={"track_id": "not-real"}).status_code == 422


def test_completion_updates_path_and_activity(client):
    start = client.get("/api/v1/learners/maya/learning-path").json()
    assert client.post("/api/v1/learners/maya/completions", json={"course_id": "sql-basics"}).status_code == 200
    after = client.get("/api/v1/learners/maya/learning-path").json()
    assert after["completed_steps"] == start["completed_steps"] + 1
    assert next(step for step in after["steps"] if step["course_id"] == "sql-basics")["status"] == "completed"
    assert after["progress_percent"] > start["progress_percent"]
    activity = client.get("/api/v1/learners/maya/activity").json()
    assert activity[0]["event_type"] == "completed"
    assert activity[0]["course_id"] == "sql-basics"
    assert activity[0]["occurred_at"] is not None
    assert client.post("/api/v1/learners/maya/completions", json={"course_id": "sql-basics"}).status_code == 200
    assert len(client.get("/api/v1/learners/maya/activity").json()) == 1


def test_path_is_demo_only_and_offline_model_untouched(client):
    assert client.get("/api/v1/learners/unknown/learning-path").status_code == 404
    assert client.get("/api/v1/learners/maya/activity?limit=0").status_code == 422
    assert client.get("/api/v1/recommendations/maya").json()["model_version"] == "tfidf-v2"
    research = client.get("/api/v1/admin/offline-cf").json()
    assert research["is_real_learning_outcome"] is False
