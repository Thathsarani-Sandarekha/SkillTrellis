
def test_health(client):
    assert client.get('/health').json()['status'] == 'ok'


def test_demo_learners_have_different_recommendations(client):
    a = client.get('/api/v1/recommendations/maya').json()
    b = client.get('/api/v1/recommendations/jordan').json()
    assert a['data_origin'] == 'synthetic_demo_only'
    ids_a = {x['course_id'] for x in a['recommendations']}
    ids_b = {x['course_id'] for x in b['recommendations']}
    assert ids_a and ids_b and ids_a != ids_b
    assert 'sql-basics' in ids_a or 'stats-foundations' in ids_a
    assert 'cloud-intro' in ids_b or 'docker' in ids_b


def test_prerequisite_unlocks_after_assessment(client):
    before = client.get('/api/v1/recommendations/maya').json()
    assert 'ml-foundations' not in {x['course_id'] for x in before['recommendations']}
    assert any(x['course_id'] == 'ml-foundations' for x in before['blocked_courses'])
    response = client.post('/api/v1/learners/maya/assessments', json={'skill': 'statistics', 'score': 75})
    assert response.status_code == 200
    after = client.get('/api/v1/recommendations/maya?k=20').json()
    assert 'ml-foundations' in {x['course_id'] for x in after['recommendations']}
    assert client.get('/api/v1/learners/maya').json()['skills']['statistics'] == 75


def test_unknown_and_invalid_assessments(client):
    assert client.get('/api/v1/recommendations/unknown').status_code == 404
    assert client.post('/api/v1/learners/maya/assessments', json={'skill': 'python', 'score': 101}).status_code == 422
    assert client.post('/api/v1/learners/maya/assessments', json={'skill': 'completely-fictional', 'score': 50}).status_code == 422


def test_completion_is_idempotent_and_changes_recommendations(client):
    response = client.post('/api/v1/learners/maya/completions', json={'course_id': 'sql-basics'})
    assert response.status_code == 200
    assert client.post('/api/v1/learners/maya/completions', json={'course_id': 'sql-basics'}).status_code == 200
    assert 'sql-basics' not in {x['course_id'] for x in client.get('/api/v1/recommendations/maya?k=20').json()['recommendations']}
    assert client.post('/api/v1/learners/maya/completions', json={'course_id': 'mlops'}).status_code == 409


def test_feedback_excludes_disliked_course(client):
    before = client.get('/api/v1/recommendations/maya').json()
    disliked = before['recommendations'][0]['course_id']
    assert client.post('/api/v1/learners/maya/feedback', json={'course_id': disliked, 'feedback': 'not_interested'}).status_code == 200
    after = client.get('/api/v1/recommendations/maya?k=20').json()
    assert disliked not in {x['course_id'] for x in after['recommendations']}
    assert client.post('/api/v1/learners/maya/feedback', json={'course_id': disliked, 'feedback': 'invalid'}).status_code == 422


def test_admin_discloses_synthetic_evaluation_separately(client):
    stats = client.get('/api/v1/admin/overview').json()
    assert stats['courses'] == 19
    assert stats['learners'] == 2
    assert stats['evaluation']['status'] == 'synthetic_fixture_evaluated'
    report = client.get('/api/v1/admin/evaluation').json()
    assert report['data_origin'] == 'synthetic_evaluation_fixture'
    assert report['is_real_platform_outcome'] is False
    assert report['windows']['test']['methods']['popularity']['ndcg_at_k'] is not None
    assert 'synthetic' in stats['data_origin']


def test_baseline_respects_prerequisites(client):
    recs = client.get('/api/v1/baselines/popularity/maya?k=20').json()
    assert recs['method'] == 'synthetic_demo_completion_count'
    assert 'mlops' not in {c['course_id'] for c in recs['recommendations']}
