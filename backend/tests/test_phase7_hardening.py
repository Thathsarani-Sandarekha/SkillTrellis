"""Regression evidence for honest unknown-skill semantics and safe Groq."""
from __future__ import annotations

import sys
from types import SimpleNamespace

from app.explanations import approved_explanations, optional_groq_explanation
from app.recommender import RecommendationEngine


def test_unassessed_not_the_same_as_assessment_zero(client):
    start = client.get('/api/v1/learners/jordan/learning-path').json()
    before = {x['skill']: x for x in start['skill_targets']}['cloud networking']
    assert before['assessed'] is False
    assert before['current'] is None
    assert before['gap'] is None

    response = client.post('/api/v1/learners/jordan/assessments',
                           json={'skill': 'cloud networking', 'score': 0})
    assert response.status_code == 200
    after = client.get('/api/v1/learners/jordan/learning-path').json()
    assessed = {x['skill']: x for x in after['skill_targets']}['cloud networking']
    assert assessed['assessed'] is True
    assert assessed['current'] == 0
    assert assessed['gap'] == 60


def test_unknown_prerequisites_are_blocked_with_assessment_action():
    unknown = SimpleNamespace(prerequisites={'statistics': 60})
    missing = RecommendationEngine.missing_prerequisites(unknown, {})
    assert missing == [{'skill': 'statistics', 'current': None,
                        'assessed': False, 'required': 60.0}]
    measured = RecommendationEngine.missing_prerequisites(unknown, {'statistics': 0})
    assert measured[0]['assessed'] is True
    assert measured[0]['current'] == 0.0
    assert RecommendationEngine.missing_prerequisites(unknown, {'statistics': 60}) == []


def test_unknown_target_skill_has_no_measured_score_and_uses_neutral_prior(client):
    response = client.get('/api/v1/recommendations/jordan?k=20')
    assert response.status_code == 200
    data = response.json()
    assert data['model_version'] == 'tfidf-v2'
    items = data['recommendations']
    relevant = [item for item in items
                if any(not sk['assessed'] for sk in item['ranking_details']['target_skills'])]
    assert relevant, 'Expected at least one eligible course covering an unassessed skill'
    for item in relevant:
        for skill in item['ranking_details']['target_skills']:
            if not skill['assessed']:
                assert skill['current'] is None


def test_groq_unapproved_text_falls_back_and_approved_option_works(client, monkeypatch):
    item = client.get('/api/v1/recommendations/jordan?k=5').json()['recommendations'][0]
    options = approved_explanations(item)
    assert {'A', 'B', 'C'} == set(options)
    monkeypatch.setenv('GROQ_API_KEY', 'local-test-key')

    class FakeClient:
        def __init__(self, **kwargs):
            pass
        @property
        def chat(self):
            return self
        @property
        def completions(self):
            return self
        def create(self, **kwargs):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.result))])

    client_stub = FakeClient()
    monkeypatch.setitem(sys.modules, 'groq', SimpleNamespace(Groq=lambda **kwargs: client_stub))
    client_stub.result = 'Guaranteed a job in three weeks'
    assert optional_groq_explanation(item) == item['explanation']
    client_stub.result = 'B'
    assert optional_groq_explanation(item) == options['B']
    client_stub.result = 'B plus invented claim'
    assert optional_groq_explanation(item) == item['explanation']
    monkeypatch.delenv('GROQ_API_KEY')
    assert optional_groq_explanation(item) == item['explanation']


def test_missing_skill_not_reported_as_0_on_course_target(client):
    data = client.get('/api/v1/recommendations/jordan?k=20').json()
    found = [sk for item in data['recommendations']
             for sk in item['ranking_details']['target_skills'] if not sk['assessed']]
    assert found and all(sk['current'] is None for sk in found)
