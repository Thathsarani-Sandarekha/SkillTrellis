"""Read-only HTTP integration smoke test. Never reset or modify someone's demo data."""
from __future__ import annotations
import argparse
import json
import urllib.request


def verify(base: str) -> dict:
    def get(route):
        with urllib.request.urlopen(base.rstrip('/') + route, timeout=10) as res:
            return json.load(res)
    assert get('/health')['status'] == 'ok'
    assert get('/ready')['status'] == 'ready'
    catalog = get('/api/v1/courses')
    assert len(catalog) >= 19
    outputs = {}
    for learner in ('maya', 'jordan'):
        profile = get(f'/api/v1/learners/{learner}')
        rec = get(f'/api/v1/recommendations/{learner}?k=20')
        path = get(f'/api/v1/learners/{learner}/learning-path')
        assert rec['model_version'] == 'tfidf-v2'
        assert all(item['ranking_details']['prerequisites_satisfied'] for item in rec['recommendations'])
        assert not set(profile['completed']) & {item['course_id'] for item in rec['recommendations']}
        assert all(all(skill in profile['skills'] and profile['skills'][skill] >= threshold
                       for skill, threshold in item['prerequisites'].items()) for item in rec['recommendations'])
        outputs[learner] = {'track': path['track_title'], 'top_courses': [item['course_id'] for item in rec['recommendations'][:5]], 'eligible_count': len(rec['recommendations'])}
    assert get('/api/v1/admin/evaluation')['is_real_platform_outcome'] is False
    research = get('/api/v1/admin/offline-cf')
    assert research['is_real_learning_outcome'] is False
    return {'status':'passed', 'mode':'read_only', 'learners':outputs, 'offline_research_status': research['status']}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url', default='http://127.0.0.1:8000')
    args = p.parse_args()
    print(json.dumps(verify(args.base_url), indent=2))
