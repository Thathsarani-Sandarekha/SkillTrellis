"""Opt-in integration test with an isolated temporary schema on a disposable PostgreSQL DB."""
import os
import uuid

import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session
from app.database import Base
from app.models import Course, Learner, LearningEvent
from app.seed import seed_if_empty
from app.recommender import RecommendationEngine


def test_postgres_persistence_and_recommendation():
    if os.getenv('SKILLTRELLIS_POSTGRES_TEST') != '1':
        pytest.skip('PostgreSQL integration requires explicit opt-in and disposable DB')
    url = os.environ['SKILLTRELLIS_POSTGRES_TEST_URL']
    assert url.startswith('postgresql+psycopg://'), 'Use a test PostgreSQL URL, not a production database'
    schema = 'st_test_' + uuid.uuid4().hex
    admin = create_engine(url)
    engine = None
    try:
        with admin.begin() as conn:
            conn.execute(text(f'CREATE SCHEMA {schema}'))
        engine = create_engine(url, connect_args={'options': f'-csearch_path={schema}'})
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            seed_if_empty(db)
            maya = db.get(Learner, 'maya')
            maya.skills = {**maya.skills, 'statistics': 75}
            db.add(LearningEvent(learner_id='maya', event_type='assessment', skill='statistics', numeric_value=75))
            db.commit()
        with Session(engine) as db:
            maya = db.get(Learner, 'maya')
            assert maya.skills['statistics'] == 75
            courses = list(db.scalars(select(Course)))
            items = RecommendationEngine(courses).recommend(maya, [], k=20)['recommendations']
            assert any(x['course_id'] == 'ml-foundations' for x in items)
            assert db.scalar(select(LearningEvent)).numeric_value == 75
    finally:
        if engine is not None:
            engine.dispose()
        with admin.begin() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS {schema} CASCADE'))
        admin.dispose()
