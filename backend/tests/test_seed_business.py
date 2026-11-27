from datetime import datetime, timezone
from collections import Counter
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from app.database import Base
from app.seed import seed_if_empty
from app.seed_business import seed_business, PREFIX, COUNT
from app.commerce import Purchase, Exposure, owner_analytics, price, utc
from app.models import Learner, Course, LearningEvent
from app.recommender import RecommendationEngine


def test_business_seed_integrity_and_idempotency():
    engine = create_engine('sqlite:///:memory:')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        seed_if_empty(db)
        maya = db.get(Learner, 'maya'); original = dict(maya.skills)
        maya.skills = {**original, 'statistics': 76}
        db.add(Purchase(learner_id='maya', course_id='llm-apps', amount_cents=7900, source='catalog'))
        db.commit()
        as_of = datetime(2026, 11, 24, 10, tzinfo=timezone.utc)
        result = seed_business(db, as_of=as_of); db.commit()
        assert result['new_learners'] == COUNT
        assert 600 <= result['new_purchases'] <= 800
        assert db.get(Learner,'maya').skills['statistics'] == 76
        orders = list(db.scalars(select(Purchase).where(Purchase.learner_id.startswith(PREFIX))))
        assert len(orders) == len({(o.learner_id,o.course_id) for o in orders}) == result['new_purchases']
        assert len({utc(o.occurred_at).strftime('%Y-%m') for o in orders}) == 6
        deliveries = {(e.learner_id,e.course_id):utc(e.occurred_at) for e in db.scalars(select(Exposure))}
        courses = {c.id:c for c in db.scalars(select(Course))}
        events = list(db.scalars(select(LearningEvent).where(LearningEvent.learner_id.startswith(PREFIX))))
        histories = {}
        for e in events: histories.setdefault(e.learner_id, []).append(e)
        for o in orders:
            when = utc(o.occurred_at)
            assert when <= as_of and o.amount_cents == price(courses[o.course_id])
            if o.source == 'recommendation': assert deliveries[o.learner_id,o.course_id] <= when
            scores = {}
            for e in sorted(histories[o.learner_id], key=lambda e:(utc(e.occurred_at),e.id)):
                if e.event_type == 'assessment' and utc(e.occurred_at) <= when: scores[e.skill] = e.numeric_value
                if e.event_type == 'completed' and e.course_id == o.course_id: assert utc(e.occurred_at) >= when
            assert not RecommendationEngine.missing_prerequisites(courses[o.course_id], scores)
        assert len(events) and result['feedback_events'] > 0
        analytics = owner_analytics(db)
        assert analytics['learner_count'] == 250
        assert analytics['sales_count'] == result['new_purchases'] + 1
        assert analytics['revenue_cents'] == result['revenue_cents'] + 7900
        assert analytics['completed_purchases'] == result['completed_purchases']
        assert analytics['transactions'] == sorted(analytics['transactions'], key=lambda x:(x['occurred_at'],x['id']), reverse=True)
        assert seed_business(db, as_of=as_of)['status'] == 'already_seeded'
        db.commit()
        assert owner_analytics(db)['sales_count'] == analytics['sales_count']
    engine.dispose()


def test_partial_cohort_refused():
    import pytest
    engine = create_engine('sqlite:///:memory:')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        seed_if_empty(db)
        db.add(Learner(id=PREFIX+'001', display_name='Existing', goal='AI Engineer', skills={}, completed=[], recent_topics=[])); db.commit()
        with pytest.raises(ValueError, match='Partial synthetic cohort'):
            seed_business(db, as_of=datetime(2026,11,24,tzinfo=timezone.utc))
    engine.dispose()
