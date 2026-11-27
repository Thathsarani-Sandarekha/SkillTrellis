"""Opt-in, additive synthetic storefront activity; never a training/evaluation dataset."""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from .commerce import Exposure, Purchase, price, utc
from .database import Base, SessionLocal, engine
from .models import Course, Learner, LearningEvent, utc_now
from .pathways import TRACKS
from .recommender import RecommendationEngine
from .seed import seed_if_empty

PREFIX = 'business-demo-v1-'
COUNT = 248
FIRST = ('Alex', 'Avery', 'Cameron', 'Casey', 'Drew', 'Ellis', 'Jamie', 'Jules', 'Morgan', 'Parker', 'Quinn', 'Reese', 'Riley', 'Rowan', 'Sam', 'Taylor')
LAST = ('Adler', 'Bennett', 'Carter', 'Diaz', 'Ellison', 'Foster', 'Gray', 'Hayes', 'Irwin', 'James', 'Kim', 'Lane', 'Morgan', 'Patel', 'Reed', 'Stone')


def seed_business(db: Session, *, as_of: datetime, seed: int = 20261124) -> dict:
    """Insert a fixed cohort once. Caller owns transaction; existing rows are untouched."""
    end = utc(as_of).replace(microsecond=0)
    month = end.year * 12 + end.month - 1 - 5
    start = datetime(month // 12, month % 12 + 1, 1, tzinfo=timezone.utc)
    ids = [f'{PREFIX}{i:03d}' for i in range(1, COUNT + 1)]
    existing = set(db.scalars(select(Learner.id).where(Learner.id.in_(ids))))
    if existing:
        if existing == set(ids):
            return {'status': 'already_seeded', 'new_learners': 0, 'new_purchases': 0}
        raise ValueError('Partial synthetic cohort exists; refusing to overwrite or duplicate records.')
    courses = sorted(db.scalars(select(Course)), key=lambda c: c.id)
    catalog = {c.id: c for c in courses}
    if any(cid not in catalog for track in TRACKS.values() for cid in track['course_ids']):
        raise ValueError('Expected SkillTrellis catalog is missing; initialize the application first.')
    ranker = RecommendationEngine(courses)
    rng = random.Random(seed)
    names = [(a, b) for a in FIRST for b in LAST]; rng.shuffle(names)
    stats = dict(status='seeded', data_origin='synthetic_business_fixture_only', new_learners=COUNT,
                 new_purchases=0, revenue_cents=0, completed_purchases=0, delivered_pairs=0, feedback_events=0,
                 assessment_events=0, as_of=end.isoformat(), seed=seed)
    span = (end-start).total_seconds()
    for i, lid in enumerate(ids):
        track = rng.choices(list(TRACKS.values()), weights=[39, 25, 22, 14])[0]
        career_courses = [catalog[cid] for cid in track['course_ids']]
        skills = sorted(set(track['skills']) | {s for c in career_courses for s in [*c.skills, *c.prerequisites]})
        level = rng.choices([42, 61, 76], weights=[25, 50, 25])[0]
        scores = {s: max(5, min(98, round(rng.gauss(level, 20)))) for s in skills if rng.random() < .9}
        joined = start + timedelta(seconds=int(span * rng.random() ** 1.5 * .82))
        learner = Learner(id=lid, display_name=' '.join(names[i]) + ' (demo)', goal=track['goal_query'],
                          skills=dict(scores), completed=[], recent_topics=[])
        db.add(learner); db.flush()
        for s, val in scores.items():
            db.add(LearningEvent(learner_id=lid, event_type='assessment', skill=s, numeric_value=val, occurred_at=joined))
            stats['assessment_events'] += 1
        owned, exposed, feedback_events = set(), set(), []
        desired = rng.choices([0, 2, 3, 4, 5], weights=[10, 15, 30, 30, 15])[0]
        visits = max(1, desired)
        times = sorted(joined + timedelta(seconds=int((end-joined).total_seconds() * rng.random())) for _ in range(visits))
        for j, when in enumerate(times):
            recommendations = [r['course_id'] for r in ranker.recommend(learner, feedback_events, k=len(courses))['recommendations'] if r['course_id'] not in owned][:5]
            for cid in recommendations:
                if cid not in exposed:
                    db.add(Exposure(learner_id=lid, course_id=cid, occurred_at=when)); exposed.add(cid); stats['delivered_pairs'] += 1
            if recommendations and rng.random() < .46:
                cid = rng.choice(recommendations)
                evt = LearningEvent(learner_id=lid, course_id=cid, event_type='feedback', text_value=rng.choices(['helpful','not_interested'], weights=[78,22])[0], occurred_at=when)
                db.add(evt); db.flush(); feedback_events.append(evt); stats['feedback_events'] += 1
            if not desired: continue
            negative = {cid for cid, val in ranker.latest_feedback(feedback_events).items() if val == 'not_interested'}
            recommended = [cid for cid in recommendations if cid not in negative]
            eligible = [c.id for c in career_courses if c.id not in owned and c.id not in negative and not ranker.missing_prerequisites(c, learner.skills)]
            if not eligible and not recommended: continue
            if recommended and (not eligible or rng.random() < .65):
                cid = rng.choices(recommended, weights=list(range(len(recommended),0,-1)))[0]; source = 'recommendation'
            else:
                cid = rng.choice(eligible); source = rng.choice(['catalog', 'path'])
            c = catalog[cid]; amount = price(c)
            db.add(Purchase(learner_id=lid, course_id=cid, amount_cents=amount, source=source, occurred_at=when))
            owned.add(cid); stats['new_purchases'] += 1; stats['revenue_cents'] += amount
            next_visit = times[j+1] if j+1 < len(times) else end
            finished = when + timedelta(days=rng.randint(2, 16))
            if finished <= next_visit and rng.random() < .77:
                learner.completed = [*learner.completed, cid]
                learner.recent_topics = list(dict.fromkeys([*learner.recent_topics, *c.topics]))[-8:]
                db.add(LearningEvent(learner_id=lid, course_id=cid, event_type='completed', occurred_at=finished))
                stats['completed_purchases'] += 1
                updated = dict(learner.skills)
                for s in c.skills:
                    updated[s] = min(100, max(62, updated.get(s, 0) + rng.randint(8, 22)))
                    db.add(LearningEvent(learner_id=lid, event_type='assessment', skill=s, numeric_value=updated[s], occurred_at=finished))
                    stats['assessment_events'] += 1
                learner.skills = updated
    db.flush()
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Explicitly insert synthetic records into the configured local demo database')
    parser.add_argument('--as-of', help='ISO date/time for reproducible generation (defaults to now, UTC)')
    args = parser.parse_args()
    if not args.apply: parser.error('No changes made. Use --apply only on your local demonstration database.')
    if engine.url.get_backend_name() != 'sqlite' and engine.url.host not in {'localhost', '127.0.0.1', '::1', 'db', 'postgres'}:
        parser.error('Refusing to seed a nonlocal database. Use a disposable local demo database.')
    as_of = utc(datetime.fromisoformat(args.as_of)) if args.as_of else utc_now()
    if as_of > utc_now(): parser.error('--as-of cannot be in the future')
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        seed_if_empty(db)
        with db.begin():
            result = seed_business(db, as_of=as_of)
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
