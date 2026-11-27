"""Local simulated storefront. No payment processor or card data. Existing schema is preserved."""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import DateTime, ForeignKey, Integer, String, UniqueConstraint, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column
from .database import Base, get_db
from .models import Course, Learner, LearningEvent, utc_now
from .pathways import track_for_goal, TRACKS
from .recommender import RecommendationEngine

router = APIRouter(prefix='/api/v1/store', tags=['Simulated storefront'])
PRICES = {'beginner': 4900, 'intermediate': 7900, 'advanced': 11900}

class Purchase(Base):
    __tablename__ = 'store_purchases'
    __table_args__ = (UniqueConstraint('learner_id', 'course_id', name='uq_store_purchase'),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    learner_id: Mapped[str] = mapped_column(ForeignKey('learners.id'), index=True)
    course_id: Mapped[str] = mapped_column(ForeignKey('courses.id'))
    amount_cents: Mapped[int] = mapped_column(Integer)
    source: Mapped[str] = mapped_column(String(20))
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

class Exposure(Base):
    __tablename__ = 'store_recommendation_deliveries'
    __table_args__ = (UniqueConstraint('learner_id', 'course_id', name='uq_store_delivery'),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    learner_id: Mapped[str] = mapped_column(ForeignKey('learners.id'), index=True)
    course_id: Mapped[str] = mapped_column(ForeignKey('courses.id'))
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

class Checkout(BaseModel):
    course_id: str = Field(min_length=1, max_length=100)
    source: Literal['catalog','recommendation','path'] = 'catalog'

class Completion(BaseModel):
    course_id: str = Field(min_length=1, max_length=100)

def person(db, lid):
    p = db.get(Learner, lid)
    if not p: raise HTTPException(404, 'Learner not found')
    return p

def course(db, cid):
    c = db.get(Course, cid)
    if not c: raise HTTPException(404, 'Course not found')
    return c

def price(c): return PRICES[c.difficulty.lower()]

def utc(dt): return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)

def order_dict(p, courses, learners):
    return {'id': p.id, 'learner_id': p.learner_id, 'learner_name': learners[p.learner_id].display_name.replace(' (demo)', ''),
            'course_id': p.course_id, 'title': courses[p.course_id].title, 'amount_cents': p.amount_cents,
            'currency': 'USD', 'source': p.source, 'occurred_at': utc(p.occurred_at).isoformat(), 'status': 'simulated'}

def purchases(db, lid): return list(db.scalars(select(Purchase).where(Purchase.learner_id == lid)))

@router.get('/{lid}/catalog')
def storefront(lid: str, db: Session = Depends(get_db)):
    p = person(db, lid)
    owned = {x.course_id for x in purchases(db,lid)}
    return [{'id': c.id, 'title': c.title, 'description': c.description, 'difficulty': c.difficulty,
             'topics': c.topics, 'skills': c.skills, 'prerequisites': c.prerequisites,
             'price_cents': price(c), 'owned': c.id in owned or c.id in p.completed,
             'completed': c.id in p.completed, 'missing': RecommendationEngine.missing_prerequisites(c, p.skills or {})}
            for c in db.scalars(select(Course).order_by(Course.title))]

@router.post('/{lid}/recommendations')
def deliver(lid: str, db: Session = Depends(get_db)):
    """Record distinct learner/course deliveries, not browser impressions or clicks."""
    p = person(db, lid)
    courses = list(db.scalars(select(Course)))
    events = list(db.scalars(select(LearningEvent).where(LearningEvent.learner_id == lid)))
    owned = {x.course_id for x in purchases(db,lid)}
    ranking = RecommendationEngine(courses).recommend(p, events, k=len(courses))
    items = [x for x in ranking['recommendations'] if x['course_id'] not in owned][:5]
    existing = set(db.scalars(select(Exposure.course_id).where(Exposure.learner_id == lid)))
    for item in items:
        cid = item['course_id']
        if cid not in existing:
            try:
                with db.begin_nested():
                    db.add(Exposure(learner_id=lid, course_id=cid)); db.flush()
            except IntegrityError:
                pass  # concurrent delivery already stored the same pair
    db.commit()
    return {'recommendations': items, 'data_origin': 'synthetic_demo_only'}

@router.post('/{lid}/checkout')
def checkout(lid: str, payload: Checkout, db: Session = Depends(get_db)):
    p = person(db,lid); c = course(db,payload.course_id)
    old = db.scalar(select(Purchase).where(Purchase.learner_id == lid, Purchase.course_id == c.id))
    if old: return {'purchase_id': old.id, 'amount_cents': old.amount_cents, 'already_owned': True, 'status':'simulated'}
    if c.id in p.completed: raise HTTPException(409, 'This course is already in your learning history')
    missing = RecommendationEngine.missing_prerequisites(c,p.skills or {})
    if missing: raise HTTPException(409, 'Complete the required skill checks before purchasing this course')
    if payload.source == 'recommendation' and not db.scalar(select(Exposure.id).where(Exposure.learner_id == lid, Exposure.course_id == c.id)):
        raise HTTPException(409, 'No recommendation delivery recorded for this course')
    row = Purchase(learner_id=lid,course_id=c.id,amount_cents=price(c),source=payload.source)
    try:
        db.add(row); db.commit()
    except IntegrityError:
        db.rollback()
        row = db.scalar(select(Purchase).where(Purchase.learner_id == lid, Purchase.course_id == c.id))
        if row is None: raise
        return {'purchase_id': row.id,'amount_cents': row.amount_cents,'already_owned':True,'status':'simulated'}
    return {'purchase_id': row.id, 'amount_cents': row.amount_cents, 'already_owned': False, 'status':'simulated'}

@router.get('/{lid}/purchases')
def history(lid: str, db: Session = Depends(get_db)):
    p = person(db,lid); cs={c.id:c for c in db.scalars(select(Course))}
    return [order_dict(x,cs,{lid:p}) for x in sorted(purchases(db,lid),key=lambda x:x.id,reverse=True)]

@router.post('/{lid}/complete')
def complete(lid: str, payload: Completion, db: Session = Depends(get_db)):
    p=person(db,lid); c=course(db,payload.course_id)
    if c.id in p.completed: return {'completed':p.completed}
    if not db.scalar(select(Purchase.id).where(Purchase.learner_id == lid, Purchase.course_id == c.id)):
        raise HTTPException(409,'Purchase the course before marking it complete')
    if RecommendationEngine.missing_prerequisites(c,p.skills or {}): raise HTTPException(409,'Prerequisites not met')
    p.completed=[*p.completed,c.id]
    db.add(LearningEvent(learner_id=lid,course_id=c.id,event_type='completed')); db.commit()
    return {'completed':p.completed}

@router.get('/owner/analytics')
def owner_analytics(db: Session = Depends(get_db)):
    cs={c.id:c for c in db.scalars(select(Course))}; ls={p.id:p for p in db.scalars(select(Learner))}
    orders=list(db.scalars(select(Purchase).order_by(Purchase.occurred_at.desc(), Purchase.id.desc())))
    deliveries=list(db.scalars(select(Exposure)))
    events=list(db.scalars(select(LearningEvent)))
    month=utc_now(); keys=[]
    for offset in range(5,-1,-1):
        index=month.year*12+month.month-1-offset; keys.append(f'{index//12:04d}-{index%12+1:02d}')
    monthly={key:0 for key in keys}
    for x in orders:
        key=utc(x.occurred_at).strftime('%Y-%m')
        if key in monthly: monthly[key]+=x.amount_cents
    sales=Counter(x.course_id for x in orders); amounts=Counter()
    for x in orders: amounts[x.course_id]+=x.amount_cents
    attributed=sum(x.source=='recommendation' for x in orders)
    completed=sum(x.course_id in ls[x.learner_id].completed for x in orders)
    feedback={}
    for e in sorted(events,key=lambda e:e.id):
        if e.event_type=='feedback': feedback[e.learner_id,e.course_id]=e.text_value
    goals = Counter(TRACKS[track_for_goal(p.goal)]['title'] for p in ls.values())
    gaps = Counter(); unassessed = Counter()
    for p in ls.values():
        for skill, target in TRACKS[track_for_goal(p.goal)]['skills'].items():
            value = (p.skills or {}).get(skill)
            if value is None: unassessed[skill] += 1
            elif value < target: gaps[skill] += 1
    return {'career_goals': dict(goals), 'skill_gaps': dict(gaps), 'unassessed_skills': dict(unassessed), 'currency':'USD','data_origin':'simulated_transactions_only','revenue_cents':sum(x.amount_cents for x in orders),
            'sales_count':len(orders),'learner_count':len(ls),'catalog_count':len(cs),'purchasing_learners':len({x.learner_id for x in orders}),
            'completed_purchases':completed,'completion_rate':completed/len(orders) if orders else None,
            'delivered_pairs':len(deliveries),'attributed_purchases':attributed,
            'attributed_rate':attributed/len(deliveries) if deliveries else None,
            'helpful':sum(v=='helpful' for v in feedback.values()),'not_interested':sum(v=='not_interested' for v in feedback.values()),
            'monthly':[{'month':k,'revenue_cents':v} for k,v in monthly.items()],
            'courses':[{'id':c.id,'title':c.title,'difficulty':c.difficulty,'price_cents':price(c),'sales':sales[c.id],
                        'revenue_cents':amounts[c.id],'completions':sum(c.id in p.completed for p in ls.values())} for c in sorted(cs.values(),key=lambda c:(-amounts[c.id],c.title))],
            'learners':[{'id':p.id,'name':p.display_name.replace(' (demo)',''),'goal':TRACKS[track_for_goal(p.goal)]['title'],
                         'assessed_skills':len(p.skills),'completed':len(p.completed),'purchases':sum(x.learner_id==p.id for x in orders),
                         'spent_cents':sum(x.amount_cents for x in orders if x.learner_id==p.id)} for p in ls.values()],
            'transactions':[order_dict(x,cs,ls) for x in orders]}
