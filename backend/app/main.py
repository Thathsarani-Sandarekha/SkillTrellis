"""Single FastAPI backend for the local SkillTrellis demo (no user authentication yet)."""
from __future__ import annotations

import os
import json
from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import Session

from .database import Base, SessionLocal, engine, get_db
from .logging_config import configure_logging, request_telemetry
from .explanations import optional_groq_explanation
from .models import Course, Learner, LearningEvent
from .recommender import RecommendationEngine
from .seed import DATA_DIR, seed_if_empty
from .commerce import router as commerce_router
from .pathways import TRACKS, available_tracks, build_learning_path
from evaluation.pipeline import read_report

load_dotenv()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as session:
        seed_if_empty(session)
    yield


app = FastAPI(title="SkillTrellis Learning API", version="0.2.0", lifespan=lifespan)
app.include_router(commerce_router)
configure_logging()
app.middleware("http")(request_telemetry)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[x.strip() for x in os.getenv("FRONTEND_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class AssessmentUpdate(BaseModel):
    skill: str = Field(min_length=1, max_length=80)
    score: float = Field(ge=0, le=100)


class CompletionInput(BaseModel):
    course_id: str = Field(min_length=1, max_length=100)


class CareerGoalUpdate(BaseModel):
    track_id: str = Field(min_length=1, max_length=80)


class FeedbackInput(BaseModel):
    course_id: str = Field(min_length=1, max_length=100)
    feedback: str = Field(pattern="^(helpful|not_interested|clear)$")


def learner_or_404(db: Session, learner_id: str) -> Learner:
    learner = db.get(Learner, learner_id)
    if learner is None:
        raise HTTPException(status_code=404, detail="Learner not found")
    return learner


def catalog(db: Session) -> list[Course]:
    return list(db.scalars(select(Course).order_by(Course.id)))


def serialize_learner(learner: Learner) -> dict:
    return {"id": learner.id, "display_name": learner.display_name, "goal": learner.goal,
            "skills": learner.skills, "completed": learner.completed, "recent_topics": learner.recent_topics}


def serialize_course(course: Course) -> dict:
    return {"id": course.id, "title": course.title, "description": course.description,
            "difficulty": course.difficulty, "topics": course.topics, "skills": course.skills,
            "prerequisites": course.prerequisites}


@app.get("/health")
def health():
    return {"status": "ok", "phase": "local_functional_mvp", "data_origin": "synthetic_demo_only"}


@app.get("/ready")
def ready(db: Session = Depends(get_db)):
    """Dependency readiness; no database details or credentials in the response."""
    try:
        db.execute(text("SELECT 1"))
        if db.scalar(select(Course.id).limit(1)) is None:
            raise RuntimeError("Catalog unavailable")
    except Exception:
        raise HTTPException(status_code=503, detail="Database or catalog unavailable") from None
    return {"status": "ready", "database": "reachable", "catalog": "available"}


@app.get("/api/v1/learners")
def learners(db: Session = Depends(get_db)):
    return [serialize_learner(learner) for learner in db.scalars(select(Learner).order_by(Learner.id))]


@app.get("/api/v1/learners/{learner_id}")
def learner_detail(learner_id: str, db: Session = Depends(get_db)):
    return serialize_learner(learner_or_404(db, learner_id))


@app.get("/api/v1/courses")
def courses(db: Session = Depends(get_db)):
    return [serialize_course(c) for c in catalog(db)]


@app.get("/api/v1/career-tracks")
def career_tracks():
    return available_tracks()


@app.post("/api/v1/learners/{learner_id}/career-goal")
def change_career_goal(learner_id: str, payload: CareerGoalUpdate, db: Session = Depends(get_db)):
    learner = learner_or_404(db, learner_id)
    meta = TRACKS.get(payload.track_id)
    if meta is None:
        raise HTTPException(status_code=422, detail="Unknown career track")
    if learner.goal != meta["goal_query"]:
        learner.goal = meta["goal_query"]
        # Earlier demo-topic preferences should not pull new tracks toward the old goal.
        learner.recent_topics = []
        db.add(LearningEvent(learner_id=learner_id, event_type="goal_changed",
                             text_value=payload.track_id))
        db.commit()
    return serialize_learner(learner)


@app.get("/api/v1/learners/{learner_id}/learning-path")
def learning_path(learner_id: str, db: Session = Depends(get_db)):
    learner = learner_or_404(db, learner_id)
    events = list(db.scalars(select(LearningEvent).where(LearningEvent.learner_id == learner_id)))
    return build_learning_path(learner, catalog(db), events)


@app.get("/api/v1/learners/{learner_id}/activity")
def learner_activity(learner_id: str, limit: int = Query(default=15, ge=1, le=40),
                     db: Session = Depends(get_db)):
    learner_or_404(db, learner_id)
    rows = list(db.scalars(select(LearningEvent)
                           .where(LearningEvent.learner_id == learner_id)
                           .order_by(LearningEvent.id.desc()).limit(limit)))
    return [{"id": row.id, "event_type": row.event_type, "course_id": row.course_id,
             "skill": row.skill, "numeric_value": row.numeric_value,
             "text_value": row.text_value,
             "occurred_at": row.occurred_at.isoformat() if row.occurred_at else None}
            for row in rows]


@app.get("/api/v1/recommendations/{learner_id}")
def recommendations(learner_id: str, k: int = Query(default=5, ge=1, le=20), use_groq: bool = False,
                    db: Session = Depends(get_db)):
    learner = learner_or_404(db, learner_id)
    events = list(db.scalars(select(LearningEvent).where(LearningEvent.learner_id == learner_id)))
    result = RecommendationEngine(catalog(db)).recommend(learner, events, k=k)
    if use_groq:
        for item in result["recommendations"]:
            item["explanation"] = optional_groq_explanation(item)
    return result


@app.get("/api/v1/baselines/popularity/{learner_id}")
def popularity(learner_id: str, k: int = Query(default=5, ge=1, le=20), db: Session = Depends(get_db)):
    learner = learner_or_404(db, learner_id)
    learners_all = list(db.scalars(select(Learner)))
    return {"method": "synthetic_demo_completion_count", "data_origin": "synthetic_demo_only",
            "recommendations": RecommendationEngine(catalog(db)).popularity_baseline(learner, learners_all, k)}


@app.post("/api/v1/learners/{learner_id}/assessments")
def save_assessment(learner_id: str, payload: AssessmentUpdate, db: Session = Depends(get_db)):
    learner = learner_or_404(db, learner_id)
    skill = payload.skill.strip().lower()
    available = {s for c in catalog(db) for s in [*c.skills, *c.prerequisites.keys()]}
    if skill not in available:
        raise HTTPException(status_code=422, detail="Skill must exist in the catalog")
    updated = dict(learner.skills or {})
    updated[skill] = payload.score
    learner.skills = updated
    db.add(LearningEvent(learner_id=learner_id, event_type="assessment", skill=skill,
                         numeric_value=payload.score))
    db.commit()
    return {"learner_id": learner_id, "skill": skill, "score": payload.score}


@app.post("/api/v1/learners/{learner_id}/completions")
def save_completion(learner_id: str, payload: CompletionInput, db: Session = Depends(get_db)):
    learner = learner_or_404(db, learner_id)
    course = db.get(Course, payload.course_id)
    if course is None:
        raise HTTPException(status_code=404, detail="Course not found")
    completed = list(learner.completed or [])
    if course.id not in completed:
        missing = RecommendationEngine.missing_prerequisites(course, learner.skills or {})
        if missing:
            raise HTTPException(status_code=409, detail={"message": "Prerequisites unmet", "missing": missing})
        completed.append(course.id)
        learner.completed = completed
        db.add(LearningEvent(learner_id=learner_id, course_id=course.id, event_type="completed"))
        db.commit()
    return {"learner_id": learner_id, "completed": completed}


@app.get("/api/v1/learners/{learner_id}/preferences")
def learner_preferences(learner_id: str, db: Session = Depends(get_db)):
    learner_or_404(db, learner_id)
    events = list(db.scalars(select(LearningEvent).where(
        LearningEvent.learner_id == learner_id, LearningEvent.event_type == "feedback")))
    states = RecommendationEngine.latest_feedback(events)
    titles = {course.id: course.title for course in catalog(db)}
    return {"learner_id": learner_id, "preferences": [
        {"course_id": cid, "title": titles[cid], "feedback": value}
        for cid, value in sorted(states.items()) if cid in titles]}


@app.post("/api/v1/learners/{learner_id}/feedback")
def save_feedback(learner_id: str, payload: FeedbackInput, db: Session = Depends(get_db)):
    learner_or_404(db, learner_id)
    if db.get(Course, payload.course_id) is None:
        raise HTTPException(status_code=404, detail="Course not found")
    old = learner_preferences(learner_id, db)["preferences"]
    previous = next((item["feedback"] for item in old if item["course_id"] == payload.course_id), None)
    new = None if payload.feedback == "clear" else payload.feedback
    # Idempotent updates keep the activity feed meaningful.
    if previous != new:
        db.add(LearningEvent(learner_id=learner_id, course_id=payload.course_id,
                             event_type="feedback", text_value=payload.feedback))
        db.commit()
    return {"learner_id": learner_id, "course_id": payload.course_id,
            "feedback": new, "ranking_retrained": False}


@app.post("/api/v1/learners/{learner_id}/demo-reset")
def reset_demo_learner(learner_id: str, request: Request, db: Session = Depends(get_db)):
    """Local, opt-in demo reset only; never expose this on an unauthenticated deployment."""
    enabled = os.getenv("SKILLTRELLIS_ENABLE_DEMO_RESET", "").lower() in {"1", "true", "yes"}
    host = request.client.host if request.client else ""
    if not enabled or host not in {"127.0.0.1", "::1", "testclient"}:
        raise HTTPException(status_code=403, detail="Demo reset is disabled. Enable only for local development.")
    learner = learner_or_404(db, learner_id)
    seed_profiles = json.loads((DATA_DIR / "learners.json").read_text(encoding="utf-8"))
    original = next((person for person in seed_profiles if person["id"] == learner_id), None)
    if original is None:
        raise HTTPException(status_code=404, detail="No original demo profile exists for this learner")
    learner.goal = original["goal"]
    learner.skills = original["skills"]
    learner.completed = original["completed"]
    learner.recent_topics = original["recent_topics"]
    db.execute(delete(LearningEvent).where(LearningEvent.learner_id == learner_id))
    db.commit()
    return {"learner_id": learner_id, "reset": True, "origin": "bundled_synthetic_profile",
            "warning": "Only this learner's demo changes and events were reset."}


@app.get("/api/v1/admin/overview")
def admin_overview(db: Session = Depends(get_db)):
    return {
        "learners": db.scalar(select(func.count()).select_from(Learner)) or 0,
        "courses": db.scalar(select(func.count()).select_from(Course)) or 0,
        "events": db.scalar(select(func.count()).select_from(LearningEvent)) or 0,
        "models": [{"name": "TF-IDF content similarity + fixed skill-gap rule", "version": "tfidf-v2", "status": "active"},
                   {"name": "Popularity by synthetic demo completions", "version": "baseline-v1", "status": "baseline"}],
        "evaluation": {"status": "synthetic_fixture_evaluated" if read_report() else "not_run",
                       "reason": "Only synthetic offline replay has been evaluated; authentic learner outcome quality remains unmeasured."
                       if read_report() else "Run python -m evaluation.run inside backend to generate the synthetic diagnostic report."},
        "data_origin": "synthetic_demo_only",
        "difficulty_counts": dict(db.execute(select(Course.difficulty, func.count()).group_by(Course.difficulty)).all()),
    }


@app.get("/api/v1/admin/evaluation")
def admin_evaluation():
    """Read immutable synthetic evaluation artifact; never use mutable demo DB as labels."""
    report = read_report()
    if report is None:
        return {"status": "not_run", "data_origin": "synthetic_evaluation_fixture",
                "is_real_platform_outcome": False,
                "reason": "No current report. Run python -m evaluation.run from backend."}
    return report


@app.get("/api/v1/admin/offline-cf")
def admin_offline_cf():
    """Aggregate offline experiment report; never modify demo serving or learners."""
    path = Path(__file__).resolve().parents[1] / "reports" / "cf_experiment.json"
    if not path.exists():
        return {"status": "not_run", "reason": "Run python -m training.run from backend; see docs/DATA.md",
                "is_real_learning_outcome": False}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if (report.get("status") != "offline_cf_research_only"
                or report.get("is_real_learning_outcome") is not False):
            raise ValueError("Unexpected provenance or status")
    except (OSError, json.JSONDecodeError, ValueError):
        return {"status": "invalid_report", "reason": "Invalid offline CF report. Rerun training pipeline.",
                "is_real_learning_outcome": False}
    # This artifact includes only aggregate test stats and course counts, not users.
    return report
