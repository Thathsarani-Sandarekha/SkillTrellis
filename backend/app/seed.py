"""Idempotent bootstrap of clearly synthetic learning data."""
from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import Course, Learner

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def seed_if_empty(db: Session) -> None:
    if db.scalar(select(Course.id).limit(1)) is None:
        courses = json.loads((DATA_DIR / "catalog.json").read_text(encoding="utf-8"))
        db.add_all(Course(**course) for course in courses)
    if db.scalar(select(Learner.id).limit(1)) is None:
        learners = json.loads((DATA_DIR / "learners.json").read_text(encoding="utf-8"))
        db.add_all(Learner(**learner) for learner in learners)
    db.commit()
