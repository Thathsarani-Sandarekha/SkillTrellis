"""Content-based TF-IDF ranking; prerequisites and feedback are deterministic rules.

The demo dataset is fully synthetic. This is NOT a trained collaborative-filtering
or learning-to-rank model and it has no claimed offline quality metrics.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import Course, Learner, LearningEvent


class RecommendationEngine:
    def __init__(self, courses: list[Course]):
        self.courses = courses
        if not courses:
            raise ValueError("At least one course is required")
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        texts = [" ".join([c.title, c.description, *c.topics, *c.skills]) for c in courses]
        self.vectors = self.vectorizer.fit_transform(texts)

    @staticmethod
    def missing_prerequisites(course: Course, skills: dict) -> list[dict]:
        missing = []
        for skill, required in course.prerequisites.items():
            raw = skills.get(skill)
            # Unknown ≠ a measured score of 0; both block a prerequisite, but
            # the UI must give different next actions for each state.
            assessed = raw is not None
            current = float(raw) if assessed else None
            if current is None or current < required:
                missing.append({"skill": skill, "current": current,
                                "assessed": assessed, "required": float(required)})
        return missing

    @staticmethod
    def latest_feedback(events: list[LearningEvent]) -> dict[str, str]:
        latest: dict[str, str] = {}
        for event in sorted((e for e in events if e.event_type == "feedback"), key=lambda e: e.id):
            if event.course_id:
                if event.text_value == "clear":
                    latest.pop(event.course_id, None)
                elif event.text_value in {"helpful", "not_interested"}:
                    latest[event.course_id] = event.text_value
        return latest

    def recommend(self, learner: Learner, events: list[LearningEvent], k: int = 5) -> dict:
        skills = learner.skills or {}
        weak = [name for name, value in skills.items() if value < 65]
        goal_query = " ".join([learner.goal, *weak, *(learner.recent_topics or [])])
        similarities = cosine_similarity(self.vectorizer.transform([goal_query]), self.vectors)[0]

        # Feedback is a deterministic preference overlay, not model retraining.
        latest_feedback = self.latest_feedback(events)

        eligible, blocked = [], []
        for index, course in enumerate(self.courses):
            if course.id in (learner.completed or []):
                continue
            missing = self.missing_prerequisites(course, skills)
            if missing:
                if similarities[index] >= 0.025:
                    blocked.append({"course_id": course.id, "title": course.title,
                                    "missing_prerequisites": missing,
                                    "relevance": round(float(similarities[index]), 4)})
                continue
            if latest_feedback.get(course.id) == "not_interested":
                continue
            # Missing assessments get a neutral exploration prior (0.5), NOT
            # the maximum gap reserved for a measured score of zero.
            gap_values = [max(0, 80 - float(skills[s])) / 80
                          if skills.get(s) is not None else 0.5 for s in course.skills]
            gap = float(np.mean(gap_values)) if gap_values else 0.0
            similarity = float(similarities[index])
            if gap <= 0 or similarity < 0.02:
                continue
            # Fixed, transparent combination: not a trained learning-to-rank model.
            score = 0.75 * similarity + 0.25 * gap
            feedback_boost = 0.03 if latest_feedback.get(course.id) == "helpful" else 0.0
            score += feedback_boost  # fixed preference rule; no model retraining
            course_skills = ", ".join(course.skills)
            target_skills = [{"skill": s,
                              "current": float(skills[s]) if skills.get(s) is not None else None,
                              "assessed": skills.get(s) is not None} for s in course.skills]
            eligible.append({
                "course_id": course.id,
                "title": course.title,
                "description": course.description,
                "difficulty": course.difficulty,
                "topics": course.topics,
                "skills": course.skills,
                "prerequisites": course.prerequisites,
                "model_similarity": round(similarity, 5),
                "skill_gap_priority": round(gap, 5),
                "score": round(score, 5),
                "ranking_details": {"tfidf_similarity_weight": 0.75,
                                    "skill_gap_weight": 0.25,
                                    "feedback_boost": feedback_boost,
                                    "prerequisites_satisfied": True,
                                    "target_skills": target_skills,
                                    "preference": latest_feedback.get(course.id)},
                "explanation": f"Relevant to your {' '.join(learner.goal.split()[:2])} goal; develops {course_skills}. Prerequisites satisfied.",
                "score_origin": "tfidf_similarity_plus_fixed_business_weights",
            })
        eligible.sort(key=lambda c: (-c["score"], c["course_id"]))
        blocked.sort(key=lambda c: (-c["relevance"], c["course_id"]))
        return {
            "learner_id": learner.id,
            "goal": learner.goal,
            "ranking_method": "TF-IDF cosine similarity (ML) + fixed skill-gap weights (policy)",
            "data_origin": "synthetic_demo_only",
            "model_version": "tfidf-v2",
            "recommendations": eligible[:k],
            "blocked_courses": blocked[:6],
            "eligible_count": len(eligible),
        }

    def popularity_baseline(self, learner: Learner, learners: list[Learner], k: int = 5) -> list[dict]:
        """Synthetic demo popularity baseline from completed lists, not observed platform outcomes."""
        counts = Counter(cid for person in learners for cid in (person.completed or []))
        results = []
        for course in self.courses:
            if course.id in (learner.completed or []):
                continue
            if self.missing_prerequisites(course, learner.skills or {}):
                continue
            results.append({"course_id": course.id, "title": course.title,
                            "completed_by_demo_learners": counts[course.id]})
        results.sort(key=lambda x: (-x["completed_by_demo_learners"], x["course_id"]))
        return results[:k]
