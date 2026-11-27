"""Create deterministic, plainly SYNTHETIC timestamped records for pipeline tests.

These records represent no actual students or platform outcomes. They are not
suitable evidence of recommendation lift or model quality in a real population.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "evaluation"


def build_fixture(out_dir: Path = DATA_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    people: list[dict] = []
    events: list[dict] = []

    def event(user: str, when: str, kind: str, course: str = "", skill: str = "", value: str = ""):
        events.append({"learner_id": user, "occurred_at": f"{when}T12:00:00Z", "event_type": kind,
                       "course_id": course, "skill": skill, "numeric_value": value,
                       "text_value": ""})

    for i in range(1, 13):
        u = f"ai-{i:02d}"
        people.append({"learner_id": u, "created_at": "2026-01-03T10:00:00Z",
                       "goal": "AI Engineer machine learning Python statistics data science SQL LLM",
                       "initial_skills": {"python": 78 + i % 8, "statistics": 25 + i % 15,
                                          "sql": 20 + i % 12, "machine learning": 10, "pandas": 10, "llm": 20},
                       "recent_topics": ["python", "machine learning"]})
        if i <= 8:
            event(u, f"2026-01-{8+i:02d}", "completed", "python-basics")
        event(u, f"2026-02-{7+i:02d}", "completed", "stats-foundations" if i % 2 else "sql-basics")
        if i % 3 == 0:
            event(u, "2026-02-25", "assessment", skill="statistics", value="72")
        event(u, f"2026-03-{7+i:02d}", "completed",
              "ml-foundations" if i % 3 == 0 else ("llm-apps" if i % 2 else "pandas-data"))

    for i in range(1, 13):
        u = f"cloud-{i:02d}"
        people.append({"learner_id": u, "created_at": "2026-01-03T10:00:00Z",
                       "goal": "Cloud Engineer AWS Linux networking containers DevOps infrastructure",
                       "initial_skills": {"linux": 75 + i % 10, "networking": 68 + i % 9,
                                          "cloud": 20 + i % 13, "aws": 12, "docker": 20, "devops": 5},
                       "recent_topics": ["cloud computing"]})
        if i <= 8:
            event(u, f"2026-01-{8+i:02d}", "completed", "linux-basics")
        event(u, f"2026-02-{7+i:02d}", "completed", "cloud-intro" if i % 2 else "docker")
        if i % 3 == 0:
            event(u, "2026-02-25", "assessment", skill="cloud", value="74")
        event(u, f"2026-03-{7+i:02d}", "completed",
              "aws-fundamentals" if i % 3 == 0 else ("devops-tools" if i % 2 else "iac-intro"))

    for i in range(1, 13):
        u = f"backend-{i:02d}"
        people.append({"learner_id": u, "created_at": "2026-01-03T10:00:00Z",
                       "goal": "Backend Software Engineer Python REST APIs databases SQL Docker",
                       "initial_skills": {"python": 72 + i % 10, "sql": 25 + i % 12,
                                          "linux": 70, "backend": 10, "docker": 12},
                       "recent_topics": ["software engineering", "python"]})
        if i <= 8:
            event(u, f"2026-01-{8+i:02d}", "completed", "python-basics")
        event(u, f"2026-02-{7+i:02d}", "completed", "fastapi" if i % 2 else "sql-basics")
        if i % 3 == 0:
            event(u, "2026-02-25", "assessment", skill="sql", value="75")
        event(u, f"2026-03-{7+i:02d}", "completed",
              "sql-analytics" if i % 3 == 0 else ("docker" if i % 2 else "pandas-data"))

    ppath = out_dir / "profiles.synthetic.json"
    epath = out_dir / "events.synthetic.csv"
    ppath.write_text(json.dumps(people, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with epath.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["learner_id", "occurred_at", "event_type", "course_id",
                                                 "skill", "numeric_value", "text_value"])
        writer.writeheader()
        writer.writerows(sorted(events, key=lambda e: (e["occurred_at"], e["learner_id"])))
    return ppath, epath


if __name__ == "__main__":
    p, e = build_fixture()
    print(f"Wrote synthetic-only fixtures: {p} and {e}")
