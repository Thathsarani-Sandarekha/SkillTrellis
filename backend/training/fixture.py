"""Deterministic artificial course-enrollment fixture for CI, NOT a real evaluation."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

TRACKS = [
    ("ai", ["python", "sql", "statistics", "ml", "deep-learning"]),
    ("cloud", ["linux", "networking", "aws", "terraform", "kubernetes"]),
    ("web", ["html", "javascript", "react", "node", "fastapi"]),
]


def write_fixture(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["learner_id", "course_id", "occurred_at"])
        for group, courses in TRACKS:
            for i in range(40):
                uid = f"fixture-{group}-{i:02d}"
                # Repeatable artificial trajectories with several mentor users
                # exposing future targets BEFORE the training cutoff.
                study = [
                    (courses[0], datetime(2025, 1, 5, tzinfo=timezone.utc) + timedelta(minutes=i)),
                    (courses[1], datetime(2025, 1, 12, tzinfo=timezone.utc) + timedelta(minutes=i)),
                    (courses[2], datetime(2025, 1, 19, tzinfo=timezone.utc) + timedelta(minutes=i)),
                ]
                if i < 10:
                    study += [
                        (courses[3], datetime(2025, 1, 22, tzinfo=timezone.utc) + timedelta(minutes=i)),
                        (courses[4], datetime(2025, 1, 25, tzinfo=timezone.utc) + timedelta(minutes=i)),
                    ]
                else:
                    study += [
                        (courses[3], datetime(2025, 2, 10, tzinfo=timezone.utc) + timedelta(minutes=i)),
                        (courses[4], datetime(2025, 3, 10, tzinfo=timezone.utc) + timedelta(minutes=i)),
                    ]
                for cid, ts in study:
                    writer.writerow([uid, cid, ts.isoformat()])
    return path


if __name__ == "__main__":
    p = write_fixture(Path("data/training/enrollments.synthetic.csv"))
    print(f"Artificial smoke fixture generated: {p}")
