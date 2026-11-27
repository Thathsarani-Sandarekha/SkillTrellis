"""Stream public MOOCCubeX user.json into minimal timestamped enrollment CSV.

Supports UTF-8 JSON arrays and NDJSON (one user object per line). Source user
IDs are replaced with a salted SHA256 pseudonym; names and demographic fields
are never copied. Course IDs remain unchanged so model inputs can be joined to
course metadata later. This is a data transformation, not permission to publish
raw learner-level data. See docs/DATA.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


def stream_objects(path: Path) -> Iterator[dict]:
    """Iterate JSON array or newline-delimited objects without loading full file."""
    with path.open("r", encoding="utf-8-sig") as handle:
        first = handle.read(1)
        while first and first.isspace():
            first = handle.read(1)
        if first == "{":
            # Source is JSON Lines: each line is one complete JSON object.
            for raw in [first + handle.readline()]:
                if raw.strip():
                    yield json.loads(raw)
            for raw in handle:
                if raw.strip():
                    yield json.loads(raw)
            return
        if first != "[":
            raise ValueError("Source must be a JSON array or one JSON object per line")
        decoder = json.JSONDecoder()
        buffer = ""
        closed = False
        while True:
            # Parse one item, preserving the unconsumed suffix on partial chunks.
            buffer = buffer.lstrip()
            if buffer.startswith(","):
                buffer = buffer[1:].lstrip()
            if buffer.startswith("]"):
                closed = True
                if buffer[1:].strip() or handle.read().strip():
                    raise ValueError("Unexpected content after closing JSON array")
                break
            try:
                obj, consumed = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                chunk = handle.read(65536)
                if not chunk:
                    raise ValueError("Malformed or incomplete JSON array") from None
                buffer += chunk
                continue
            if not isinstance(obj, dict):
                raise ValueError("Every user array member must be a JSON object")
            yield obj
            buffer = buffer[consumed:]
            # A nonseparator token between objects will be rejected on the next parse.
        if not closed:
            raise ValueError("JSON array was not closed")


def normalize_timestamp(raw: str) -> str:
    """MOOCCubeX time fields often have no offset; adopt UTC consistently.

    This is a *declared interpretation*, not evidence the actual source uses UTC.
    Chronological ordering within one unambiguous source timezone is retained.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Missing or invalid enrollment timestamp: {raw!r}")
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Unparseable enrollment timestamp: {raw!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def include_user(user_id: str, sample_fraction: float, seed: str) -> bool:
    if not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction must be within (0, 1]")
    if sample_fraction == 1:
        return True
    key = hashlib.sha256(f"{seed}|{user_id}".encode()).digest()
    return int.from_bytes(key[:8], "big") / (2**64) < sample_fraction


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for chunk in iter(lambda: reader.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert(source: Path, output: Path, *, sample_fraction: float = 0.05,
            seed: str = "skilltrellis-2026", salt: str = "skilltrellis-private") -> dict:
    if not source.exists():
        raise FileNotFoundError(source)
    if not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction must be within (0, 1]")
    if source.resolve() == output.resolve():
        raise ValueError("Output cannot overwrite the input")
    if not salt or salt == "skilltrellis-private":
        # Still pseudonymize by default, but make the nonprivate default obvious.
        salt_warning = "DEFAULT SALT IS PUBLIC; change --salt for private pseudonyms"
    else:
        salt_warning = None
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"raw_users": 0, "sampled_users": 0, "written_enrollments": 0,
              "missing_timestamp": 0, "duplicate_user_course": 0}
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["learner_id", "course_id", "occurred_at"])
        writer.writeheader()
        for profile in stream_objects(source):
            counts["raw_users"] += 1
            uid = str(profile.get("id", ""))
            if not uid:
                raise ValueError("Profile missing id")
            if not include_user(uid, sample_fraction, seed):
                continue
            counts["sampled_users"] += 1
            course_ids = profile.get("course_order") or []
            times = profile.get("enroll_time") or []
            if not isinstance(course_ids, list) or not isinstance(times, list) or len(course_ids) != len(times):
                raise ValueError(f"Non-parallel course_order/enroll_time for user {uid!r}")
            earliest = {}
            for cid, raw_time in zip(course_ids, times):
                # MOOCCubeX uses integer course IDs. Normalize them to CSV-safe
                # strings before applying the existing enrollment validation.
                # bool is an int subclass but is not a valid course identifier.
                if isinstance(cid, int) and not isinstance(cid, bool):
                    cid = str(cid)
                if not isinstance(cid, str) or not cid:
                    continue
                if not raw_time:
                    counts["missing_timestamp"] += 1
                    continue
                timestamp = normalize_timestamp(raw_time)
                if cid in earliest:
                    counts["duplicate_user_course"] += 1
                    earliest[cid] = min(earliest[cid], timestamp)
                else:
                    earliest[cid] = timestamp
            pseudonym = "learner_" + hashlib.sha256(f"{salt}|{uid}".encode()).hexdigest()[:24]
            for cid, timestamp in sorted(earliest.items(), key=lambda t: (t[1], t[0])):
                writer.writerow({"learner_id": pseudonym, "course_id": cid,
                                 "occurred_at": timestamp})
                counts["written_enrollments"] += 1
    metadata = {
        "schema": "learner_id,course_id,occurred_at",
        "declared_source": "MOOCCubeX entities/user.json; supplied by operator, not independently authenticated",
        "source_url": "https://lfs.aminer.cn/misc/moocdata/data/mooccube2/entities/user.json",
        "source_sha256": sha256_file(source),
        "output_sha256": sha256_file(output),
        "selection": "deterministic hash of user ID; not a representative sample of US learners",
        "sample_fraction": sample_fraction,
        "seed": seed,
        "timezone_assumption": "Naive source timestamps interpreted as UTC (unverified)",
        "signal": "course enrollments only; not completion or learning outcomes",
        "salt_warning": salt_warning,
        "counts": counts,
    }
    metadata_path = output.with_suffix(output.suffix + ".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="MOOCCubeX entities/user.json")
    parser.add_argument("--output", type=Path, default=Path("data/external/mooccubex_enrollments.csv"))
    parser.add_argument("--sample-fraction", type=float, default=0.05)
    parser.add_argument("--seed", default="skilltrellis-2026")
    parser.add_argument("--salt", default="skilltrellis-private")
    args = parser.parse_args()
    report = convert(args.source, args.output, sample_fraction=args.sample_fraction,
                     seed=args.seed, salt=args.salt)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
