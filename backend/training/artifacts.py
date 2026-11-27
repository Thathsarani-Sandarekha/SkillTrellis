"""Minimal, local, deterministic model research manifests (not a registry service)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def version_for_run(*, input_sha256: str, train_end: str, valid_end: str,
                    k: int, shrinkage: float, max_neighbors: int) -> str:
    """Stable experiment ID for identical normalized data, split and settings."""
    spec = {
        "method": "shrunken_cosine_itemcf_v1", "input_sha256": input_sha256,
        "train_end": train_end, "valid_end": valid_end,
        "k": k, "shrinkage": shrinkage, "max_neighbors": max_neighbors,
    }
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()
    return f"itemcf-{digest[:16]}"


def catalog_overlap(item_ids: list[str], catalog_path: Path) -> dict:
    """Check identifier overlap only; matching IDs alone never authorize serving."""
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(catalog, list) or not all(
        isinstance(item, dict) and isinstance(item.get("id"), str) for item in catalog
    ):
        raise ValueError("Course catalog must be a list with string ID fields")
    live_ids = {item["id"] for item in catalog}
    research_ids = set(item_ids)
    overlap = len(live_ids & research_ids)
    return {
        "demo_catalog_courses": len(live_ids),
        "research_catalog_courses": len(research_ids),
        "shared_course_ids": overlap,
        "all_demo_course_ids_in_research_model": bool(live_ids) and live_ids <= research_ids,
        "serving_ready": False,
        "status": "offline_only_identifiers_disjoint" if overlap == 0
        else "offline_only_additional_validations_required",
        "reason": "IDs and eligibility/course metadata must be validated before model promotion; "
                  "a research enrollment model cannot bypass live prerequisite rules.",
    }
