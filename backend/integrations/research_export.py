"""Allowlisted aggregate research exports. Never send enrollment rows or model binaries."""
from __future__ import annotations
import hashlib
import json
import math
import re
from pathlib import Path

METRICS = ("evaluable_users", "precision_at_k", "recall_at_k", "ndcg_at_k",
           "catalog_coverage", "p50_latency_ms", "p95_latency_ms", "warm_users", "cold_users",
           *(f"{cohort}_user_{metric}_at_k" for cohort in ("cold", "warm")
             for metric in ("precision", "recall", "ndcg")))


def numbers(obj: dict, keys: tuple[str, ...]) -> dict:
    return {key: obj[key] for key in keys if key in obj and
            (obj[key] is None or (type(obj[key]) in (int, float) and math.isfinite(obj[key])))}


def export_bundle(report_path: Path, manifest_path: Path) -> dict:
    """Validate report/manifest association and export only fixed names and numeric fields."""
    raw = report_path.read_bytes()
    report, manifest = json.loads(raw), json.loads(manifest_path.read_text(encoding="utf-8"))
    version = report.get("model_version", "")
    source = report.get("source")
    if (report.get("status") != "offline_cf_research_only" or
        report.get("is_real_learning_outcome") is not False or
        report.get("serving_status") != "offline_research_only_not_deployed" or
        source not in ("synthetic_fixture", "operator_supplied_mooccubex") or
        not isinstance(version, str) or not re.fullmatch(r"itemcf-[0-9a-f]{16}", version)):
        raise ValueError("Expected a versioned offline Item-CF research report")
    if (manifest.get("model_version") != version or manifest.get("source") != source or
        manifest.get("report_sha256") != hashlib.sha256(raw).hexdigest() or
        manifest.get("artifact_sha256") != report.get("model_artifact_sha256")):
        raise ValueError("Report and manifest do not match; use files from the same training run")
    fingerprint = report.get("model_artifact_sha256", "")
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("Invalid model artifact fingerprint")
    windows = {}
    for name in ("validation", "test"):
        window = report["windows"][name]
        windows[name] = {
            **numbers(window, ("evaluable_users", "excluded_unknown_catalog_positives", "warm_users", "cold_users")),
            "catalog_eligibility": numbers(window["catalog_eligibility"], (
                "positive_events_in_training_catalog", "positive_events_new_to_training_catalog",
                "new_item_positive_fraction", "users_with_only_new_item_positives")),
            "methods": {method: numbers(window["methods"][method], METRICS)
                        for method in ("popularity", "item_cf")},
        }
    return {"schema_version": "aggregate-research-v1", "model_version": version, "source": source,
            "serving_status": "offline_research_only_not_deployed", "is_real_learning_outcome": False,
            "new_course_cold_start_evaluated": False,
            "manifest": {"model_type": "shrunken_cosine_itemcf_v1", "artifact_sha256": fingerprint,
                         "report_sha256": hashlib.sha256(raw).hexdigest()},
            "hyperparameters": numbers(report["hyperparameters"], ("k", "shrinkage", "max_neighbors")),
            **numbers(report, ("training_users", "training_events", "training_catalog_size")),
            "windows": windows}


def bundle_bytes(bundle: dict) -> bytes:
    return (json.dumps(bundle, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
