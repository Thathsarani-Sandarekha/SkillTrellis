"""Train/evaluate standalone item-item CF model with dated enrollment input.

Example (in backend/):
  python -m training.run --events data/training/enrollments.synthetic.csv \
    --origin synthetic_fixture --train-end 2025-01-31T23:59:59Z \
    --valid-end 2025-02-28T23:59:59Z

For actual operator-supplied data, prepare MOOCCubeX user.json first; do not
call synthetic smoke benchmarks real educational outcomes.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib

from .experiment import load_events, parse_ts, run_experiment, sha256_file
from .artifacts import version_for_run, catalog_overlap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--origin", choices=["synthetic_fixture", "operator_supplied_mooccubex"], required=True)
    parser.add_argument("--train-end", default=None, help="ISO-8601 timestamp with UTC offset")
    parser.add_argument("--valid-end", default=None, help="ISO-8601 timestamp with UTC offset")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--shrinkage", type=float, default=10.0)
    parser.add_argument("--max-neighbors", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("reports/cf_experiment.json"))
    parser.add_argument("--model-path", type=Path, default=Path("models/item_cf.joblib"))
    parser.add_argument("--mlflow", action="store_true", help="Opt-in aggregate MLflow tracking after local artifacts are saved")
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument("--allow-remote-tracking", action="store_true")
    args = parser.parse_args()
    events = load_events(args.events)
    meta_path = args.events.with_suffix(args.events.suffix + ".metadata.json")
    if args.origin == "operator_supplied_mooccubex":
        if not meta_path.exists():
            parser.error("Public-source runs require the metadata from training.prepare")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if metadata.get("output_sha256") != sha256_file(args.events):
            parser.error("Enrollment file hash does not match preparation metadata")
    else:
        metadata = None
    model, report = run_experiment(
        events, train_end=parse_ts(args.train_end) if args.train_end else None,
        valid_end=parse_ts(args.valid_end) if args.valid_end else None,
        k=args.k, shrinkage=args.shrinkage, max_neighbors=args.max_neighbors,
        source=args.origin,
    )
    report["normalized_input_sha256"] = sha256_file(args.events)
    report["preparation_metadata"] = metadata
    source_hash = report["normalized_input_sha256"]
    report["model_version"] = version_for_run(
        input_sha256=source_hash, train_end=report["model_cutoff"],
        valid_end=report["validation_cutoff"], k=args.k,
        shrinkage=args.shrinkage, max_neighbors=args.max_neighbors,
    )
    catalog_path = Path(__file__).resolve().parents[1] / "data" / "catalog.json"
    report["serving_compatibility"] = catalog_overlap(model.item_ids, catalog_path)
    report["serving_status"] = "offline_research_only_not_deployed"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    # Save locally generated artifacts only. Never load untrusted joblib files.
    joblib.dump(model, args.model_path)
    report["model_artifact_sha256"] = sha256_file(args.model_path)
    report["experiment_report_created_at_utc"] = datetime.now(timezone.utc).isoformat()
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "schema_version": "1.0",
        "model_version": report["model_version"],
        "model_type": "shrunken_cosine_itemcf_v1",
        "serving_status": report["serving_status"],
        "input_sha256": source_hash,
        "artifact_sha256": report["model_artifact_sha256"],
        "report_sha256": sha256_file(args.output),
        "source": args.origin,
        "train_end": report["model_cutoff"],
        "valid_end": report["validation_cutoff"],
        "training_users": report["training_users"],
        "training_events": report["training_events"],
        "training_catalog_size": report["training_catalog_size"],
        "hyperparameters": report["hyperparameters"],
        "serving_compatibility": report["serving_compatibility"],
        "created_at_utc": report["experiment_report_created_at_utc"],
    }
    manifest_path = args.model_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.mlflow:
        from integrations.mlflow_tracking import track_report
        try:
            run_id = track_report(args.output, manifest_path, uri=args.mlflow_uri,
                                  allow_remote=args.allow_remote_tracking)
        except Exception as exc:
            # Do not expose credential-bearing URLs or provider exception text.
            parser.exit(1, f"Local training artifacts saved; optional MLflow tracking failed ({type(exc).__name__}). Retry using integrations.mlflow_tracking.\n")
        print(f"MLflow run: {run_id}")
    print(f"Model version: {report['model_version']}")
    print(f"Manifest: {manifest_path} (offline research only)")
    print(f"Experiment report: {args.output}")
    print(f"Model artifact: {args.model_path} (offline research only; NOT wired into dashboard)")
    print(f"Source: {report['source_description']}")
    for label, window in report["windows"].items():
        eligibility = window["catalog_eligibility"]
        print(f"{label}: {window['evaluable_users']} evaluable learners; "
              f"{window['excluded_unknown_catalog_positives']} new-item positives excluded "
              f"({eligibility['new_item_positive_fraction']:.1%} of first-enrollment positives); "
              f"{eligibility['users_with_only_new_item_positives']} learners ONLY have new-item positives")
        for name, values in window["methods"].items():
            print(f"  {name:12} NDCG@{args.k}={values['ndcg_at_k']} "
                  f"Recall@{args.k}={values['recall_at_k']} "
                  f"Coverage={values['catalog_coverage']}")


if __name__ == "__main__":
    main()
