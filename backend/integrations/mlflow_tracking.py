"""Optional MLflow tracking of aggregate offline research; no raw data or model upload."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
from urllib.parse import urlparse
from .research_export import export_bundle


def track_report(report: Path, manifest: Path, *, uri: str | None = None,
                 allow_remote: bool = False) -> str:
    bundle = export_bundle(report, manifest)
    default = Path(__file__).resolve().parents[1] / "mlflow.db"
    uri = uri or os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{default.as_posix()}"
    scheme = urlparse(uri).scheme
    if scheme not in ("sqlite", "file", "") and not allow_remote:
        raise ValueError("Remote MLflow requires explicit --allow-remote-tracking and data-use approval")
    import mlflow  # optional dependency, no import on normal serving path
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("skilltrellis-offline-itemcf")
    with mlflow.start_run(run_name=bundle["model_version"]) as run:
        mlflow.set_tags({"model_version": bundle["model_version"], "source": bundle["source"],
                         "serving_status": bundle["serving_status"], "target": "historical_enrollment_not_learning_outcome"})
        mlflow.log_params(bundle["hyperparameters"])
        counts = {key: bundle[key] for key in ("training_users", "training_events", "training_catalog_size") if key in bundle}
        mlflow.log_metrics(counts)
        for name, window in bundle["windows"].items():
            for method, metrics in window["methods"].items():
                mlflow.log_metrics({f"{name}.{method}.{key}": value for key, value in metrics.items() if value is not None})
        mlflow.log_dict(bundle, "aggregate_research.json")
        return run.info.run_id


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=Path("reports/cf_experiment.json"))
    p.add_argument("--manifest", type=Path, default=Path("models/item_cf.manifest.json"))
    p.add_argument("--tracking-uri")
    p.add_argument("--allow-remote-tracking", action="store_true")
    a = p.parse_args()
    print("MLflow run:", track_report(a.report, a.manifest, uri=a.tracking_uri, allow_remote=a.allow_remote_tracking))


if __name__ == "__main__":
    main()
