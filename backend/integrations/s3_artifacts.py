"""Publish an allowlisted aggregate report + manifest metadata to private S3, opt-in only."""
from __future__ import annotations
import argparse
import hashlib
import re
from pathlib import Path
from .research_export import bundle_bytes, export_bundle


def publish(report: Path, manifest: Path, *, bucket: str, prefix: str = "skilltrellis/research",
            expected_owner: str | None = None, commit: bool = False, client=None) -> dict:
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket):
        raise ValueError("Provide a valid S3 bucket name")
    if not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", prefix):
        raise ValueError("Invalid artifact prefix")
    bundle = export_bundle(report, manifest)
    body = bundle_bytes(bundle)
    digest = hashlib.sha256(body).hexdigest()
    key = f"{prefix}/{bundle['model_version']}/{digest}/aggregate_research.json"
    result = {"status": "dry_run", "bucket": bucket, "key": key, "bytes": len(body), "sha256": digest}
    if not commit:
        return result  # no AWS client created, no network, no credentials needed
    if not expected_owner or not re.fullmatch(r"[0-9]{12}", expected_owner):
        raise ValueError("--commit requires the expected 12-digit AWS bucket owner account")
    if client is None:
        import boto3
        client = boto3.client("s3")  # standard credential provider chain; no secrets in code
    client.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/json",
                      ServerSideEncryption="AES256", ExpectedBucketOwner=expected_owner,
                      Metadata={"sha256": digest})
    result["status"] = "uploaded"
    return result


def main() -> None:
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=Path("reports/cf_experiment.json"))
    p.add_argument("--manifest", type=Path, default=Path("models/item_cf.manifest.json"))
    p.add_argument("--bucket", required=True)
    p.add_argument("--prefix", default="skilltrellis/research")
    p.add_argument("--expected-owner")
    p.add_argument("--commit", action="store_true", help="Explicitly authorize S3 write after checking data-use terms and private bucket settings")
    a = p.parse_args()
    print(json.dumps(publish(a.report, a.manifest, bucket=a.bucket, prefix=a.prefix,
                             expected_owner=a.expected_owner, commit=a.commit), indent=2))


if __name__ == "__main__":
    main()
