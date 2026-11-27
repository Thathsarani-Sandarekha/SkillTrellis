from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from integrations.research_export import export_bundle, bundle_bytes
from integrations.mlflow_tracking import track_report
from integrations.s3_artifacts import publish
from training import run


@pytest.fixture
def files(tmp_path, monkeypatch):
    report = tmp_path / 'report.json'
    model = tmp_path / 'model.joblib'
    fixture = Path(__file__).resolve().parents[1] / 'data/training/enrollments.synthetic.csv'
    monkeypatch.setattr(sys, 'argv', ['training.run', '--events', str(fixture), '--origin', 'synthetic_fixture',
        '--train-end', '2025-01-31T23:59:59Z', '--valid-end', '2025-02-28T23:59:59Z',
        '--output', str(report), '--model-path', str(model)])
    run.main()
    return report, model.with_suffix('.manifest.json')


def test_export_uses_only_allowlisted_fields(files):
    report, manifest = files
    raw = json.loads(report.read_text())
    raw['preparation_metadata'] = {'learner_id': 'private-learner', 'secret': 'private-salt'}
    raw['windows']['test']['methods']['item_cf']['extra_private'] = 'private-text'
    report.write_text(json.dumps(raw))
    m = json.loads(manifest.read_text()); m['report_sha256'] = hashlib.sha256(report.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(m))
    bundle = export_bundle(report, manifest)
    data = bundle_bytes(bundle)
    assert b'private' not in data
    assert bundle['is_real_learning_outcome'] is False
    assert bundle['windows']['test']['methods']['item_cf']['ndcg_at_k'] == 1.0


def test_mismatched_report_rejected(files):
    report, manifest = files
    report.write_bytes(report.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='do not match'):
        export_bundle(report, manifest)


def test_s3_dry_run_never_calls_client(files):
    client = MagicMock()
    result = publish(*files, bucket='skilltrellis-example', client=client)
    assert result['status'] == 'dry_run'
    client.put_object.assert_not_called()
    with pytest.raises(ValueError, match='expected'):
        publish(*files, bucket='skilltrellis-example', commit=True, client=client)
    client.put_object.assert_not_called()


def test_s3_encrypted_upload_contract(files):
    boto3 = pytest.importorskip('boto3')
    from botocore.stub import Stubber
    client = boto3.client('s3', region_name='us-east-1', aws_access_key_id='test', aws_secret_access_key='test')
    plan = publish(*files, bucket='skilltrellis-example')
    expected = {'Bucket': plan['bucket'], 'Key': plan['key'], 'Body': bundle_bytes(export_bundle(*files)),
                'ContentType': 'application/json', 'ServerSideEncryption': 'AES256',
                'ExpectedBucketOwner': '123456789012', 'Metadata': {'sha256': plan['sha256']}}
    with Stubber(client) as stub:
        stub.add_response('put_object', {}, expected)
        assert publish(*files, bucket=plan['bucket'], commit=True, expected_owner='123456789012', client=client)['status'] == 'uploaded'
        stub.assert_no_pending_responses()


def test_mlflow_adapter_contract(files, monkeypatch):
    m = MagicMock()
    m.start_run.return_value.__enter__.return_value = SimpleNamespace(info=SimpleNamespace(run_id='test-run'))
    monkeypatch.setitem(sys.modules, 'mlflow', m)
    assert track_report(*files, uri='sqlite:///test.db') == 'test-run'
    m.set_experiment.assert_called_once_with('skilltrellis-offline-itemcf')
    assert m.log_dict.call_args.args[1] == 'aggregate_research.json'
    assert m.log_params.call_args.args[0]['k'] == 5
    assert any('test.item_cf.ndcg_at_k' in call.args[0] for call in m.log_metrics.call_args_list)


def test_remote_tracking_requires_opt_in(files):
    with pytest.raises(ValueError, match='Remote MLflow'):
        track_report(*files, uri='https://remote.example')


def test_real_mlflow_local_storage(files, tmp_path, monkeypatch):
    mlflow = pytest.importorskip('mlflow')
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    run_id = track_report(*files, uri=uri)
    tracking = mlflow.tracking.MlflowClient(tracking_uri=uri)
    result = tracking.get_run(run_id)
    assert result.data.metrics['test.item_cf.ndcg_at_k'] == 1.0
    assert result.data.tags['source'] == 'synthetic_fixture'
    assert any(x.path == 'aggregate_research.json' for x in tracking.list_artifacts(run_id))


def test_ready_and_request_logging(client, monkeypatch):
    from app import logging_config
    log = MagicMock()
    monkeypatch.setattr(logging_config, 'logger', log)
    assert client.get('/ready').json()['status'] == 'ready'
    assert client.get('/api/v1/recommendations/maya?private=secret').status_code == 200
    payload = json.loads(log.log.call_args.args[1])
    assert payload['route'] == '/api/v1/recommendations/{learner_id}'
    assert 'maya' not in json.dumps(payload) and 'secret' not in json.dumps(payload)
    assert payload['status'] == 200 and payload['duration_ms'] >= 0


def test_readiness_unavailable(client):
    from app.main import app
    from app.database import get_db
    def broken():
        db = MagicMock()
        db.execute.side_effect = RuntimeError('secret database error')
        yield db
    app.dependency_overrides[get_db] = broken
    response = client.get('/ready')
    assert response.status_code == 503
    assert 'secret' not in response.text
