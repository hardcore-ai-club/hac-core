import pickle
import sys
import warnings
from pathlib import Path

import mlflow
import pytest

import hac_core as hac
from hac_core import console

CONSOLE_LOG = "logs/console.log"


@pytest.fixture
def client(isolated):
    return mlflow.MlflowClient()


def console_log(client, run_id):
    return Path(client.download_artifacts(run_id, CONSOLE_LOG)).read_text(encoding="utf-8")


def test_console_capture_and_run_isolation(client, capsys):
    stdout, stderr = sys.stdout, sys.stderr
    capsys.readouterr()

    with hac.start_run("demo", run_name="baseline", tags={"custom": "yes"}) as run:
        run_id = run.info.run_id
        assert mlflow.active_run() is run
        assert run.info.run_name == "baseline"
        assert run.data.tags["custom"] == "yes"
        mlflow.log_metric("score", 0.5)
        print("first stdout")
        print("first stderr", file=sys.stderr)
        captured = capsys.readouterr()
        assert "first stdout\n" in captured.out
        assert "first stderr\n" in captured.err
        assert client.list_artifacts(run_id, "logs") == []

    assert sys.stdout is stdout and sys.stderr is stderr
    assert mlflow.active_run() is None
    saved = client.get_run(run_id)
    assert saved.info.status == "FINISHED"
    assert saved.data.metrics["score"] == 0.5
    print("between runs")

    with hac.start_run("demo") as second:
        print("second stdout")

    first_log = console_log(client, run_id)
    second_log = console_log(client, second.info.run_id)
    assert "first stdout\nfirst stderr\n" in first_log
    assert "second stdout\n" in second_log
    assert "second stdout" not in first_log
    assert "first stdout" not in second_log and "first stderr" not in second_log
    assert all("between runs" not in log for log in (first_log, second_log))
    assert sys.stdout is stdout and sys.stderr is stderr


def test_exception_is_preserved_and_logged(client):
    stdout, stderr = sys.stdout, sys.stderr
    error = RuntimeError("training failed")
    with pytest.raises(RuntimeError) as raised, hac.start_run("demo") as run:
        print("before failure")
        raise error

    assert raised.value is error
    assert sys.stdout is stdout and sys.stderr is stderr
    assert mlflow.active_run() is None
    assert client.get_run(run.info.run_id).info.status == "FAILED"
    log = console_log(client, run.info.run_id)
    assert "before failure\n" in log
    assert "Traceback (most recent call last):" in log
    assert "RuntimeError: training failed" in log


def test_capture_can_be_disabled(client, capsys):
    stdout, stderr = sys.stdout, sys.stderr
    with hac.start_run("demo", capture_logs=False) as run:
        assert mlflow.active_run() is run
        assert sys.stdout is stdout and sys.stderr is stderr
        print("uncaptured stdout")
        print("uncaptured stderr", file=sys.stderr)

    captured = capsys.readouterr()
    assert "uncaptured stdout\n" in captured.out
    assert "uncaptured stderr\n" in captured.err
    assert client.list_artifacts(run.info.run_id, "logs") == []


def test_redaction_in_split_writes_and_traceback(client, monkeypatch, tmp_path, capsys):
    config = tmp_path / ".config/hac-core/.env"
    config.parent.mkdir(parents=True)
    config.write_text(
        "CF_ACCESS_CLIENT_ID=dummy.access\nCF_ACCESS_CLIENT_SECRET=from-dotenv\n",
        encoding="utf-8",
    )
    # SQLite doesn't use Cloudflare. File values still need redaction.
    monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "")
    monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "")
    monkeypatch.setenv("KAGGLE_KEY", "env-credential")
    with pytest.raises(ValueError, match="from-dotenv"), hac.start_run("demo") as run:
        sys.stdout.write("first env-")
        sys.stdout.writelines(["credential\n", "Authorization: Bearer header-value\n"])
        print("user dummy.access")
        print("KGAT_dummy-test-token")
        print("CF-Access-Client-Secret: header-secret", file=sys.stderr)
        print('token = {"access_token":"raw-token"}')
        monkeypatch.delenv("KAGGLE_KEY")
        raise ValueError("from-dotenv")

    assert "first env-credential" in capsys.readouterr().out
    log = console_log(client, run.info.run_id)
    assert "first " in log and "ValueError" in log
    for secret in (
        "dummy.access",
        "from-dotenv",
        "env-credential",
        "header-value",
        "header-secret",
        "raw-token",
        "dummy-test-token",
    ):
        assert secret not in log


def test_long_output_keeps_complete_recent_lines(monkeypatch):
    monkeypatch.setattr(console, "_LIMIT", 128)
    tail = console._Tail()
    for _ in range(1000):
        tail.write("epoch 1\n")
    assert len(tail.data) <= 2 * console._LIMIT
    tail.write("password=" + "秘密" * 1000 + "\n最終行\n")
    result = tail.finish(set())
    assert "truncated" in result and result.endswith("最終行\n")
    assert "秘密" not in result and "epoch" not in result


@pytest.mark.parametrize("separator", ["\n", "\r", "\r\n"])
def test_limit_on_line_boundary(monkeypatch, separator):
    latest = "最新\r\nの行"
    monkeypatch.setattr(console, "_LIMIT", len(latest.encode()))
    tail = console._Tail()
    tail.write("older output" + separator)
    tail.write(latest)
    assert tail.finish(set()).endswith("\n" + latest)


def test_upload_failure_is_secondary(client, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("sensitive response")

    monkeypatch.setattr(mlflow, "log_text", fail)
    original = sys.stdout, sys.stderr
    with (
        pytest.warns(RuntimeWarning, match="console.log") as caught,
        hac.start_run("demo") as run,
    ):
        print("done")
    assert client.get_run(run.info.run_id).info.status == "FINISHED"
    assert all("sensitive response" not in str(item.message) for item in caught)
    with (
        pytest.warns(RuntimeWarning, match="console.log"),
        pytest.raises(LookupError, match="training"),
        hac.start_run("demo") as failed,
    ):
        raise LookupError("training")
    assert client.get_run(failed.info.run_id).info.status == "FAILED"
    assert (sys.stdout, sys.stderr) == original
    assert mlflow.active_run() is None

    # A tracking outage can affect both artifact upload and MLflow's status update.
    monkeypatch.setattr(mlflow.MlflowClient, "set_terminated", fail)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(LookupError, match="original"), hac.start_run("demo"):
            raise LookupError("original")
    assert mlflow.active_run() is None


def test_manual_end_run(client, monkeypatch, tmp_path):
    config = tmp_path / ".config/hac-core/.env"
    config.parent.mkdir(parents=True)
    config.write_text("KAGGLE_KEY=another-test-token\n", encoding="utf-8")
    monkeypatch.setenv("HF_TOKEN", "dummy-test-token")
    original = sys.stdout, sys.stderr
    run = hac.start_run("demo")
    try:
        assert isinstance(run, mlflow.ActiveRun)
        assert mlflow.active_run().info.run_id == run.info.run_id
        assert b"test-token" not in pickle.dumps(run)
        assert "test-token" not in str(vars(run))
        assert (sys.stdout, sys.stderr) == original
        mlflow.log_metric("score", 1.0)
    finally:
        mlflow.end_run()
    assert client.get_run(run.info.run_id).data.metrics["score"] == 1.0
    assert not client.list_artifacts(run.info.run_id, "logs")
