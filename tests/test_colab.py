import argparse
import io
import json
import os
import signal
import subprocess
import tarfile
from pathlib import Path

import pytest
import requests

from hac_core import _colab_run, colab, datasets

SCRIPT = Path("experiments/example/run.py")
ARGS = ["", "spaces ' and $shell;\ncharacters", "--hac"]
COMMIT = "a" * 40


def archive_with(name, kind=tarfile.REGTYPE):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        if name != "project/other.py" and name != f"project/{SCRIPT}":
            archive.addfile(tarfile.TarInfo(f"project/{SCRIPT}"))
        entry = tarfile.TarInfo(name)
        entry.type = kind
        archive.addfile(entry)
    return output.getvalue()


@pytest.mark.parametrize(
    "name, kind",
    [
        ("project/../run.py", tarfile.REGTYPE),
        ("/project/run.py", tarfile.REGTYPE),
        (f"project/{SCRIPT}", tarfile.SYMTYPE),
        ("project/other.py", tarfile.REGTYPE),
        ("project/.env", tarfile.REGTYPE),
        ("project/client_secret_2.json", tarfile.REGTYPE),
    ],
)
def test_archive_rejects_unsafe_or_missing_script(monkeypatch, name, kind):
    monkeypatch.setattr(
        colab, "command", lambda *a, **kw: argparse.Namespace(stdout=archive_with(name, kind))
    )
    with pytest.raises(ValueError):
        colab.project_archive(COMMIT, SCRIPT)


@pytest.mark.skipif(not hasattr(signal, "pthread_sigmask"), reason="POSIX signals required")
@pytest.mark.parametrize("failure", [None, "new", "archive", "interrupt", "stop"])
def test_launcher(monkeypatch, capsys, failure):
    monkeypatch.setenv("PYTHONPATH", ".")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "local-only")
    monkeypatch.setattr(datasets, "short_token", lambda: pytest.fail("No --data"))
    archive = archive_with(f"project/{SCRIPT}")
    calls = []

    def run(argv, **kwargs):
        stdout = None
        status = 0
        if argv[0] == "git":
            stdout = COMMIT + "\n\n" if argv[1] == "rev-parse" else archive
        elif argv[0] == "colab":
            assert "KAGGLE_API_TOKEN" not in kwargs["env"]
            step = argv[3]
            if step == "ssh":
                assert Path(kwargs["cwd"]) == Path(argv[7]).parent
                assert kwargs["env"]["PYTHONSAFEPATH"] == "1"
                assert "PYTHONPATH" not in kwargs["env"]
                step = "archive" if argv[9] == "tar" else "train"
            calls.append((step, argv, kwargs.get("input")))
            if step == "train" and failure == "interrupt":
                raise KeyboardInterrupt
            if step == failure or step == "train" and failure is None:
                status = 17
        return subprocess.CompletedProcess(argv, status, stdout)

    monkeypatch.setattr(colab.metadata, "experiment_name", lambda: "example", raising=False)
    drive_credentials = {
        "client_id": "client",
        "client_secret": "dummy-drive-secret",
        "refresh_token": "dummy-refresh-token",
    }
    monkeypatch.setattr(
        colab,
        "credentials",
        lambda: {"env": {"KEY": "dummy-secret"}, "drive_credentials": drive_credentials},
    )
    monkeypatch.setattr(subprocess, "run", run)
    args = argparse.Namespace(gpu=None, auth="adc", hac=True, data=None, script=SCRIPT, args=ARGS)
    if failure in ("new", "archive"):
        with pytest.raises(RuntimeError, match="exit 17"):
            colab.run(args)
    elif failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            colab.run(args)
    else:
        assert colab.run(args) == 17

    expected = ["new", "archive", "train", "stop"]
    if failure in ("new", "archive"):
        expected = expected[: expected.index(failure) + 1] + ["stop"]
    assert [step for step, _, _ in calls] == expected
    assert len({argv[5] for _, argv, _ in calls}) == 1
    for step, argv, stdin in calls:
        assert "dummy-secret" not in str(argv)
        assert "dummy-drive-secret" not in str(argv)
        assert "dummy-refresh-token" not in str(argv)
        if step == "archive":
            assert stdin == archive
        if step == "train":
            assert all(arg not in argv for arg in ARGS)
            assert "kaggle_token" not in json.loads(stdin)
            assert json.loads(stdin)["argv"] == [SCRIPT.as_posix(), *ARGS]
            assert json.loads(stdin)["env"] == {"KEY": "dummy-secret"}
            assert json.loads(stdin)["drive_credentials"] == drive_credentials
    logs = capsys.readouterr()
    assert "dummy-secret" not in logs.out + logs.err
    assert "dummy-drive-secret" not in logs.out + logs.err
    assert "dummy-refresh-token" not in logs.out + logs.err
    assert ("colab sessions" in logs.err) == (failure == "stop")


def test_credentials_only_forward_oauth_fields(monkeypatch, tmp_path):
    monkeypatch.setattr(colab.tracking, "colab_env", dict)
    credentials = {"client_id": "client", "client_secret": "secret", "refresh_token": "token"}
    path = tmp_path / "drive.json"
    path.write_text(json.dumps({**credentials, "token": "stale", "extra": "unrelated"}))
    monkeypatch.setenv("HAC_DRIVE_CREDENTIALS", str(path))
    assert colab.credentials()["drive_credentials"] == credentials


def test_bootstrap_keeps_kaggle_token_out_of_training(monkeypatch):
    monkeypatch.setenv("KAGGLE_API_TOKEN", "ambient")
    monkeypatch.setenv("KAGGLE_API_V1_TOKEN", "ambient-file")
    payload = {
        "experiment": "example",
        "commit": COMMIT,
        "data": "raw",
        "kaggle_token": "dummy-kaggle",
        "env": {"CF_ACCESS_CLIENT_SECRET": "dummy-secret"},
        "drive_credentials": {
            "client_id": "client",
            "client_secret": "dummy-drive-secret",
            "refresh_token": "dummy-refresh-token",
        },
        "argv": [SCRIPT.as_posix(), *ARGS],
    }
    monkeypatch.setattr(_colab_run.sys, "stdin", io.StringIO(json.dumps(payload)))
    monkeypatch.setattr(os, "chdir", lambda path: None)
    credential_files = []
    calls = []

    def run(argv, **kwargs):
        if argv[0].startswith(".venv/"):
            calls.append(argv)
            env = kwargs["env"]
            assert "KAGGLE_API_V1_TOKEN" not in env
            if argv[0].endswith("/hac"):
                assert env["KAGGLE_API_TOKEN"] == "dummy-kaggle"
                assert env["DISABLE_COLAB_CACHE"] == "1"
                assert env.get("CF_ACCESS_CLIENT_SECRET") != "dummy-secret"
                assert kwargs["stderr"] == kwargs["stdout"] == subprocess.DEVNULL
            else:
                assert "KAGGLE_API_TOKEN" not in env
                assert env["CF_ACCESS_CLIENT_SECRET"] == "dummy-secret"
                config = Path(env["HAC_DRIVE_CREDENTIALS"])
                credential_files.append(config)
                assert config.parent.parent == Path("/tmp")
                assert json.loads(config.read_text()) == payload["drive_credentials"]
                assert config.stat().st_mode & 0o777 == 0o600
                return subprocess.CompletedProcess(argv, 12)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", run)
    assert _colab_run.main() == 12
    assert calls == [
        [".venv/bin/hac", "dataset", "download", "--only", "raw"],
        [".venv/bin/python", "-u", "--", SCRIPT.as_posix(), *ARGS],
    ]
    assert len(credential_files) == 1
    assert not credential_files[0].parent.exists()


@pytest.mark.skipif(not hasattr(signal, "pthread_sigmask"), reason="POSIX signals required")
def test_pending_interrupt_allows_registration():
    registered = False
    with pytest.raises(KeyboardInterrupt), colab.defer_interrupts():
        signal.raise_signal(signal.SIGINT)
        registered = True
    assert registered


def test_invalid_committed_dataset_does_not_start_runtime(monkeypatch):
    def run(argv, **kwargs):
        assert argv[0] == "git"
        output = {
            "rev-parse": COMMIT + "\n\n",
            "archive": archive_with(f"project/{SCRIPT}"),
            "show": 'raw = "competition"',
        }
        if argv[1] == "show":
            assert argv[-1] == f"{COMMIT}:{datasets.CONFIG}"
        return subprocess.CompletedProcess(argv, 0, output[argv[1]])

    monkeypatch.setattr(subprocess, "run", run)
    args = argparse.Namespace(
        gpu=None, auth="oauth2", hac=False, data="features", script=SCRIPT, args=[]
    )
    with pytest.raises(ValueError, match="Unknown or unconfigured"):
        colab.run(args)


@pytest.mark.skipif(not hasattr(signal, "pthread_sigmask"), reason="POSIX signals required")
@pytest.mark.parametrize("failure", [None, "denied", "echo", "unexpected-ttl", "missing"])
def test_data_uses_only_a_temporary_sdk_token(isolated, monkeypatch, capsys, failure):
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_API_ENVIRONMENT", raising=False)
    token = Path.home() / ".kaggle/access_token"
    token.parent.mkdir()
    if failure != "missing":
        token.write_text("long-lived\n")
    issued = []
    calls = []

    def send(session, request, **kwargs):
        issued.append(request)
        if failure == "denied":
            raise OSError("private long-lived")
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps(
            {
                "token": "long-lived" if failure == "echo" else "temporary",
                "expiresIn": 86400 if failure == "unexpected-ttl" else 21600,
            }
        ).encode()
        return response

    def run(argv, **kwargs):
        assert "long-lived" not in str((argv, kwargs.get("input")))
        assert "temporary" not in argv
        if argv[0] == "git":
            outputs = {
                "rev-parse": COMMIT + "\n\n",
                "archive": archive_with(f"project/{SCRIPT}"),
                "show": 'raw="demo"',
            }
            return subprocess.CompletedProcess(argv, 0, outputs[argv[1]])
        assert argv[0] in ("ssh-keygen", "colab")
        if argv[0] == "colab":
            assert "KAGGLE_API_TOKEN" not in kwargs["env"]
            calls.append(argv[3])
            if argv[3] == "ssh" and argv[9] == "python3":
                assert json.loads(kwargs["input"])["kaggle_token"] == "temporary"
            else:
                assert "temporary" not in str(kwargs.get("input"))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(requests.Session, "send", send)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(colab.metadata, "experiment_name", lambda: "demo")
    args = argparse.Namespace(
        gpu=None, auth="oauth2", hac=False, data="raw", script=SCRIPT, args=[]
    )
    if failure:
        with pytest.raises((ValueError, RuntimeError)) as exc:
            colab.run(args)
        assert "long-lived" not in str(exc.value)
        assert calls == []
    else:
        assert colab.run(args) == 0
        assert calls == ["new", "ssh", "ssh", "stop"]
    if failure != "missing":
        (request,) = issued
        assert request.url == "https://api.kaggle.com/v1/users.AccountService/GenerateAccessToken"
        assert request.headers["Authorization"] == "Bearer long-lived"
        assert json.loads(request.body) == {
            "apiVersion": "API_VERSION_V1",
            "expirationDuration": "21600s",
        }
    else:
        assert not issued
    messages = "".join(capsys.readouterr())
    assert "long-lived" not in messages and "temporary" not in messages
