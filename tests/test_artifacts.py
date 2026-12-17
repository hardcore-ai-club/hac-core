import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import mlflow
import pytest
from mlflow.tracking import fluent
from mlflow.tracking._tracking_service import utils

import hac_core as hac
from hac_core import artifacts, auth, drive
from hac_core.cli import main


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for key in tuple(os.environ):
        if key.startswith(("MLFLOW_", "HAC_", "CF_ACCESS_", "RCLONE_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("RCLONE_CONFIG", os.devnull)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path.as_posix()}/runs.db")
    monkeypatch.setenv("HAC_DRIVE_FOLDER_ID", "shared")
    monkeypatch.setenv("HAC_USER", "member")
    monkeypatch.setattr(auth, "_access", None)
    monkeypatch.setattr(utils, "_tracking_uri", None)
    monkeypatch.setattr(fluent, "_active_experiment_id", None)
    monkeypatch.setattr(drive, "_run", lambda *a, **kw: pytest.fail("Unexpected rclone command"))


def test_round_trip_and_recovery(isolated, monkeypatch, capsys):
    # Real MLflow store with an in-memory replacement for the rclone subprocess.
    stored = {}
    transfers = []

    def rclone(command, *args, **kwargs):
        if command == "listremotes":
            return '[{"name":"gdrive","type":"drive"}]'
        if command == "lsjson":
            return json.dumps(
                [
                    {
                        "Name": key.rsplit("/", 1)[1],
                        "Size": len(data),
                        "ID": file_id,
                        "Hashes": {"sha256": hashlib.sha256(data).hexdigest()},
                        "IsDir": False,
                    }
                    for key, (file_id, data) in stored.items()
                    if key.startswith(args[-1] + "/")
                ]
            )
        if command == "copyto":
            source, key = args[-2:]
            assert key not in stored
            stored[key] = (f"id{len(stored)}", Path(source).read_bytes())
            transfers.append(Path(source))
            return ""
        assert command == "backend" and args[0] == "copyid"
        file_id, target = args[-2:]
        Path(target).write_bytes(next(data for key, data in stored.values() if key == file_id))
        return ""

    monkeypatch.setattr(drive, "_run", rclone)
    weights = Path("model.bin")
    weights.write_bytes(b"weights")
    config = Path("config.txt")
    config.write_bytes(b"config")
    with hac.start_run("demo", "baseline", tags={"custom": "yes"}) as run:
        run_id = run.info.run_id
        mlflow.log_metric("score", 0.5)
        mlflow.log_param("lr", 0.1)
        mlflow.log_artifact(str(config))
        ref = hac.save_artifact(weights)
        assert ref["sha256"] == hashlib.sha256(b"weights").hexdigest()

    client = mlflow.MlflowClient()
    saved = client.get_run(run_id)
    assert saved.info.status == "FINISHED"
    assert saved.data.params["lr"] == "0.1" and saved.data.metrics["score"] == 0.5
    assert saved.data.tags["custom"] == "yes"
    assert saved.data.tags["mlflow.user"] == "member"
    assert saved.data.tags["mlflow.source.git.repoURL"] == ""
    assert saved.data.tags["mlflow.source.name"] == "hac-core"
    assert [a.path for a in client.list_artifacts(run_id)] == ["config.txt"]
    assert hac.save_artifact(weights, run_id=run_id) == ref
    weights.write_bytes(b"changed")
    with pytest.raises(FileExistsError):
        hac.save_artifact(weights, run_id=run_id)

    oof = Path("予測.csv")
    oof.write_bytes(b"OOF")
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise mlflow.MlflowException("network")

        patch.setattr(mlflow.MlflowClient, "set_tag", fail)
        with pytest.raises(RuntimeError, match=run_id):
            hac.save_artifact(oof, run_id=run_id)
    assert hac.list_artifacts(run_id) == [ref]
    assert main(["save", run_id, str(oof)]) == 0
    assert len(transfers) == 2
    capsys.readouterr()
    assert main(["list", run_id]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2

    monkeypatch.delenv("HAC_DRIVE_FOLDER_ID")
    assert hac.fetch_artifacts(run_id, "all") == Path("all")
    assert Path("all/model.bin").read_bytes() == b"weights"
    assert Path("all/予測.csv").read_bytes() == b"OOF"
    assert main(["fetch", run_id, "one", "--name", oof.name]) == 0
    assert list(Path("one").iterdir()) == [Path("one") / oof]
    assert main(["fetch", run_id, "one"]) == 1
    assert not Path("one/model.bin").exists()
    stored[next(reversed(stored))] = ("id1", b"bad")
    with pytest.raises(OSError, match="SHA-256"):
        hac.fetch_artifacts(run_id, "corrupt")
    assert not Path("corrupt").exists() and not list(Path().glob(".hac-*"))

    with monkeypatch.context() as patch:

        def race(*args):
            Path("raced").mkdir()
            args[-1].write_bytes(b"weights")

        patch.setattr(drive, "download", race)
        with pytest.raises(FileExistsError):
            hac.fetch_artifacts(run_id, "raced", name="model.bin")
    assert list(Path("raced").iterdir()) == []

    with mlflow.start_run() as native:
        assert hac.list_artifacts(native.info.run_id) == []
        with pytest.raises(ValueError, match="nested"):
            hac.start_run("other")


@pytest.mark.parametrize(
    "name",
    [
        "../escape",
        r"a\b",
        "C:evil",
        "x:ads",
        "NUL.dat",
        "a.",
        "a ",
        ".env.local",
        "rclone.conf.old",
        "credentials-backup.json",
        "private.key",
        "a\nb",
        "",
        None,
    ],
)
def test_reject_unsafe_names(name):
    with pytest.raises(ValueError):
        artifacts._validate_name(name)


def test_tag_validation():
    tags = {}
    run = SimpleNamespace(
        info=SimpleNamespace(lifecycle_stage="active"), data=SimpleNamespace(tags=tags)
    )
    client = SimpleNamespace(get_run=lambda _: run)
    ref = {"name": "a", "size_bytes": 0, "file_id": "id", "sha256": "f" * 64}
    run_id = "a" * 32
    for change in ({"file_id": "wrong"}, {"sha256": "bad"}, {"name": "../x"}, {"size_bytes": True}):
        tags["hac.drive.v1.id"] = json.dumps(ref | change)
        with pytest.raises(ValueError):
            artifacts._references(client, run_id)
    tags["hac.drive.v1.id"] = json.dumps(ref)
    tags["hac.drive.v1.other"] = json.dumps(ref | {"file_id": "other", "name": "A"})
    with pytest.raises(ValueError, match="same filename"):
        artifacts._references(client, run_id)
    with pytest.raises(ValueError, match="run ID"):
        artifacts._references(client, "../run")
    run.info.lifecycle_stage = "deleted"
    with pytest.raises(ValueError, match="deleted"):
        artifacts._references(client, run_id)


@pytest.mark.skipif(os.name == "nt", reason="Creating symlinks may require Windows privileges")
def test_source_symlink(isolated, monkeypatch):
    Path("a/b").mkdir(parents=True)
    Path("link").symlink_to("a/b")
    Path("a/model").write_bytes(b"expected")
    Path("model").write_bytes(b"wrong")
    Path("secret").symlink_to("model")
    with pytest.raises(ValueError, match="symlink"):
        hac.save_artifact("secret")
    monkeypatch.setattr(artifacts, "_references", lambda *args: [])
    monkeypatch.setattr(
        mlflow, "MlflowClient", lambda: SimpleNamespace(set_tag=lambda *a, **kw: None)
    )

    def upload(remote, folder, run_id, path, size, digest, **kw):
        assert path == Path("a/model").resolve()
        return "test"

    monkeypatch.setattr(drive, "upload", upload)
    hac.save_artifact("link/../model", run_id="1" * 32)
