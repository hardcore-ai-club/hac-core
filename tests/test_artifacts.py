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


@pytest.fixture
def fake_drive(isolated, monkeypatch):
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
                    if key.rpartition("/")[0] == args[-1]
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
    return SimpleNamespace(stored=stored, transfers=transfers)


def test_round_trip_and_recovery(fake_drive, monkeypatch, capsys):
    stored, transfers = fake_drive.stored, fake_drive.transfers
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
        key = f"gdrive,root_folder_id=shared:demo/{run_id}/{ref['sha256']}/model.bin"
        assert stored[key] == (ref["file_id"], b"weights")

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


def test_directory_round_trip_and_retry(fake_drive, capsys):
    source = Path("bundle")
    files = {"a/result.bin": b"first", "b/result.bin": b"second", "root.txt": b"root"}
    for name, data in files.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (source / "a/empty").mkdir()
    with hac.start_run("Directory Experiment", "a run name") as run:
        run_id = run.info.run_id
        ref = hac.save_artifact(source)

    prefix = next(iter(fake_drive.stored)).split("/bundle/")[0]
    assert prefix.startswith(f"gdrive,root_folder_id=shared:Directory Experiment/{run_id}/")
    assert len(prefix.rsplit("/", 1)[1]) == 64
    manifest_id, manifest = fake_drive.stored[f"{prefix}/.hac-manifest.json"]
    assert ref["type"] == "directory"
    assert ref["name"] == source.name
    assert ref["size_bytes"] == sum(map(len, files.values()))
    assert ref["file_id"] == manifest_id
    assert ref["sha256"] == hashlib.sha256(manifest).hexdigest()
    assert {key: data for key, (_, data) in fake_drive.stored.items()} == {
        f"{prefix}/.hac-manifest.json": manifest,
        **{f"{prefix}/bundle/{name}": data for name, data in files.items()},
    }
    assert hac.list_artifacts(run_id) == [ref]
    assert main(["save", run_id, str(source)]) == 0
    assert json.loads(capsys.readouterr().out) == ref
    assert len(fake_drive.transfers) == len(files) + 1

    other = Path("other.txt")
    other.write_bytes(b"separate")
    hac.save_artifact(other, run_id=run_id)
    assert main(["fetch", run_id, "selected", "--name", source.name]) == 0
    assert capsys.readouterr().out.strip() == "selected"
    assert list(Path("selected").iterdir()) == [Path("selected/bundle")]
    restored = Path("selected/bundle")
    assert {path.relative_to(restored).as_posix() for path in restored.rglob("*")} == {
        "a",
        "b",
        "a/empty",
        *files,
    }
    assert all((restored / name).read_bytes() == data for name, data in files.items())
    assert (restored / "a/empty").is_dir()

    fake_drive.stored[f"{prefix}/.hac-manifest.json"] = (manifest_id, b"x" * len(manifest))
    with pytest.raises(OSError, match="SHA-256"):
        hac.fetch_artifacts(run_id, "corrupt")
    assert not Path("corrupt").exists()
    fake_drive.stored[f"{prefix}/.hac-manifest.json"] = (manifest_id, manifest)

    key = f"{prefix}/bundle/a/result.bin"
    file_id, original = fake_drive.stored[key]
    for corrupt in (b"wrong", b"shorter!"):
        fake_drive.stored[key] = (file_id, corrupt)
        with pytest.raises(OSError):
            hac.fetch_artifacts(run_id, "corrupt", name=source.name)
        assert not Path("corrupt").exists()
    fake_drive.stored[key] = (file_id, original)

    (source / "a/result.bin").write_bytes(b"other")
    with pytest.raises(FileExistsError):
        hac.save_artifact(source, run_id=run_id)
    assert len(fake_drive.transfers) == len(files) + 2


def test_directory_upload_failure_is_unregistered(fake_drive, monkeypatch, capsys):
    source = Path("bundle")
    source.mkdir()
    (source / "a").write_bytes(b"data")
    with hac.start_run("demo") as run:
        run_id = run.info.run_id
    rclone = drive._run

    def fail_manifest(command, *args, **kwargs):
        if command == "copyto" and args[-1].endswith("/.hac-manifest.json"):
            raise OSError("simulated upload failure")
        return rclone(command, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(drive, "_run", fail_manifest)
        assert main(["save", run_id, str(source)]) == 1
    assert hac.list_artifacts(run_id) == []
    assert not [
        key
        for key in mlflow.MlflowClient().get_run(run_id).data.tags
        if key.startswith("hac.drive.")
    ]
    assert len(fake_drive.transfers) == 1
    capsys.readouterr()
    assert main(["save", run_id, str(source)]) == 0
    ref = json.loads(capsys.readouterr().out)
    assert hac.list_artifacts(run_id) == [ref]
    assert len(fake_drive.transfers) == 2


def test_legacy_file_reference(fake_drive):
    source = Path("legacy.bin")
    data = b"legacy"
    source.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    ref = {"name": source.name, "size_bytes": len(data), "file_id": "legacy", "sha256": digest}
    with hac.start_run("demo") as run:
        run_id = run.info.run_id
    key = f"gdrive,root_folder_id=shared:{run_id}/{digest}/{source.name}"
    fake_drive.stored[key] = ("legacy", data)
    mlflow.MlflowClient().set_tag(run_id, "hac.drive.v1.legacy", json.dumps(ref))
    assert hac.list_artifacts(run_id) == [ref]
    assert hac.save_artifact(source, run_id=run_id) == ref
    assert fake_drive.stored == {key: ("legacy", data)}
    assert not fake_drive.transfers
    assert hac.fetch_artifacts(run_id, "legacy-output") == Path("legacy-output")
    assert Path("legacy-output/legacy.bin").read_bytes() == data

    Path("new").mkdir()
    hac.save_artifact("new", run_id=run_id)
    assert len(hac.list_artifacts(run_id)) == 2
    hac.fetch_artifacts(run_id, "both")
    assert Path("both/new").is_dir()
    assert Path("both/legacy.bin").read_bytes() == data


@pytest.mark.parametrize(
    "name",
    [
        ".env",
        "credentials.json",
        "credentials2.json",
        "Credentials (1).JSON",
        "rclone.conf",
        ".git",
    ],
)
def test_preflight_rejects_nested_secrets_and_unsafe_names(tmp_path, name):
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / name).touch()
    with pytest.raises(ValueError):
        list(artifacts._scan(tmp_path, tmp_path))


@pytest.mark.skipif(os.name == "nt", reason="Needs case-sensitive paths and symlink privileges")
def test_directory_rejects_collisions_and_links(tmp_path):
    (tmp_path / "a").touch()
    (tmp_path / "A").mkdir()
    with pytest.raises(ValueError, match="case"):
        list(artifacts._scan(tmp_path, tmp_path))
    (tmp_path / "A").rename(tmp_path / "nested")
    (tmp_path / "nested/link").symlink_to(tmp_path / "a")
    with pytest.raises(ValueError, match="symlink"):
        list(artifacts._scan(tmp_path, tmp_path))


@pytest.mark.parametrize(
    "entries",
    [
        [{"path": path, "type": "directory"}]
        for path in ("../outside", "/outside", "C:evil", r"x\y", "missing/child", ".env", "..")
    ]
    + [
        [{"path": "a", "type": "directory"}, {"path": "A", "type": "directory"}],
        [{"path": "a", "type": "directory"}, {"path": "A/child", "type": "directory"}],
        [{"path": "a", "file_id": "../id", "size_bytes": 0, "sha256": "f" * 64}],
        [{"path": "a", "file_id": "valid", "size_bytes": 1, "sha256": "f" * 64}],
        [{"path": "a", "type": "symlink"}],
        [None],
    ],
)
def test_reject_unsafe_manifest_even_with_valid_digest(tmp_path, monkeypatch, entries):
    data = json.dumps({"name": "model", "entries": entries}).encode()
    ref = {
        "name": "model",
        "type": "directory",
        "size_bytes": 0,
        "manifest_bytes": len(data),
        "file_id": "id",
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    monkeypatch.setattr(drive, "download", lambda remote, file_id, target: target.write_bytes(data))
    with pytest.raises(ValueError):
        artifacts._read_manifest("remote", ref, tmp_path / "marker")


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
            artifacts._references(run)
    tags["hac.drive.v1.id"] = json.dumps(ref)
    tags["hac.drive.v1.other"] = json.dumps(ref | {"file_id": "other", "name": "A"})
    with pytest.raises(ValueError, match="same filename"):
        artifacts._references(run)
    with pytest.raises(ValueError, match="run ID"):
        artifacts._get_run(client, "../run")
    run.info.lifecycle_stage = "deleted"
    with pytest.raises(ValueError, match="deleted"):
        artifacts._get_run(client, run_id)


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
        artifacts,
        "_get_run",
        lambda *args: SimpleNamespace(info=SimpleNamespace(experiment_id="1")),
    )
    monkeypatch.setattr(
        mlflow,
        "MlflowClient",
        lambda: SimpleNamespace(
            get_experiment=lambda _: SimpleNamespace(name="demo"), set_tag=lambda *a, **kw: None
        ),
    )

    def upload(remote, folder, run_id, path, size, digest, **kw):
        assert path == Path("a/model").resolve()
        return "test"

    monkeypatch.setattr(drive, "upload", upload)
    hac.save_artifact("link/../model", run_id="1" * 32)
