import os
from pathlib import Path

import mlflow
import pytest
import test_artifacts

import hac_core as hac
from hac_core.receipts import outputs_saved

fake_drive = test_artifacts.fake_drive
pytestmark = pytest.mark.skipif(os.name != "posix", reason="Slurm receipts require flock")


@pytest.fixture
def repo(fake_drive, tmp_path, monkeypatch):
    checkout = tmp_path / "repo"
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    monkeypatch.setenv("HAC_LAB_RUN_DIR", str(tmp_path))
    return checkout


def test_empty_outputs_and_legacy_marker(repo):
    assert outputs_saved(repo)
    Path("outputs").mkdir()
    assert outputs_saved(repo)
    Path("outputs/.saved").touch()
    Path("outputs/unsaved.bin").touch()
    assert not outputs_saved(repo)


def test_each_output_must_be_saved_and_unchanged(repo, monkeypatch):
    model = Path("outputs/model")
    model.mkdir(parents=True)
    weights = model / "weights.bin"
    weights.write_bytes(b"abc")
    predictions = Path("outputs/fold/validation.csv")
    predictions.parent.mkdir()
    predictions.write_bytes(b"1")
    with hac.start_run("demo"):
        hac.save_artifact(model)
        assert not outputs_saved(repo)
        hac.save_artifact(predictions)

    # Cleanup runs outside the batch process.
    monkeypatch.delenv("HAC_LAB_RUN_DIR")
    assert outputs_saved(repo)
    for path in (weights, predictions):
        original = path.read_bytes()
        path.write_bytes(b"x" * len(original))
        assert not outputs_saved(repo)
        path.write_bytes(original)
    assert outputs_saved(repo)
    (model / "late.bin").touch()
    assert not outputs_saved(repo)


def test_registration_failure_requires_retry(repo, monkeypatch, fake_drive):
    Path("outputs").mkdir()
    Path("outputs/file").touch()

    def fail(*args, **kwargs):
        raise mlflow.MlflowException("network")

    with hac.start_run("demo") as run:
        with monkeypatch.context() as patch:
            patch.setattr(mlflow.MlflowClient, "set_tag", fail)
            with pytest.raises(RuntimeError, match=run.info.run_id):
                hac.save_artifact("outputs/file")
        assert not outputs_saved(repo)
    hac.save_artifact("outputs/file", run_id=run.info.run_id)
    assert len(fake_drive.transfers) == 1
    assert outputs_saved(repo)


@pytest.mark.skipif(os.name == "nt", reason="Creating symlinks may require Windows privileges")
def test_link_replacing_saved_output_blocks_cleanup(repo):
    Path("outputs").mkdir()
    file = Path("outputs/file")
    file.write_bytes(b"data")
    with hac.start_run("demo"):
        hac.save_artifact(file)
    assert outputs_saved(repo)
    file.rename("outside")
    file.symlink_to("../outside")
    assert not outputs_saved(repo)


def test_same_path_locked_until_registration(repo):
    import fcntl

    from hac_core.receipts import recording

    with recording(repo / "outputs/model") as stream:
        (record,) = (repo.parent / "saved").iterdir()
        with record.open("r+") as concurrent:
            with pytest.raises(BlockingIOError):
                fcntl.flock(concurrent, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert stream is not None
    assert not outputs_saved(repo)
