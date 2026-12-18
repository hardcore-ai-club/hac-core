import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hac_core import lab

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux Slurm runner")


@pytest.fixture
def runs(isolated, tmp_path, monkeypatch):
    home = tmp_path
    source = home / "experiment"
    source.mkdir()
    monkeypatch.chdir(source)
    (source / "train.py").write_text("raise AssertionError")
    (source / "sitecustomize.py").write_text("open('executed','w').close()")
    for key, value in {
        "HOME": str(home),
        "GITHUB_REPOSITORY_ID": "42",
        "GITHUB_REPOSITORY": "org/demo",
        "COMMIT_SHA": "a" * 40,
        "PYTHON_SCRIPT": "train.py",
        "ARGS_JSON": "[]",
        "GITHUB_STEP_SUMMARY": str(home / "summary"),
        "SECRET": "private",
    }.items():
        monkeypatch.setenv(key, value)
    commands = home / ".local/bin"
    commands.mkdir(parents=True)
    unsafe = source / "git"
    unsafe.write_text("#!/bin/bash\n/bin/touch executed\nexit 1\n")
    unsafe.chmod(0o700)
    monkeypatch.setenv("PATH", f"{source}:{commands}")
    for name, body in {
        "git": """
case "$3" in
rev-parse) echo aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa ;;
clone) /bin/mkdir "$8"; /bin/cp -a . "$8" ;;
checkout) [[ "$4" == --detach && "$5" == aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa ]] ;;
*) exit 3 ;;
esac""",
        "sbatch": """
[[ -z ${SECRET-} && $1 == --parsable && $2 == --job-name=hac-42-* &&
   $3 == --qos=background && $4 == --gres=gpu:1 && $5 == --cpus-per-task=12 &&
   $6 == --mem=32G && $7 == --export=NIL ]]
cd "${8#--chdir=}"
[[ $9 == "--output=${PWD%/repo}/slurm.log" ]]
/bin/cat > "$HOME/batch"
echo '123;mock'""",
        "sacct": '/bin/cat "$HOME/history"',
        "uv": """
[[ $HAC_EXPERIMENT == demo && $HAC_USER == member && $PWD == "$HAC_LAB_RUN_DIR/repo" &&
   $UV_CACHE_DIR == "$HOME/.cache/hac-lab/uv" && $HF_HOME == "$HOME/.cache/hac-lab/huggingface" &&
   $PYTHONUNBUFFERED == 1 ]]
printf '%s\\0' "$@" """,
    }.items():
        binary = commands / name
        binary.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
        binary.chmod(0o700)
    (home / "history").touch()
    monkeypatch.setitem(
        sys.modules, "hac_core.receipts", SimpleNamespace(outputs_saved=lambda p: False)
    )
    return home / ".local/share/hac-lab/runs/42"


@pytest.mark.parametrize(
    ("script", "command"),
    [
        ("train.py", ["python", "--", "train.py"]),
        ("@dataset", ["hac", "dataset", "download"]),
    ],
)
def test_batch(runs, monkeypatch, script, command):
    args = ["--only", "a b", "", "line\nbreak", "$(touch executed)", "x'y"]
    monkeypatch.setenv("PYTHON_SCRIPT", script)
    monkeypatch.setenv("ARGS_JSON", json.dumps(args))
    lab.submit()
    (folder,) = runs.iterdir()
    repo = folder / "repo"
    home = Path.home()
    assert folder.stat().st_mode & 0o077 == 0
    assert (folder / "job_id").read_text() == "123;mock\n"
    assert (home / "summary").read_text() == f"Submitted Slurm job 123 (hac-42-{folder.name[4:]})\n"
    for kind in ("raw", "external", "processed", "features"):
        assert (repo / "data" / kind).samefile(runs.parents[1] / "data/demo" / kind)
    result = subprocess.check_output(["/bin/bash", home / "batch"], cwd=repo, env={})
    assert result.decode().split("\0") == ["run", "--locked", *command, *args, ""]
    assert not list(home.rglob("executed"))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("ARGS_JSON", "private"),
        ("ARGS_JSON", "[1]"),
        ("ARGS_JSON", "{}"),
        ("ARGS_JSON", json.dumps(["\0"])),
        ("PYTHON_SCRIPT", "../train.py"),
        ("GITHUB_REPOSITORY", "org/.."),
        ("GITHUB_REPOSITORY_ID", "../42"),
        ("COMMIT_SHA", "b" * 40),
    ],
)
def test_invalid(runs, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError) as error:
        lab.submit()
    assert "private" not in str(error.value)
    assert not runs.exists()


@pytest.mark.parametrize("path", ["data", "data/raw", "outputs", "outputs/.saved", "train.py"])
def test_unsafe_checkout(runs, path):
    target = Path(path)
    target.parent.mkdir(exist_ok=True)
    target.unlink(missing_ok=True)
    target.symlink_to(Path.home() / "outside")
    with pytest.raises((ValueError, OSError)):
        lab.submit()
    assert not (Path.home() / "batch").exists()
    assert not (Path.home() / "outside").exists()


def test_cleanup(runs, monkeypatch):
    lab.submit()
    (folder,) = runs.iterdir()
    repo = folder / "repo"
    outputs = repo / "outputs"
    saved = folder / "saved"
    saved.mkdir()
    (saved / ("a" * 64 + ".json")).touch()
    outputs.mkdir()
    (outputs / ".saved").touch()
    log = folder / "slurm.log"
    log.touch()
    history = Path.home() / "history"
    name = f"hac-42-{folder.name[4:]}"
    success = f"123|{name}|COMPLETED|0:0\n"
    history.write_text(success)
    lab.cleanup()
    assert repo.exists()
    monkeypatch.setattr(sys.modules["hac_core.receipts"], "outputs_saved", lambda p: p == repo)
    for row in [
        "",
        success * 2,
        success.replace(name, "other"),
        success.replace("123", "456"),
        *(
            f"123|{name}|{state}\n"
            for state in ("RUNNING|0:0", "PENDING|0:0", "FAILED|1:0", "COMPLETED|1:0")
        ),
    ]:
        history.write_text(row)
        lab.cleanup()
        assert repo.exists()
    history.write_text(success)
    second = runs / "run.abcdefgh"
    second.mkdir()
    (second / "job_id").write_text("123")
    lab.cleanup()
    assert repo.exists()
    (second / "job_id").unlink()
    marker = folder / "job_id"
    marker.rename(second / "job_id")
    marker.symlink_to(second / "job_id")
    lab.cleanup()
    assert repo.exists()
    marker.unlink()
    (second / "job_id").rename(marker)
    lab.cleanup()
    assert not repo.exists() and not saved.exists()
    lab.cleanup()
    assert log.exists()
    other = folder / "unrelated"
    other.touch()
    os.utime(folder, (1, 1))
    lab.cleanup()
    assert other.exists()
    other.unlink()
    os.utime(folder, (1, 1))
    lab.cleanup()
    assert not folder.exists()
    assert (runs.parents[1] / "data/demo/raw").is_dir()


@pytest.mark.parametrize(
    "result", ["echo private >&2; exit 1", "echo private", "echo 123; echo 456"]
)
def test_failed_submission_does_not_record_job(runs, result):
    (Path.home() / ".local/bin/sbatch").write_text("#!/bin/bash\n" + result)
    with pytest.raises(RuntimeError) as error:
        lab.submit()
    assert "private" not in str(error.value)
    assert not list(runs.glob("*/job_id"))
    assert not (Path.home() / "summary").exists()


def test_storage_symlink(runs):
    runs.parent.mkdir(parents=True)
    runs.symlink_to(Path.home())
    for operation in (lab.submit, lab.cleanup):
        with pytest.raises(ValueError):
            operation()
    assert not (Path.home() / "batch").exists()


def test_unrelated_records(runs, monkeypatch):
    lab.submit()
    (folder,) = runs.iterdir()
    saved = folder / "saved"
    saved.mkdir()
    other = saved / "other.json"
    other.touch()
    link = saved / ("b" * 64 + ".json")
    link.symlink_to(other)
    (Path.home() / "history").write_text(f"123|hac-42-{folder.name[4:]}|COMPLETED|0:0\n")
    monkeypatch.setattr(sys.modules["hac_core.receipts"], "outputs_saved", lambda p: True)
    lab.cleanup()
    os.utime(folder, (1, 1))
    lab.cleanup()
    assert link.is_symlink() and other.exists()


def test_real_commit_and_cleanup(runs, monkeypatch):
    # Only Git is real. PATH contains exclusively the isolated binaries from the fixture.
    import shutil

    from hac_core import receipts
    from hac_core.cli import main

    git = shutil.which("git", path=os.defpath)
    if not git:
        pytest.skip("Git not installed")
    home = Path.home()
    binary = home / ".local/bin/git"
    binary.unlink()
    binary.symlink_to(git)
    monkeypatch.setitem(sys.modules, "hac_core.receipts", receipts)
    for args in [
        ["init", "--quiet"],
        ["add", "train.py", "sitecustomize.py"],
        ["-c", "user.email=test@example.org", "-c", "user.name=test", "commit", "-qm", "demo"],
        ["checkout", "--detach"],
    ]:
        subprocess.run([git, *args], check=True)
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setenv("COMMIT_SHA", sha)
    Path("train.py").write_text("uncommitted")
    assert main(["lab", "submit"]) == 0
    (job,) = runs.iterdir()
    repo = job / "repo"
    assert (repo / "train.py").read_text() == "raise AssertionError"
    assert not list(home.rglob("executed"))
    (home / "history").write_text(f"123|hac-42-{job.name[4:]}|COMPLETED|0:0\n")
    (repo / "outputs").mkdir()
    unsaved = repo / "outputs/result"
    unsaved.write_text("unregistered")
    assert main(["lab", "cleanup"]) == 0
    assert unsaved.exists()
    unsaved.unlink()
    assert main(["lab", "cleanup"]) == 0
    assert not repo.exists()
