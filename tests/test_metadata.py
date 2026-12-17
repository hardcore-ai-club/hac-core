import subprocess

import pytest

from hac_core import metadata


@pytest.mark.parametrize(
    ("env", "environment", "status"),
    [
        ({}, "local", ""),
        ({"COLAB_RELEASE_TAG": "private"}, "colab", "?? private/path"),
        ({"SLURM_JOB_ID": "42", "COLAB_GPU": "1"}, "slurm", " M private/path"),
    ],
)
def test_collect_tags(monkeypatch, env, environment, status):
    for name in ("SLURM_JOB_ID", "COLAB_GPU", "COLAB_RELEASE_TAG"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("HOSTNAME", "private-host")
    versions = {"hac-core": "0.1", "mlflow": "3.0"}
    monkeypatch.setattr(metadata.metadata, "version", versions.__getitem__)

    outputs = {
        "nvidia-smi": "GPU A\nGPU B\n",
        "rev-parse": "abc123\n",
        "symbolic-ref": "main\n",
        "status": status,
    }

    def run(args, **kwargs):
        assert kwargs["timeout"] == 1
        command = args[2] if args[0] == "git" else args[0]
        return subprocess.CompletedProcess(args, 0, outputs[command])

    monkeypatch.setattr(metadata.subprocess, "run", run)
    assert metadata.collect_tags("experimenter") == {
        "mlflow.user": "experimenter",
        "hac.os": metadata.platform.system(),
        "hac.arch": metadata.platform.machine(),
        "hac.python.version": metadata.platform.python_version(),
        "hac.environment": environment,
        "hac.hac-core.version": "0.1",
        "hac.mlflow.version": "3.0",
        "hac.gpu.name": "GPU A, GPU B",
        "hac.git.commit": "abc123",
        "mlflow.source.git.commit": "abc123",
        "hac.git.branch": "main",
        "hac.git.dirty": "true" if status else "false",
    }


def test_unavailable_metadata(monkeypatch):
    def run(args, **kwargs):
        if args[0] == "nvidia-smi":
            raise FileNotFoundError
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    def version(name):
        if name == "mlflow-skinny":
            return "3.0"
        raise metadata.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata.subprocess, "run", run)
    monkeypatch.setattr(metadata.metadata, "version", version)
    monkeypatch.setattr(metadata.getpass, "getuser", lambda: "local-user")
    tags = metadata.collect_tags()
    assert tags["mlflow.user"] == "local-user"
    assert tags["hac.mlflow.version"] == "3.0"
    assert "hac.hac-core.version" not in tags
    assert "hac.gpu.name" not in tags
    assert not any(key.startswith(("hac.git.", "mlflow.source.git.")) for key in tags)
