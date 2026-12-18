"""Bootstrap the experiment inside the temporary Colab VM."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def install_rclone(directory):
    release = "rclone-v1.76.1-linux-amd64"
    archive = directory / "rclone.zip"
    url = f"https://downloads.rclone.org/v1.76.1/{release}.zip"
    subprocess.run(["curl", "-fsSL", "--max-time", "180", "-o", archive, url], check=True)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != (
        "76e009a1d5d9325eeec3f9e0f6140c48f7b06a8cc66cec4d8ce8f1024ffa6c31"
    ):
        sys.exit("rclone checksum mismatch")
    with zipfile.ZipFile(archive) as package:
        binary = directory / "rclone"
        binary.write_bytes(package.read(f"{release}/rclone"))
        binary.chmod(0o700)


def main():
    payload = json.load(sys.stdin)
    os.chdir("/content/project")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    subprocess.run(["uv", "sync", "--locked"], check=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE_")}
    env.update(HAC_EXPERIMENT=payload["experiment"], HAC_COMMIT=payload["commit"])
    if "data" in payload:
        subprocess.run(
            [".venv/bin/hac", "dataset", "download", "--only", payload["data"]],
            # KaggleHub's Colab cache ignores output_dir, bypassing the staged download.
            env=dict(env, KAGGLE_API_TOKEN=payload.pop("kaggle_token"), DISABLE_COLAB_CACHE="1"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    with tempfile.TemporaryDirectory() as tmp:
        if "rclone" in payload:
            install_rclone(Path(tmp))
            config = Path(tmp) / "rclone.conf"
            config.touch(mode=0o600)
            config.write_text(payload["rclone"], encoding="utf-8")
            env.update(payload["env"], RCLONE_CONFIG=str(config), PATH=tmp + ":" + env["PATH"])
        return subprocess.run(
            [".venv/bin/python", "-u", "--", *payload["argv"]], env=env, check=False
        ).returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as error:
        sys.exit(f"Colab setup failed (exit {error.returncode})")
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        sys.exit("Colab setup failed")
