"""Bootstrap the experiment inside the temporary Colab VM."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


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
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        if "drive_credentials" in payload:
            credentials = Path(tmp) / "drive.json"
            credentials.touch(mode=0o600)
            credentials.write_text(json.dumps(payload["drive_credentials"]), encoding="utf-8")
            env.update(payload["env"], HAC_DRIVE_CREDENTIALS=str(credentials))
        return subprocess.run(
            [".venv/bin/python", "-u", "--", *payload["argv"]], env=env, check=False
        ).returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as error:
        sys.exit(f"Colab setup failed (exit {error.returncode})")
    except (OSError, ValueError, KeyError):
        sys.exit("Colab setup failed")
