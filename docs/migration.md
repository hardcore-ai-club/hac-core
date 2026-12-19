# kaggle-template から hac-core 0.7.0 への移行ガイド

`kaggle-template` と派生リポジトリの共通処理を `hac-core` に移す手順です。以下の例は [0.7.0 の実装コミット](https://github.com/hardcore-ai-club/hac-core/commit/3427cd90db7716a644c8705876c709803f76888f) に固定しています。

**0.6.x から更新する場合**は、`pyproject.toml` と `.github/workflows/lab-submit.yml` の SHA をそろえ、`uv lock` と `uv sync --locked` を実行します。更新した `uv.lock` もコミットしてください。

Drive は API v3 に移行しました。各自で [Drive の認証](../README.md#4-google-drive-の認証各自)を済ませ、`uv run hac doctor` で確認します。既存の rclone 設定を取り込む場合は `uv run hac drive import-rclone` を使います。`HAC_DRIVE_FOLDER_ID` と `~/.kaggle/access_token` はそのまま使えます。

## 1. 削除するファイルと残す設定

### 削除可能な全ファイル

| 削除対象 | 移行先 |
|---|---|
| `scripts/colab.py` | `uv run hac colab run` |
| `scripts/colab_run.py` | `hac-core` 内蔵（`hac_core._colab_run`） |
| `scripts/download_data.py` | `uv run hac dataset download`（Slurm は `script=@dataset`） |
| `scripts/lab-submit.sh` | `hac lab submit` |
| `scripts/lab-run.sh` | `hac-core` 内蔵（`hac lab submit`） |
| `scripts/lab-cleanup.py` | `hac lab cleanup` |
| `src/competition/datasets.py` | `hac_core.datasets` |
| `tests/test_colab.py` | `hac-core` 側テストへ集約 |
| `tests/test_datasets.py` | `hac-core` 側テストへ集約 |
| `tests/test_lab_slurm.py` | `hac-core` 側テストへ集約 |

- `scripts/` に独自スクリプトが残っていなければ、ディレクトリごと削除します。
- `docs/guides/{datasets,colab,lab,tracking}.md` の共通手順は、`hac-core` 側の各ガイドへのリンクに置き換えるかコマンド例を `hac` CLI に更新します。

### 残す設定・ファイル

- `configs/datasets.toml`（書式互換のまま利用）
- `.github/workflows/lab-submit.yml`（手順 3 で更新）
- `pyproject.toml`・`uv.lock`（手順 2 で更新）
- `.python-version`・`.gitignore`
- `src/competition/__init__.py`（`uv_build` パッケージのルートとして残す。不要になった `experiment_name()` は削除可）
- `experiments/`（手順 4 で更新）と `tests/test_smoke.py`（手順 5 で更新）・コンペ固有テスト
- `docs/competition/`・`docs/guides/setup.md`・`docs/research/`・`docs/submissions.md`・`README.md`・`AGENTS.md`・`.agents/`・`.claude/`（旧コマンド参照箇所のみ更新）

## 2. 依存関係とロックファイルの更新

`pyproject.toml` で `hac-core[datasets]` を 0.7.0 の 40 桁 SHA に固定し、直接依存していた `kagglehub>=1.0.3` を削除します。`[datasets]` はローカルでの取得・アップロード、Colab の `--data`、Slurm の `@dataset` で必要です。

```toml
[project]
name = "competition"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "hac-core[datasets]",
]

[tool.uv.sources]
hac-core = { git = "https://github.com/hardcore-ai-club/hac-core.git", rev = "3427cd90db7716a644c8705876c709803f76888f" }

[build-system]
requires = ["uv_build>=0.13,<0.14"]
build-backend = "uv_build"
```

```bash
uv lock
uv sync --locked
```

[Kaggle トークン](../README.md#5-kaggle-api-token-の設定各自)は各自で設定します。Kaggle OAuth ログインは不要です。公式 `kaggle` CLI は [Dataset の新規作成・版更新](datasets.md)にだけ必要です。[Colab](colab.md) を使う端末には `google-colab-cli==0.8.1` を用意します。

## 3. GitHub Actions の変更

`.github/workflows/lab-submit.yml` から `control` の sparse-checkout を削除し、`experiment`（`persist-credentials: false`）を cwd として信頼済み別コミット固定の `hac lab submit` を呼び出します。`env` の 4 項目は現行のまま維持します。

```yaml
name: Lab Submit

on:
  workflow_dispatch:
    inputs:
      commit_sha:
        description: Full commit SHA (defaults to workflow ref)
        required: false
        type: string
      script:
        description: Relative Python script path or @dataset
        required: true
        type: string
        default: experiments/261218_smoke/run.py
      args_json:
        description: JSON array of string arguments
        required: true
        type: string
        default: '["--track"]'

permissions:
  contents: read

jobs:
  submit:
    if: github.event.repository.visibility == 'private'
    runs-on: [self-hosted, lab-gpu]
    steps:
      - name: Validate commit SHA
        env:
          COMMIT_SHA: ${{ inputs.commit_sha || github.sha }}
        run: |
          [[ "$COMMIT_SHA" =~ ^[0-9a-fA-F]{40}$ ]]
      - name: Fetch experiment commit
        uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          path: experiment
          ref: ${{ inputs.commit_sha || github.sha }}
          persist-credentials: false
      - name: Submit Slurm job
        env:
          COMMIT_SHA: ${{ inputs.commit_sha || github.sha }}
          PYTHON_SCRIPT: ${{ inputs.script }}
          ARGS_JSON: ${{ inputs.args_json }}
          HAC_USER: ${{ github.actor }}
        working-directory: experiment
        run: |
          uv tool run --isolated --no-config --python 3.14 \
            --from "git+https://github.com/hardcore-ai-club/hac-core.git@3427cd90db7716a644c8705876c709803f76888f" \
            hac lab submit
```

## 4. 実験コードの変更

`experiments/261218_smoke/run.py` 等の実験コードから次の 4 点を取り除きます。

1. `from competition import experiment_name` と `experiment` 引数の手動渡し（`hac.start_run()` が自動解決）
2. `HAC_COMMIT` から `hac.git.commit`・`mlflow.source.git.commit` を手動で `tags` に詰める処理
3. `SLURM_JOB_ID` から `slurm.job_id` を手動で `tags` に詰める処理
4. `outputs/.saved` を作成する処理（`hac.save_artifact()` 成功時の SHA-256 記録で自動回収を判定するため不要。古い `outputs/.saved` を残したジョブは自動削除の対象外となり保持される）

```python
import hac_core as hac
import mlflow

with hac.start_run(run_name=name) as active_run:
    print(f"run_id={active_run.info.run_id}", flush=True)
    mlflow.log_params(config)
    mae, path = run(config, name)
    mlflow.log_metric("mae", mae)
    hac.save_artifact(path)
```

Slurm で自動回収させるには、`outputs/` 配下に作ったファイルをすべて `hac.save_artifact()` で保存し、保存後に追加・変更・シンボリックリンク作成を行わないでください。

## 5. テストの更新と確認

- `tests/test_colab.py`、`tests/test_datasets.py`、`tests/test_lab_slurm.py` を削除します。
- `tests/test_smoke.py` から `outputs/.saved`・`tags["slurm.job_id"]`・`experiment_name` の検証を外し、正常終了時に `outputs/.saved` を作らないこと、`hac.start_run(run_name=...)` で呼ばれること、例外時に失敗が伝播し学習失敗時は `hac.save_artifact` が呼ばれないこと、正常時に生成ファイルを `hac.save_artifact` へ渡すことを確認するよう更新します。
- リポジトリ内で `scripts/download_data.py`・`scripts/colab.py`・`scripts/lab-`・`outputs/.saved`・`competition.datasets`・`experiment_name` を検索し、残った参照を更新します。

```bash
uv run python experiments/261218_smoke/run.py
uv run python -m unittest discover -s tests
```

## 6. 使い方の対応表

| 用途 | 移行前 | 移行後 |
|---|---|---|
| ローカルでのデータ取得 | `uv run python scripts/download_data.py [--only raw,features]` | `uv run hac dataset download [--only raw,features]` |
| Slurm でのデータ取得 | `-f script=scripts/download_data.py -f args_json='["--only","raw,features"]'` | `-f script=@dataset -f args_json='["--only","raw,features"]'` |
| Private Dataset 作成・共有 | `kaggle datasets create -p <dir> -t` 後に Web UI で共有 | `uv run hac dataset upload <dir>` |
| Private Dataset 版追加 | `kaggle datasets version -p <dir> -t -m "<notes>"` | `uv run hac dataset upload <dir> -m "<notes>"` |
| 共有権限の再確認・再試行 | Web UI で手動確認 | `uv run hac dataset upload <dir> --share-only` |
| Google Colab 実行 | `uv run python scripts/colab.py [options] <path.py> [args...]` | `uv run hac colab run [options] <path.py> [args...]` |
| Slurm ジョブ投入 | `scripts/lab-submit.sh` | `hac lab submit` |
| Slurm 手動掃除 | `GITHUB_REPOSITORY_ID=123456789 python3 scripts/lab-cleanup.py` | `GITHUB_REPOSITORY_ID=123456789 uv tool run --isolated --no-config --python 3.14 --from "git+https://github.com/hardcore-ai-club/hac-core.git@3427cd90db7716a644c8705876c709803f76888f" hac lab cleanup` |

詳細は [datasets.md](datasets.md)、[colab.md](colab.md)、[lab.md](lab.md)、[usage.md](usage.md) を参照してください。

## 7. 注意事項・未検証事項

- 更新時も、投入と掃除に使う `hac-core` の SHA は信頼できるワークフロー側で固定します。実験コミットの `pyproject.toml` や `uv.lock` からは取得しません。
- 移行前に古い `outputs/.saved` を生成した既存ジョブのフォルダは `hac lab cleanup` の自動削除対象外のため、必要に応じて管理者が手動で確認・削除してください。
- 実環境での初回確認が必要な未検証事項は次のとおりです。
  - self-hosted runner（`lab-gpu`）上での Python 3.14 指定 `uv tool run ... hac lab submit` / `hac lab cleanup` の動作、および実ジョブ完了後の `repo/outputs` SHA-256 照合による自動回収
  - 実 Kaggle サービスへの Private Dataset の新規作成・版追加・Group 共有と、権限が必要なデータの取得。公開 Dataset は標準ファイルと短期トークンの両方で取得を確認済み
  - 実 Google Colab VM 上での `hac colab run`（`--data` と `--hac` の併用を含む）
