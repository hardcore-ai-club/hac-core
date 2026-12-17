# AGENTS.md

公開 Python パッケージ `hac-core`（MLflow 実験管理と rclone 経由の Google Drive 成果物共有）の開発・保守指針です。対象環境は Python 3.11 以上、Windows / Linux / Google Colab、rclone 1.70.3 以上とし、CI、Git hooks、共通ワークフロー、Runner、プロジェクトテンプレートは対象外とします。

## 構成と検証

パッケージ本体は `src/hac_core/`（`uv_build`）、テストは `tests/` にあります。変更後は次を実行します。

```bash
uv sync --locked
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv build
```

## 設計上の不変条件

仕様変更の明示的な指示がない限り、次を維持してください。

- 設定は `~/.config/hac-core/.env` のみ読み込み、cwd の `.env` は読まない。プロセス環境変数を優先する。
- `MLFLOW_TRACKING_URI` は必須。Cloudflare Access 利用時は `https://` に限定し、`CF_ACCESS_CLIENT_ID`・`CF_ACCESS_CLIENT_SECRET` を URI と同じ設定元にセットで要求する。設定先オリジン以外への送出、リダイレクト、TLS 検証無効化を拒否する。
- `HAC_USER` 省略時は OS ユーザー名、`HAC_RCLONE_REMOTE` の既定値は `gdrive`、`HAC_DRIVE_FOLDER_ID` は Drive 保存と `hac doctor` で必須とする。
- 小容量ファイルとパラメータ・メトリクスは標準 `mlflow`、大容量成果物だけ明示的に Drive へ保存し、サイズ自動振り分けは入れない。
- `hac.configure()` 後の `mlflow.start_run()` 併用と、各公開 API の自動設定読み込みを維持する。`hac.start_run()` の自動タグは `src/hac_core/metadata.py` を基準とし、ホスト名・プライベート URL・ローカル絶対パスなどの機微情報を出さない。
- `hac.save_artifact(path, *, run_id=None) -> dict` は通常ファイル 1 件を Drive の `<RUN_ID>/<SHA256>/<ファイル名>` へ保存し、SHA-256・サイズ・Drive ID 検証後に MLflow タグへ記録する。同一 Run・同一ファイルの再試行を許容し、別内容・同名の上書きは禁止する。
- `hac.list_artifacts(run_id) -> list[dict]` は Drive へ接続せず Run タグから一覧を返す。`hac.fetch_artifacts(run_id, destination, *, name=None) -> Path` は未作成ディレクトリへの復元のみ許可し、SHA-256・サイズ検証、不正ファイル名・同名重複・上書きの拒否を行う。
- CLI は `hac doctor`（読み取り専用）、`hac save RUN_ID PATH`（JSON 出力）、`hac list RUN_ID`（JSON 出力）、`hac fetch RUN_ID DEST [--name NAME]`（パス出力）を維持する。
- rclone は `--ask-password=false --interactive=false` で呼び出し、エラー出力に rclone の生出力や認証情報を含めない。

## 公開リポジトリの制約とドキュメント同期

- 個人名、プライベートリポジトリ固有の情報、実運用のドメイン・Drive ID・認証値・OAuth トークンをコード、テスト、ドキュメント、コミットへ含めない（例示は `example.com` 等のプレースホルダーを使う）。個人の容量プランや具体的な容量数値も公開しない。
- `.env`、`rclone.conf*`、`*.pem`、`*.key`、`credentials*.json` 等の秘密ファイルをコミットしない。ドキュメントで認証情報の共有を案内しない。
- 自動テストや通常の開発作業では実運用の MLflow サーバーや Google Drive へ接続せず、モックやローカル一時ディレクトリで検証する。ユーザーから実環境確認の明示的な依頼がある場合を除き、実インフラへ接続・変更しない。
- 環境変数、公開 API、CLI、自動タグを変更したときは `README.md` と `.env.example`（必要に応じて `AGENTS.md`）を同時に更新する。
