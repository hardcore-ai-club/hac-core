# AGENTS.md

公開 Python パッケージ `hac-core`（MLflow 実験管理と rclone 経由の Google Drive 成果物共有）の開発・保守指針です。対象環境は Python 3.11 以上、Windows / Linux / Google Colab（原則 Google Colab CLI 経由）、rclone 1.70.3 以上とし、CI、Git hooks、共通ワークフロー、Runner、プロジェクトテンプレートは対象外とします。Colab の起動・環境構築・認証受け渡しは今後 `kaggle-template` が担当予定のため、`hac-core` に専用処理は入れません。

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
- `MLFLOW_TRACKING_URI`・`CF_ACCESS_CLIENT_ID`・`CF_ACCESS_CLIENT_SECRET`・`HAC_DRIVE_FOLDER_ID` はチーム共通とし、`HAC_USER`・Google Drive OAuth・`rclone` 設定・Kaggle API Token は各自とする。
- `MLFLOW_TRACKING_URI` は必須。Cloudflare Access 利用時は `https://` に限定し、全員で 1 組の Service Token（非公開配布・公開禁止）を URI と同じ設定元にセットで要求する。設定先オリジン以外への送出、リダイレクト、TLS 検証無効化を拒否する。
- `HAC_USER` 省略時は OS ユーザー名、`HAC_RCLONE_REMOTE` の既定値は `gdrive`。`HAC_DRIVE_FOLDER_ID` は Drive 保存と `hac doctor` で必須とし、全コンペ共通の親フォルダ `mlflow` を指定してコンペごとの再設定を不要とする。
- Kaggle API Token（各自が `https://www.kaggle.com/settings/api` で生成）は `hac doctor` で必須とし、環境変数 `KAGGLE_API_TOKEN` > `~/.config/hac-core/.env` の `KAGGLE_API_TOKEN` > `~/.kaggle/access_token`（Windows は `%USERPROFILE%` 以下、`.txt` も可）の順でトークン値自体を読む（ファイルパス指定不可、既存設定があれば重複設定不要）。認証成功時は `Kaggle (API token): OK` を出力し、未設定・失効・通信失敗は非ゼロで終了する（コンペの参加権は確認しない）。学習・取得 API では要求せず、環境変数への自動エクスポートは行わず、外部 CLI の OAuth ログインとは別扱いとする。
- 小容量ファイルとパラメータ・メトリクスは標準 `mlflow`、大容量成果物だけ明示的に Drive へ保存し、サイズ自動振り分けは入れない。
- `hac.configure()` 後の `mlflow.start_run()` 併用と各公開 API の自動設定読み込みを維持する。`hac.start_run()` の自動タグは `src/hac_core/metadata.py` を基準とし、機微情報（ホスト名・プライベート URL・ローカル絶対パス等）を出さない。
- `with hac.start_run(...)` は Python の標準出力・標準エラーを通常どおり表示し、終了時に直近約 1 MiB を MLflow の `logs/console.log` に保存する。`capture_logs=False` と `with` を使わない手動実行では収集しない。
- 保存前に Cloudflare 認証情報や代表的な認証ヘッダーをマスクする。例外時は可能な限り Traceback を含め、保存失敗時は秘密を含まない警告を出して元の実験結果・例外を維持する。
- `hac.save_artifact(path, *, run_id=None) -> dict` は通常ファイル 1 件またはフォルダ 1 件を `mlflow/<Experiment 名>/<Run ID>/<SHA256>/<名前>/...` へ保存する（Experiment 名は安全な単一の名前）。ハッシュは通常ファイルで内容、フォルダで構成と内容から生成する。
- 通常ファイルは検証後に MLflow タグへ記録し（新規は `experiment` を含み、旧形式は含まない）、フォルダは各ファイル検証後に目録（相対パス・ID・サイズ・SHA-256）を Drive へ保存してから Run へ 1 件だけ登録する（`type="directory"`、`size_bytes` は合計、`sha256` と `file_id` は目録）。
- 書きかけは取得対象外とし、失敗時は同じ Run ID と未変更の対象で再実行して検証済みファイルを再送しない。別内容・同名の上書きは禁止し、既存の `Run ID` 直下の旧形式ファイルは移動不要で一覧・復元・同じファイルの再保存を維持する。
- `hac.list_artifacts(run_id) -> list[dict]` は Drive へ接続せず Run タグから一覧を返す（フォルダはトップ 1 件）。`hac.fetch_artifacts(run_id, destination, *, name=None) -> Path` は未作成ディレクトリへの復元のみ許可し、`name` 指定時はファイルまたはトップのフォルダ 1 件を内部階層・空フォルダごと復元する。
- 対象は通常ファイルとフォルダのみとし、SHA-256・サイズ検証と、リンク・隠しファイル・代表的な認証名・移植できない名前・大小文字衝突・同名重複・上書きの拒否を行う。
- CLI は `hac doctor`（読み取り専用）、`hac save RUN_ID PATH`（ファイル・フォルダ対応、JSON 出力）、`hac list RUN_ID`（JSON 出力）、`hac fetch RUN_ID DEST [--name NAME]`（パス出力）を維持する。
- rclone は `--ask-password=false --interactive=false` で呼び出し、エラー出力に rclone の生出力や認証情報を含めない。

## 公開リポジトリの制約とドキュメント同期

- 個人名、プライベートリポジトリ固有の情報、コンペ名・実データ、実運用のドメイン・Drive ID・認証値・OAuth トークンをコード、テスト、ドキュメント、コミットへ含めない（例示は `example.com` 等のプレースホルダーを使う）。個人の容量プランや具体的な容量数値も公開しない。
- `.env`、`rclone.conf*`、`*.pem`、`*.key`、`credentials*.json`、Kaggle の `access_token*` 等の秘密ファイルをコミットしない。Google Drive OAuth、`rclone` 設定、個人の Kaggle API Token など個人認証情報の共有は案内しない（設定例では `KAGGLE_API_TOKEN` を必ずコメントアウトする）。
- 自動テストや通常の開発作業では実運用の MLflow サーバー、Google Drive、Kaggle API へ接続せず、モックやローカル一時ディレクトリで検証する。ユーザーから実環境確認の明示的な依頼がある場合を除き、実インフラへ接続・変更しない。
- 環境変数、公開 API、CLI、自動タグを変更したときは `README.md` と `.env.example`（必要に応じて `AGENTS.md`）を同時に更新する。
