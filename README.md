# hac-core

Hardcore AI Club の実験を MLflow に記録し、モデルの重みや OOF 予測を Run ID で共有する Python パッケージです。大きなファイルは各計算機から Google Drive に直接転送します。

## すぐ試す（手元 → Run ID → 別 PC）

初回は両方の PC で[インストール](#要件とインストール)と[初期設定](#初期設定)を済ませます。実験を始めたら `run.info.run_id` を控えてください。保存途中で失敗しても同じ Run ID で再試行できます。

```python
from pathlib import Path
import mlflow
import hac_core as hac

# 動作確認用に小さなデモファイルを新規作成（実運用では既存の重みファイル等を指定）
demo = Path("hac_demo")
demo.mkdir(exist_ok=False)
(demo / "config.txt").write_text("lr=1e-3\n", encoding="utf-8")
(demo / "model.bin").write_bytes(b"demo-weights")

with hac.start_run("example-experiment", run_name="baseline-v1") as run:
    print(run.info.run_id)
    mlflow.log_param("lr", 1e-3)
    mlflow.log_metric("cv", 0.85)
    mlflow.log_artifact(str(demo / "config.txt"))  # 小容量ファイルは標準 MLflow
    hac.save_artifact(demo / "model.bin")  # 大容量ファイルは明示的に Drive へ
```

別の PC で `RUN_ID` を受け取った値に置き換えると、`restored_run/model.bin` を復元できます。復元先には未作成のディレクトリを指定してください。`config.txt` は MLflow の画面や [MLflow の標準 API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.artifacts.html) から取得できます。

```bash
uv run hac list RUN_ID
uv run hac fetch RUN_ID restored_run
```

## 要件とインストール

- Python 3.11 以上。Windows、Linux、Google Colab を想定
- rclone 1.70.3 以上（Google Drive の確認・保存・復元を使う場合）

```bash
uv add git+https://github.com/hardcore-ai-club/hac-core.git
```

フォルダを共有するには、保存側と復元側の両方で hac-core 0.2.0 以上を使います。上記の方法で導入済みのプロジェクトは `uv sync --upgrade-package hac-core` で更新できます。

## 初期設定

`hac-core` はホーム配下の `~/.config/hac-core/.env`（Windows は `%USERPROFILE%\.config\hac-core\.env`）だけを読み込み、カレントディレクトリの `.env` は読みません。プロセスの環境変数が設定されている場合は、環境変数が設定ファイルより優先されます。

`uv add` で導入したプロジェクトにはテンプレートが手元にないため、リポジトリ上の [.env.example](.env.example) を参考に、既存ファイルを上書きしない形で設定ファイルを作成してください。Linux / macOS では権限を所有者のみ読み書き可（`chmod 600 ~/.config/hac-core/.env`）にします。

| 環境変数 | 必須条件 | 共有範囲 | 内容 |
|---|---|---|---|
| `MLFLOW_TRACKING_URI` | 必須 | チーム共通 | MLflow サーバーの URL（例 `https://mlflow.example.com`） |
| `CF_ACCESS_CLIENT_ID` | Cloudflare 利用時 | チーム共通 | Service Token の ID（`https://` とシークレットがセット） |
| `CF_ACCESS_CLIENT_SECRET` | Cloudflare 利用時 | チーム共通 | Service Token のシークレット（ID とセット） |
| `HAC_DRIVE_FOLDER_ID` | Drive 保存・`hac doctor` | チーム共通 | 全コンペ共通の親フォルダ `mlflow` の ID |
| `HAC_RCLONE_REMOTE` | 任意 | 各自 | rclone の `drive` リモート名（既定 `gdrive`、末尾の `:` 不要） |
| `HAC_USER` | 任意 | 各自 | `mlflow.user` タグの実行者名（省略時は OS ユーザー名） |

[Cloudflare Access の Service Token](https://developers.cloudflare.com/cloudflare-one/access-controls/service-credentials/service-tokens/) は全員で 1 組を安全な非公開経路で配布し、公開しないでください。使う場合は `MLFLOW_TRACKING_URI`・ID・シークレットの 3 つを環境変数か設定ファイルのどちらかにそろえ、URL に認証情報を含めず TLS 検証を有効にします。設定ファイル内の `${VAR}` は展開しません。Google Drive OAuth と `rclone` 設定は各自で用意します。

### rclone の準備

1. 全コンペ共通の共有親フォルダ `mlflow` の URL の `/folders/` 以降の ID を `HAC_DRIVE_FOLDER_ID` に指定します（コンペごとの再設定不要）。保存には編集権限、復元には閲覧とダウンロードの権限が必要です。
2. [rclone をインストール](https://rclone.org/install/)し、各自の Google アカウントで [Google Drive リモート](https://rclone.org/drive/)を用意します。既存のリモートを使う場合は `HAC_RCLONE_REMOTE` をその名前に合わせ、新規作成する場合は `rclone config` で名前 `gdrive`・種類 `drive` として認証します。
3. `rclone.conf` や OAuth トークンはリポジトリや共有フォルダに置かず、Linux では `rclone.conf` の権限を `600` にします。`hac-core` は rclone を非対話で実行します。

### Google Colab での利用

Google Colab は原則 Google Colab CLI 経由で利用します。起動・環境構築・認証受け渡しは今後 `kaggle-template` が担当する予定であり、`hac-core` 側に Colab 専用の処理はありません。

### 接続確認

ローカル環境では `uv run hac doctor` を実行します。`hac doctor` は読み取り専用で、設定・MLflow 到達性・rclone リモート・Drive フォルダの参照可否を確認し、書き込みテストは行いません。

## Drive 容量の仕組みと使い分け

[マイドライブの共有フォルダ](https://support.google.com/drive/answer/17196458?hl=ja)では、アップロードした人の保存容量を消費します。フォルダを共有しても、個人の契約容量はチームに分配されません。[Google Workspace の共有ドライブ](https://support.google.com/a/users/answer/7212025?hl=ja)では組織がファイルを所有します。Google アカウント・Google Drive OAuth・`rclone.conf` は各自で管理し、メンバー間で共有しないでください。

ファイルサイズによる自動振り分け機能はありません。パラメータ、メトリクス、小容量ファイルは標準の `mlflow` を使い、モデル重みや OOF 予測などの大容量成果物だけ明示的に `hac.save_artifact` または `hac save` で Drive へ保存します。

## Python API と CLI

各 API は未設定時に自動で設定を読み込みます。既存 Run の再開やネストした Run には、`hac.configure()` のあとに標準の `mlflow.start_run()` を併用してください。

`hac.start_run(experiment, run_name=None, *, tags=None)` は `src/hac_core/metadata.py` に従い、`mlflow.user`、`hac.os`、`hac.arch`、`hac.python.version`、`hac.environment`（`slurm` / `colab` / `local`）、取得できる場合は `hac.hac-core.version`、`hac.mlflow.version`、`hac.gpu.name`、`hac.git.commit`（`mlflow.source.git.commit`）、`hac.git.branch`、`hac.git.dirty` を付与します。機微な URL やローカル絶対パスを避けるため、`mlflow.source.git.repoURL` は空文字、`mlflow.source.name` は `"hac-core"` で上書きされます。

- `hac.save_artifact(path, *, run_id=None) -> dict` — 通常ファイル 1 件またはフォルダ 1 件を検証して Drive へ保存し、最後に MLflow Run タグへ 1 件だけ登録します。失敗時は同じ `run_id` と変更していない対象で再実行でき、Drive 上で検証済みのファイルは再送しません。登録前の書きかけは取得対象外、同一 Run 内での別内容・同名の上書きは禁止です（同名成果物の並列保存も避けてください）。
- `hac.list_artifacts(run_id) -> list[dict]` — Drive へ接続せず MLflow Run タグから成果物参照の一覧を返します。フォルダはトップのフォルダ 1 件として扱います。
- `hac.fetch_artifacts(run_id, destination, *, name=None) -> Path` — Run に登録した Drive 成果物をすべて取得し、全ファイルの SHA-256 とサイズを検証してから未作成ディレクトリ `destination` に復元します。`name` を指定するとファイル 1 件またはトップのフォルダ 1 件だけ取得します。

### フォルダの保存と復元

Hugging Face の `save_pretrained` で出力したフォルダも、圧縮せずそのまま保存・復元できます。

```python
# 保存側（アクティブな Run 内）
model.save_pretrained("model")
tokenizer.save_pretrained("model")
hac.save_artifact("model")

# 復元側（restored/model/... に内部階層と空フォルダを維持して復元）
hac.fetch_artifacts(run_id, "restored", name="model")
```

### Drive の保存先と参照形式

新規保存では共有親フォルダ `mlflow` の配下に次の構造で配置されます（Experiment 名は安全な単一の名前）。

```text
mlflow/
└── example-competition/          # Experiment 名
    └── 0123456789abcdef.../      # Run ID
        ├── <内容のSHA256>/
        │   └── model.bin
        └── <構成と内容のSHA256>/
            ├── .hac-manifest.json
            └── model/
                ├── config.json
                └── ...
```

- パス上のハッシュは、通常ファイルではファイル内容の SHA-256、フォルダではファイル構成と内容から生成した SHA-256 を使います。
- フォルダ保存時は各ファイルを検証したあと、相対パス・Drive ID・サイズ・SHA-256 を記した小さな目録（`.hac-manifest.json`）を Drive に保存してから Run タグへ登録します。
- 既存の `Run ID` 直下の旧形式ファイルは移動不要で、一覧・復元・同じファイルの再保存を維持します。
- 対象は通常ファイルとフォルダのみです。リンク、隠しファイル・隠しフォルダ（`.` 始まり）、`rclone.conf` など代表的な認証ファイル名、移植できない名前（パス区切り・予約名等）、大小文字衝突は拒否します。中身から秘密情報を検出する機能はないため、保存前に確認してください。

`save_artifact` と `list_artifacts` が返す Drive 参照の例（新規ファイル）は次のとおりです。旧形式で保存されたファイル参照には `"experiment"` キーがありません。フォルダ参照は `"type": "directory"` で識別し、`size_bytes` は配下ファイルの合計サイズ、`sha256` と `file_id` は目録ファイルの値になります。

```json
{
  "name": "model.bin",
  "experiment": "example-competition",
  "file_id": "1ExampleDriveFileId",
  "size_bytes": 12,
  "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "url": "https://drive.google.com/open?id=1ExampleDriveFileId"
}
```

SHA-256 検証は転送時の整合性を確認する仕組みであり、モデルの安全性を保証するものではありません。信頼できない配布元のモデルや pickle を含むファイルは、ハッシュが一致してもそのまま実行しないでください。

| CLI コマンド | 動作と出力 |
|---|---|
| `uv run hac doctor` | 設定・MLflow・rclone・Drive フォルダを読み取り専用で検査 |
| `uv run hac save RUN_ID PATH` | 通常ファイル 1 件またはフォルダ 1 件を保存し、登録した Drive 参照を JSON で出力 |
| `uv run hac list RUN_ID` | Run の Drive 参照一覧を JSON で出力（フォルダはトップのフォルダ 1 件） |
| `uv run hac fetch RUN_ID DEST [--name NAME]` | 未作成ディレクトリ `DEST` へ復元し、復元先パスを出力（`--name` はファイルまたはトップのフォルダ 1 件） |

## トラブルシュート

| 症状 | 確認と対処 |
|---|---|
| `MLFLOW_TRACKING_URI` のエラー | `~/.config/hac-core/.env` または環境変数を確認する（cwd の `.env` は読まれない）。URL に認証情報やクエリを含めない |
| Cloudflare Access の認証・リダイレクトエラー | `https://` の URI と両認証情報を同じ設定元にそろえ、トークン期限と Access ポリシーを確認する |
| rclone 未検出・リモートエラー | rclone 1.70.3 以上を `PATH` に追加し、`drive` リモートを設定する。`HAC_RCLONE_REMOTE` に末尾の `:` を付けない |
| Drive アクセス失敗 | `HAC_DRIVE_FOLDER_ID` と共有フォルダ権限を確認する。トークン失効時は `rclone config reconnect REMOTE:` で再認証する |
| `save` の途中失敗・同名エラー | 同じファイルまたは変更していないフォルダのまま `uv run hac save RUN_ID PATH` を再実行する（検証済みファイルは再送しない）。別内容を保存する場合は名前か Run を分ける |
| `fetch` が既存パスで拒否される | 既存ファイルは消さず、別の未作成ディレクトリ名を `destination` に指定して再実行する |
| SHA-256・サイズ不一致 | Drive 上の同名重複や不完全ファイルを確認し、原因解消後に再試行する |

## 開発

```bash
uv sync --locked
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv build
```
