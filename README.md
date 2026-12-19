# hac-core

Hardcore AI Club の実験を MLflow に記録し、大容量ファイルを Google Drive で共有するパッケージです。

> **`.env` の内容は管理者に聞いてください。**
> チーム共通の 4 項目は非公開で受け取ります。あわせて、自分の Google アカウントで共有フォルダ `mlflow` を使えるよう管理者に依頼してください。保存には編集権限、復元には閲覧・ダウンロード権限が必要です。

## 1. 必要なツールを入れる

Windows / Linux で [uv](https://docs.astral.sh/uv/getting-started/installation/)、[Git](https://git-scm.com/downloads) をインストールします。開発・新規プロジェクトでは Python 3.14 を基準としており、uv で用意できます（3.11 以上に対応）。

## 2. プロジェクトへの導入

コンペのプロジェクトに `hac-core` が入っている場合は、プロジェクトのルートで `uv sync` を実行して手順 3 に進みます。既存の `uv.lock` を更新する場合は `uv sync --upgrade-package hac-core` を実行します。

まだ入っていない場合は、プロジェクトのルートで次を実行します。新規プロジェクトなら、先に空のフォルダで `uv init --bare --python 3.14` を実行してください。

```bash
uv add git+https://github.com/hardcore-ai-club/hac-core.git
```

## 3. 設定ファイル（`.env`）の作成

ホームに設定を一度保存すれば、すべてのコンペで使えます。使っている OS のコマンドでファイルを開きます。

```bash
# Linux / macOS (~/.config/hac-core/.env)
mkdir -p ~/.config/hac-core
touch ~/.config/hac-core/.env
chmod 600 ~/.config/hac-core/.env
${EDITOR:-nano} ~/.config/hac-core/.env
```

```powershell
# Windows PowerShell (%USERPROFILE%\.config\hac-core\.env)
$p = "$env:USERPROFILE\.config\hac-core\.env"
New-Item -ItemType Directory -Force -Path (Split-Path $p) | Out-Null
if (!(Test-Path $p)) { New-Item -ItemType File -Path $p | Out-Null }
notepad $p
```

下の例の先頭 4 項目を管理者から受け取った値に、`your-handle` を自分の実験者名に置き換えて保存します。

```dotenv
# チーム共通（管理者に聞く）
MLFLOW_TRACKING_URI=https://mlflow.example.com
CF_ACCESS_CLIENT_ID=your-cloudflare-client-id.access
CF_ACCESS_CLIENT_SECRET=your-cloudflare-client-secret
HAC_DRIVE_FOLDER_ID=your_google_drive_folder_id

# 各自で設定（省略時はOS のユーザー名）
HAC_USER=your-handle
```

プロジェクト内の `.env` は読み込みません。環境変数が優先されるため、MLflow の HTTPS URL と Cloudflare の ID・シークレットは同じ設定元にそろえます。`.env`、OAuth クライアント JSON、`drive.json`、個人の Kaggle API Token はコミットしたり共有フォルダに置いたりしないでください。

## 4. Google Drive の認証（各自）

0.7.0 以降はローカル・Colab・Slurm ともに `google-api-python-client` で Google Drive API v3 を直接呼び出します。通常の実行に rclone は不要です。

1. [Google Cloud](https://console.cloud.google.com/) で Google Drive API を有効にし、OAuth 同意画面を設定します。外部向けのテスト中は自分をテストユーザーに追加します。
2. OAuth クライアントを「デスクトップ アプリ」で作成し、JSON をプロジェクト外に保存します。
3. ブラウザを使える端末で次のパスを置き換えて実行し、共有フォルダを使えるアカウントで許可します。認証結果は同じ端末の `localhost` に戻ります。

```bash
uv run hac drive login --client /path/to/client_secret.json
```

[要求する権限](https://developers.google.com/workspace/drive/api/guides/api-specific-auth)は `https://www.googleapis.com/auth/drive` で、共有フォルダ以外のファイルにも及びます。外部向けアプリの公開ステータスが「テスト」の場合、[更新トークンは 7 日で失効します](https://developers.google.com/identity/protocols/oauth2#expiration)。

### 既存の rclone 設定から移行する場合

独自の `client_id`・`client_secret` と `refresh_token` が設定済みの Drive 接続なら、ログインの代わりにローカルの rclone CLI から一度だけ取り込めます。rclone 標準のクライアントを使っている場合は上記の手順でログインしてください。

```bash
uv run hac drive import-rclone
```

接続名は `--remote NAME`、`HAC_RCLONE_REMOTE`、`gdrive` の順で決まります。取り込み時はトークンの更新に成功してから保存します。

### 認証情報の保存先

どちらの方法でも更新トークンを含む個人用の認証情報（authorized user JSON）を `~/.config/hac-core/drive.json` に保存します。保存先・読み込み先は環境変数 `HAC_DRIVE_CREDENTIALS` に絶対パスを指定して変更できます。既存ファイルを上書きする場合だけコマンドに `--force` を付けます。

ブラウザのない自分専用の端末には、生成した `drive.json` を SSH などで安全にコピーし、Linux では `chmod 600 ~/.config/hac-core/drive.json` で保護してください。共有アカウントには個人の認証情報を置かないでください。

## 5. Kaggle API Token の設定（各自）

各自で [Kaggle の API 設定ページ](https://www.kaggle.com/settings/api)からトークンを発行し、`~/.kaggle/access_token`（Windows は `%USERPROFILE%\.kaggle\access_token`）に値だけを 1 行で保存します。すでに設定済みならそのまま使えます。`.env` への記載や Kaggle OAuth ログインは不要です。

個人のトークンは共有せず、Linux では `chmod 600 ~/.kaggle/access_token` で保護してください。環境変数 `KAGGLE_API_TOKEN` に値がある場合はそちらを優先します。

Dataset の取得・アップロードや Colab の `--data` を使う場合は、プロジェクトに [`hac-core[datasets]`](docs/datasets.md#導入と前提ツール) を入れてください。

## 6. 接続確認

プロジェクトのルートで実行します。

```bash
uv run hac doctor
```

3 項目がすべて `OK` なら設定完了です。Kaggle はトークンを読み取って形式を確認します。Kaggle への接続や失効の確認、Drive への書き込みは行いません。

```text
Kaggle (token file): OK
MLflow (Cloudflare Access): OK
Google Drive (API v3): OK
```

`KAGGLE_API_TOKEN` を使う場合は `Kaggle (KAGGLE_API_TOKEN): OK`、Cloudflare Access を使わない場合は `MLflow (standard): OK` と表示されます。失敗した項目に応じて次を確認してください。

- Kaggle はファイル名、読み取り権限、トークン値だけが 1 行で入っているか、古い `KAGGLE_API_TOKEN` が残っていないか
- MLflow は `.env` の場所と共通の認証情報
- Drive は `drive.json` の場所と有効性、`HAC_DRIVE_FOLDER_ID`、共有権限

`hac-core` 0.3.0 以降では、`with hac.start_run(...)` 内の標準出力・標準エラーを終了時に MLflow の `logs/console.log` へ自動保存します。実験の記録、ログ保存の無効化、Run ID からの復元は[利用ガイド](docs/usage.md)を参照してください。

Google Colab は Google Colab CLI 経由で `uv run hac colab run` から使います（[Google Colab での実行](docs/colab.md)）。

## ガイド

- [実験管理と成果物の共有](docs/usage.md)
- [Kaggle Dataset の共有と取得](docs/datasets.md)
- [Google Colab での実行](docs/colab.md)
- [研究室 Slurm GPU での実行](docs/lab.md)
- [kaggle-template 移行ガイド](docs/migration.md)
