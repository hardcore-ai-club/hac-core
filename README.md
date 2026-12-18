# hac-core

Hardcore AI Club の実験を MLflow に記録し、大容量ファイルを Google Drive で共有するパッケージです。

> **`.env` の内容は管理者に聞いてください。**
> チーム共通の 4 項目は非公開で受け取ります。あわせて、自分の Google アカウントで共有フォルダ `mlflow` を使えるよう管理者に依頼してください。保存には編集権限、復元には閲覧・ダウンロード権限が必要です。

## 1. 必要なツールを入れる

Windows / Linux で [uv](https://docs.astral.sh/uv/getting-started/installation/)、[Git](https://git-scm.com/downloads)、[rclone 1.70.3 以上](https://rclone.org/install/) をインストールします。Python 3.11 以上は uv で用意できます。

## 2. プロジェクトへの導入

コンペのプロジェクトに `hac-core` が入っている場合は、プロジェクトのルートで `uv sync` を実行して手順 3 に進みます。既存の `uv.lock` を更新する場合は `uv sync --upgrade-package hac-core` を実行します。

まだ入っていない場合は、プロジェクトのルートで次を実行します。新規プロジェクトなら、先に空のフォルダで `uv init --bare --python 3.12` を実行してください。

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

# 各自で設定（省略時は順に gdrive、OS のユーザー名）
HAC_RCLONE_REMOTE=gdrive
HAC_USER=your-handle
# Kaggle API Token（既存設定がなければ手順 5 でトークン値自体を設定。ファイルパス不可）
# KAGGLE_API_TOKEN=your_kaggle_api_token
```

プロジェクト内の `.env` は読み込みません。環境変数が優先されるため、MLflow の HTTPS URL と Cloudflare の ID・シークレットは同じ設定元にそろえます。`.env`、`rclone.conf`、個人の Kaggle API Token はコミットしたり共有フォルダに置いたりしないでください。

## 4. Google Drive の rclone 設定（各自）

各自の Google アカウントで認証します。既存の設定を使う場合は `rclone listremotes --long` で種類が `drive` の接続先を確認し、名前を末尾の `:` なしで `HAC_RCLONE_REMOTE` に設定して手順 5 へ進みます。名前は半角英数字で始め、以降は半角英数字・`-`・`_` を使えます。

### 初めて接続する場合

1. [Google Cloud Console](https://console.cloud.google.com/) でプロジェクトを作成し、Google Drive API を有効にします。
2. 「Google Auth Platform」で同意画面を設定します。「対象」は「外部」を選び、自分をテストユーザーに追加します。「データアクセス」で `https://www.googleapis.com/auth/drive` を追加します。
3. 「クライアント」で「デスクトップ アプリ」を選び、[OAuth クライアントを作成](https://rclone.org/drive/#making-your-own-client-id)して ID とシークレットを控えます。

続けて `rclone config` を実行し、次のように入力します。

| プロンプト | 入力 | 補足 |
|---|---|---|
| `n/s/q>` / `name>` / `Storage>` | `n` / `gdrive` / `drive` | 名前は `.env` の `HAC_RCLONE_REMOTE` と一致させる |
| `client_id>` / `client_secret>` | 直前に作成した Google の ID / シークレット | Cloudflare の `CF_ACCESS_*` は入れない |
| `scope>` | `drive` | 共有フォルダ以外の Drive ファイルにも読み書きを許可 |
| `service_account_file>` / `Edit advanced config?` | 空欄で Enter / `n` | 個人ログインのため既定のまま |
| `Use web browser ...?` | `y`（ブラウザなしは `n`） | 共有先のアカウントで許可。`n` の場合は表示されたコマンドを手元の PC で実行して結果を貼る |
| `Shared Drive (Team Drive)?` / `Keep ...?` | `n` / `y` → `q` | マイドライブの共有フォルダなら `n`。設定を `y` で保存し `q` で終了 |

公開ステータスが「テスト」の間は[更新トークンが 7 日で失効](https://developers.google.com/identity/protocols/oauth2#expiration)します。期限が切れたら `rclone config reconnect gdrive:` で再認証します。接続名を変えた場合は `gdrive` を読み替えてください。

## 5. Kaggle API Token の設定（各自）

`uv run hac doctor` の認証確認に各自の Kaggle API Token が必須です。[Kaggle の API 設定ページ](https://www.kaggle.com/settings/api)で発行し、次の優先順のいずれかに**トークン値自体**を設定します（ファイルパスの指定は不可）。

1. 環境変数 `KAGGLE_API_TOKEN`
2. `~/.config/hac-core/.env`（Windows は `%USERPROFILE%\.config\hac-core\.env`）の `KAGGLE_API_TOKEN`
3. `~/.kaggle/access_token`（Windows は `%USERPROFILE%\.kaggle\access_token`、`.txt` も可）

設定済みなら再発行は不要です。`.env` に記入する場合は `KAGGLE_API_TOKEN` の行頭の `#` を外します。個人のトークンは共有しないでください。

`hac doctor` はトークンを環境変数に書き出しません。Kaggle CLI の OAuth を利用する場合は別途 `kaggle auth login` を実行します。

## 6. 接続確認

プロジェクトのルートで実行します。

```bash
uv run hac doctor
```

3 項目がすべて `OK` なら設定完了です。Cloudflare Access を使わない場合、MLflow は `MLflow (standard): OK` と表示されます。書き込み権限やコンペの参加権は検査しません。

```text
Kaggle (API token): OK
MLflow (Cloudflare Access): OK
Google Drive (rclone, list): OK
```

失敗した項目に応じて次を確認してください。

- Kaggle はトークンの設定先と有効期限、ネットワーク接続
- MLflow は `.env` の場所と共通の認証情報
- Drive は rclone の接続名、`HAC_DRIVE_FOLDER_ID`、共有権限

`hac-core` 0.3.0 以降では、`with hac.start_run(...)` 内の標準出力・標準エラーを終了時に MLflow の `logs/console.log` へ自動保存します。実験の記録、ログ保存の無効化、Run ID からの復元は[利用ガイド](docs/usage.md)を参照してください。

Google Colab は原則 Google Colab CLI 経由で使います。起動・環境構築・認証情報の受け渡しは今後 `kaggle-template` で扱う予定です。
