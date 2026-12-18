# Google Colab での実行

Linux または WSL（Windows は WSL を利用）のリポジトリルートから、コミット済みコードを Google Colab の一時 VM 上で実行します。

## 導入と認証

手元に `ssh`・`ssh-keygen`・`git` と [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) `0.8.1` を用意します。

```bash
uv tool install google-colab-cli==0.8.1
```

認証は `oauth2`（既定）か `adc`（ヘッドレス環境・エージェント向け）を選びます。`oauth2` は初回に `colab sessions` を実行するとブラウザ認証が開き、OS のキーリングに保存されます。`adc` を使う場合は次の 4 スコープを付けてログインし、実行時に `--auth adc` を指定します。

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

認証の確認は読み取り専用の `colab sessions` で行えます。

## 実行例

ローカルの `HEAD` を送るため、コード・`configs/datasets.toml`・`uv.lock` は先にコミットします（push 不要）。`references/`、未追跡ファイル、未コミット変更は送りません。

```bash
# CPU で動作確認（Kaggle や hac-core の認証情報は送らない）
uv run hac colab run experiments/261218_smoke/run.py

# GPU・データ取得・MLflow / Drive 記録付きで実行
uv run hac colab run --gpu A100 --data raw,features --hac experiments/261218_baseline/run.py --track
```

スクリプトパスより後ろの引数（上の `--track` など）はそのまま実験スクリプトに渡されます。コマンド引数や標準出力・標準エラーに秘密値を書かないでください。

## オプション

| オプション / 引数 | 説明 |
|---|---|
| `--gpu T4\|L4\|G4\|A100\|H100` | 使用する GPU（省略時は CPU。CPU も計算資源を消費） |
| `--data all\|raw,features` | VM 内で取得するデータグループ（省略時は Kaggle に接続しない） |
| `--auth oauth2\|adc` | Google Colab CLI の認証方式（既定は `oauth2`） |
| `--hac` | MLflow・Cloudflare Access・Google Drive（rclone）の認証情報を VM に渡す |
| `<path.py> [引数...]` | リポジトリルートからの相対 `.py` パス（`HEAD` の通常ファイル）と引数 |

- `--data` を使うには、プロジェクトに `hac-core[datasets]` を含め、ローカルに Kaggle API トークン（`~/.kaggle/access_token` に値のみ 1 行、または明示的な `KAGGLE_API_TOKEN`）を用意します。公式 `kaggle` CLI や別途の Kaggle OAuth ログインは不要です。VM 起動前に `HEAD` の `configs/datasets.toml` を検証します。
- `--hac` を付けた場合のみ、HTTPS の `MLFLOW_TRACKING_URI`、`CF_ACCESS_CLIENT_ID`、`CF_ACCESS_CLIENT_SECRET`、`HAC_USER`、`HAC_DRIVE_FOLDER_ID`、および rclone の Google Drive OAuth リモート（`type = drive` と `token`）が必須です。`HAC_RCLONE_REMOTE` は省略できます（既定 `gdrive`）。データ取得だけなら `--hac` は不要です。

## 認証情報とランタイムの扱い

- `--hac` では個人の Google Drive OAuth 更新トークンも VM に渡るため、信頼済みのコミットだけを実行してください。
- 使い捨ての ed25519 SSH 鍵と標準入力を使い、VM 内の `/content/project` で `uv sync --locked` を実行します。`HAC_EXPERIMENT` と `HAC_COMMIT` が自動設定されるため、`.git` がない環境でも `hac.start_run()` が Experiment 名と Git コミットを記録します（[利用ガイド](usage.md)）。
- `--data` 指定時だけ、VM 起動前に公式 SDK で最長 6 時間の短期トークンを発行します。発行できない場合は起動を中止します。手元の Kaggle トークンは転送しません。
- 短期トークンは SSH の標準入力で送り、VM 内の `hac dataset download` にだけ `KAGGLE_API_TOKEN` として渡します。学習プロセスには引き継ぎません。読み取り専用の保証はないため、信頼できるコードでのみ使ってください。
- `--hac` 指定時は選択した Drive リモート設定だけを権限 600 の一時ファイルへ配置し、チェックサム検証済みの rclone を一時ディレクトリに展開します。
- 終了時（失敗・中断を含む）は VM を自動停止するため、未保存の出力は消えます。強制終了や通信断で停止に失敗した場合は `colab sessions` を確認し、自分のセッションだけ `colab stop -s <name>` で止めます。
