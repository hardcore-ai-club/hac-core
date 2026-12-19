# 研究室 Slurm GPU での実行

GitHub Actions の self-hosted runner（`lab-gpu`）から `hac lab submit` を呼び出して Slurm ジョブを投入します。**Actions の成功は Slurm への投入成功を意味します。** 進捗と結果は [MLflow](usage.md) で確認します。

`hac lab submit` と `hac lab cleanup` はどちらも引数を取りません。Private リポジトリの `.github/workflows/lab-submit.yml` から、`experiment` を作業ディレクトリ・`persist-credentials: false` にして、信頼した 40 桁コミット SHA 固定の `uv tool run` で呼び出します。ワークフローの具体例は [移行ガイド](migration.md#3-github-actions-の変更) を参照してください。

Drive に保存する場合は、管理者が実行アカウント用の [Drive 認証情報](../README.md#4-google-drive-の認証各自)を実行環境に用意します。

## データの準備

コンペごとに共有ストレージのデータを再利用します。管理者が事前に配置したデータを使う場合、学習ジョブに Kaggle トークンは不要です。

**共有 Linux アカウントのホームに個人のトークンを置かないでください。** `chmod 600` でも同じユーザーで動く他のジョブから読み取れます。管理者に事前取得を依頼するか、取得権限のある専用の実行アカウントを使います。

専用アカウントで取得する場合は、そのホームの `~/.kaggle/access_token` に API トークン値だけを 1 行で保存します。`hac-core[datasets]` と `configs/datasets.toml` を含むコミットを push し、次のジョブを投入します。公式 `kaggle` CLI や Kaggle OAuth ログインは不要です。

```bash
gh workflow run lab-submit.yml --ref main \
  -f script=@dataset \
  -f args_json='["--only","raw,features"]'
```

`script=@dataset` はジョブ内で `uv run --locked hac dataset download <引数...>` を実行し、MLflow Run は作成しません。学習前に管理者が取得完了を確認します。GitHub Actions に個人の認証情報を渡さないでください。

## ジョブの投入

チーム共通の Linux アカウントで動作するため、信頼できるコミットだけを実行し、引数やログに認証情報を含めないでください。GitHub の **Actions → Lab Submit → Run workflow** か、push 後に次を実行します（`commit_sha` 省略時はワークフローと同じコミット）。

```bash
gh workflow run lab-submit.yml --ref main \
  -f commit_sha="$(git rev-parse HEAD)" \
  -f script=experiments/261218_smoke/run.py \
  -f args_json='["--track"]'
```

- `script` はチェックアウト内の相対 `.py` パスまたは `@dataset`、`args_json` は文字列配列の JSON（引数なしは `[]`）を指定します。
- Actions の Summary に出る **Slurm ジョブ ID** と投入ログの `Run directory` を控えます。
- 投入条件は `--qos=background`、GPU 1 基、CPU 12、RAM 32 GB、`--export=NIL` で固定されており、同時実行数や実行時間の上限は Slurm の設定に従います。

## 進捗と終了の確認

MLflow でリポジトリ名の Experiment を開きます。`hac.start_run()` は `HAC_EXPERIMENT` と `SLURM_JOB_ID`（`slurm.job_id` タグ）を自動で記録します。長い学習では計算前に `hac.start_run()` を開始し、指標と必要な成果物を保存してから Run を閉じます。

- `FINISHED` は正常終了、例外で終了すると `FAILED` になります。待機中・環境構築中・開始前失敗では Run が作られません。強制終了では `RUNNING` が残ることがあります。
- 停止やログ調査は Slurm ジョブ ID と Actions 実行 URL を管理者に伝えます。Actions をキャンセルしても Slurm ジョブは止まりません。投入中断で ID が不明な場合は、重複投入を避けるため再実行前に管理者に確認してください。

## 実行ディレクトリと自動回収（`hac lab cleanup`）

残す成果物は必ずリポジトリ直下の `outputs/` に置きます。共有データを除き、`outputs/` の外にある作業ファイルは回収時に保存確認なしで削除されます。

- ジョブには `HAC_EXPERIMENT`（リポジトリ名）、`HAC_USER`（投入者の GitHub ユーザー名）、`HAC_LAB_RUN_DIR`（実行フォルダ）が渡されます。データは `~/.local/share/hac-lab/data/<repo>/{raw,external,processed,features}`、キャッシュは `~/.cache/hac-lab/{uv,huggingface}` を再利用します。
- 同じリポジトリから次に `hac lab submit` を実行するとき、自動で `hac lab cleanup` を実行します（失敗しても警告のみで投入を続行）。
- `sacct` でジョブ ID とジョブ名が一意に一致し、`COMPLETED`・終了コード `0:0` のジョブだけが対象です。
- `repo/outputs` が未作成・空であるか、`repo/outputs` 配下の全ファイルが `hac.save_artifact` 成功時の SHA-256 と一致する場合のみ、`repo` と保存記録を自動回収します。
  - 未保存のファイル、保存後に追加・変更されたファイル、シンボリックリンク、保存失敗がある場合は `repo` を保持します。
  - 旧方式で `outputs/.saved` を作ったジョブは自動削除の対象外となり保持されます。新しい実験コードでは `outputs/.saved` を作らないでください（チェックアウトに `outputs/.saved` や `data`・`outputs` のシンボリックリンクがあると投入時に拒否されます）。
- `repo` 回収から 7 日以上経過した後の掃除で、`job_id` と `slurm.log` だけが残った実行フォルダも削除します。
- 失敗・キャンセル・保存未完了・状態不明のジョブは保持されます。管理者は `Run directory`（`~/.local/share/hac-lab/runs/<repository-id>/run.XXXXXXXX/`）と Slurm 終了状態を確認し、必要なら `repo/outputs/` を回収してから削除してください。
- 次回投入がない場合に管理者が手動で掃除するときは、研究室の実行アカウントで対象リポジトリの数値 ID を指定して実行します。

```bash
# 123456789 は対象リポジトリの数値 ID に置き換える
GITHUB_REPOSITORY_ID=123456789 uv tool run --isolated --no-config --python 3.14 \
  --from "git+https://github.com/hardcore-ai-club/hac-core.git@3427cd90db7716a644c8705876c709803f76888f" \
  hac lab cleanup
```
