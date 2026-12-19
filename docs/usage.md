# hac-core の使い方

初回セットアップは [README.md](../README.md) を参照してください。

## 基本例（記録と復元）

手元に `config.txt` と `model.bin` がある例です。保存先はコードで選びます（サイズによる自動振り分けはしません）。小容量のパラメータやメトリクスは標準 `mlflow` に記録し、モデル重みや OOF 予測などの大容量ファイル・フォルダだけ `hac.save_artifact` または `uv run hac save` で Google Drive へ保存します。出力先は `outputs/<実験名>-<実行ごとの一意な文字列>/` のように実行単位で分けます。

`hac.start_run(experiment=None, run_name=None, *, tags=None, capture_logs=True)` は実験者、Git 情報、実行環境を自動で記録します。`experiment` を省略すると、`HAC_EXPERIMENT` → Git の `origin` リポジトリ名 → カレントディレクトリ名（`cwd`）の順で Experiment 名を決めます。`.git` がない Colab アーカイブ実行でも `HAC_COMMIT` から Git コミット情報（`hac.git.commit`・`mlflow.source.git.commit`）を、Slurm 実行では `SLURM_JOB_ID` から `slurm.job_id` タグを自動で記録します。

```python
import mlflow
import hac_core as hac

with hac.start_run(run_name="baseline-v1") as run:
    print(run.info.run_id)
    mlflow.log_param("lr", 1e-3)
    mlflow.log_metric("cv", 0.85)
    mlflow.log_artifact("config.txt")  # 小容量は標準 MLflow
    hac.save_artifact("model.bin")  # 大容量は Drive へ
```

別の PC で `RUN_ID` を表示された ID に置き換えます。Drive に保存した `model.bin` は、新しいフォルダ `restored_run` に復元されます。`config.txt` は MLflow から取得します。

```bash
uv run hac list RUN_ID
uv run hac fetch RUN_ID restored_run
```

Hugging Face のモデルは、上の `with` ブロック内でフォルダごと保存できます。保存側・復元側ともに `hac-core` 0.2.0 以上を使ってください。

```python
model.save_pretrained("model")
tokenizer.save_pretrained("model")
hac.save_artifact("model")
```

このフォルダだけを復元するには `uv run hac fetch RUN_ID restored --name model` を実行します。`restored/model/` の下に元の階層と空フォルダも復元されます。

## 実験ログの自動保存

実験終了後に MLflow で対象の Run を開き、**Artifacts → logs → console.log** を選びます。`hac-core` 0.3.0 以降では、`with hac.start_run(...)` 内の Python の標準出力・標準エラーを端末に表示しながら記録し、終了時にまとめて保存します。例外で終了した場合は、可能な限り Traceback を記録して元の例外を再送出します。

自動保存を無効にするには `capture_logs=False` を指定します。

```python
with hac.start_run(capture_logs=False) as run:
    ...
```

- 直近約 1 MiB を残します。上限を超えたら古い出力と途中で切れた行を省き、先頭に省略を示します。保存に失敗しても警告にとどめ、実験結果を優先します。
- Cloudflare の認証情報や代表的な認証ヘッダーは保存前にマスクします。検出には限界があり、端末にはそのまま表示されます。秘密情報を出力しないでください。
- `sys.stdout` と `sys.stderr` をプロセス全体で切り替えるため、同時に実行する実験は 1 プロセスにつき 1 件にしてください。子プロセス、ファイル記述子への直接書き込み、開始前に出力先を固定したロガー、Slurm のシェル出力は対象外です。
- プロセスが強制終了した場合や、`with` を使わず手動で `mlflow.end_run()` を呼ぶ場合は自動保存されません。

## API と CLI

既存 Run の再開やネストには `hac.configure()` の後で `mlflow.start_run()` を使います。

| CLI コマンド | 対応 Python API / 動作 |
|---|---|
| `uv run hac doctor` | MLflow・Google Drive の接続と、Kaggle トークンの取得元・形式を確認 |
| `uv run hac save RUN_ID PATH` | `hac.save_artifact(path, run_id=run_id)` でファイルかフォルダを保存 |
| `uv run hac list RUN_ID` | `hac.list_artifacts(run_id)` で MLflow から Drive の成果物一覧を取得 |
| `uv run hac fetch RUN_ID DEST [--name NAME]` | `hac.fetch_artifacts(run_id, dest, name=None)` で全件復元。名前を指定すると 1 件だけ復元 |
| `uv run hac dataset download` / `upload` | Kaggle データの版固定取得と Private Dataset の共有（[datasets.md](datasets.md)） |
| `uv run hac colab run ...` | コミット済みコードの Google Colab 一時 VM 実行（[colab.md](colab.md)） |
| `hac lab submit` / `cleanup` | 研究室 Slurm GPU へのジョブ投入と検証済み作業コピーの自動回収（[lab.md](lab.md)） |

`hac doctor` は Dataset コマンドと同じ手順で [Kaggle トークン](../README.md#5-kaggle-api-token-の設定各自)を読み取ります。未設定・空・形式不正なら終了コード 1 を返します。Kaggle への通信は行わず、失効やアクセス権は確認しません。実験記録や Drive の成果物の取得には Kaggle トークンは不要です。

## 保存仕様・復旧・注意点

- Drive の保存先は `mlflow/<Experiment 名>/<Run ID>/<SHA256>/<名前>` です。フォルダは目録も保存し、Run に 1 件として登録します。旧形式のファイルもそのまま復元できます。
- 転送に失敗したら、同じ Run ID と変更していないファイルやフォルダで `hac save` を再実行します。検証済みのファイルは再送しません。同じ Run で同名の成果物を上書きしたり、並列で保存したりしないでください。
- 復元先にはまだ存在しないフォルダを指定します。全ファイルの SHA-256 とサイズを検証してから復元します。信頼できないモデルや pickle は読み込まないでください。
- リンク、隠しファイル、代表的な認証ファイル名などは保存できません。ファイルの中身に秘密情報がないか、保存前に確認してください。
- [マイドライブの共有フォルダ](https://support.google.com/drive/answer/17196458?hl=ja)では、アップロードした人の容量を消費します。不要な巨大チェックポイントは保存しないでください。
- 研究室 Slurm 環境では、`hac.save_artifact` 成功時のファイル SHA-256 が自動回収の照合に使われます（[lab.md](lab.md)）。

### 転送が中断した場合

Drive への転送中に一時的な通信エラーが起きると、同じプロセス内で送信済みの範囲を確認して再試行します。プロセスが終了しても元のファイルが残っていれば、内容を変えず同じ Run ID で再度保存できます。保存済みのファイルはサイズと SHA-256 で照合します。同じ場所への同時保存は避けてください。Drive に同名のファイルやフォルダが複数ある場合は処理を止めます。

Colab の VM 自体が失われると、未転送のデータは復元できません。長時間の実験では重要な予測やチェックポイントを途中でも別名で保存してください。
