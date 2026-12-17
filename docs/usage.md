# hac-core の使い方

初回セットアップは [README.md](../README.md) を参照してください。

## 基本例（記録と復元）

手元に `config.txt` と `model.bin` がある例です。保存先はコードで選びます。`hac.start_run()` は実験者、Git 情報、実行環境を自動で記録します。

```python
import mlflow
import hac_core as hac

with hac.start_run("example-experiment", run_name="baseline-v1") as run:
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

## API と CLI

既存 Run の再開やネストには `hac.configure()` の後で `mlflow.start_run()` を使います。

| CLI コマンド | 対応 Python API / 動作 |
|---|---|
| `uv run hac doctor` | 接続・設定を読み取り専用で検査 |
| `uv run hac save RUN_ID PATH` | `hac.save_artifact(path, run_id=run_id)` でファイルかフォルダを保存 |
| `uv run hac list RUN_ID` | `hac.list_artifacts(run_id)` で MLflow から Drive の成果物一覧を取得 |
| `uv run hac fetch RUN_ID DEST [--name NAME]` | `hac.fetch_artifacts(run_id, dest, name=None)` で全件復元。名前を指定すると 1 件だけ復元 |

## 保存仕様・復旧・注意点

- Drive の保存先は `mlflow/<Experiment 名>/<Run ID>/<SHA256>/<名前>` です。フォルダは目録も保存し、Run に 1 件として登録します。旧形式のファイルもそのまま復元できます。
- 転送に失敗したら、同じ Run ID と変更していないファイルやフォルダで `hac save` を再実行します。検証済みのファイルは再送しません。同じ Run で同名の成果物を上書きしたり、並列で保存したりしないでください。
- 復元先にはまだ存在しないフォルダを指定します。全ファイルの SHA-256 とサイズを検証してから復元します。信頼できないモデルや pickle は読み込まないでください。
- リンク、隠しファイル、代表的な認証ファイル名などは保存できません。ファイルの中身に秘密情報がないか、保存前に確認してください。
- [マイドライブの共有フォルダ](https://support.google.com/drive/answer/17196458?hl=ja)では、アップロードした人の容量を消費します。
