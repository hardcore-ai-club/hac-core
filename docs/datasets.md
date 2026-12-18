# Kaggle Dataset の共有と取得

チームで繰り返し使う前処理済みデータや特徴量は、作成者が Kaggle に **Private Dataset** として登録し、Group `hardcore-ai-club` に共有します。メンバーは `configs/datasets.toml` から版を固定して取得します。

| 対象 | 共有方法 |
|---|---|
| 公式データ | 各自がコンペ規約に同意し、コンペから直接取得 |
| 既存の Kaggle Dataset | 元の Dataset の版を指定して取得 |
| 自作の加工データ・特徴量・共通の分割 | 再利用するものを Private Dataset に登録 |
| 実験ごとの重み・OOF | [MLflow・Google Drive](usage.md) で保存。提出用 Notebook に必要なものだけ Private Dataset に登録 |

## 導入と前提ツール

Dataset の取得・アップロードには `hac-core[datasets]`（`kagglehub` と `kagglesdk==0.1.38`）が必要です。`pyproject.toml` では信頼できる 0.6.1 の 40 桁コミット SHA に固定します。

```toml
[project]
dependencies = ["hac-core[datasets]"]

[tool.uv.sources]
hac-core = { git = "https://github.com/hardcore-ai-club/hac-core.git", rev = "38597365c685d41f9e05e1df39fc56d40adbe2c2" }
```

認証には `~/.kaggle/access_token`（Windows は `%USERPROFILE%\.kaggle\access_token`）に保存した個人の API トークン値（1 行のみ）を使います。`.env` への記載や別途の Kaggle OAuth ログインは不要で、個人のトークンはチーム内で共有しないでください。明示的な環境変数 `KAGGLE_API_TOKEN`（値のみ。空は無視）がある場合は公式 CLI と同様に優先します。

Dataset の新規作成・版更新を行う端末だけ、`uv tool install kaggle==2.2.5` で公式 CLI を用意します。`hac dataset download`、`--share-only`、[Colab の `--data`](colab.md) では不要です。

## アップロードと共有

1. コンペ規約と元データの利用条件で加工・アップロード・チーム内共有が許可されているか確認し、出典・条件・生成手順をプロジェクト内のデータ記録に残します。
2. Git 管理外のフォルダ（例 `outputs/upload/images/`）に通常のデータファイルだけを配置します。認証情報、ログ、未加工の公式データは入れないでください。
3. 対象フォルダ内に `dataset-metadata.json` を用意します（雛形は `kaggle datasets init -p outputs/upload/images` で生成可）。`id` には認証中の自分のアカウント名を含む `<owner>/<slug>`、`title` には分かりやすい名称、`licenses` には元データの条件に合うライセンス（`name` を持つ 1 件）を指定します。`id_no` は非対応のため書かず、`isPrivate` は省略するか `true` にします。
4. `hac dataset upload` で Private Dataset を作成し、Group `hardcore-ai-club` に `READER` 権限を付与します。

```bash
# 新規 Private Dataset を作成して共有
uv run hac dataset upload outputs/upload/images

# 共有権限の確認・付与だけをやり直す（再アップロードしない）
uv run hac dataset upload outputs/upload/images --share-only
```

- 隠しファイル、代表的な認証ファイル、シンボリックリンクは拒否します。指定フォルダ直下には Kaggle CLI が除外する `datapackage.json`、`kernel-metadata.json`、`model-metadata.json`、`model-instance-metadata.json`、`dataset-cover-image.{png,jpg,jpeg,webp}` も置けません。
- 本番環境限定です（`KAGGLE_API_ENVIRONMENT` は未設定で可）。内部では公式 `kaggle` CLI の `-t -r zip`（CSV 変換を抑止し、サブディレクトリを zip 化）で送信するため、取得後のファイル構成を確認してください。
- 共有時は Group `hardcore-ai-club` に `READER` を付与し、既存の共有権限は維持します。コンペのチーム参加だけでは権限が付かないため、Group 外のアカウントに閲覧が必要な場合は Kaggle の **Settings → Sharing** で確認します。
- 共有処理では取得したメタデータに Group を追加して書き戻し、再取得して照合します。競合による上書きを避けるため、処理中は同じ Dataset の設定を並行して編集しないでください。
- アップロード後に共有設定だけ失敗しても自動再アップロードはしません。Kaggle 上で処理完了を確認してから `--share-only` で再試行してください。

## 版を固定して取得する

`configs/datasets.toml` に `data/` からの相対パスと取得元を書いてコミットします。`raw` には公式コンペの slug、それ以外は `external/`・`processed/`・`features/` 配下に版（1 以上の整数）を固定します。

```toml
raw = "competition-slug"
"external/corpus-v1" = "owner/corpus/versions/1"
"processed/images-v3" = "owner/images/versions/3"
"features/embeddings-v2" = "owner/embeddings/versions/2"
```

```bash
uv run hac dataset download
uv run hac dataset download --only raw,features
```

- 完了したデータには `.hac-source` を書き込み、同じ取得元なら再利用します。別版には別の保存先名を指定してください（既存の非空ディレクトリは上書きせずエラー）。
- `data/` 本体や `data/<保存先>` のシンボリックリンクは拒否します（`data/<種類>` が共有ディレクトリへのシンボリックリンクなら展開先として使います）。
- 公式データ（`data/raw/`）は読み取り専用で扱います。slug が同じため更新は自動検出されないので、使用中のジョブがないことを確認して旧版を退避してから再取得します。
- [Google Colab](colab.md) は起動時に `--data` で取得し、[研究室 Slurm GPU](lab.md) は `script=@dataset` で共有ストレージへ一度取得します。提出用 Notebook では Add Input から対象 Dataset と版を確認します。

## 新版への更新

同じ `id` の `dataset-metadata.json` と新版ファイル一式を用意し、`-m`（または `--version-notes`）で変更理由を明示して自分の Private Dataset に版を追加します（`--share-only` とは排他）。ローカルの `dataset-metadata.json` に書いた `description`・`subtitle`・`keywords` が Kaggle 上の現在値と食い違う場合は、意図しない変更を防ぐため拒否します。

```bash
uv run hac dataset upload outputs/upload/images -m "Resize images to 512px"
```

Kaggle 上で処理完了と版番号を確認したら、`configs/datasets.toml` の保存先と版番号（例 `"processed/images-v4" = "owner/images/versions/4"`）を更新し、実験コードの読み込み先と一緒にコミットします。過去の実験を再現できるよう、旧版は残します。
