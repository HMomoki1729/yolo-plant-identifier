# yolo-plant-identifier

写真から植物の種類を判定する、YOLO を使ったアプリです（非公式）。
神戸女学院大学（西宮市岡田山）のキャンパスで iNaturalist によく記録されている植物を対象に、
iNaturalist の写真で学習した分類モデルで判定します。

## 概要

1. **データ収集**：iNaturalist の API から、キャンパス内の植物の観察記録を取得し、観察回数の多い種を選ぶ
2. **データセット作成**：選んだ種の写真を iNaturalist から集め、学習用・検証用に分ける
3. **学習**：YOLO の分類モデル（`yolo11n-cls`）を、集めた写真で追加学習する
4. **判定**：Web 画面（Gradio）に写真をアップロードすると、上位5件の候補を確率つきで表示する

### 判定できる植物（19種）

ビワ、クチナシ、ヒガンバナ、タラノキ、アカメガシワ、モウソウチク、シロツメクサ、ヒメツルソバ、ヒサカキ、
カタバミ、アレチヌスビトハギ、ヤツデ、セイヨウタンポポ、ツユクサ、ベニシダ、ヒメジョオン、
ノコンギク（広義）、ムラサキカタバミ、クスノキ

これ以外の植物の写真でも、19種のどれかとして判定されます。

## ファイル構成

```
src/
├── kobe_college_plants.py  # キャンパス内の植物の観察記録を iNaturalist から取得・集計する
├── main.py                 # キャンパスの植物の一覧を表示する
├── build_dataset.py        # 学習用の写真を集めてデータセットを作る
├── train.py                # YOLO の分類モデルを学習する
└── app.py                  # 写真を判定する Web 画面（Gradio）
```

学習用の写真（`data/`）、学習結果（`runs/`）、モデルの重み（`*.pt`）はリポジトリに含めていません。

## 必要なもの

- [uv](https://docs.astral.sh/uv/)（Python 3.12 は uv が自動で用意します）

## セットアップ

```bash
git clone https://github.com/HMomoki1729/yolo-plant-identifier.git
cd yolo-plant-identifier
uv sync
```

## 使い方

### 1. キャンパスの植物の一覧を見る

```bash
uv run src/main.py
```

### 2. データセットを作る（20〜30分）

```bash
uv run src/build_dataset.py
```

`data/plants/` に、学習用・検証用の写真、`classes.json`（クラス名と和名の対応）、
`attribution.csv`（写真の出典とライセンス）が作られます。
途中で止めても、もう一度実行すれば取得済みの写真を飛ばして続きから取得します。

種類数や枚数は、`src/build_dataset.py` の先頭で変更できます。

| 設定 | 既定値 | 内容 |
|---|---|---|
| `NUM_CLASSES` | 20 | 判定する植物の種類数（キャンパスで観察回数が多い順） |
| `IMAGES_PER_CLASS` | 150 | 1種類あたりに集める写真の枚数 |
| `MIN_IMAGES` | 30 | 写真がこれより少ない種類は除外する |
| `VAL_RATIO` | 0.2 | 検証用に回す割合 |

### 3. 学習する（CPU で10〜15分）

```bash
uv run src/train.py
```

学習済みモデルは `runs/classify/plants/weights/best.pt` に保存されます。
macOS 15 以降では Mac の GPU（MPS）、それ以外では CPU を自動で使います。

### 4. Web 画面で判定する

```bash
uv run src/app.py
```

ブラウザで http://127.0.0.1:7860 を開き、植物の写真をアップロードします。

#### ほかの人に見せる場合

`src/app.py` の最後を `demo.launch(share=True)` に変えると、
`https://xxxx.gradio.live` 形式の共有リンクが発行されます。
リンクは、このコマンドを実行している間だけ使えます。

#### モデルの読み込み元

| 環境変数 | 既定値 | 内容 |
|---|---|---|
| `APP_ENV` | `local`（Hugging Face Spaces 上では `production`） | `local` は手元の `runs/` と `data/` を、`production` は Hugging Face からダウンロードしたモデルを使う |
| `MODEL_REPO` | `HMomoki1729/yolo-plant-identifier-model` | `production` のときにモデルを取得する Hugging Face のリポジトリ |

## うまく動かないとき

- **`CERTIFICATE_VERIFY_FAILED` や `UnknownIssuer` が出る**
  社内ネットワークなどで、通信の証明書が差し替えられている場合に起こります。
  Python のコードでは `truststore` を使って Mac の証明書を使うようにしてあります。
  uv で起こる場合は、`~/.config/uv/uv.toml` に `system-certs = true` を追加してください。
- **学習を始めた直後に `MPSNDArray` のエラーで落ちる**
  macOS 14 以前では、PyTorch の MPS（Mac の GPU）が使えません。
  `train.py` は自動で CPU を使うので、最新のコードになっているか確認してください。

## データとライセンス

- 写真と観察記録は [iNaturalist](https://www.inaturalist.org/) から取得しています。
  学習には CC0 / CC BY / CC BY-NC の写真のみを使用し、出典は `data/plants/attribution.csv` に記録しています。
  CC BY-NC の写真を含むため、学習済みモデルは非商用での利用に限ってください。
- 本プロジェクトは iNaturalist および神戸女学院大学とは関係のない、非公式のものです。
- YOLO には [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0）を使用しています。
