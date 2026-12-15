"""植物の写真をアップロードすると、学習した YOLO モデルで種類を判定する Web 画面。

実行環境によって、モデルと classes.json の読み込み元を切り替える。
    local      : 手元で学習した runs/ と data/ のファイルを使う
    production : Hugging Face のモデル用リポジトリからダウンロードして使う

環境は APP_ENV で指定できる。指定がなければ、Hugging Face Spaces 上（SPACE_ID がある）なら
production、それ以外は local とみなす。
"""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IS_SPACES = "SPACE_ID" in os.environ  # Hugging Face Spaces が自動で設定する環境変数
APP_ENV = os.environ.get("APP_ENV", "production" if IS_SPACES else "local")

if APP_ENV == "local":
    # 会社のネットワークで CERTIFICATE_VERIFY_FAILED になる場合の対策（ローカルのみ）
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass

import gradio as gr
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

LOCAL_MODEL_PATH = ROOT / "runs" / "classify" / "plants" / "weights" / "best.pt"
LOCAL_CLASSES_PATH = ROOT / "data" / "plants" / "classes.json"
MODEL_REPO = os.environ.get("MODEL_REPO", "HMomoki1729/yolo-plant-identifier-model")


def load_files() -> tuple[Path, Path]:
    """環境に応じて、(モデルのパス, classes.json のパス) を返す。"""
    if APP_ENV == "local":
        if not LOCAL_MODEL_PATH.exists():
            raise SystemExit(
                f"モデルがありません: {LOCAL_MODEL_PATH}\n先に uv run src/train.py を実行してください。"
            )
        return LOCAL_MODEL_PATH, LOCAL_CLASSES_PATH

    if APP_ENV == "production":
        # 非公開リポジトリの場合は、環境変数 HF_TOKEN のトークンが自動で使われる
        model_path = hf_hub_download(repo_id=MODEL_REPO, filename="best.pt")
        classes_path = hf_hub_download(repo_id=MODEL_REPO, filename="classes.json")
        return Path(model_path), Path(classes_path)

    raise SystemExit(f"APP_ENV は local か production を指定してください（今の値: {APP_ENV}）")


model_path, classes_path = load_files()
print(f"環境: {APP_ENV} / モデル: {model_path}")
model = YOLO(model_path)
classes: dict[str, dict] = json.loads(classes_path.read_text(encoding="utf-8"))


def classify(image) -> dict[str, float]:
    """画像を判定し、上位5件を {表示名: 確率} で返す。"""
    if image is None:
        return {}
    result = model.predict(image, imgsz=224, verbose=False)[0]
    probs = result.probs
    output: dict[str, float] = {}
    for idx in probs.top5:
        key = result.names[idx]
        info = classes.get(key, {})
        label = f"{info.get('name', key)}（{info.get('scientific_name', key)}）"
        output[label] = float(probs.data[idx])
    return output


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="植物の写真"),
    outputs=gr.Label(num_top_classes=5, label="判定結果"),
    title="キャンパス植物判定",
    description="神戸女学院大学のキャンパスでよく観察される植物の中から、写真の植物を判定します（非公式）。",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
