"""植物の写真をアップロードすると、学習した YOLO モデルで種類を判定する Web 画面。"""

import json
from pathlib import Path

import gradio as gr
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "runs" / "classify" / "plants" / "weights" / "best.pt"
CLASSES_PATH = ROOT / "data" / "plants" / "classes.json"

if not MODEL_PATH.exists():
    raise SystemExit(f"モデルがありません: {MODEL_PATH}\n先に uv run src/train.py を実行してください。")

model = YOLO(MODEL_PATH)
classes: dict[str, dict] = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))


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
    description="神戸女学院大学のキャンパスでよく観察される植物の中から、写真の植物を判定します。",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
