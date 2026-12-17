"""写真から植物の種類を判定する。

実行（どのフォルダからでも可。例: プロジェクトのルートで）:
    .venv/bin/python src/predict.py 写真1.jpg 写真2.jpg ...
    .venv/bin/python src/predict.py 写真のフォルダ/
"""

import json
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent    # プロジェクトのルート
MODEL_PATH = ROOT / "runs" / "classify" / "plants" / "weights" / "best.pt"
CLASSES_JSON = ROOT / "data" / "plants" / "classes.json"
IMGSZ = 224  # train.py と同じ値にする
TOP_K = 3

if len(sys.argv) < 2:
    sys.exit(__doc__)

classes = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
model = YOLO(str(MODEL_PATH))

for result in model.predict(sys.argv[1:], imgsz=IMGSZ, verbose=False, stream=True):
    print(Path(result.path).name)
    probs = result.probs
    for idx in probs.top5[:TOP_K]:
        class_name = result.names[idx]
        info = classes.get(class_name, {})
        name = info.get("name", class_name)
        sci = info.get("scientific_name", class_name.replace("_", " "))
        print(f"  {name} ({sci}): {float(probs.data[idx]):.1%}")
