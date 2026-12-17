"""テスト用写真 (data/plants_test/) でモデルの精度を測る。

実行（どのフォルダからでも可。例: プロジェクトのルートで）:
    .venv/bin/python src/eval/evaluate.py
    .venv/bin/python src/eval/evaluate.py runs/classify/plants2/weights/best.pt   # モデルを指定する場合

出力: 全体の正解率 (top1 / top5)、種ごとの正解率、よくある取り違え
      撮影者が学習データと「別の人」「同じ人」での正解率の比較
      runs/eval/test_results.csv （写真ごとの判定結果）
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]       # プロジェクトのルート（src/eval の2つ上）
CLASSES_JSON = ROOT / "data" / "plants" / "classes.json"
TEST_DIR = ROOT / "data" / "plants_test"
RESULTS_CSV = ROOT / "runs" / "eval" / "test_results.csv"
DEFAULT_MODEL = ROOT / "runs" / "classify" / "plants" / "weights" / "best.pt"
IMGSZ = 224  # train.py と同じ値にする

model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MODEL
classes = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
model = YOLO(str(model_path))


def ja(class_name):
    """クラス名（フォルダ名）→ 和名"""
    return classes.get(class_name, {}).get("name", class_name)


# 写真ごとに「学習データと同じ撮影者か」を読み込む
with open(TEST_DIR / "attribution.csv", encoding="utf-8") as f:
    same_user = {(r["class"], r["photo_id"]): r.get("same_user") == "True" for r in csv.DictReader(f)}

rows = []
per_class = defaultdict(lambda: [0, 0])   # 正解数, 枚数
mistakes = Counter()
top5_hits = 0

for class_dir in sorted(p for p in TEST_DIR.iterdir() if p.is_dir()):
    truth = class_dir.name
    images = sorted(class_dir.glob("*.jpg"))
    if not images:
        continue
    for r in model.predict([str(p) for p in images], imgsz=IMGSZ, device="cpu", verbose=False, stream=True):
        top5 = [r.names[i] for i in r.probs.top5]
        pred = top5[0]
        conf = float(r.probs.top1conf)
        per_class[truth][1] += 1
        if pred == truth:
            per_class[truth][0] += 1
        else:
            mistakes[(truth, pred)] += 1
        top5_hits += truth in top5
        path = Path(r.path)
        rows.append({
            "file": str(path.relative_to(ROOT)),
            "truth": ja(truth),
            "predicted": ja(pred),
            "confidence": round(conf, 4),
            "correct": pred == truth,
            "same_user": same_user.get((truth, path.stem), False),
        })

if not rows:
    sys.exit(f"テスト写真がありません: {TEST_DIR}（先に src/eval/download.py を実行）")

total = len(rows)
correct = sum(c for c, _ in per_class.values())
print(f"モデル: {model_path}")
print(f"テスト写真: {total} 枚")
print(f"正解率 (top1): {correct / total:.1%}")
print(f"上位5候補に正解が入る率 (top5): {top5_hits / total:.1%}")

print("\n--- 撮影者別 ---")
for label, flag in [("学習データと別の撮影者", False), ("学習データと同じ撮影者", True)]:
    group = [r for r in rows if r["same_user"] == flag]
    if group:
        acc = sum(r["correct"] for r in group) / len(group)
        print(f"{label}: {acc:.1%} ({len(group)} 枚)")

print("\n--- 種ごとの正解率（低い順）---")
for name, (c, n) in sorted(per_class.items(), key=lambda kv: kv[1][0] / kv[1][1]):
    print(f"{ja(name):<14} {c}/{n} = {c / n:.0%}")

print("\n--- よくある取り違え ---")
for (truth, pred), n in mistakes.most_common(10):
    print(f"{ja(truth)} → {ja(pred)}: {n} 枚")

# 確信度が高いのに間違えた写真（要注意）
confident_wrong = [r for r in rows if not r["correct"] and r["confidence"] >= 0.8]
print(f"\n確信度80%以上で間違えた写真: {len(confident_wrong)} 枚")

RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
with open(RESULTS_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"写真ごとの結果: {RESULTS_CSV.relative_to(ROOT)}")
