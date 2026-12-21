"""評価スクリプト（evaluate.py・compare.py）と experiments.py で共通に使う、パスと関数。

ここに置くもの:
- パス（データ・モデル・結果の置き場所）
- 実験フォルダの名前の決め方（experiments.py も使う）
- 写真の一覧を作る、モデルで確率を求める、正解かどうかを判定する、和名に変える
"""

import json
from functools import cache
from pathlib import Path
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]  # プロジェクトのルート（src/eval の2つ上）
DATASET_DIR = ROOT / "data" / "plants"
CLASSES_JSON = DATASET_DIR / "classes.json"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = ROOT / "data" / "plants_test"
EXP_DIR = ROOT / "runs" / "experiments"
EVAL_DIR = ROOT / "runs" / "eval"
BASELINE_MODEL = ROOT / "runs" / "classify" / "plants" / "weights" / "best.pt"


def run_dir(out_dir: Path, config: str, seed: int) -> Path:
    """実験1回分のフォルダ（例: runs/experiments/s320_seed0）。experiments.py もこれを使う。"""
    return out_dir / f"{config}_seed{seed}"


def experiment_weights(config: str, seed: int) -> Path:
    """experiments.py で学習したモデルの重み（best.pt）のパス。"""
    return run_dir(EXP_DIR, config, seed) / "weights" / "best.pt"


@cache
def load_classes() -> dict[str, dict]:
    """classes.json（クラス名 → 和名・学名など）を読む。1回だけ読み込む。"""
    return json.loads(CLASSES_JSON.read_text(encoding="utf-8"))


def ja(class_name: str) -> str:
    """クラス名（フォルダ名）→ 和名"""
    return load_classes().get(class_name, {}).get("name", class_name)


def list_images(split_dir: Path) -> tuple[list[Path], list[str]]:
    """<split_dir>/<クラス名>/*.jpg の一覧と、それぞれの正解のクラス名を返す。"""
    images, truths = [], []
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        for p in sorted(class_dir.glob("*.jpg")):
            images.append(p)
            truths.append(class_dir.name)
    return images, truths


def predict_probs(
    weights: Path, images: list[Path], cache_path: Path | None = None
) -> tuple[np.ndarray, list[str]]:
    """モデルで写真を判定し、(確率の表, クラス名の並び) を返す。

    確率の表は「写真の数 × 種の数」で、列の並びはクラス名の並びと同じ。
    画像サイズは、モデルに保存されている学習時の値を使う。
    cache_path を指定すると、結果を保存し、次回からは判定をやり直さずに読み込む。
    """
    model = YOLO(str(weights))
    class_names = list(model.names.values())
    if cache_path and cache_path.exists():
        probs = np.load(cache_path)
        if probs.shape == (len(images), len(class_names)):
            return probs, class_names

    imgsz = model.overrides.get("imgsz", 224)  # 学習時の画像サイズ
    print(
        f"判定中: {weights.relative_to(ROOT) if weights.is_relative_to(ROOT) else weights}"
        f"（画像サイズ {imgsz}）"
    )
    rows = [
        r.probs.data.cpu().numpy()
        for r in model.predict(
            [str(p) for p in images],
            imgsz=imgsz,
            device="cpu",
            verbose=False,
            stream=True,
        )
    ]
    probs = np.stack(rows)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, probs)
    return probs, class_names


def judge(probs: np.ndarray, truth_idx: np.ndarray) -> dict[str, np.ndarray]:
    """写真ごとに、1位の番号・その確率・1位が正解か・上位5件に正解があるか、を返す。"""
    order = np.argsort(-probs, axis=1)
    pred = order[:, 0]
    return {
        "pred": pred,
        "conf": probs.max(axis=1),
        "correct": pred == truth_idx,
        "top5_hit": (order[:, :5] == truth_idx[:, None]).any(axis=1),
        "order": order,
    }
