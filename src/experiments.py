"""設定の組み合わせを順番に学習し、結果を1つの表にまとめる。

手順（reports/improvement_plan.md の「5. 実験の進め方」）:
  段階1: 4通り（n224・n320・s224・s320）を学習する
      .venv/bin/python src/experiments.py
  段階2: 上位の設定を、乱数シードを変えて追加で学習する
      .venv/bin/python src/experiments.py --configs n320 s320 --seeds 1 2
  表だけ作り直す（学習しない）:
      .venv/bin/python src/experiments.py --summary
  動作確認（1エポック・データ1割で、すぐ終わる。結果は runs/experiments_quick/ に分けて保存）:
      .venv/bin/python src/experiments.py --quick --configs n224

- 学習済みの組み合わせは飛ばすので、途中で止めても同じコマンドで続きから再開できる
- 選ぶ基準は検証データ (val) の正解率。テストデータ (data/plants_test) はここでは使わない

出力:
  runs/experiments/<設定>_seed<番号>/   各学習の結果（weights/best.pt, results.csv など）
  runs/experiments/runs.csv            学習1回ごとの結果
  runs/experiments/summary.csv         設定ごとの平均とばらつき
  runs/experiments/summary.md          同じ表（Markdown。レポートに貼れる）
"""

import argparse
import csv
import gc
import json
import statistics
import time
from pathlib import Path

from train import DATASET_DIR, ROOT, select_device  # truststore の設定も train.py で行われる
from eval.common import run_dir  # 実験フォルダの名前の決め方（評価スクリプトと共通）
from ultralytics import YOLO

# 試す設定（名前: モデル, 画像サイズ）
CONFIGS = {
    "n224": ("yolo11n-cls.pt", 224),
    "n320": ("yolo11n-cls.pt", 320),
    "s224": ("yolo11s-cls.pt", 224),
    "s320": ("yolo11s-cls.pt", 320),
}

EPOCHS = 100        # 多めにして、patience で自動的に止める
PATIENCE = 15       # 検証精度が15エポック続けて更新されなければ終了
BATCH = 32          # メモリ不足のエラーが出たら 16 に
N_SPEED_IMAGES = 50 # 判定速度を測る枚数


def read_results_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]


def measure_inference_ms(weights: Path, imgsz: int) -> float:
    """検証画像で、CPU での1枚あたりの判定時間 (ms) を測る。"""
    images = sorted((DATASET_DIR / "val").glob("*/*.jpg"))[:N_SPEED_IMAGES]
    model = YOLO(str(weights))
    model.predict(str(images[0]), imgsz=imgsz, device="cpu", verbose=False)  # ウォームアップ
    times = [
        r.speed["inference"]
        for r in model.predict([str(p) for p in images], imgsz=imgsz, device="cpu", verbose=False, stream=True)
    ]
    return statistics.mean(times)


def train_one(config: str, seed: int, out_dir: Path, device: str, epochs: int, fraction: float) -> None:
    model_name, imgsz = CONFIGS[config]
    name = run_dir(out_dir, config, seed).name
    print(f"\n===== {name}: {model_name}, imgsz={imgsz}, seed={seed} =====")

    start = time.time()
    model = YOLO(model_name)
    model.train(
        data=str(DATASET_DIR),
        epochs=epochs,
        patience=PATIENCE,
        imgsz=imgsz,
        batch=BATCH,
        seed=seed,
        deterministic=True,
        fraction=fraction,
        device=device,
        project=str(out_dir),
        name=name,
        exist_ok=True,
    )
    train_minutes = (time.time() - start) / 60

    d = run_dir(out_dir, config, seed)
    weights = d / "weights" / "best.pt"
    info = {
        "config": config,
        "model": model_name,
        "imgsz": imgsz,
        "seed": seed,
        "device": device,
        "train_minutes": round(train_minutes, 1),
        "model_mb": round(weights.stat().st_size / 1e6, 1),
        "inference_ms": round(measure_inference_ms(weights, imgsz), 1),
    }
    # 完了の印（これがある組み合わせは次回から飛ばす）
    (d / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    del model
    gc.collect()


def collect_runs(out_dir: Path) -> list[dict]:
    """完了した学習の結果を集める。"""
    rows = []
    for info_path in sorted(out_dir.glob("*/run_info.json")):
        info = json.loads(info_path.read_text(encoding="utf-8"))
        epochs = read_results_csv(info_path.parent / "results.csv")
        best = max(epochs, key=lambda r: float(r["metrics/accuracy_top1"]))
        rows.append({
            **info,
            "val_top1": round(float(best["metrics/accuracy_top1"]) * 100, 2),
            "val_top5": round(float(best["metrics/accuracy_top5"]) * 100, 2),
            "best_epoch": int(float(best["epoch"])),
            "stopped_epoch": int(float(epochs[-1]["epoch"])),
        })
    return rows


def summarize(out_dir: Path) -> None:
    runs = collect_runs(out_dir)
    if not runs:
        print(f"完了した学習がありません: {out_dir}")
        return

    with open(out_dir / "runs.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
        writer.writeheader()
        writer.writerows(runs)

    summary = []
    for config in CONFIGS:
        group = [r for r in runs if r["config"] == config]
        if not group:
            continue
        top1 = [r["val_top1"] for r in group]
        summary.append({
            "config": config,
            "model": group[0]["model"],
            "imgsz": group[0]["imgsz"],
            "n_runs": len(group),
            "val_top1_mean": round(statistics.mean(top1), 2),
            "val_top1_std": round(statistics.stdev(top1), 2) if len(top1) > 1 else "",
            "val_top5_mean": round(statistics.mean(r["val_top5"] for r in group), 2),
            "best_epoch_mean": round(statistics.mean(r["best_epoch"] for r in group), 1),
            "train_minutes_mean": round(statistics.mean(r["train_minutes"] for r in group), 1),
            "model_mb": group[0]["model_mb"],
            "inference_ms": round(statistics.mean(r["inference_ms"] for r in group), 1),
        })
    summary.sort(key=lambda s: -s["val_top1_mean"])

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "| 設定 | モデル | 画像 | 回数 | 検証 top1 (平均 ± 標準偏差) | 検証 top5 | 最良エポック | 学習時間 (分) | 大きさ (MB) | 判定 (ms/枚, CPU) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        std = f" ± {s['val_top1_std']}" if s["val_top1_std"] != "" else ""
        lines.append(
            f"| {s['config']} | {s['model'].removesuffix('.pt')} | {s['imgsz']} | {s['n_runs']} "
            f"| {s['val_top1_mean']}%{std} | {s['val_top5_mean']}% | {s['best_epoch_mean']} "
            f"| {s['train_minutes_mean']} | {s['model_mb']} | {s['inference_ms']} |"
        )
    table = "\n".join(lines)
    (out_dir / "summary.md").write_text(table + "\n", encoding="utf-8")

    print("\n" + table)
    print(f"\n保存先: {(out_dir / 'summary.md').relative_to(ROOT)}, summary.csv, runs.csv")
    print("※ 標準偏差は3回以上学習した設定で比べる。差がばらつきの範囲内なら「同じ」とみなす")


def main() -> None:
    parser = argparse.ArgumentParser(description="設定の組み合わせを学習して比較する")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS),
                        help="試す設定（既定: 4通りすべて）")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0], help="乱数シード（既定: 0）")
    parser.add_argument("--summary", action="store_true", help="学習せず、表だけ作り直す")
    parser.add_argument("--quick", action="store_true",
                        help="動作確認用: 1エポック・データ1割。結果は runs/experiments_quick/ に保存")
    args = parser.parse_args()

    out_dir = ROOT / "runs" / ("experiments_quick" if args.quick else "experiments")
    epochs, fraction = (1, 0.1) if args.quick else (EPOCHS, 1.0)

    if not args.summary:
        device = select_device()
        todo = [(c, s) for s in args.seeds for c in args.configs]
        print(f"デバイス: {device} / 学習する組み合わせ: {len(todo)} 通り")
        for config, seed in todo:
            if (run_dir(out_dir, config, seed) / "run_info.json").exists():
                print(f"スキップ（学習済み）: {config}_seed{seed}")
                continue
            train_one(config, seed, out_dir, device, epochs, fraction)

    summarize(out_dir)


if __name__ == "__main__":
    main()
