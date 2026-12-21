"""複数のモデルと、その組み合わせ（アンサンブル）を、テスト用写真 (data/plants_test/) で比べる。

アンサンブル: 複数のモデルが出した「各種である確率」を平均し、いちばん高い種を答えにする。
学習はやり直さず、学習済みのモデルをそのまま使う。

実行（プロジェクトのルートで）:
    .venv/bin/python src/eval/compare.py

- 各モデルの画像サイズは、モデルに保存されている学習時の値を自動で使う
- 各モデルの判定結果（確率）は runs/eval/probs/ に保存し、次回からは判定をやり直さない
  （モデルを学習し直したときは、runs/eval/probs/ を消してから実行する）

出力:
  runs/eval/compare.md                   比較表（Markdown）
  runs/eval/ensemble_<名前>_results.csv  アンサンブルの写真ごとの判定結果（間違いの確認用）
"""

import csv
import statistics
import numpy as np
from common import (
    BASELINE_MODEL,
    EVAL_DIR,
    ROOT,
    TEST_DIR,
    experiment_weights,
    ja,
    judge,
    list_images,
    predict_probs,
)

PROBS_DIR = EVAL_DIR / "probs"

# 比べる単体のモデル（名前: 重みのパス）
SEEDS = [0, 1, 2]
MODELS = {"baseline_n224": BASELINE_MODEL}
for config in ["n320", "s320"]:
    for seed in SEEDS:
        MODELS[f"{config}_seed{seed}"] = experiment_weights(config, seed)

# 比べるアンサンブル（名前: 組み合わせるモデル）
ENSEMBLES = {
    "n320x3": [f"n320_seed{s}" for s in SEEDS],
    "s320x3": [f"s320_seed{s}" for s in SEEDS],
    "n320x3+s320x3": [f"{c}_seed{s}" for c in ["n320", "s320"] for s in SEEDS],
}

CONF_THRESHOLD = 0.7  # 確信度がこれ以上の写真だけに答える場合の正解率も出す


def score(probs: np.ndarray, truth_idx: np.ndarray) -> dict:
    """表に載せる数字（top1・top5・不正解の数・確信度で絞った場合）を計算する。"""
    j = judge(probs, truth_idx)
    sure = j["conf"] >= CONF_THRESHOLD
    return {
        "top1": j["correct"].mean() * 100,
        "top5": j["top5_hit"].mean() * 100,
        "wrong": int((~j["correct"]).sum()),
        "coverage": sure.mean() * 100,
        "sure_acc": j["correct"][sure].mean() * 100 if sure.any() else float("nan"),
    }


def main() -> None:
    images, truths = list_images(TEST_DIR)
    if not images:
        raise SystemExit(f"テスト写真がありません: {TEST_DIR}")

    available = {n: w for n, w in MODELS.items() if w.exists()}
    missing = sorted(set(MODELS) - set(available))
    if missing:
        print(f"見つからないモデルは飛ばします: {', '.join(missing)}")

    probs, class_names = {}, None
    for name, weights in available.items():
        probs[name], names = predict_probs(weights, images, PROBS_DIR / f"{name}.npy")
        if class_names is None:
            class_names = names
        elif names != class_names:
            raise SystemExit(f"{name}: 種の並びがほかのモデルと違います")
    truth_idx = np.array([class_names.index(t) for t in truths])

    # 単体のモデル
    single = {n: score(p, truth_idx) for n, p in probs.items()}
    # アンサンブル（確率の平均）
    ens_probs = {
        e: np.mean([probs[m] for m in ms], axis=0)
        for e, ms in ENSEMBLES.items()
        if all(m in probs for m in ms)
    }
    ensemble = {e: score(p, truth_idx) for e, p in ens_probs.items()}

    n = len(images)
    lines = [
        f"テスト写真: {n} 枚（1 枚 = {100 / n:.2f}pt）",
        "",
        "| 種類 | 名前 | top1 | top5 | 不正解 | "
        f"確信度 {CONF_THRESHOLD:.0%} 以上の写真の割合 | その写真での正解率 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    def row(kind, name, s):
        return (
            f"| {kind} | {name} | {s['top1']:.1f}% | {s['top5']:.1f}% | {s['wrong']} | "
            f"{s['coverage']:.0f}% | {s['sure_acc']:.1f}% |"
        )

    for name, s in single.items():
        lines.append(row("単体", name, s))
    for config in ["n320", "s320"]:
        vals = [
            single[f"{config}_seed{s}"] for s in SEEDS if f"{config}_seed{s}" in single
        ]
        if len(vals) >= 2:
            top1s = [v["top1"] for v in vals]
            lines.append(
                f"| 単体の平均 | {config}（{len(vals)} 個） | "
                f"{statistics.mean(top1s):.1f}% ± {statistics.stdev(top1s):.1f} | "
                f"{statistics.mean(v['top5'] for v in vals):.1f}% | "
                f"{statistics.mean(v['wrong'] for v in vals):.1f} | | |"
            )
    for name, s in ensemble.items():
        lines.append(row("**アンサンブル**", f"**{name}**", s))

    table = "\n".join(lines)
    print("\n" + table)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "compare.md").write_text(table + "\n", encoding="utf-8")

    # アンサンブルの写真ごとの結果（間違えた写真を確認する用）
    for name, p in ens_probs.items():
        j = judge(p, truth_idx)
        out = EVAL_DIR / f"ensemble_{name.replace('+', '_')}_results.csv"
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "file",
                    "truth",
                    "predicted",
                    "confidence",
                    "correct",
                    "second",
                    "second_conf",
                ]
            )
            for img, t, pr, order, ok in zip(
                images, truth_idx, p, j["order"], j["correct"]
            ):
                w.writerow(
                    [
                        img.relative_to(ROOT),
                        ja(class_names[t]),
                        ja(class_names[order[0]]),
                        round(float(pr[order[0]]), 4),
                        ok,
                        ja(class_names[order[1]]),
                        round(float(pr[order[1]]), 4),
                    ]
                )
    print(
        f"\n保存しました: {(EVAL_DIR / 'compare.md').relative_to(ROOT)}、ensemble_*_results.csv"
    )


if __name__ == "__main__":
    main()
