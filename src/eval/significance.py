"""モデル同士の正解率の差を検定し、確信度で絞った場合の正解率の信頼区間を求める。

手順と式は reports/significance_test.md を参照。

- 検定: マクネマー検定（二項分布による正確検定、両側）。参考としてカイ二乗近似（連続性補正つき）も出す
- 多重比較の補正: Holm 法（有意水準 5%）
- 信頼区間: ウィルソン法（95%）

実行（プロジェクトのルートで。先に compare.py を実行して、runs/eval/probs/ に確率を保存しておく）:
    .venv/bin/python src/eval/significance.py

出力:
  runs/eval/significance.md   検定と信頼区間の表（Markdown）

外部のライブラリ（scipy など）は使わず、式をそのまま計算する。
"""

import math
import numpy as np
from ultralytics import YOLO
from common import EVAL_DIR, TEST_DIR, judge, list_images
from compare import CONF_THRESHOLD, ENSEMBLES, MODELS, PROBS_DIR

ALPHA = 0.05          # 有意水準
Z = 1.96              # 95% 信頼区間に使う値
TARGET_ACC = 0.95     # 基準: 確信度で絞って答えたときの正解率（信頼区間の下限で判定）

# 検定する組み合わせ（A, B）。検定の前に決めておき、結果を見てから増やさない
COMPARISONS = [
    ("s320x3", "baseline_n224"),
    ("s320x3", "s320_seed0"),
    ("s320x3", "s320_seed1"),
    ("s320x3", "s320_seed2"),
    ("s320x3", "n320x3"),
]

# 信頼区間を出すモデル
CI_TARGETS = ["baseline_n224", "s320_seed0", "s320_seed1", "s320_seed2", "n320x3", "s320x3", "n320x3+s320x3"]


# ---------- 表示 ----------

def format_p(p: float) -> str:
    """p 値を表に書く形にする。0.0001 未満は「< 0.0001」と書く（0.0000 と表示しないため）。"""
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


# ---------- 式 ----------

def mcnemar_exact(b: int, c: int) -> float:
    """マクネマー検定（正確検定）の p 値（両側）。

    p = 2 × Σ[i=0..k] C(n, i) × (1/2)^n   （n = b + c、k = min(b, c)。1 を超えたら 1）
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def mcnemar_chi2(b: int, c: int) -> tuple[float, float]:
    """マクネマー検定（カイ二乗近似、連続性補正つき）の (χ², p 値)。

    χ² = (|b − c| − 1)² / (b + c)   自由度 1
    自由度 1 のカイ二乗分布では、p 値 = erfc(√(χ² / 2))
    """
    n = b + c
    if n == 0:
        return 0.0, 1.0
    chi2 = max(abs(b - c) - 1, 0) ** 2 / n
    return chi2, math.erfc(math.sqrt(chi2 / 2))


def holm(p_values: list[float], alpha: float = ALPHA) -> list[bool]:
    """Holm 法で、それぞれの検定が有意かどうかを返す（入力と同じ順番）。

    p 値を小さい順に並べ、i 番目（1 から数える）が alpha / (m − i + 1) 以下かを順に確かめる。
    一度でも満たさなければ、そこで止め、それ以降はすべて有意でないとする。
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    significant = [False] * m
    for rank, i in enumerate(order, start=1):
        if p_values[i] <= alpha / (m - rank + 1):
            significant[i] = True
        else:
            break
    return significant


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    """正解数 k / 枚数 n の、ウィルソン法による信頼区間 (下限, 上限)。

    中心 = (p̂ + z²/(2n)) / (1 + z²/n)
    幅   = z × √(p̂(1 − p̂)/n + z²/(4n²)) / (1 + z²/n)
    """
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return center - half, center + half


# ---------- データの準備 ----------

def load_all_probs(n_images: int) -> tuple[dict[str, np.ndarray], list[str]]:
    """保存済みの確率を読み込み、アンサンブルの確率（平均）も加えて返す。"""
    probs, class_names = {}, None
    for name, weights in MODELS.items():
        cache = PROBS_DIR / f"{name}.npy"
        if not cache.exists():
            raise SystemExit(f"確率が保存されていません: {cache}（先に src/eval/compare.py を実行）")
        probs[name] = np.load(cache)
        if probs[name].shape[0] != n_images:
            raise SystemExit(f"{name}: 写真の枚数が合いません。src/eval/compare.py を実行し直してください")
        names = list(YOLO(str(weights)).names.values())  # 確率の列の並び（クラス名）
        if class_names is None:
            class_names = names
        elif names != class_names:
            raise SystemExit(f"{name}: 種の並びがほかのモデルと違います")
    for name, members in ENSEMBLES.items():
        probs[name] = np.mean([probs[m] for m in members], axis=0)
    return probs, class_names


def main() -> None:
    images, truths = list_images(TEST_DIR)
    probs, class_names = load_all_probs(len(images))
    truth_idx = np.array([class_names.index(t) for t in truths])
    results = {name: judge(p, truth_idx) for name, p in probs.items()}
    n_images = len(images)

    lines = [f"テスト写真: {n_images} 枚", ""]

    # ---------- 1. マクネマー検定 ----------
    rows = []
    for a, b_name in COMPARISONS:
        ca, cb = results[a]["correct"], results[b_name]["correct"]
        b = int((ca & ~cb).sum())   # A だけが正解
        c = int((~ca & cb).sum())   # B だけが正解
        chi2, p_chi2 = mcnemar_chi2(b, c)
        rows.append({
            "a": a, "b_name": b_name,
            "acc_a": ca.mean() * 100, "acc_b": cb.mean() * 100,
            "b": b, "c": c,
            "p_exact": mcnemar_exact(b, c),
            "chi2": chi2, "p_chi2": p_chi2,
        })
    for row, sig in zip(rows, holm([r["p_exact"] for r in rows])):
        row["significant"] = sig

    m = len(rows)
    lines += [
        "## 1. マクネマー検定（正確検定・両側）",
        "",
        f"Holm 法で補正（有意水準 {ALPHA:.0%}、検定 {m} 回）。カイ二乗近似は参考値。",
        "",
        "| A | B | A の top1 | B の top1 | b（A だけ正解） | c（B だけ正解） | p 値（正確検定） "
        "| χ²（参考） | p 値（参考） | Holm 補正後 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['a']} | {r['b_name']} | {r['acc_a']:.1f}% | {r['acc_b']:.1f}% | {r['b']} | {r['c']} "
            f"| {format_p(r['p_exact'])} | {r['chi2']:.2f} | {format_p(r['p_chi2'])} "
            f"| {'**有意**' if r['significant'] else '有意でない'} |"
        )

    # Holm 法の判定の過程（どの基準と比べたか）
    lines += ["", "Holm 法の判定の過程（p 値の小さい順）:", ""]
    lines += ["| 順番 | 組み合わせ | p 値 | 基準 α / (m − i + 1) | 判定 |", "|---:|---|---:|---:|---|"]
    stopped = False
    for rank, r in enumerate(sorted(rows, key=lambda r: r["p_exact"]), start=1):
        limit = ALPHA / (m - rank + 1)
        if stopped:
            verdict = "（打ち切り後のため有意でない）"
        elif r["p_exact"] <= limit:
            verdict = "有意"
        else:
            verdict = "有意でない → ここで打ち切り"
            stopped = True
        lines.append(f"| {rank} | {r['a']} vs {r['b_name']} | {format_p(r['p_exact'])} | {limit:.4f} | {verdict} |")

    # ---------- 2. 確信度で絞った場合の正解率の信頼区間 ----------
    lines += [
        "",
        f"## 2. 確信度 {CONF_THRESHOLD:.0%} 以上で答えた場合の正解率（ウィルソン法 95% 信頼区間）",
        "",
        f"基準: 信頼区間の下限が {TARGET_ACC:.0%} 以上",
        "",
        "| モデル | 答えた枚数 | 答えた割合 | 正解数 | 正解率 | 95% 信頼区間 | 基準 |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for name in CI_TARGETS:
        j = results[name]
        sure = j["conf"] >= CONF_THRESHOLD
        n = int(sure.sum())
        k = int(j["correct"][sure].sum())
        low, high = wilson(k, n)
        lines.append(
            f"| {name} | {n} | {n / n_images * 100:.0f}% | {k} | {k / n * 100:.1f}% "
            f"| {low * 100:.1f}% 〜 {high * 100:.1f}% | {'満たす' if low >= TARGET_ACC else '満たさない'} |"
        )

    table = "\n".join(lines)
    print(table)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / "significance.md"
    out.write_text(table + "\n", encoding="utf-8")
    print(f"\n保存しました: {out}")


if __name__ == "__main__":
    main()
