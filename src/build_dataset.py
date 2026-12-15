"""キャンパスでよく観察される植物を選び、iNaturalist の写真で YOLO 分類用のデータセットを作る。

出力先（YOLO の分類データセットの形式）:
    data/plants/train/<クラス名>/*.jpg
    data/plants/val/<クラス名>/*.jpg
    data/plants/classes.json      クラス名 → 和名・学名などの対応表
    data/plants/attribution.csv   写真の出典とライセンス（CC BY は表示義務があるため）
"""

import csv
import json
import random
import re
import time
from pathlib import Path

import requests

from kobe_college_plants import API_URL, HEADERS, fetch_observations, summarize_plants

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "plants"

NUM_CLASSES = 20          # 分類する植物の種類数（キャンパスで観察回数が多い順）
IMAGES_PER_CLASS = 150    # 1種類あたりに集める写真の枚数
MIN_IMAGES = 30           # これより少ない種類は学習から外す
VAL_RATIO = 0.2           # 検証用に回す割合
JAPAN_PLACE_ID = 6737     # iNaturalist の「日本」
ALLOWED_LICENSES = ["cc0", "cc-by", "cc-by-nc"]
SEED = 42


def select_species() -> list[tuple[int, dict]]:
    """キャンパスの観察記録から、観察回数の多い「種」を NUM_CLASSES 個選ぶ。"""
    observations, _ = fetch_observations()
    plants, counts = summarize_plants(observations)
    species = [(tid, p) for tid, p in plants.items() if p["rank"] == "species"]
    species.sort(key=lambda kv: -counts[kv[0]])
    return species[:NUM_CLASSES]


def class_dir_name(plant: dict) -> str:
    """フォルダ名は学名をもとに英数字とアンダースコアだけにする（例: Camellia_japonica）。"""
    return re.sub(r"[^A-Za-z0-9]+", "_", plant["scientific_name"]).strip("_")


def fetch_photos(taxon_id: int, limit: int) -> list[dict]:
    """種の写真を、まず日本の記録から、足りなければ世界の記録から集める。"""
    photos: list[dict] = []
    seen: set[int] = set()

    for place_id in (JAPAN_PLACE_ID, None):
        page = 1
        while len(photos) < limit:
            params = {
                "taxon_id": taxon_id,
                "quality_grade": "research",
                "photos": "true",
                "photo_license": ",".join(ALLOWED_LICENSES),
                "per_page": 200,
                "page": page,
            }
            if place_id:
                params["place_id"] = place_id
            response = requests.get(API_URL, params=params, headers=HEADERS, timeout=30)
            response.raise_for_status()
            results = response.json().get("results", [])
            if not results:
                break

            for obs in results:
                # 1件の観察から1枚だけ使う（同じ個体の写真ばかりにならないように）
                for photo in obs.get("photos", [])[:1]:
                    if photo["id"] in seen or photo.get("license_code") not in ALLOWED_LICENSES:
                        continue
                    seen.add(photo["id"])
                    photos.append({
                        "photo_id": photo["id"],
                        "url": photo["url"].replace("/square.", "/medium."),
                        "license": photo["license_code"],
                        "attribution": photo.get("attribution", ""),
                        "observation_url": obs.get("uri", ""),
                    })
                if len(photos) >= limit:
                    break

            page += 1
            time.sleep(1)  # iNaturalist の API は 1秒1リクエスト程度に抑える
        if len(photos) >= limit:
            break

    return photos


def download(url: str, path: Path) -> bool:
    if path.exists():  # 途中で止めても、やり直したときに続きから取れるように
        return True
    try:
        response = requests.get(url, headers=HEADERS, timeout=30)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"    取得失敗: {url} ({e})")
        return False
    path.write_bytes(response.content)
    time.sleep(0.2)
    return True


def main() -> None:
    random.seed(SEED)
    species = select_species()
    print(f"対象の植物: {len(species)} 種類")

    classes: dict[str, dict] = {}
    attribution_rows: list[dict] = []

    for n, (taxon_id, plant) in enumerate(species, start=1):
        name = class_dir_name(plant)
        print(f"[{n}/{len(species)}] {plant['name']}（{plant['scientific_name']}）")
        photos = fetch_photos(taxon_id, IMAGES_PER_CLASS)
        if len(photos) < MIN_IMAGES:
            print(f"    写真が {len(photos)} 枚しかないため除外します")
            continue

        random.shuffle(photos)
        n_val = max(1, int(len(photos) * VAL_RATIO))
        for i, photo in enumerate(photos):
            split = "val" if i < n_val else "train"
            out_dir = DATASET_DIR / split / name
            out_dir.mkdir(parents=True, exist_ok=True)
            if download(photo["url"], out_dir / f"{photo['photo_id']}.jpg"):
                attribution_rows.append({"class": name, "split": split, **photo})

        classes[name] = {
            "taxon_id": taxon_id,
            "name": plant["name"],
            "scientific_name": plant["scientific_name"],
            "url": plant["url"],
        }
        print(f"    {len(photos)} 枚（うち検証用 {n_val} 枚）")

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "classes.json").write_text(
        json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with open(DATASET_DIR / "attribution.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(attribution_rows[0].keys()))
        writer.writeheader()
        writer.writerows(attribution_rows)

    print(f"完了: {len(classes)} 種類 → {DATASET_DIR}")


if __name__ == "__main__":
    main()
