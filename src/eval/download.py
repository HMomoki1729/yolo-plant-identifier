"""テスト用の植物写真を iNaturalist からダウンロードする。

学習 (train) にも検証 (val) にも使っていない写真だけを集める:
  - 学習・検証に使った観察・写真は除外（data/plants/attribution.csv）
  - 学習・検証の写真を撮っていない人の観察を優先し、足りない分だけ
    学習データの撮影者の（別の）観察で補う。どちらかは same_user 列に記録
    （同じ人のカメラや撮り方のクセで精度が高めに出ることがあるため、評価時に分けて集計）
  - 1人あたり MAX_PER_USER 件までにして、特定の人の写真に偏らないようにする
  - build_dataset.py と同じく、まず日本の記録から、足りなければ世界の記録から探す

入力: data/plants/classes.json, data/plants/attribution.csv（build_dataset.py が作るもの）
出力: data/plants_test/<クラス名>/*.jpg
      data/plants_test/attribution.csv （写真ごとの撮影者・ライセンス表示）

実行（どのフォルダからでも可。例: プロジェクトのルートで）:
    .venv/bin/python src/eval/download.py
"""

import csv
import json
import shutil
import time
from collections import Counter
from pathlib import Path
import requests

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[2]  # プロジェクトのルート（src/eval の2つ上）
DATASET_DIR = ROOT / "data" / "plants"  # 学習・検証データ（build_dataset.py の出力）
TEST_DIR = ROOT / "data" / "plants_test"  # テストデータの出力先

API_URL = "https://api.inaturalist.org/v1/observations"
HEADERS = {"User-Agent": "kobe-college-plant-classifier/1.0"}

TEST_PER_CLASS = 30  # 1種あたりのテスト枚数
MAX_PER_USER = 3  # 1人あたりの最大件数
MAX_PAGES = 10  # 1種・1地域あたり最大何ページ (200件/ページ) まで探すか
JAPAN_PLACE_ID = 6737
LICENSES = ["cc0", "cc-by", "cc-by-nc"]  # build_dataset.py の ALLOWED_LICENSES と同じ

session = requests.Session()
session.headers.update(HEADERS)


def api_get(params):
    resp = session.get(API_URL, params=params, timeout=30)
    resp.raise_for_status()
    time.sleep(1)  # iNaturalist 推奨: 1秒1リクエスト程度
    return resp.json().get("results", [])


def load_used():
    """学習・検証に使った観察IDと写真IDの一覧。"""
    obs_ids, photo_ids = set(), set()
    with open(DATASET_DIR / "attribution.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("observation_url"):
                obs_ids.add(int(r["observation_url"].rstrip("/").split("/")[-1]))
            photo_ids.add(int(r["photo_id"]))
    return obs_ids, photo_ids


def load_users_of(observation_ids):
    """観察IDから撮影者 (ユーザーID) を調べる。200件ずつまとめて問い合わせる。"""
    ids = sorted(observation_ids)
    users = set()
    for i in range(0, len(ids), 200):
        chunk = ids[i : i + 200]
        results = api_get({"id": ",".join(map(str, chunk)), "per_page": 200})
        users.update(obs["user"]["id"] for obs in results if obs.get("user"))
    return users


def collect_test_records(taxon_id, used_obs, used_photos, train_users):
    """未使用の観察を集める。学習データの撮影者でない人の写真を優先する。"""
    fresh, same_user = [], []
    per_user = Counter()
    for place_id in (JAPAN_PLACE_ID, None):  # 日本 → 足りなければ世界
        for page in range(1, MAX_PAGES + 1):
            params = {
                "taxon_id": taxon_id,
                "quality_grade": "research",
                "photo_license": ",".join(LICENSES),
                "photos": "true",
                "per_page": 200,
                "page": page,
                "order_by": "id",
                "order": "asc",  # 学習データ（新しい順に取得）とは逆に、古い順に探す
            }
            if place_id:
                params["place_id"] = place_id
            results = api_get(params)
            for obs in results:
                user_id = obs.get("user", {}).get("id")
                if obs["id"] in used_obs or per_user[user_id] >= MAX_PER_USER:
                    continue
                photo = next(
                    (
                        p
                        for p in obs.get("photos", [])
                        if p.get("license_code") in LICENSES
                        and p.get("url")
                        and p["id"] not in used_photos
                    ),
                    None,
                )
                if not photo:
                    continue
                per_user[user_id] += 1
                is_same = user_id in train_users
                (same_user if is_same else fresh).append(
                    {
                        "photo_id": photo["id"],
                        "url": photo["url"].replace("/square.", "/medium."),
                        "license": photo["license_code"],
                        "attribution": photo.get("attribution", ""),
                        "observation_url": f"https://www.inaturalist.org/observations/{obs['id']}",
                        "same_user": is_same,
                    }
                )
                if len(fresh) >= TEST_PER_CLASS:
                    return fresh
            if len(results) < 200:
                break
        if len(fresh) + len(same_user) >= TEST_PER_CLASS:
            break
    return (fresh + same_user)[:TEST_PER_CLASS]


def main():
    # classes.json: {"Eriobotrya_japonica": {"taxon_id": ..., "name": "ビワ", "scientific_name": ...}, ...}
    classes = json.loads((DATASET_DIR / "classes.json").read_text(encoding="utf-8"))
    used_obs, used_photos = load_used()

    print(f"学習・検証データ {len(used_obs)} 件の撮影者を調べています…")
    train_users = load_users_of(used_obs)
    print(f"  学習データの撮影者: {len(train_users)} 人")

    if TEST_DIR.exists():
        shutil.rmtree(TEST_DIR)

    attributions = []
    for class_name, info in classes.items():
        records = collect_test_records(
            info["taxon_id"], used_obs, used_photos, train_users
        )

        dest_dir = TEST_DIR / class_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        saved = n_same = 0
        for rec in records:
            dest = dest_dir / f"{rec['photo_id']}.jpg"
            try:
                resp = session.get(rec["url"], timeout=30)
                resp.raise_for_status()
                dest.write_bytes(resp.content)
            except requests.RequestException as e:
                print(f"  ダウンロード失敗: {rec['url']} ({e})")
                continue
            saved += 1
            n_same += rec["same_user"]
            attributions.append({"class": class_name, **rec})
            time.sleep(0.2)

        note = (
            ""
            if saved >= TEST_PER_CLASS
            else "  ※目標より少ない（条件に合う写真が足りない）"
        )
        print(
            f"{info['name']}（{info['scientific_name']}）: {saved} 枚"
            f"（うち学習データの撮影者 {n_same} 枚）{note}"
        )

    with open(TEST_DIR / "attribution.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class",
                "photo_id",
                "url",
                "license",
                "attribution",
                "observation_url",
                "same_user",
            ],
        )
        writer.writeheader()
        writer.writerows(attributions)

    print(f"完了: {len(attributions)} 枚 → {TEST_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
