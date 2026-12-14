import time
from collections import Counter

import requests

# macOS で CERTIFICATE_VERIFY_FAILED になる場合の対策:
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

API_URL = "https://api.inaturalist.org/v1/observations"
HEADERS = {"User-Agent": "kobe-college-plant-list/1.0"}

# 神戸女学院大学（西宮市岡田山）キャンパスの範囲
# OpenStreetMap のキャンパス範囲に少し余裕を持たせています
BASE_PARAMS = {
    "taxon_id": 47126,       # Plantae（植物界）
    "swlat": 34.7550,
    "swlng": 135.3480,
    "nelat": 34.7620,
    "nelng": 135.3540,
    "verifiable": "true",    # 日付・位置・写真のある検証可能な記録のみ
    "locale": "ja",          # 和名を優先して取得
    "per_page": 100,
    "order_by": "observed_on",
    "order": "desc",
}

MAX_PAGES = 100  # 最大10,000件


def fetch_observations() -> tuple[list[dict], int]:
    """iNaturalist から観察記録をすべて取得し、(観察記録のリスト, 総件数) を返す。"""
    params = {**BASE_PARAMS, "page": 1}
    observations: list[dict] = []
    total = 0

    for _ in range(MAX_PAGES):
        response = requests.get(API_URL, params=params, headers=HEADERS, timeout=30)
        response.raise_for_status()
        data = response.json()

        total = data.get("total_results", 0)
        results = data.get("results", [])
        observations.extend(results)

        # 最終ページに到達したら終了
        if not results or len(observations) >= total:
            break

        params["page"] += 1
        time.sleep(1)  # APIへの負荷を抑える（iNaturalist推奨: 1秒1リクエスト程度）

    return observations, total


def summarize_plants(observations: list[dict]) -> tuple[dict[int, dict], Counter]:
    """観察された植物を種類ごとにまとめ、(植物の情報, 観察回数) を返す。"""
    plants: dict[int, dict] = {}
    counts: Counter = Counter()

    for obs in observations:
        taxon = obs.get("taxon")
        if not taxon:
            continue

        taxon_id = taxon["id"]
        counts[taxon_id] += 1
        if taxon_id not in plants:
            plants[taxon_id] = {
                "name": taxon.get("preferred_common_name") or taxon.get("name"),
                "scientific_name": taxon.get("name"),
                "rank": taxon.get("rank"),
                "url": f"https://www.inaturalist.org/taxa/{taxon_id}",
            }

    return plants, counts


def print_plant_info() -> None:
    """観察記録を取得して、植物の一覧を観察回数の多い順に表示する。"""
    observations, total = fetch_observations()
    plants, counts = summarize_plants(observations)

    print(f"該当する観察記録の総数: {total}")
    print(f"取得した観察記録数: {len(observations)}")
    print(f"植物の種類数: {len(plants)}")
    print()

    # 観察回数の多い順、同数なら名前順
    for taxon_id, plant in sorted(
        plants.items(), key=lambda kv: (-counts[kv[0]], kv[1]["name"])
    ):
        print(f'{plant["name"]} ({plant["scientific_name"]}, {plant["rank"]}) - {counts[taxon_id]}件')
        print(f'  {plant["url"]}')


if __name__ == "__main__":
    print_plant_info()
