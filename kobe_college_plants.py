"""神戸女学院大学キャンパスの植物観察記録を iNaturalist から取得し、Power BI 用に出力する。

使い方は2通り:
  1. 普通に実行 → plants.csv（種類ごとの集計）と observations.csv（観察記録1件ずつ）を出力
       .venv/bin/python kobe_college_plants.py
  2. Power BI Desktop の「データを取得 > Python スクリプト」に貼り付け
       → plants_df / observations_df の2つのテーブルが表示される
"""

import time

import pandas as pd
import requests

# macOS で CERTIFICATE_VERIFY_FAILED になる場合の対策:
# `pip install truststore` しておくと OS の証明書ストアを使います
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

API_URL = "https://api.inaturalist.org/v1/observations"
HEADERS = {"User-Agent": "kobe-college-plant-list/1.0"}

# 神戸女学院大学（西宮市岡田山）キャンパスの範囲
# OpenStreetMap のキャンパス範囲に少し余裕を持たせています
params = {
    "taxon_id": 47126,       # Plantae（植物界）
    "swlat": 34.7550,
    "swlng": 135.3480,
    "nelat": 34.7620,
    "nelng": 135.3540,
    "verifiable": "true",    # 日付・位置・写真のある検証可能な記録のみ
    "locale": "ja",          # 和名を優先して取得
    "per_page": 200,
    "page": 1,
    "order_by": "observed_on",
    "order": "desc",
}

MAX_PAGES = 5  # 最大1,000件

observations = []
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

# 観察記録を1行ずつの表にする
rows = []
for obs in observations:
    taxon = obs.get("taxon")
    if not taxon:
        continue

    lat, lng = None, None
    if obs.get("location"):
        lat, lng = (float(v) for v in obs["location"].split(","))

    rows.append({
        "observation_id": obs["id"],
        "observed_on": obs.get("observed_on"),
        "taxon_id": taxon["id"],
        "name": taxon.get("preferred_common_name") or taxon.get("name"),
        "scientific_name": taxon.get("name"),
        "rank": taxon.get("rank"),
        "quality_grade": obs.get("quality_grade"),
        "latitude": lat,
        "longitude": lng,
        "observation_url": f"https://www.inaturalist.org/observations/{obs['id']}",
    })

observations_df = pd.DataFrame(rows)
observations_df["observed_on"] = pd.to_datetime(observations_df["observed_on"])

# 種類ごとの集計表
plants_df = (
    observations_df.groupby(["taxon_id", "name", "scientific_name", "rank"], dropna=False)
    .agg(
        observation_count=("observation_id", "count"),
        first_observed=("observed_on", "min"),
        last_observed=("observed_on", "max"),
    )
    .reset_index()
    .sort_values(["observation_count", "name"], ascending=[False, True])
)
plants_df["taxon_url"] = "https://www.inaturalist.org/taxa/" + plants_df["taxon_id"].astype(str)

# CSV 出力（Power BI の Python スクリプトとして使う場合は、この部分は無くても動きます）
# utf-8-sig: Excel / Power BI で日本語が文字化けしないよう BOM 付きで保存
plants_df.to_csv("plants.csv", index=False, encoding="utf-8-sig")
observations_df.to_csv("observations.csv", index=False, encoding="utf-8-sig")

print(f"該当する観察記録の総数: {total}")
print(f"取得した観察記録数: {len(observations_df)}")
print(f"植物の種類数: {len(plants_df)}")
print("plants.csv と observations.csv を出力しました")
