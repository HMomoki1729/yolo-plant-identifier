"""植物の写真をアップロードすると、YOLO で種類を判定し、神戸女学院大学のキャンパス内のどこで
観察されているかを地図に表示する Web 画面。

実行環境によって、モデルと classes.json の読み込み元を切り替える。
    local      : 手元で学習した runs/ と data/ のファイルを使う
    production : Hugging Face のモデル用リポジトリからダウンロードして使う

環境は APP_ENV で指定できる。指定がなければ、Hugging Face Spaces 上（SPACE_ID がある）なら
production、それ以外は local とみなす。
"""

# isort: skip_file
# ↑ truststore の設定を、ほかのライブラリより先に実行するため、import の自動並べ替えを止める

import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IS_SPACES = "SPACE_ID" in os.environ  # Hugging Face Spaces が自動で設定する環境変数
APP_ENV = os.environ.get("APP_ENV", "production" if IS_SPACES else "local")

if APP_ENV == "local":
    # 会社のネットワークで CERTIFICATE_VERIFY_FAILED になる場合の対策（ローカルのみ）
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass

import gradio as gr
import plotly.graph_objects as go
import requests
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from kobe_college_plants import API_URL, BASE_PARAMS, HEADERS

LOCAL_MODEL_PATH = ROOT / "runs" / "classify" / "plants" / "weights" / "best.pt"
LOCAL_CLASSES_PATH = ROOT / "data" / "plants" / "classes.json"
MODEL_REPO = os.environ.get("MODEL_REPO", "HMomoki1729/yolo-plant-identifier-model")

# キャンパスの範囲（kobe_college_plants.py の検索範囲と同じ）
SW_LAT, SW_LNG = BASE_PARAMS["swlat"], BASE_PARAMS["swlng"]
NE_LAT, NE_LNG = BASE_PARAMS["nelat"], BASE_PARAMS["nelng"]
CENTER = {"lat": (SW_LAT + NE_LAT) / 2, "lon": (SW_LNG + NE_LNG) / 2}

LOW_CONFIDENCE = 0.5  # 1位の確率がこれ未満なら「自信がない」と表示する
SHOW_SECOND_BELOW = 0.8  # 1位の確率がこれ以下なら、2位の分布も地図に表示する
MARKER_COLORS = ["#2e7d32", "#ef6c00"]  # 1位: 緑、2位: オレンジ
COLOR_NAMES = ["緑", "オレンジ"]


def load_files() -> tuple[Path, Path]:
    """環境に応じて、(モデルのパス, classes.json のパス) を返す。"""
    if APP_ENV == "local":
        if not LOCAL_MODEL_PATH.exists():
            raise SystemExit(
                f"モデルがありません: {LOCAL_MODEL_PATH}\n先に uv run src/train.py を実行してください。"
            )
        return LOCAL_MODEL_PATH, LOCAL_CLASSES_PATH

    if APP_ENV == "production":
        # 非公開リポジトリの場合は、環境変数 HF_TOKEN のトークンが自動で使われる
        model_path = hf_hub_download(repo_id=MODEL_REPO, filename="best.pt")
        classes_path = hf_hub_download(repo_id=MODEL_REPO, filename="classes.json")
        return Path(model_path), Path(classes_path)

    raise SystemExit(f"APP_ENV は local か production を指定してください（今の値: {APP_ENV}）")


model_path, classes_path = load_files()
print(f"環境: {APP_ENV} / モデル: {model_path}")
model = YOLO(model_path)
classes: dict[str, dict] = json.loads(classes_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=64)
def fetch_campus_locations(taxon_id: int) -> tuple[tuple[float, float, str, str], ...]:
    """キャンパス内での観察記録を (緯度, 経度, 観察日, 観察ページの URL) の一覧で返す。

    同じ種は何度判定されても API を1回しか呼ばないよう、結果をキャッシュする。
    位置がぼかされている記録（希少種の保護や投稿者の設定による）は、正しい場所ではないので除く。
    """
    params = {
        **{k: v for k, v in BASE_PARAMS.items() if k not in ("order_by", "order")},
        "taxon_id": taxon_id,
        "per_page": 200,
    }
    response = requests.get(API_URL, params=params, headers=HEADERS, timeout=30)
    response.raise_for_status()

    locations = []
    for obs in response.json().get("results", []):
        geojson = obs.get("geojson")
        if not geojson or obs.get("obscured"):
            continue
        lng, lat = geojson["coordinates"]
        locations.append((lat, lng, obs.get("observed_on") or "日付不明", obs.get("uri", "")))
    return tuple(locations)


def campus_map(species: list[tuple[str, list]]) -> go.Figure:
    """キャンパスの範囲と、植物ごとの観察地点を描いた地図を作る。

    species は [(植物名, 観察地点の一覧), ...] で、順番に MARKER_COLORS の色で描く。
    """
    fig = go.Figure()
    # キャンパスの範囲を枠線で表示する
    fig.add_trace(go.Scattermap(
        lat=[SW_LAT, SW_LAT, NE_LAT, NE_LAT, SW_LAT],
        lon=[SW_LNG, NE_LNG, NE_LNG, SW_LNG, SW_LNG],
        mode="lines",
        line={"color": "gray", "width": 2},
        hoverinfo="skip",
        name="検索範囲",
        showlegend=False,
    ))
    for (label, locations), color in zip(species, MARKER_COLORS):
        fig.add_trace(go.Scattermap(
            lat=[loc[0] for loc in locations],
            lon=[loc[1] for loc in locations],
            mode="markers",
            marker={"size": 14, "color": color},
            text=[f"{label}<br>観察日: {loc[2]}" for loc in locations],
            hoverinfo="text",
            name=label,
        ))
    fig.update_layout(
        map={"style": "open-street-map", "center": CENTER, "zoom": 16},
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        height=450,
        showlegend=len(species) > 1,  # 2種類を表示するときだけ凡例を出す
        legend={"x": 0.01, "y": 0.99, "bgcolor": "rgba(255,255,255,0.8)"},
    )
    return fig


def describe_species(name: str, taxon_id, color_name: str) -> tuple[list, list[str]]:
    """1種類分の (観察地点の一覧, 説明文の行) を返す。"""
    lines = [f"#### {name}（{color_name}の点）"]
    if not taxon_id:
        return [], lines
    try:
        locations = list(fetch_campus_locations(int(taxon_id)))
    except requests.RequestException as e:
        lines.append(f"観察記録を取得できませんでした（{e.__class__.__name__}）。")
        return [], lines

    if locations:
        latest = max(locations, key=lambda loc: loc[2])
        lines.append(
            f"キャンパス内で **{len(locations)} 件** の観察記録があります。"
            f"最近の記録: {latest[2]}（[観察ページ]({latest[3]})）"
        )
    else:
        lines.append("キャンパス内で位置のわかる観察記録は見つかりませんでした。")
    return locations, lines


def classify(image):
    """画像を判定し、(上位5件の確率, 分布地図, 説明文) を返す。

    1位の確率が SHOW_SECOND_BELOW 以下のときは、2位の植物の分布も一緒に表示する。
    """
    if image is None:
        return {}, campus_map([]), ""

    result = model.predict(image, imgsz=224, verbose=False)[0]
    probs = result.probs

    scores: dict[str, float] = {}
    for idx in probs.top5:
        key = result.names[idx]
        info = classes.get(key, {})
        label = f"{info.get('name', key)}（{info.get('scientific_name', key)}）"
        scores[label] = float(probs.data[idx])

    top_conf = float(probs.top1conf)
    n_show = 2 if top_conf <= SHOW_SECOND_BELOW else 1
    targets = probs.top5[:n_show]

    lines = ["### キャンパス内の分布（iNaturalist の観察記録）"]
    if top_conf < LOW_CONFIDENCE:
        lines.append(f"⚠️ 判定の確率が {top_conf:.0%} と低いため、別の植物の可能性があります。")
    if n_show == 2:
        lines.append(f"1位の確率が {top_conf:.0%} で {SHOW_SECOND_BELOW:.0%} 以下のため、2位の植物の分布も表示しています。")

    species = []
    for idx, color_name in zip(targets, COLOR_NAMES):
        key = result.names[idx]
        info = classes.get(key, {})
        name = info.get("name", key)
        locations, species_lines = describe_species(name, info.get("taxon_id"), color_name)
        species.append((name, locations))
        lines.extend(species_lines)

    return scores, campus_map(species), "\n\n".join(lines)


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="植物の写真"),
    outputs=[
        gr.Label(num_top_classes=5, label="判定結果"),
        gr.Plot(label="キャンパス内の分布"),
        gr.Markdown(),
    ],
    title="キャンパス植物判定",
    description=(
        "神戸女学院大学のキャンパスでよく観察される植物の中から、写真の植物を判定し、"
        "キャンパス内のどこで観察されているかを表示します（非公式）。"
        "分布は iNaturalist の観察記録にもとづきます。"
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
