"""data/plants のデータセットで YOLO の分類モデルを学習する。"""

# macOS で CERTIFICATE_VERIFY_FAILED になる場合の対策（ultralytics を読み込む前に実行する）
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import platform
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "plants"


def select_device() -> str:
    """学習に使うデバイスを決める。

    PyTorch 2.15 の MPS（Mac の GPU）は macOS 15 未満だと学習中に落ちるため、
    macOS 15 以降のときだけ MPS を使い、それ以外は CPU を使う。
    """
    mac_version = platform.mac_ver()[0]  # 例: "14.8.5"。Mac 以外では空文字
    mac_major = int(mac_version.split(".")[0]) if mac_version else 0
    if torch.backends.mps.is_available() and mac_major >= 15:
        return "mps"
    return "cpu"


def main() -> None:
    device = select_device()
    print(f"学習に使うデバイス: {device}")

    model = YOLO("yolo11n-cls.pt")  # ImageNet で学習済みの小さな分類モデルから始める
    model.train(
        data=str(DATASET_DIR),
        epochs=30,
        imgsz=224,
        batch=32,
        device=device,
        project=str(ROOT / "runs" / "classify"),
        name="plants",
        exist_ok=True,
    )
    print(f"学習済みモデル: {ROOT / 'runs/classify/plants/weights/best.pt'}")


if __name__ == "__main__":
    main()
