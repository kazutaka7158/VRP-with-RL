"""Tải split LaDe từ HuggingFace về thư mục local trong project.

- Cache của HuggingFace được trỏ vào ``data/raw/hf_cache`` (không dùng ~/.cache mặc định).
- Bản đã đọc được lưu lại thành parquet ``data/raw/{dataset}_{city}.parquet`` để các lần
  sau đọc nhanh bằng pandas mà không cần gọi lại thư viện ``datasets``.
"""

from pathlib import Path

from datasets import load_dataset

from ..config import DATA_RAW, HF_REPO

HF_CACHE = DATA_RAW / "hf_cache"
HF_CACHE.mkdir(parents=True, exist_ok=True)


def download_lade(dataset: str, city: str, force: bool = False) -> Path:
    """Tải một split (thành phố) của LaDe-P/LaDe-D, trả về đường dẫn parquet local.

    Args:
        dataset: "pickup" (LaDe-P) hoặc "delivery" (LaDe-D).
        city: viết tắt thành phố, ví dụ "yt".
        force: nạp lại kể cả khi đã có parquet cache.
    """
    if dataset not in HF_REPO:
        raise ValueError(f"dataset phải thuộc {list(HF_REPO)}, nhận: {dataset!r}")

    parquet_path = DATA_RAW / f"{dataset}_{city}.parquet"
    if parquet_path.exists() and not force:
        return parquet_path

    split = f"{dataset}_{city}"  # ví dụ: "pickup_yt", "delivery_yt"
    ds = load_dataset(HF_REPO[dataset], split=split, cache_dir=str(HF_CACHE))
    ds.to_pandas().to_parquet(parquet_path)
    return parquet_path
