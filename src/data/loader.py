"""Nạp và làm sạch một split LaDe thành DataFrame sẵn dùng."""

import pandas as pd

from . import schema
from .download import download_lade

# Khoảng toạ độ hợp lệ cho lãnh thổ Trung Quốc (lọc điểm lỗi/mặc định 0,0).
_LNG_RANGE = (73.0, 135.0)
_LAT_RANGE = (18.0, 54.0)


def _parse_time(series: pd.Series) -> pd.Series:
    """Parse chuỗi thời gian LaDe sang datetime (vector hoá, có chỉ định format).

    LaDe ghi dạng ``MM-DD HH:MM:SS`` (thiếu năm, dữ liệu thu 2022) → ghép "2022-" rồi
    parse với format cố định cho nhanh. Nếu format này không khớp (phần lớn thất bại)
    thì fallback để pandas tự suy luận.
    """
    s = series.astype("string").str.strip()
    out = pd.to_datetime("2022-" + s, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    if out.notna().mean() < 0.5:
        out = pd.to_datetime(s, errors="coerce")
    return out


def load_lade(dataset: str, city: str, clean: bool = True) -> pd.DataFrame:
    """Trả về DataFrame LaDe đã chuẩn hoá cho (dataset, city).

    - Chuẩn hoá cột định danh (``order_id``/``package_id``) về ``id``.
    - Parse các cột thời gian sang datetime.
    - Nếu ``clean``: bỏ dòng thiếu/sai toạ độ và khử trùng lặp.
    """
    path = download_lade(dataset, city)
    df = pd.read_parquet(path)

    id_col = schema.ID_COL[dataset]
    if id_col in df.columns:
        df = df.rename(columns={id_col: "id"})

    for col in schema.TIME_COLS[dataset]:
        if col in df.columns:
            df[col] = _parse_time(df[col])

    if clean:
        df = _clean(df)
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    lng, lat = schema.COORD
    df = df.dropna(subset=[lng, lat])
    df = df[df[lng].between(*_LNG_RANGE) & df[lat].between(*_LAT_RANGE)]
    df = df.drop_duplicates()
    return df.reset_index(drop=True)


def iter_courier_days(df: pd.DataFrame, dataset: str):
    """Sinh từng (courier_id, ds) -> DataFrame các tác vụ, sắp theo thời điểm hoàn thành.

    Thứ tự hoàn thành thực tế của courier = route ground-truth cho trực quan/đánh giá.
    """
    event = schema.EVENT_TIME[dataset]
    for key, grp in df.groupby([schema.COURIER_ID, schema.DS]):
        yield key, grp.sort_values(event).reset_index(drop=True)
