"""Biểu đồ tĩnh (matplotlib) cho EDA dữ liệu LaDe, xuất PNG vào outputs/figures/."""

import matplotlib

matplotlib.use("Agg")  # backend không cần màn hình
import matplotlib.pyplot as plt

from .. import config
from ..data import schema


def _save(fig, name: str):
    path = config.FIG_DIR / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def _spatial_scatter(df, dataset, city):
    lng, lat = schema.COORD
    fig, ax = plt.subplots(figsize=(7, 7))
    sc = ax.scatter(
        df[lng], df[lat], c=df[schema.AOI_TYPE], cmap="tab10", s=4, alpha=0.4
    )
    ax.set(
        title=f"Phân bố điểm {dataset} — {config.CITIES.get(city, city)}",
        xlabel="lng",
        ylabel="lat",
    )
    ax.set_aspect("equal", adjustable="datalim")
    fig.colorbar(sc, ax=ax, label="aoi_type")
    return _save(fig, f"{dataset}_{city}_spatial.png")


def _orders_per_courier(df, dataset, city):
    counts = df.groupby([schema.COURIER_ID, schema.DS]).size()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(counts, bins=40, color="#4C72B0")
    ax.set(
        title="Số tác vụ / (courier, ngày)",
        xlabel="số tác vụ trong ngày",
        ylabel="tần suất",
    )
    return _save(fig, f"{dataset}_{city}_orders_per_courier.png")


def _hourly(df, dataset, city):
    event = schema.EVENT_TIME[dataset]
    hours = df[event].dropna().dt.hour
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(hours, bins=range(0, 25), color="#55A868", align="left", rwidth=0.9)
    ax.set(
        title=f"Phân bố giờ {event}",
        xlabel="giờ trong ngày",
        ylabel="số tác vụ",
        xticks=range(0, 24, 2),
    )
    return _save(fig, f"{dataset}_{city}_hourly.png")


def _time_window_width(df, city):
    start, end = schema.TIME_WINDOW
    width_min = (df[end] - df[start]).dt.total_seconds() / 60
    width_min = width_min[width_min.between(0, 24 * 60)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(width_min, bins=40, color="#C44E52")
    ax.set(
        title="Độ rộng cửa sổ thời gian lấy hàng",
        xlabel="phút",
        ylabel="tần suất",
    )
    return _save(fig, f"pickup_{city}_time_window.png")


def generate_eda_figures(df, dataset: str, city: str):
    """Sinh các biểu đồ EDA cho một DataFrame LaDe. Trả về danh sách đường dẫn PNG."""
    figs = [
        _spatial_scatter(df, dataset, city),
        _orders_per_courier(df, dataset, city),
        _hourly(df, dataset, city),
    ]
    if dataset == "pickup" and set(schema.TIME_WINDOW).issubset(df.columns):
        figs.append(_time_window_width(df, city))
    return figs
