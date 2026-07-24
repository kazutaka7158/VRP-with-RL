"""Baseline OR-Tools cho PDPTW nhiều điểm xuất phát (tuyến mở).

Ràng buộc: mỗi request lấy trước giao sau, cùng một xe; tôn trọng tải trọng.
Mục tiêu: tối thiểu tổng quãng đường. Tuyến mở = không tính chi phí quay về điểm xuất phát.
Cửa sổ thời gian có thể bật qua ``use_time_windows`` (mặc định tắt để đảm bảo khả thi).
"""

from dataclasses import dataclass

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2


@dataclass
class Solution:
    routes: list           # routes[k] = [node,...] xe k đi qua (bắt đầu tại điểm xuất phát)
    route_distances: list  # mét, theo từng xe
    total_distance: float
    used_vehicles: int


def solve(
    instance,
    time_limit: int = 10,
    span_coefficient: int = 100,
    use_time_windows: bool = False,
    speed_kmh: float = 25.0,
    time_scale: float = None,
    vehicle_fixed_cost: int = 0,
    cost_scale: float = 1.0,
    first_solution: str = "PARALLEL_CHEAPEST_INSERTION",
    metaheuristic: str = "GUIDED_LOCAL_SEARCH",
):
    """Giải instance PDPTW. Trả về ``Solution`` hoặc ``None`` nếu không tìm được.

    - ``span_coefficient`` > 0 phạt tuyến dài nhất để CÂN BẰNG TẢI giữa các tài xế.
    - ``use_time_windows``: bật ràng buộc cửa sổ thời gian cứng. Thời gian di chuyển giữa
      hai node = khoảng cách * ``time_scale`` + service_time[from]. Nếu ``time_scale`` None thì
      suy từ ``speed_kmh`` (dữ liệu LaDe, mét). Li & Lim dùng ``time_scale=1.0`` (thời gian = Euclid).
    - ``vehicle_fixed_cost`` > 0: chi phí cố định mỗi xe -> ưu tiên DÙNG ÍT XE (mục tiêu Li & Lim).
    - ``cost_scale``: nhân khoảng cách trước khi làm tròn thành chi phí nguyên (giữ độ chính xác
      cho toạ độ Euclid nhỏ, ví dụ Li & Lim dùng 100).
    """
    n, K = instance.num_nodes, instance.num_vehicles
    raw_dist = np.asarray(instance.distance_matrix, dtype=float)
    dist = np.rint(raw_dist * cost_scale).astype(np.int64)
    service = np.asarray(instance.service_times, dtype=float)
    starts = list(instance.starts)
    single_depot = len(set(starts)) == 1

    if single_depot:
        manager = pywrapcp.RoutingIndexManager(n, K, starts[0])
    else:
        manager = pywrapcp.RoutingIndexManager(n, K, starts, starts)
    routing = pywrapcp.RoutingModel(manager)

    # Chi phí cung: tuyến mở -> cạnh đi VÀO node xuất phát (điểm kết thúc) miễn phí.
    start_nodes = set(starts) if instance.open_route else set()

    def dist_cb(i, j):
        b = manager.IndexToNode(j)
        if b in start_nodes:
            return 0
        return int(dist[manager.IndexToNode(i)][b])

    transit = routing.RegisterTransitCallback(dist_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit)

    # Chi phí cố định mỗi xe -> ưu tiên dùng ít xe (mục tiêu Li & Lim).
    if vehicle_fixed_cost > 0:
        routing.SetFixedCostOfAllVehicles(int(vehicle_fixed_cost))

    # Chiều quãng đường + phạt span để cân bằng tải giữa các tài xế.
    if span_coefficient > 0:
        routing.AddDimension(transit, 0, 10 ** 12, True, "Distance")
        routing.GetDimensionOrDie("Distance").SetGlobalSpanCostCoefficient(span_coefficient)

    # Tải trọng.
    def demand_cb(i):
        return int(instance.demands[manager.IndexToNode(i)])

    dem = routing.RegisterUnaryTransitCallback(demand_cb)
    routing.AddDimensionWithVehicleCapacity(
        dem, 0, [instance.vehicle_capacity] * K, True, "Capacity"
    )
    cap_dim = routing.GetDimensionOrDie("Capacity")

    # Cửa sổ thời gian (tuỳ chọn). Thời gian đi i->j = service[i] + khoảng cách * time_scale.
    # Nhân TP để giảm sai số làm tròn của chiều thời gian nguyên (toạ độ Euclid nhỏ).
    time_dim = None
    if use_time_windows:
        ts = time_scale if time_scale is not None else 60.0 / (speed_kmh * 1000)
        TP = 10

        def time_cb(i, j):
            a, b = manager.IndexToNode(i), manager.IndexToNode(j)
            return int(round((service[a] + raw_dist[a][b] * ts) * TP))

        tr_time = routing.RegisterTransitCallback(time_cb)
        horizon = int(np.ceil(instance.time_windows[:, 1].max() * TP)) + 1
        routing.AddDimension(tr_time, horizon, horizon, False, "Time")  # slack=horizon: cho phép chờ
        time_dim = routing.GetDimensionOrDie("Time")
        start_set = set(starts)
        for node in range(n):
            if node in start_set:
                continue
            lo, hi = instance.time_windows[node]
            time_dim.CumulVar(manager.NodeToIndex(node)).SetRange(
                int(round(lo * TP)), int(np.ceil(hi * TP)))
        for k in range(K):
            lo, hi = instance.time_windows[starts[k]]
            time_dim.CumulVar(routing.Start(k)).SetRange(
                int(round(lo * TP)), int(np.ceil(hi * TP)))

    # Precedence lấy -> giao, cùng xe.
    solver = routing.solver()
    for p, d in instance.pairs:
        pi, di = manager.NodeToIndex(p), manager.NodeToIndex(d)
        routing.AddPickupAndDelivery(pi, di)
        solver.Add(routing.VehicleVar(pi) == routing.VehicleVar(di))
        solver.Add(cap_dim.CumulVar(pi) <= cap_dim.CumulVar(di))
        if time_dim is not None:
            solver.Add(time_dim.CumulVar(pi) <= time_dim.CumulVar(di))

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = getattr(
        routing_enums_pb2.FirstSolutionStrategy, first_solution
    )
    params.local_search_metaheuristic = getattr(
        routing_enums_pb2.LocalSearchMetaheuristic, metaheuristic
    )
    params.time_limit.FromSeconds(time_limit)

    sol = routing.SolveWithParameters(params)
    if sol is None:
        return None

    routes, route_d = [], []
    for k in range(K):
        idx = routing.Start(k)
        start_node = manager.IndexToNode(idx)
        route = []
        while not routing.IsEnd(idx):
            route.append(manager.IndexToNode(idx))
            idx = sol.Value(routing.NextVar(idx))
        route.append(manager.IndexToNode(idx))
        # Tuyến mở: bỏ node quay về điểm xuất phát ở cuối.
        if instance.open_route and len(route) > 1 and route[-1] == start_node:
            route = route[:-1]
        # Quãng đường THẬT (ma trận gốc), không phải chi phí đã scale.
        d = sum(raw_dist[route[i]][route[i + 1]] for i in range(len(route) - 1))
        routes.append(route)
        route_d.append(float(d))

    # Xe được coi là "đã dùng" nếu có ghé ít nhất một node không phải điểm xuất phát.
    start_set = set(starts)
    used = sum(1 for r in routes if any(node not in start_set for node in r))
    return Solution(
        routes=routes,
        route_distances=route_d,
        total_distance=float(sum(route_d)),
        used_vehicles=used,
    )
