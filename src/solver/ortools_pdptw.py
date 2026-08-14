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
    solution_limit: int = None,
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
    starts = [int(s) for s in instance.starts]  # ép int Python (OR-Tools từ chối np.int64)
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
        pi, di = manager.NodeToIndex(int(p)), manager.NodeToIndex(int(d))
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
    # solution_limit=1 -> dừng ngay sau lời giải khởi tạo (PCI thuần, không local search).
    if solution_limit is not None:
        params.solution_limit = solution_limit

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


def solve_dynamic(instance, time_limit: int = 15, max_distance_m: float = 40000.0,
                  capacity: int = 5, fixed_vehicle_cost: int = 100000,
                  first_solution: str = "PARALLEL_CHEAPEST_INSERTION",
                  metaheuristic: str = "GUIDED_LOCAL_SEARCH",
                  use_time_windows: bool = False, speed_kmh: float = 25.0):
    """Baseline OR-Tools cho chế độ TÀI XẾ ĐỘNG (depot ẢO, không có vị trí tài xế cố định).

    Mẹo mô hình hoá: thêm depot ảo (index 0) với cạnh chi phí 0 tới/ từ mọi node đơn -> xe "xuất hiện"
    miễn phí tại pickup đầu và không phải quay về (tuyến mở). Ràng buộc:
    - ``Orders`` dimension (mỗi pickup +1, cap ``capacity``) -> ≤5 đơn/tuyến (TỔNG số đơn).
    - ``Distance`` dimension (cận trên ``max_distance_m``) -> ≤40km/tuyến, đồng thời ép precedence.
    - ``fixed_vehicle_cost`` lớn -> TỐI THIỂU số xe (gom đơn).
    Trả về ``Solution`` với routes = node đơn (đã bỏ depot), kèm ``driver_starts`` = toạ độ pickup đầu.
    """
    raw = np.asarray(instance.distance_matrix, dtype=float)
    n = instance.num_nodes
    pickups = {p for p, _ in instance.pairs}
    K = len(instance.pairs)                       # đủ xe (fixed cost sẽ ép dùng ít)

    # Ma trận mở rộng: node 0 = depot ảo; node đơn i -> i+1. Cạnh depot = 0.
    aug = np.zeros((n + 1, n + 1), dtype=np.int64)
    aug[1:, 1:] = np.rint(raw).astype(np.int64)

    manager = pywrapcp.RoutingIndexManager(n + 1, K, 0)   # single depot ảo, mọi xe start/end tại 0
    routing = pywrapcp.RoutingModel(manager)

    def dist_cb(i, j):
        a, b = manager.IndexToNode(i), manager.IndexToNode(j)
        if a == 0 or b == 0:
            return 0                              # cạnh vào/ra depot ảo = 0 (start/return miễn phí)
        return int(aug[a][b])

    transit = routing.RegisterTransitCallback(dist_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit)
    routing.SetFixedCostOfAllVehicles(int(fixed_vehicle_cost))

    # ≤ capacity đơn/tuyến (đếm pickup, không giảm).
    def order_cb(i):
        node = manager.IndexToNode(i)
        return 1 if (node - 1) in pickups else 0
    order_idx = routing.RegisterUnaryTransitCallback(order_cb)
    routing.AddDimensionWithVehicleCapacity(order_idx, 0, [capacity] * K, True, "Orders")

    # ≤ max_distance mỗi tuyến (và dùng cumul để ép precedence lấy->giao).
    routing.AddDimension(transit, 0, int(max_distance_m), True, "Distance")
    dist_dim = routing.GetDimensionOrDie("Distance")

    solver = routing.solver()
    for p, d in instance.pairs:
        pi, di = manager.NodeToIndex(int(p) + 1), manager.NodeToIndex(int(d) + 1)
        routing.AddPickupAndDelivery(pi, di)
        solver.Add(routing.VehicleVar(pi) == routing.VehicleVar(di))
        solver.Add(dist_dim.CumulVar(pi) <= dist_dim.CumulVar(di))

    # ≤ cửa sổ thời gian CỨNG: thời gian di chuyển = quãng đường·(phút/mét) + service; đơn vị = phần-trăm phút.
    if use_time_windows:
        mpm = 60.0 / (speed_kmh * 1000.0)
        svc = (np.asarray(instance.service_times, dtype=float)
               if instance.service_times is not None else np.zeros(n))
        tw = np.asarray(instance.time_windows, dtype=float)
        TS = 100                                  # centi-phút cho độ chính xác nguyên

        def time_cb(i, j):
            a, b = manager.IndexToNode(i), manager.IndexToNode(j)
            if a == 0 or b == 0:
                return 0                          # depot ảo: không tốn thời gian (tài xế xuất hiện tại pickup)
            return int(round((aug[a][b] * mpm + svc[a - 1]) * TS))

        time_idx = routing.RegisterTransitCallback(time_cb)
        horizon = int((float(tw[:, 1].max()) + 1) * TS)
        routing.AddDimension(time_idx, horizon, horizon, False, "Time")   # slack lớn (cho chờ), start linh hoạt
        time_dim = routing.GetDimensionOrDie("Time")
        for node in range(1, n + 1):              # đặt cửa sổ [a_i, b_i] cho từng node đơn
            a, b = tw[node - 1]
            time_dim.CumulVar(manager.NodeToIndex(node)).SetRange(int(a * TS), int(b * TS))
        for k in range(K):                        # tối thiểu hoá giờ khởi hành mỗi xe
            routing.AddVariableMinimizedByFinalizer(time_dim.CumulVar(routing.Start(k)))

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = getattr(routing_enums_pb2.FirstSolutionStrategy, first_solution)
    params.local_search_metaheuristic = getattr(
        routing_enums_pb2.LocalSearchMetaheuristic, metaheuristic)
    params.time_limit.FromSeconds(time_limit)

    sol = routing.SolveWithParameters(params)
    if sol is None:
        return None

    routes, route_d, driver_starts = [], [], []
    for k in range(K):
        idx = routing.Start(k)
        route = []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            if node != 0:
                route.append(node - 1)            # bỏ depot ảo, đổi về chỉ số node đơn gốc
            idx = sol.Value(routing.NextVar(idx))
        if not route:
            continue
        d = sum(raw[route[i]][route[i + 1]] for i in range(len(route) - 1))
        routes.append(route)
        route_d.append(float(d))
        driver_starts.append(instance.coords[route[0]])   # tài xế xuất hiện tại pickup đầu

    out = Solution(routes=routes, route_distances=route_d,
                   total_distance=float(sum(route_d)), used_vehicles=len(routes))
    out.driver_starts = driver_starts
    return out
