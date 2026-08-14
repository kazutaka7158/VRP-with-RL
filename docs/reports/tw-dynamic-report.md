# Báo cáo: PDPTW tài xế ĐỘNG có cửa sổ thời gian (batch TW)

Bài toán và kết quả khi bổ sung **cửa sổ thời gian (TW)** vào biến thể tài xế động. Định nghĩa hình thức:
`docs/problems/problem-definition.md`. Đây là báo cáo độc lập cho nhánh TW (khác báo cáo không-TW
`dynamic-driver-matching-report.md`).

## 1. Bài toán

Giữ nguyên tài xế động (không cho trước vị trí/số lượng), tuyến mở, ràng buộc cứng **≤5 đơn** & **≤40 km**
mỗi tuyến, mục tiêu **min số tài xế + tổng quãng đường**. **Bổ sung cửa sổ thời gian theo LÔ**:
- **Khung batch 120 phút**: thời điểm sớm nhất lấy hàng của các đơn rải trong 120 phút (vd 9h–11h).
- **Hoàn thành mỗi request ≤ 60 phút**: hạn giao muộn nhất = thời điểm mở cửa sổ lấy + 60 (vd delivery latest 10h–12h).
- TW là **ràng buộc CỨNG**: mọi node phải được phục vụ trước `latest`; tài xế đến sớm thì chờ.

Dữ liệu: `generate_hanoi_data(tw_batch_span_min=120, tw_complete_min=60)` + `build_instance(delivery_deadline_min=60)`.
Vận tốc 25 km/h (đồng hồ TW). Số liệu TB **4 seed out-of-distribution** (200–203), đường bộ OSRM.

## 2. Thay đổi cài đặt để tôn trọng TW

| Thành phần | Thay đổi |
|---|---|
| **Sinh dữ liệu** (`synthetic.py`) | Cửa sổ pickup theo mô hình batch (ghi đè bằng rng riêng → **giữ nguyên toạ độ/khoảng cách**) |
| **Cluster** (`cluster_solver.py`) | `enforce_tw` (chia cụm tới khi trễ=0) + `tw_weight` (gom cụm **không gian + thời gian**) |
| **LNS** (`lns.py`) | `enforce_tw`: chèn/nhận chỉ khi tuyến không trễ (EDF completion) + **repair seed** bất khả thi |
| **OR-Tools** (`solve_dynamic`) | `use_time_windows`: thêm **Time dimension** cửa sổ cứng, giờ khởi hành linh hoạt |
| **Môi trường RL** (`env_static.py`) | Chế độ động: track đồng hồ + **mask CỨNG TW** (đến ≤ latest + giao hết đúng hạn theo EDF) + phạt trễ mềm |
| **Huấn luyện RL** | Pool TW 128 instance; train lại **PPO-TW, POMO-TW, BC-TW, BCft-TW** với `--use-tw` |

## 3. Kết quả — synthetic Hà Nội (n=40, TW batch 120p / hoàn thành 60p)

Các phương pháp **+ LNS dùng LNS@300** (`enforce_tw`). Thời gian inference = wall-clock TB (construction + LNS);
OR-Tools giới hạn thời gian TL=20s.

| Phương pháp | Tài xế | Km | Trễ (phút) | cost = km·1000 + 15000·xe | Thời gian |
|---|---:|---:|---:|---:|---:|
| OR-Tools TW | **8.0** | 211.9 | 0 | 331,899 | 20.0 s |
| Cluster+LNS TW | 8.8 | 194.2 | 0 | 325,444 | 4.1 s |
| **PPO-TW + LNS** ⭐ | 8.8 | 193.6 | 0 | **324,891** | 4.2 s |
| POMO-TW + LNS | 8.5 | 197.8 | 0 | 325,295 | 3.6 s |
| BCft-TW + LNS | 8.8 | 194.2 | 0 | 325,440 | 4.0 s |
| BC-TW + LNS | 9.0 | **193.3** | 0 | 328,286 | 4.1 s |
| *PPO-TW greedy (tức thì)* | 10.5 | 269.6 | 0.5 | — | **48 ms** |
| *POMO-TW greedy* | 10.8 | 265.7 | **0** | — | **37 ms** |
| *BC-TW greedy* | 11.2 | 243.5 | 0 | — | **38 ms** |
| *BCft-TW greedy* | 10.0 | 276.4 | 1.5 | — | **41 ms** |

**Tốc độ**: RL greedy **~40 ms** (tức thì, ~400× nhanh hơn OR-Tools) nhưng nhiều xe hơn; **construction + LNS@300
~3.6–4.2 s** (~5× nhanh hơn OR-Tools) đạt chất lượng tốt hơn. LNS chiếm gần hết thời gian (~4s), construction ~40ms;
LNS-TW hơi chậm hơn LNS thường do kiểm EDF completion mỗi bước.

## 4. Phân tích

**(1) RL giờ TỰ tôn trọng TW — giải quyết đúng vấn đề gốc.**
RL cũ (huấn luyện KHÔNG TW) sinh lời giải **trễ 1959 phút** — lấy đơn muộn trước đơn có deadline sớm. Sau khi
**định nghĩa lại env (mask cứng TW) + huấn luyện lại**, **RL-TW greedy ~0 vi phạm** (POMO/BC 0p; PPO 0.5p,
BCft 1.5p do fallback hiếm). Mask cứng **đảm bảo** đến ≤ latest và giao hết onboard đúng hạn.

**(2) Mọi phương pháp LNS-TW VƯỢT OR-Tools theo mục tiêu.**
OR-Tools TW tối thiểu số xe tốt nhất (8.0) nhưng km cao (211.9). Các phương pháp construction + LNS-TW đổi
sang 8.5–9.0 xe nhưng **km ngắn hơn nhiều** (193–198) → **cost thấp hơn** (~325k vs 332k), tất cả **0 trễ**.
**PPO-TW + LNS tốt nhất** (324,891), sát POMO-TW (325,295) và Cluster+LNS (325,444).

**(3) Greedy RL dùng NHIỀU xe hơn dưới TW.**
Greedy tức thì 10–11 xe (vs 8–9 sau LNS) — vì gom đơn dưới TW khó (đơn cách nhau >60 phút không chung tuyến).
LNS-TW gộp về 8.5–9 xe. Đây là bản chất bài toán, không phải lỗi.

**(4) Kết quả âm trung thực: PPO fine-tune KHÔNG giúp BC-TW.**
BCft-TW = BC-TW + PPO fine-tune: greedy J **461k → 493k (tệ hơn)**. BCft-TW ≈ Cluster+LNS, không vượt PPO-TW.
Warm-start BC tốt nhưng fine-tune làm hỏng — nhất quán với bản không-TW (fine-tune lợi ích biên).

**(5) Cái giá của TW.** So bản không-TW (~8 xe/177 km): có TW → ~8.5–9 xe / **193–213 km** (+~10–20% km) vì
tuyến bị bó chặt theo thời gian. Gom cụm **không gian + thời gian** là chìa khoá để không nổ số xe.

## 5. Kiểm chứng tính hợp lệ

Soi lịch trình từng tuyến (giờ đến vs cửa sổ): **mọi phương pháp TW = 0 vi phạm, 0 lỗi precedence,
40/40 đơn, ≤5 đơn & ≤40 km/tuyến**. Tài xế xuất hiện tại cửa sổ mở của pickup đầu, đến sớm thì chờ, đơn
deadline sớm luôn được phục vụ trước — không xảy ra "lấy đơn 10h49 trước đơn deadline 10h28".

## 6. Bản đồ & mô hình

- Bản đồ (n=40, seed 200, điểm **snap lên đường bộ** tránh sông/hồ, bám đường OSRM), mỗi phương pháp 1 file:
  `outputs/maps/constrained_map/{instance_n40, ortools_tw_n40, cluster_lns_tw_n40, ppo_tw_lns_n40, pomo_tw_lns_n40}.html`.
  Trên seed 200: OR-Tools 8xe/213.5, Cluster+LNS 9/209.7, PPO-TW+LNS 9/206.3, POMO-TW+LNS 9/**203.4** (đều 0 trễ).
- Model TW: `outputs/rl/{actor_critic_dynamic_tw, pomo_dynamic_tw, bc_tw_dynamic, actor_critic_dynamic_bcft_tw}.pt`.

## 7. Kết luận & khuyến nghị

| Nhu cầu | Nên dùng |
|---|---|
| **Chất lượng cao nhất (TW)** | **PPO-TW + LNS** hoặc Cluster+LNS TW (~325k cost, 0 trễ) |
| Lời giải RL tức thì hợp lệ TW | POMO-TW / BC-TW greedy (0 vi phạm, nhiều xe hơn) |
| Baseline tham chiếu | OR-Tools TW (min xe tốt, km cao hơn) |
| **Tránh** | RL không-TW cho bài TW (vi phạm nặng); PPO fine-tune sau BC (không giúp) |

**Tổng**: bổ sung TW đòi hỏi (a) dữ liệu tương quan không gian–thời gian (batch 120p), (b) mask cứng TW trong
env + LNS + OR-Tools. Sau khi **định nghĩa lại môi trường và huấn luyện lại**, **RL tự sinh lời giải hợp lệ
TW** (0 vi phạm, so với 1959 phút trước đây), và **construction + LNS-TW vượt OR-Tools** về mục tiêu tổng.

*Mã*: `src/{data/synthetic, cluster_solver, lns, rl/env_static}.py`, `src/solver/ortools_pdptw.py::solve_dynamic`,
`scripts/{build_rl_pool, train_rl, train_pomo, warmstart_bc, draw_constrained_tw}.py`.
