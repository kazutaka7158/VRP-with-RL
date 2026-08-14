# Giải thích các phương pháp giải (PDPTW tài xế động)

Bài toán: gom các đơn (mỗi đơn gồm một điểm lấy và một điểm giao) thành các tuyến, mỗi tuyến do một tài xế
đảm nhận. Tài xế không cho trước vị trí lẫn số lượng — họ "xuất hiện" gần điểm lấy đầu tiên của tuyến. Mỗi
tuyến chịu hai ràng buộc cứng: **tối đa 5 đơn** và **tổng quãng đường tối đa 40 km**. Mục tiêu là **tối thiểu
đồng thời số tài xế và tổng quãng đường**. Dưới đây giải thích cơ chế của từng phương pháp đã cài đặt.

---

## 1. OR-Tools động (phương pháp tham chiếu)

OR-Tools là bộ giải tối ưu tổ hợp của Google, vốn thiết kế cho bài toán định tuyến có **một kho trung tâm cố
định**. Bài toán của ta lại không có kho. Để dùng được OR-Tools, ta áp dụng một mẹo mô hình hoá: thêm một
**"kho ảo"** — một điểm tưởng tượng được nối tới mọi điểm lấy với **chi phí bằng 0**. Nhờ vậy, mỗi xe có thể
bắt đầu tuyến của mình tại bất kỳ điểm lấy nào mà không tốn quãng đường, tái hiện đúng ý tưởng "tài xế xuất
hiện tại đơn đầu".

Trên nền đó, ta cài ba điều kiện: giới hạn mỗi tuyến không quá 5 đơn; giới hạn tổng quãng đường mỗi tuyến
không quá 40 km; và gán cho **mỗi xe được sử dụng một khoản phí cố định lớn**. Khoản phí này khiến bộ giải
"ngại" mở thêm xe, nên nó sẽ ưu tiên nhồi nhiều đơn vào ít tuyến — tức tự động tối thiểu số tài xế. Bộ giải
sau đó chạy một thuật toán tìm kiếm cục bộ có hướng dẫn trong một khoảng thời gian cho trước, liên tục cải
thiện lời giải cho tới khi hết giờ. Kết quả của nó được dùng làm **mốc so sánh** cho các phương pháp khác.

---

## 2. Gom cụm trước (Cluster-first)

Đây là phương pháp dựng lời giải nhanh theo hai bước: **chia nhóm trước, vạch tuyến sau**.

**Bước chia nhóm** dựa trên thuật toán phân cụm quen thuộc *k-means*, nhưng có thêm giới hạn sức chứa. Trước
hết, mỗi đơn được đại diện bởi **điểm giữa** của cặp lấy–giao của nó (để hai điểm của cùng một đơn luôn được
xét cùng nhau). Ta ước lượng cần bao nhiêu nhóm bằng cách chia tổng số đơn cho 5 (sức chứa mỗi tuyến), rồi
gán từng đơn vào nhóm gần nhất theo kiểu tham lam, nhưng **không cho nhóm nào vượt quá 5 đơn**. Nếu sau khi
vạch tuyến mà một nhóm có tổng quãng đường vượt 40 km, ta tăng số nhóm lên và chia lại — lặp tới khi mọi
tuyến đều hợp lệ.

**Bước vạch tuyến** áp dụng cho từng nhóm quy tắc **"láng giềng gần nhất"**: xuất phát từ một điểm, luôn đi
tới điểm hợp lệ gần nhất chưa thăm (điểm giao chỉ được tới sau điểm lấy tương ứng). Ta thử lần lượt mọi điểm
lấy làm điểm khởi đầu và giữ lại thứ tự cho tuyến ngắn nhất. Lời giải thu được thường được dùng làm **điểm
khởi đầu** cho bước cải thiện phía sau.

---

## 3. Học tăng cường (Reinforcement Learning)

Ý tưởng chung của nhóm này là **huấn luyện một "bộ não" (mạng nơ-ron) tự học cách dựng tuyến**, thay vì lập
trình quy tắc thủ công. Quá trình dựng một lời giải được xem như một chuỗi quyết định: ở mỗi bước, bộ não
nhìn vào tình trạng hiện tại (những đơn đã phục vụ, tuyến đang mở, quãng đường và số đơn đã dùng của tuyến
đó) rồi chọn một hành động: **lấy thêm một đơn mới**, **giao một đơn đang mang trên xe**, hoặc **đóng tuyến
hiện tại** để một tài xế mới bắt đầu tuyến kế tiếp. Cứ thế tới khi mọi đơn được phục vụ.

**Kiến trúc chung.** Bộ não gồm ba phần. Phần thứ nhất — *bộ mã hoá* — đọc toàn bộ bản đồ các điểm và biến
mỗi điểm thành một vector đặc trưng, đồng thời "hiểu" quan hệ giữa các điểm với nhau (dựa trên kiến trúc
Transformer, vốn giỏi nắm bắt tương quan toàn cục). Phần thứ hai — *bộ chọn hành động* — căn cứ các đặc
trưng đó để tính xác suất cho mỗi hành động khả dĩ và chọn ra bước kế tiếp. Phần thứ ba — *bộ định giá* —
ước lượng "một tình trạng đang tốt hay xấu" để hỗ trợ việc học. Một cơ chế **lọc hành động hợp lệ** luôn
chặn trước những lựa chọn sẽ dẫn tới ngõ cụt: nó chỉ cho phép lấy thêm đơn nếu vẫn còn cách giao hết số đơn
đang mang trong giới hạn 5 đơn và 40 km. Phần thưởng trong quá trình học là **âm của quãng đường** đi thêm ở
mỗi bước, cộng thêm một khoản **phạt cho mỗi tài xế** khi kết thúc — nhờ vậy bộ não học cách vừa đi ngắn vừa
dùng ít xe.

Các biến thể dưới đây khác nhau ở **cách huấn luyện** bộ não đó.

**PPO (học từ đầu).** Bộ não khởi đầu hoàn toàn ngẫu nhiên, tự chơi rất nhiều lượt dựng tuyến, rồi được
điều chỉnh dần theo hướng làm những chuỗi quyết định tốt (đi ngắn, ít xe) trở nên có xác suất cao hơn. PPO
là một thuật toán cập nhật ổn định: mỗi lần chỉ điều chỉnh bộ não trong một biên độ vừa phải, tránh thay
đổi quá mạnh làm mất những gì đã học.

**Bắt chước chuyên gia (Behavior Cloning).** Thay vì mò từ đầu, ta lấy sẵn những lời giải chất lượng cao do
một "chuyên gia" tạo ra (chẳng hạn OR-Tools, hoặc phương pháp cải thiện ở mục sau), rồi **cho bộ não xem lại
từng bước** của các lời giải đó và **học thuộc** hành động chuyên gia đã chọn trong mỗi tình huống. Đây là
kiểu học có giám sát thuần tuý — bộ não học cách sao chép chuyên gia để về sau tự dựng tuyến ngay lập tức.

**Bắt chước rồi tự hoàn thiện.** Phương pháp này ghép hai bước: trước tiên cho bộ não bắt chước chuyên gia
như trên (để có một khởi đầu tốt), sau đó chuyển sang chế độ tự chơi và tự cải thiện như PPO. Nhờ khởi đầu
đã khá, quá trình tự hoàn thiện đi nhanh hơn và có thể **vượt qua giới hạn chất lượng của chính chuyên gia**,
điều mà bắt chước đơn thuần không làm được.

**POMO (đa khởi đầu).** Với cùng một bài toán, ta cho bộ não dựng **nhiều lời giải song song**, mỗi lời giải
bị buộc phải **bắt đầu từ một điểm lấy khác nhau**. Vì cùng một bộ não nhìn bài toán từ nhiều góc xuất phát,
ta lấy ngay **mức trung bình của nhóm làm chuẩn so sánh**: lời giải nào tốt hơn trung bình thì được củng cố,
kém hơn thì bị giảm. Cách này tận dụng tính đối xứng của bài toán để học nhanh và ổn định mà không cần một
bộ định giá riêng.

---

## 4. Cải thiện lời giải sẵn có

Nhóm này không dựng tuyến từ đầu mà **nhận một lời giải khả thi bất kỳ và làm nó tốt hơn**.

**Cải thiện cục bộ (Local Search).** Cơ chế đơn giản: lần lượt thử **nhấc một đơn** (cả điểm lấy lẫn điểm
giao của nó) ra khỏi vị trí hiện tại và **đặt sang chỗ khác hoặc tuyến khác**; nếu tổng quãng đường giảm mà
vẫn tôn trọng giới hạn 5 đơn và 40 km thì giữ thay đổi. Lặp đi lặp lại cho tới khi không còn cải thiện nào.
Cách này chỉ dịch chuyển từng đơn lẻ nên rất nhanh, phù hợp việc "gọt" lại một lời giải đã tương đối tốt.

**Tìm kiếm lân cận lớn (LNS).** Đây là phương pháp cải thiện mạnh nhất, dựa trên vòng lặp **"phá rồi dựng
lại"**. Mỗi vòng gồm ba bước:

1. *Phá.* Gỡ ngẫu nhiên khoảng một phần năm số đơn ra khỏi lời giải hiện tại (gỡ trọn cặp lấy–giao). Việc
   tạo một "khoảng trống" đủ lớn cho phép tổ chức lại nhiều tuyến cùng lúc — đây là điểm khác biệt so với
   cải thiện cục bộ vốn chỉ động tới từng đơn.
2. *Dựng lại.* Chèn lần lượt từng đơn vừa gỡ trở lại vào **vị trí rẻ nhất có thể** — xét mọi tuyến hiện có
   và cả phương án mở một tuyến mới, ở mọi vị trí chèn hợp lệ (điểm lấy phải đứng trước điểm giao), loại bỏ
   những chỗ làm tuyến vượt 5 đơn hoặc 40 km. Vì mở tuyến mới đồng nghĩa thêm một tài xế nên nó chỉ được
   chọn khi thật sự cần, giúp gom đơn về ít xe.
3. *Chấp nhận.* Nếu lời giải mới tốt hơn, ta nhận ngay. Nếu xấu hơn, ta **vẫn nhận với một xác suất nhỏ** —
   xác suất này cao ở đầu quá trình và **giảm dần về sau** (phỏng theo quá trình "tôi luyện kim loại" nguội
   dần). Việc thỉnh thoảng chấp nhận bước lùi giúp thoát khỏi những lời giải "tốt cục bộ nhưng chưa tối ưu".
   Suốt quá trình, lời giải tốt nhất từng gặp luôn được lưu lại.

Nhờ phá và dựng lại lặp đi lặp lại, LNS vừa rút ngắn tổng quãng đường vừa gom số xe về mức thấp — điều mà
cải thiện cục bộ không làm được. Số vòng lặp càng nhiều thì chất lượng càng cao nhưng càng tốn thời gian.

---

## 5. Chưng cất tri thức (Distillation)

Các phương pháp cải thiện như LNS cho chất lượng cao nhưng cần **tìm kiếm lặp nhiều vòng**, nên chậm. Ý tưởng
chưng cất là **truyền lại "kinh nghiệm" của phương pháp chậm cho một bộ não nhanh**: ta lấy nhiều lời giải
chất lượng cao do LNS tạo ra làm chuyên gia, rồi huấn luyện một bộ não học tăng cường bắt chước chúng (như ở
mục bắt chước chuyên gia). Sau khi học xong, bộ não này có thể **dựng ngay một lời giải khởi đầu tốt trong
tích tắc**, không cần tìm kiếm.

Trên thực tế, một lời giải dựng "một-lần" như vậy khó đạt ngay chất lượng của cả một quá trình tìm kiếm.
Bởi vậy cách dùng hiệu quả là **kết hợp hai tầng**: để bộ não đã chưng cất dựng nhanh một lời giải khởi đầu,
rồi chạy thêm LNS với **số vòng lặp ít** để tinh chỉnh. Vì điểm khởi đầu đã tốt, LNS chỉ cần vài chục vòng
là hội tụ về chất lượng tương đương chạy đầy đủ, nhưng nhanh hơn nhiều lần.

---

## Ghi chú: các phương pháp đã thử nhưng KHÔNG cải thiện hiệu năng (đã loại)

Để trung thực, hai phương pháp dưới đây đã được cài đặt và thử nghiệm nhưng **không mang lại cải thiện** nên
không đưa vào quy trình chính:

- **Học theo giá trị (DQN).** Cách học ước lượng giá trị hành động này **kém ổn định** trên bài toán định
  tuyến (thường đánh giá quá cao một số hành động), dẫn tới **phân mảnh tuyến nặng** (dùng nhiều tài xế hơn
  hẳn các cách khác). Đúng với ghi nhận chung: bài toán định tuyến hợp với hướng học trực tiếp chính sách hơn.
- **Tìm kiếm lân cận lớn có thích nghi (ALNS).** Việc thêm cách phá "dỡ trọn tuyến nhỏ nhất" tuy giúp **giảm
  số tài xế nhanh hơn**, nhưng lại **làm xấu mục tiêu chung**: để bỏ được một xe, nó chấp nhận kéo dài tổng
  quãng đường nhiều hơn phần tiết kiệm được — nên tổng chi phí cao hơn bản LNS thường. Nói cách khác, **ít xe
  hơn không đồng nghĩa tốt hơn** theo mục tiêu, và LNS cơ bản đã cân bằng đúng.
