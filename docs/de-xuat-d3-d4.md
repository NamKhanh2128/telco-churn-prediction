# Đề xuất D3 (chi phí) và D4 (chính sách cho demo)

> Người đề xuất: Nguyễn Nhật Linh · 01/12/2026 · Thuật ngữ theo [`GLOSSARY.md`](../GLOSSARY.md).
> Mục "Dán vào trang tóm tắt" ở cuối dùng cho mục 4 của `docs/brief_giang_vien.md`.

## Vấn đề của chi phí hiện tại

`src/config.py` đang dùng FP = $50, FN = $500 theo cách tính `classification`. Hai giá trị này là giả
định chưa có căn cứ. Với chúng, ngưỡng chọn trên validation của bộ IBM là 0.054. Ở ngưỡng này, mô hình
liên hệ khoảng 74% khách của tập test (snapshot §1, §2). Trên demo, khách hợp đồng 2 năm có xác suất 8.5%
vẫn bị gắn nhãn "Churn".

Cách tính `classification` còn một lỗi về mô hình. Nó coi việc liên hệ một khách sắp rời là miễn phí và
giữ được 100% khách đó.

## D3 — cách tính chi phí

Nhóm dùng cách tính `action`, đã có sẵn trong `find_cost_optimal_threshold`:

- Mỗi khách được liên hệ tốn **chi phí ưu đãi** `c`.
- Mỗi khách sắp rời mà không được liên hệ tốn **thiệt hại bỏ sót** `m = r × CLV`.
- `r` là **tỉ lệ giữ chân**. CLV là **giá trị còn lại của khách**, bằng cước tháng trung bình của khách
  rời mạng nhân số tháng kỳ vọng còn lại.

Công thức này cho cùng ngưỡng tối ưu với chi phí kỳ vọng đầy đủ có tính `r`, nên không cần viết code
mới. Chứng minh ở [ADR 0001](adr/0001-chi-phi-hanh-dong-gop-ti-le-giu-chan.md). Ngưỡng tối ưu chỉ phụ
thuộc tỉ lệ `m / c`. Vì vậy ba kịch bản dưới đây dùng được cho cả IBM và Iranian, dù Iranian không có cước
tính bằng tiền.

| Kịch bản | Chi phí ưu đãi `c` | `r` | Số tháng còn lại | Thiệt hại bỏ sót `m` | Tỉ lệ `m / c` |
|---|---|---|---|---|---|
| Thận trọng | $50 | 0.2 | 12 | $178 | 3.6 |
| **Trung bình (mặc định)** | **$30** | **0.3** | **12** | **$266** | **8.9** |
| Lạc quan | $20 | 0.5 | 24 | $888 | 44 |

- CLV dùng cước tháng trung bình $74 của khách rời mạng trong bộ IBM. Đây là số công khai của bộ dữ liệu.
  Script `src/policy_analysis.py` sẽ tính lại con số này trên tập train và cập nhật bảng.
- `c` và `r` là giả định để phân tích độ nhạy, không phải số liệu của một nhà mạng thật. Báo cáo ghi rõ
  điều này. Phân tích độ nhạy theo tỉ lệ `m / c` ∈ {2, 3, 5, 10, 20} cho thấy kết luận thay đổi thế nào
  khi giả định sai.
- Khi chốt kịch bản, `src/config.py` đổi thành `COST_ACTION = c`, `COST_FP = c`, `COST_FN = m`.

**Khoản tiết kiệm** tính so với việc không liên hệ ai, không tính so với ngưỡng 0.5. Ngưỡng 0.5 không có
ý nghĩa kinh doanh. Bảng §2 của snapshot vẫn giữ cách tính so với ngưỡng 0.5.

## D4 — chính sách cho demo

Nhóm đề xuất **chính sách top-k** theo **ngân sách liên hệ** `k`:

| Mức rủi ro | Khách thuộc mức | Demo hiển thị |
|---|---|---|
| Cao | k% khách có xác suất rời cao nhất | "Nên liên hệ" |
| Trung bình | k% kế tiếp | "Theo dõi" |
| Thấp | phần còn lại | "Không cần liên hệ" |

- Hai mốc cắt là quantile của xác suất trên tập validation, nên API chỉ cần so xác suất của một khách với
  hai số.
- `k` = 20% là ngân sách nhà mạng đặt, không chọn theo chi phí. Ở cả ba kịch bản, ngưỡng tối ưu chi phí
  liên hệ nhiều hơn 30% khách (ở ngưỡng 0.054 hiện tại là khoảng 74%), nên chọn `k` trong
  {5, 10, 20, 30}% theo chi phí thấp nhất luôn ra 30%. Ngân sách mới là giới hạn thực tế. Mục 5.3 vẫn báo
  chi phí chính sách của từng `k` và tỉ lệ liên hệ tối ưu theo chi phí để thấy khoảng cách này.
- Nhãn và mức rủi ro dùng chung một quy tắc. Demo không còn trường hợp khách "rủi ro Thấp" mà vẫn bị gắn
  "Churn", như cách hiện tại dùng ngưỡng 0.7 cho mức rủi ro và ngưỡng chi phí cho nhãn.
- Ngưỡng tối ưu chi phí vẫn được báo cáo trong mục 5.3 để so sánh, nhưng không dùng cho demo. Lý do là nó
  thay đổi mạnh theo giả định chi phí.

Bàn giao cho Hải Anh: `python -m src.policy_analysis` ghi `results/policy/api_policy.json` gồm `k`, hai
mốc cắt, kịch bản chi phí và commit đã dùng. Số tạm có trước 04/12. Số cuối có sau tag `v1.0-results`.

## Dán vào trang tóm tắt (mục 4)

> Nhóm tính chi phí theo số khách được liên hệ. Mỗi lần liên hệ tốn chi phí ưu đãi `c`. Mỗi khách sắp rời
> bị bỏ sót tốn `r × CLV`, với `r` là tỉ lệ giữ chân và CLV là cước tháng nhân số tháng còn lại. Ba kịch bản
> có tỉ lệ thiệt hại/ưu đãi là 3.6, 8.9 và 44; mặc định là 8.9 (`c` = $30, `r` = 0.3, 12 tháng). Các con số
> là giả định để phân tích độ nhạy. Xin thầy/cô cho ý kiến: kịch bản mặc định có hợp lý không, và nhóm nên
> dùng chính sách top-k (liên hệ k% khách rủi ro nhất) thay cho ngưỡng tối ưu chi phí trong demo không?
