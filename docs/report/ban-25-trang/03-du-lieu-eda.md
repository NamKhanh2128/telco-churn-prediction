# Chương 3. Dữ liệu và phân tích khám phá

## 3.1. Ba bộ dữ liệu

**Bảng 3.1.** Tổng quan ba bộ dữ liệu (toàn bộ file gốc).

| Bộ dữ liệu | Nguồn | Kích thước | Tỉ lệ churn | Thiếu, trùng | Vai trò |
|---|---|---|---|---|---|
| IBM Telco | Dữ liệu mẫu của IBM [@ibmtelco] | 7.043 × 21 | 26,5% (1.869) | 11 ô trống `TotalCharges` | Bộ chính |
| Orange Telecom | Bản của mlcourse.ai [@orangetelecom] | 3.333 × 20 | 14,5% (483) | Không | Đối chiếu |
| Iranian Churn | UCI 563, CC BY 4.0 [@uci563iranian] | 3.150 × 14 | 15,7% (495) | 300 dòng trùng hoàn toàn | Đối chiếu |

Ba file được tải và kiểm tra mã băm SHA-256 bằng `src/download_data.py` để bảo đảm tái lập. Iranian có các cột
ứng với năm yếu tố mà đề tài nêu. Khi đối chiếu nguồn, nhóm phát hiện file Orange trùng khớp từng dòng với 3.333
dòng đầu của bộ `mlc_churn` trong gói R `modeldata`, vốn được ghi là dữ liệu nhân tạo [@kuhn2026modeldata], còn
IBM là dữ liệu mẫu về một công ty hư cấu. Vì vậy hai bộ này dùng để so sánh phương pháp, không để rút ra kết luận
kinh doanh về một nhà mạng thật.

## 3.2. Tín hiệu rời mạng

![Hình 3.1. Tỉ lệ rời mạng của IBM Telco theo `Contract`, `InternetService`, `PaymentMethod` và `TechSupport` (toàn bộ 7.043 khách; n là số khách của nhóm).](../../../figures/eda/ibm_categorical_churn.png){width=72%}

- **IBM Telco** (Hình 3.1): tỉ lệ rời mạng là 42,7% ở hợp đồng theo tháng so với 2,8% ở hợp đồng hai năm;
  45,3% ở khách trả bằng Electronic check; 41,9% với cáp quang so với 19,0% với DSL; 41,6% ở khách không dùng
  hỗ trợ kỹ thuật. Khách mới (dùng 0–12 tháng) rời mạng 47,4%, so với 9,5% ở khách đã dùng 49–72 tháng.
- **Orange:** tín hiệu nằm ở ngưỡng và tương tác. Tỉ lệ rời mạng là 10,3–13,2% khi khách gọi tổng đài 0–3 lần
  nhưng lên 51,7% từ lần thứ tư trở đi; khách có gói quốc tế rời mạng 42,4% so với 11,5%. Tương quan Pearson
  lớn nhất giữa một cột số và nhãn chỉ là 0,209, gợi ý mô hình tuyến tính sẽ khó nắm bắt tín hiệu (mục 5.4).
- **Iranian:** khách từng khiếu nại rời mạng 83,0% và khách không hoạt động (`Status` = 2) rời mạng 47,3%, so
  với 10,1% và 5,3% ở nhóm còn lại; `Complains` (tương quan với nhãn 0,532) và `Status` (0,499) là hai cột tách
  lớp mạnh nhất. Không khách nào ở bậc cước từ 5 trở lên rời mạng.

## 3.3. Kiểm toán dữ liệu và quyết định xử lý

- **Biến dư thừa.** Trên IBM, `TotalCharges` gần như bằng `tenure` × `MonthlyCharges` (R² = 0,999) và 11 ô trống
  của nó đều ở khách có `tenure` = 0, nên giao thức chính bỏ cột này; ablation A1 đo lại ảnh hưởng (mục 5.2). Trên
  Orange, mỗi cột `Total * charge` tỉ lệ thuận với cột `Total * minutes` cùng khung giờ (r = 1,000 khi làm tròn);
  trên Iranian, các cặp `Age`–`Age Group` (r = 0,961), `Seconds of Use`–`Frequency of use` (0,946) và
  `Customer Value`–`Frequency of SMS` (0,925) tương quan rất mạnh. Các cặp này được giữ lại nhưng cần tính đến
  khi đọc độ quan trọng đặc trưng.
- **Dòng trùng ở Iranian.** Ngoài 300 dòng trùng hoàn toàn, 476 dòng thuộc 162 nhóm có vector đặc trưng giống hệt
  nhau, trong đó 14 nhóm (64 dòng) cùng đặc trưng nhưng khác nhãn. File không có mã khách nên không phân biệt
  được bản ghi lặp với hai khách có hồ sơ giống nhau. Nhóm không xóa dòng nào mà chia theo nhóm (mục 4.1), để
  không vector đặc trưng nào nằm ở cả train và test.
- **Rủi ro rò rỉ theo thời gian.** Theo UCI, đặc trưng của Iranian là số liệu gộp 9 tháng đầu và nhãn là trạng
  thái cuối tháng 12 [@uci563iranian], nhưng file không có mốc thời gian cho từng dòng. Nếu `Complains`, `Status`
  hay `Customer Value` được ghi nhận sau khi khách đã quyết định rời, mô hình đang dùng thông tin của tương lai.
  Pipeline không chặn được rủi ro này; nhóm nêu nó trong phần hạn chế (mục 7.2).
