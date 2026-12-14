---
status: proposed
---

# Tính chi phí theo số khách được liên hệ, gộp tỉ lệ giữ chân vào thiệt hại bỏ sót

Ngưỡng quyết định được chọn bằng chi phí chính sách theo cách `action` của
`find_cost_optimal_threshold`: mọi khách được liên hệ tốn chi phí ưu đãi, mọi khách sắp rời không được
liên hệ tốn thiệt hại bỏ sót, và thiệt hại bỏ sót đặt bằng `r × CLV`. Cách `classification` bị loại vì nó
coi việc liên hệ một khách sắp rời là miễn phí và giữ được 100% khách đó. Không viết hàm chi phí mới có
`r`, vì chi phí kỳ vọng đầy đủ `n·c + FN·CLV + TP·(1−r)·CLV` chỉ khác `n·c + FN·(r·CLV)` một hằng số
`P·(1−r)·CLV` (P là số khách sắp rời), nên hai cách cho cùng ngưỡng tối ưu và cùng chênh lệch chi phí giữa
các chính sách.

## Consequences

- Chi phí tuyệt đối in ra thấp hơn chi phí kỳ vọng thật đúng hằng số trên; chỉ so sánh chênh lệch giữa
  các chính sách, không đọc chi phí tuyệt đối như số tiền thật.
- Đổi `r` hoặc CLV chỉ cần đổi `COST_FN` trong `src/config.py`; không phải sửa code của Nam Khánh.
