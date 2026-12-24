# Review G1-02: Hồi quy logistic và gradient checking

**Kết quả cuối: ĐẠT** (lần nộp 2, 24/12/2026)

| Tiêu chí | Kết quả |
| --- | --- |
| Relative error của gradient check dưới 1e-7 | Đạt: 1,3e-9 (ε = 1e-7), khoảng 1e-11 (ε = 1e-5) |
| Accuracy test ít nhất 95% | Đạt: 95,6% (109/114) |
| Ổn định số khi lấy log của xác suất gần 0 hoặc 1 | Đạt: `np.clip` trong cost và trong sigmoid, không còn `inf` hay overflow |
| Có `fit`, `predict_proba`, `predict` | Đạt |

Bài này Nam chọn để grad_check gắn với model của bài (không bắt buộc viết hàm `grad_check(f, theta)` dùng chung); sẽ xem lại ở G1-03.

## Diễn biến qua các lần nộp

| Lần | Relative error (dW / db) | Accuracy test | Vấn đề chính |
| --- | --- | --- | --- |
| 1 | 0,89 / 0,996 | 95,6% | `db` bị chia m hai lần (0,996 đúng bằng (m−1)/(m+1)), nên bias gần như không học. Phần L2 dùng `norm(w)` (số vô hướng) thay vì `w`. grad_check không reset `W_plus`/`W_minus` nên nhiễu cộng dồn, và còn ghi đè W, b đã train (accuracy tụt còn 75,4% sau khi chạy). Chưa xử lý log(0), chưa có `predict_proba`. |
| 2 | 1,3e-9 (gộp chung) | 95,6% | Đã sửa `dZ = (A − Y)/m`, `dW = Xᵀ·dZ + λW/m`, `db = sum(dZ)`; theta được copy mỗi vòng; grad_check không còn đụng model đã train; có clip. Đạt. |

## Kiểm tra thêm khi chấm lần 2

| Trường hợp | Relative error |
| --- | --- |
| Khởi tạo ngẫu nhiên, ε = 1e-5 | 9,7e-12 |
| Tại tham số đã train | 2,3e-11 |
| λ = 0 | 1,1e-11 |
| λ = 50 | 1,4e-11 |
| Trọng số lớn (`randn * 5`), sigmoid bão hoà | 0,45 |

Dòng cuối không phải lỗi gradient: khi p bị clip về 1e-9 thì hàm cost đã bị "cắt phẳng", nên gradient số của cost đã clip khác gradient giải tích `(A − Y)/m`. Ở điểm làm việc bình thường thì không ảnh hưởng.

| Số vòng | Learning rate | Accuracy test |
| --- | --- | --- |
| 2.000 | 0,001 (bài nộp) | 95,6% |
| 2.000 | 0,01 | 98,2% |
| 2.000 | 0,1 | 98,2% |

Với lr = 0,001, đường loss vẫn đang đi xuống ở vòng 2.000 (cost 0,188), tức là mô hình chưa hội tụ.

## Bài học rút ra

1. **Gradient của BCE + sigmoid gọn nhất là `dZ = (A − Y)/m`.** Đi qua `dA` rồi nhân đạo hàm sigmoid vừa dài, vừa chia cho a và 1 − a nên dễ chia cho 0.
2. **Chỉ chia m một lần.** Đã chia trong `dZ` thì `dW`, `db` không chia nữa.
3. **Đạo hàm của λ/(2m)·‖w‖² là λ·w/m**, một vector cùng shape với w, không phải một số.
4. **Gradient check phải copy lại theta ở mỗi vòng** và không được thay đổi tham số của model.
5. **ε khoảng 1e-5 đến 1e-7 với float64**; ngưỡng đạt (1e-7) là một hằng số riêng, không nên gắn với ε.
6. **Clip làm cost ổn định nhưng làm lệch gradient khi bão hoà.** Cách vừa ổn định vừa chính xác là tính loss thẳng từ z: `np.logaddexp(0, z) − y·z`.
7. **Accuracy vừa chạm ngưỡng thì nên xem đường loss**: còn dốc xuống tức là cần thêm vòng hoặc tăng learning rate.

## Việc còn lại (không bắt buộc)

- `grad_check` đang dùng biến toàn cục `model` (và `model.X`, không phải `X` truyền vào); nên trả về `diff` thay vì chỉ in "yeah", và in ra con số để người đọc thấy.
- Dòng `dA = ...` trong `_backward` không còn dùng nhưng vẫn chạy, gây cảnh báo chia cho 0 khi sigmoid bão hoà; nên xoá.
- Chế độ `'converge'` chưa có `max_iter`.
- `predict` có thể gọi lại `predict_proba` thay vì lặp code.
- Chạy Restart & Run All trước khi nộp (số thứ tự ô đang nhảy 1, 3, 4, 33, 34, 75, 76, 86); thêm nhãn trục và tiêu đề cho biểu đồ loss.
- Đổi learning rate lên 0,01 để mô hình hội tụ (98,2%).
