# Review G1-01: Mạng nơ-ron cho hồi quy bằng NumPy

**Kết quả cuối: ĐẠT** (lần nộp 4, 19/12/2026)

| Tiêu chí | Kết quả |
| --- | --- |
| Vector hoá, không lặp qua từng mẫu | Đạt |
| MSE test của NN thấp hơn rõ so với `LinearRegression` | Đạt: 0,313 (alpha = 0,1) so với 0,556 |
| Vẽ loss theo nhiều learning rate, có giải thích | Đạt |

## Diễn biến qua các lần nộp

| Lần | MSE test | Vấn đề chính |
| --- | --- | --- |
| 1 | 1,311 | Lớp đầu ra dùng ReLU; khởi tạo `* 0.01` làm tín hiệu teo qua 4 lớp. MSE xấp xỉ var(y), tức mạng chỉ đoán giá trị trung bình. Chưa có thí nghiệm learning rate. |
| 2 | 0,504 | Forward đã đổi lớp cuối sang tuyến tính, nhưng backward vẫn giữ `dZ4 = dA4 * (Z4 > 0)`. Đường alpha = 1 nằm ngang từ vòng 0 là do bug này, không phải do learning rate. Chưa có seed. |
| 3 | 0,456 | Bug `dZ4` vẫn còn: nhánh `if l == 4` nằm trong vòng `l = 3, 2, 1` nên không bao giờ chạy. Đường alpha = 0,01 bị kẹt ở 3,23. Phần nhận xét "dao động quanh cực tiểu" không khớp với hình (đường phẳng tức là gradient bằng 0). |
| 4 | 0,313 | Đã sửa `dZ4 = dA4`, đặt seed trước mỗi alpha, có bảng MSE theo alpha. Đạt. |

## MSE test theo learning rate (lần 4, 20.000 vòng, seed 42)

| alpha | MSE test | Ghi chú |
| --- | --- | --- |
| 1 | 1,311 | Dead ReLU: sau cú vọt đầu, mọi ReLU ẩn tắt, mạng chỉ còn đoán hằng số |
| 0,1 | 0,313 | Tốt nhất |
| 0,01 | 0,361 | |
| 0,001 | 0,459 | Hội tụ chậm |

## Bài học rút ra

1. **Hồi quy thì lớp đầu ra phải tuyến tính**, và đạo hàm trong backward phải khớp với hàm kích hoạt đã dùng ở forward.
2. **Khởi tạo He** (`* np.sqrt(2 / n_prev)`) cho mạng ReLU; `* 0.01` làm tín hiệu teo qua nhiều lớp.
3. **MSE gần bằng var(y)** là dấu hiệu mô hình chỉ đoán trung bình. Nên luôn có baseline "đoán trung bình" để so.
4. **Đường loss phẳng tuyệt đối** nghĩa là gradient bằng 0 (bug hoặc dead ReLU), không phải dao động. Learning rate quá lớn thì có thể gây phân kỳ, dao động, hoặc làm chết ReLU.
5. **Thí nghiệm công bằng**: đặt seed trước mỗi lần train để mọi cấu hình bắt đầu từ cùng trọng số.
6. Bug `dZ4` lẽ ra bắt được ngay bằng gradient checking (sẽ học ở G1-02).

## Việc còn lại (không bắt buộc)

- `backward` vẫn ghi cứng 4 lớp (`dA4`, `range(3, 0, -1)`); G1-04 sẽ yêu cầu viết tổng quát.
- Mô hình chính ở ô 16 nên đổi sang alpha = 0,1.
