# Dự đoán nhu cầu thuê xe đạp

Dự án xây dựng mô hình hồi quy dự đoán tổng số lượt thuê xe đạp theo giờ (`cnt`) từ thông tin lịch và thời tiết, sử dụng Bike Sharing Dataset.

## Nội dung dự án

- [Notebook khảo sát và tiền xử lý dữ liệu](.venv/notebook/01_data_analysis.ipynb): thống kê, trực quan hóa, kiểm tra chất lượng dữ liệu và tạo từ điển đặc trưng.
- [Notebook xây dựng và đánh giá mô hình](.venv/notebook/02_data_analysis.ipynb): so sánh baseline và các mô hình hồi quy, kiểm định chéo theo thời gian, phân tích lỗi và các thử nghiệm cải tiến.
- Dữ liệu: `.venv/notebook/hour.csv` (17.379 dòng, 17 cột).

> **Lưu ý về cấu trúc hiện tại:** notebook và CSV đang được đặt bên trong `.venv/notebook`, thay vì ở thư mục riêng của dự án. Notebook tìm `hour.csv` tại thư mục làm việc hiện tại hoặc `.venv/notebook/hour.csv`. Không xóa hay tạo lại `.venv` nếu chưa sao lưu notebook và CSV trong đó.

## Yêu cầu

- Windows
- Python 3.12 (kernel hiện tại của notebook là Python 3.12.10)
- Các thư viện: NumPy, pandas, Matplotlib, scikit-learn, Jupyter và IPython

## Cài đặt môi trường

Nếu đang sử dụng môi trường `.venv` có sẵn tại thư mục gốc:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy pandas matplotlib scikit-learn jupyter ipython
```

Mở notebook trong VS Code, chọn kernel Python của dự án, sau đó chạy các cell theo thứ tự từ trên xuống. Chạy notebook EDA trước nếu muốn khảo sát dữ liệu; chạy notebook mô hình để huấn luyện và đánh giá.

Có thể mở Jupyter từ PowerShell tại thư mục gốc:

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook
```

Nếu notebook được chuyển ra khỏi `.venv/notebook`, hãy đặt `hour.csv` cùng thư mục với notebook hoặc cập nhật `DATA_CANDIDATES` trong notebook để trỏ đến vị trí CSV mới.

## Bài toán và phương pháp

- **Loại bài toán:** hồi quy có giám sát.
- **Đơn vị mẫu:** một giờ hoạt động của hệ thống.
- **Nhãn:** `cnt`, tổng lượt thuê trong giờ.
- **Đặc trưng:** biến thời tiết, mùa, năm, lịch và thời gian trong ngày. Giờ, thứ trong tuần và tháng được biểu diễn bằng các cặp sin/cos.
- **Ngăn rò rỉ nhãn:** `casual` và `registered` không được đưa vào đầu vào vì cộng lại thành `cnt`; `instant` là mã bản ghi và không dùng làm đặc trưng.
- **Chia dữ liệu:** 80% giai đoạn đầu để huấn luyện/kiểm định chéo và 20% giai đoạn cuối giữ riêng làm tập kiểm tra. `TimeSeriesSplit` 5 fold được áp dụng trên tập huấn luyện, không xáo trộn thời gian.
- **Tiền xử lý:** chuẩn hóa biến số và one-hot encoding biến phân loại được đặt trong Pipeline để fit bên trong từng fold.
- **Chỉ số:** RMSE là chỉ số chính; MAE, RMSLE và R² được dùng bổ trợ.

Các mô hình trong notebook gồm DummyRegressor làm baseline, Linear Regression, Poisson Regression, KNN, Decision Tree, Linear SVR và Random Forest. Notebook có thêm thử nghiệm Extra Trees, đặc trưng giờ cao điểm ngày làm việc (`commute_peak`) và tìm siêu tham số bằng RandomizedSearchCV.

## Một số kết quả đã lưu

Kết quả phụ thuộc vào cách chia theo thời gian đã cài đặt trong notebook:

| Thực nghiệm | RMSE CV (trung bình ± SD) | MAE CV | RMSE test |
|---|---:|---:|---:|
| Baseline dự đoán trung bình | 180,42 ± 47,85 | 138,03 | 232,56 |
| Random Forest ban đầu | 81,89 ± 20,57 | 54,36 | 76,09 |
| Random Forest + `commute_peak` | 79,93 ± 21,55 | 53,03 | Chưa đánh giá |
| Extra Trees | 81,60 ± 22,38 | 53,89 | Chưa đánh giá |
| Random Forest tuned + `commute_peak` | 79,54 ± 21,40 | 52,93 | 76,31 |

RandomizedSearchCV trên tập huấn luyện cho RMSE CV tốt nhất **81,52** với `n_estimators=200`, `max_depth=12`, `min_samples_leaf=2`, `min_samples_split=5`, `max_features=0.8`. Kết quả tìm kiếm dùng đặc trưng gốc; sau đó cấu hình được đánh giá riêng cùng `commute_peak` bằng 5 folds và trên tập test giữ lại.

Notebook cũng fit cấu hình đã tinh chỉnh kết hợp `commute_peak` trên toàn bộ tập train và chấm trên tập test giữ lại: MAE **50,90**, RMSE **76,31**, RMSLE **0,398**, R² **0,880**. Kết quả tốt hơn baseline trung bình nhưng chưa vượt Random Forest gốc trên test (RMSE **76,09**); không dùng tập test để chọn siêu tham số.

Các số liệu trên được lấy từ output đã lưu trong notebook. Để xác nhận lại sau khi thay đổi mã hoặc môi trường, hãy chạy lại notebook và cập nhật bảng nếu kết quả thay đổi.

## Nguồn dữ liệu

Bike Sharing Dataset, UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset>. Khi tái sử dụng dữ liệu, ghi công nguồn UCI và công trình gốc theo điều kiện giấy phép được công bố cùng bộ dữ liệu.

## Lưu ý về báo cáo và tái lập

- Chọn mô hình/siêu tham số theo kiểm định chéo trên tập huấn luyện; không dùng tập kiểm tra để tìm siêu tham số.
- Khi nộp kết quả, báo cáo trung bình và độ lệch chuẩn giữa các fold, kết quả test của mô hình cuối, cùng giới hạn về độ biến động theo thời gian và nhóm thời tiết hiếm.
- README này không thay thế báo cáo tiểu luận; cần bổ sung báo cáo cuối khi nộp dự án dưới dạng báo cáo.
- Nếu có sử dụng công cụ AI hỗ trợ viết mã hoặc tài liệu, hãy khai báo phạm vi sử dụng trong báo cáo và đảm bảo các thành viên giải thích được phần đã nộp.
