# Phân tích và cải tiến mô hình Bike Sharing

## Phạm vi và dữ liệu đối chiếu

Tài liệu này thực hiện tám yêu cầu trong [debai.txt](./debai.txt), dựa trên notebook khảo sát [01_data_analysis.ipynb](../.venv/notebook/01_data_analysis.ipynb), notebook mô hình [02_data_analysis.ipynb](../.venv/notebook/02_data_analysis.ipynb), dữ liệu [hour.csv](../.venv/notebook/hour.csv) và [báo cáo hiện có](<./Báo Cáo Học Máy - Copy.pdf>).

Đây là bài toán hồi quy dự đoán `cnt` theo giờ. Báo cáo/notebook gốc đã loại `casual` và `registered` (tránh rò rỉ nhãn), loại `instant`, biểu diễn chu kỳ thời gian bằng sin/cos, mã hóa biến phân loại trong Pipeline và giữ 20% giai đoạn cuối làm tập kiểm tra. Thực nghiệm cải tiến dưới đây giữ nguyên cách chia: huấn luyện 13.891 mẫu đến hết 06/08/2012; kiểm tra 3.488 mẫu từ 07/08/2012 đến 31/12/2012. Chọn cấu hình cải tiến chỉ bằng `TimeSeriesSplit` 5 fold trên tập huấn luyện; tập kiểm tra không tham gia tìm siêu tham số hay chọn cấu hình. Điểm test của Random Forest gốc được dẫn lại như một mốc đã công bố trong báo cáo hiện có.

## 1. Hạn chế của mô hình ban đầu

Các con số dưới đây là bằng chứng từ kết quả đã lưu trong notebook/báo cáo:

| Dấu hiệu | Bằng chứng | Ý nghĩa |
|---|---:|---|
| Random Forest khớp train tốt hơn validation rất nhiều | RMSE train-CV 16,10; validation-CV 81,89; khoảng cách 65,80 lượt/giờ | Có nguy cơ quá khớp, dù RMSE test 76,09 gần RMSE validation trung bình. |
| KNN có khoảng cách train-validation còn lớn hơn | RMSE train-CV 0,17; validation-CV 115,79 | Cấu hình KNN học quá sát train, tổng quát hóa yếu. |
| Sai số dồn ở các giờ cao điểm | MAE ở 17:00 là 129,50 (n=146); 18:00 là 107,47 (n=146); 08:00 là 101,87 (n=145) | Chỉ mã hóa chu kỳ giờ chưa nêu rõ tương tác giữa giờ đi làm và ngày làm việc. |
| Sai số khác nhau theo thời tiết | `weathersit=3`: MAE 67,29 (n=238); `weathersit=4` không có mẫu trong test | Nhóm thời tiết xấu ít mẫu; ước lượng nhóm hiếm không ổn định và không thể kiểm chứng mã 4 ngoài mẫu. |
| Kết quả CV biến động giữa các cửa sổ thời gian | Random Forest RMSE CV 81,89 ± 20,57 | Hiệu năng phụ thuộc giai đoạn; một trung bình duy nhất che khuất các fold khó hơn. |

Đường cong học tập chưa được lập trong báo cáo gốc. Vì vậy, không kết luận về hình dạng đường cong theo kích thước tập huấn luyện; chênh lệch train/validation ở trên là bằng chứng trực tiếp hiện có về độ khớp.

## 2. Hạn chế và giải pháp

| Hạn chế được quan sát | Giải pháp đề xuất/đã thử | Cơ sở |
|---|---|---|
| Khoảng cách train-validation của Random Forest lớn | Tìm siêu tham số có `max_depth`, `min_samples_leaf`, `min_samples_split`, `max_features`; chọn theo RMSE CV theo thời gian | Giới hạn độ sâu và tăng số mẫu tối thiểu mỗi lá làm giảm độ phức tạp/variance; CV theo thời gian tránh xáo trộn thứ tự. |
| Sai số cao tại giờ đi làm | Thêm đặc trưng nhị phân `commute_peak`, đánh dấu giờ cao điểm vào ngày làm việc | Đưa tương tác giờ × ngày làm việc thành tín hiệu trực tiếp, để mô hình không phải suy ra tương tác đó chỉ từ nhiều phép chia. |
| Cần đối chứng ngoài Random Forest | Thử ExtraTreesRegressor trên cùng folds và đặc trưng | Ngẫu nhiên hóa ngưỡng chia cây nhiều hơn, tạo một phương án tổ hợp cây khác để kiểm tra thực nghiệm. |
| Mã thời tiết hiếm, nhất là mã 4 | Giữ nguyên, báo số mẫu cùng chỉ số nhóm; bổ sung dữ liệu trước khi kết luận hoặc cân bằng | Với hồi quy, đây là phân bố nhóm đầu vào không đều, không phải mất cân bằng lớp; nhân bản mẫu hiếm không tạo thêm thông tin độc lập. |

## 3. Cải tiến dữ liệu/đặc trưng và tác động

Thêm `commute_peak = 1` khi `workingday=1` và giờ thuộc 07–09 hoặc 16–19; các giờ còn lại nhận 0. Không thay nhãn, không dùng biến nào tạo trực tiếp từ `cnt`, và phép tạo đặc trưng chỉ sử dụng ngày/giờ đã biết tại thời điểm dự đoán.

```python
data["commute_peak"] = (
    data["workingday"].eq(1)
    & data["hr"].isin([7, 8, 9, 16, 17, 18, 19])
).astype("int8")

def create_experiment_pipeline(model, numeric_columns):
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric_columns),
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_features),
    ])
    return Pipeline([
        ("preprocessing", preprocessor),
        ("regressor", model),
    ])

numeric_with_peak = numeric_features + ["commute_peak"]
rf_params = dict(
    n_estimators=150, min_samples_leaf=2, max_features=1.0,
    random_state=42, n_jobs=-1,
)
X_train_peak = X_train.copy()
X_train_peak["commute_peak"] = data.loc[X_train.index, "commute_peak"]
X_test_peak = X_test.copy()
X_test_peak["commute_peak"] = data.loc[X_test.index, "commute_peak"]
rf_feature_cv = cross_validate(
    create_experiment_pipeline(RandomForestRegressor(**rf_params),
                               numeric_with_peak),
    X_train_peak[numeric_with_peak + categorical_features], y_train,
    cv=TimeSeriesSplit(n_splits=5), scoring=scoring,
    return_train_score=True, n_jobs=1, error_score="raise",
)
```

Kết quả ablation trên cùng 5 folds, cùng tập train và cùng thước đo:

| Cấu hình Random Forest | Đặc trưng | RMSE CV (TB ± SD) | MAE CV | RMSE train-CV |
|---|---|---:|---:|---:|
| Ban đầu | Đặc trưng gốc | 81,89 ± 20,57 | 54,36 | 16,10 |
| Cùng cấu hình ban đầu | + `commute_peak` | 79,93 ± 21,55 | 53,03 | 15,86 |
| Siêu tham số được tìm trên đặc trưng gốc | Đặc trưng gốc | 81,52 ± 20,78 | 54,09 | 20,72 |
| Cùng siêu tham số đã chọn | + `commute_peak` | **79,54 ± 21,40** | **52,93** | 19,63 |

Ở cấu hình ban đầu, đặc trưng mới giảm RMSE CV 1,96 lượt/giờ (2,39%). Khi giữ nguyên siêu tham số đã tìm, thêm đặc trưng giảm RMSE CV 1,97 lượt/giờ (2,42%) và MAE CV 1,16 lượt/giờ (2,14%). Đây là cải thiện nhỏ trên CV; độ lệch chuẩn theo fold vẫn lớn, nên không xem đây là bằng chứng rằng đặc trưng mới luôn cải thiện ở mọi giai đoạn.

## 4. Thử thuật toán khác

Thử `ExtraTreesRegressor` với 150 cây, `min_samples_leaf=2`, `max_features=1.0`, `random_state=42`, giữ nguyên Pipeline và 5 folds:

```python
extra_trees = create_pipeline(ExtraTreesRegressor(
    n_estimators=150, min_samples_leaf=2, max_features=1.0,
    random_state=42, n_jobs=-1,
))
extra_trees_cv = cross_validate(
    extra_trees, X_train, y_train,
    cv=TimeSeriesSplit(n_splits=5),
    scoring=scoring, return_train_score=True,
    n_jobs=1, error_score="raise",
)
```

| Mô hình | RMSE CV (TB ± SD) | MAE CV | RMSE train-CV |
|---|---:|---:|---:|
| Random Forest ban đầu | 81,89 ± 20,57 | 54,36 | 16,10 |
| Extra Trees | 81,60 ± 22,38 | 53,89 | 11,70 |
| Random Forest tinh chỉnh + `commute_peak` | **79,54 ± 21,40** | **52,93** | 19,63 |

Extra Trees tốt hơn Random Forest ban đầu 0,29 RMSE trên CV nhưng kém cấu hình cuối 2,06 RMSE. Sai số train thấp hơn nhiều so với validation; do đó không chọn Extra Trees làm mô hình cuối.

## 5. Tối ưu siêu tham số

Dùng `RandomizedSearchCV` với 12 tổ hợp lấy từ không gian dưới đây, `TimeSeriesSplit(n_splits=5)`, tối ưu RMSE âm (RMSE nhỏ hơn là tốt hơn), `random_state=42`. Việc tìm kiếm chạy trên các đặc trưng gốc của tập train; sau đó đánh giá riêng ablation có/không có `commute_peak` bằng cùng folds và cùng siêu tham số. Không đưa tập test vào tìm kiếm hoặc chọn cấu hình. Chạy cell này trong cùng notebook sau các cell đã tạo `create_pipeline`, `X_train`, `y_train` và `scoring`.

Trong cell import, bổ sung `RandomizedSearchCV`. Tạo Pipeline Random Forest tường minh và dùng `scoring["RMSE"]` đã khai báo trong notebook:

| Siêu tham số | Không gian tìm kiếm | Giá trị được chọn |
|---|---|---:|
| `n_estimators` | 120, 200, 300 | 200 |
| `max_depth` | 8, 12, 16, `None` | 12 |
| `min_samples_leaf` | 2, 5, 10, 20 | 2 |
| `min_samples_split` | 2, 5, 10 | 5 |
| `max_features` | 0,6; 0,8; 1,0 | 0,8 |

```python
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

param_distributions = {
    "regressor__n_estimators": [120, 200, 300],
    "regressor__max_depth": [8, 12, 16, None],
    "regressor__min_samples_leaf": [2, 5, 10, 20],
    "regressor__min_samples_split": [2, 5, 10],
    "regressor__max_features": [0.6, 0.8, 1.0],
}
pipeline = create_pipeline(
    RandomForestRegressor(random_state=42, n_jobs=-1)
)
search = RandomizedSearchCV(
    estimator=pipeline, param_distributions=param_distributions, n_iter=12,
    scoring=scoring["RMSE"], cv=TimeSeriesSplit(n_splits=5),
    random_state=42, n_jobs=1, refit=True,
)
search.fit(X_train, y_train)  # chỉ tập huấn luyện; tuyệt đối không dùng X_test/y_test
print(f"Best CV RMSE: {-search.best_score_:.2f}")
print("Best parameters:", search.best_params_)
```

Best score của tìm kiếm trên đặc trưng gốc là RMSE CV 81,52. Khi áp dụng các siêu tham số này cùng `commute_peak`, RMSE CV là 79,54. Tập test không được dùng để chọn trong hai bước trên.

## 6. So sánh trước/sau và đóng góp từng thay đổi

Các hàng CV dưới đây dùng cùng tập train, cùng `TimeSeriesSplit` 5 folds và cùng cách tính RMSE/MAE. “Tuned” nghĩa là bộ siêu tham số lấy từ tìm kiếm trên đặc trưng gốc.

| Thay đổi | Mô hình/đặc trưng | RMSE CV (TB ± SD) | MAE CV | Thay đổi RMSE so với RF gốc |
|---|---|---:|---:|---:|
| Mốc ban đầu | RF gốc | 81,89 ± 20,57 | 54,36 | — |
| Chỉ đổi thuật toán | Extra Trees | 81,60 ± 22,38 | 53,89 | −0,29 (−0,35%) |
| Chỉ thêm đặc trưng | RF gốc + `commute_peak` | 79,93 ± 21,55 | 53,03 | −1,96 (−2,39%) |
| Chỉ tinh chỉnh | RF tuned, đặc trưng gốc | 81,52 ± 20,78 | 54,09 | −0,38 (−0,46%) |
| Kết hợp thay đổi được chọn | RF tuned + `commute_peak` | **79,54 ± 21,40** | **52,93** | **−2,35 (−2,87%)** |

Kết quả cho thấy phần lớn mức giảm CV đến từ đặc trưng `commute_peak`; chỉ tinh chỉnh siêu tham số cho mức giảm nhỏ. Không cộng cơ học phần trăm giữa các hàng vì hiệu ứng các thay đổi có thể tương tác.

## 7. Khả năng tổng quát hóa

Mô hình được chọn theo RMSE CV là Random Forest tuned + `commute_peak`. Chỉ sau khi chọn xong, mô hình được fit trên toàn bộ train và đánh giá một lần trên test giữ lại.

| Tập/ước lượng | RMSE (lượt/giờ) | Ghi chú |
|---|---:|---|
| Train-CV trung bình | 19,63 | Trung bình lỗi trên phần train của 5 folds |
| Validation-CV trung bình | 79,54 ± 21,40 | SD là độ lệch chuẩn giữa 5 folds |
| Test giữ lại | 76,31 | Giai đoạn 07/08–31/12/2012 |

RMSE test thấp hơn RMSE validation trung bình 3,24 lượt/giờ và nằm trong độ lệch giữa các folds; đây là dấu hiệu hợp lý về hiệu năng ở giai đoạn cuối, nhưng không xóa bỏ biến động theo thời gian. RMSE train-CV thấp hơn validation 59,92 lượt/giờ, nên nguy cơ quá khớp vẫn còn.

RMSE từng fold validation: 96,66; 54,87; 68,14; 106,64; 71,40. Chênh lệch lớn nhất–nhỏ nhất là 51,77 lượt/giờ, cho thấy độ ổn định giữa các cửa sổ thời gian còn hạn chế.

| Mô hình | MAE test | RMSE test | R² test |
|---|---:|---:|---:|
| Baseline dự đoán trung bình | 174,97 | 232,56 | −0,112 |
| Random Forest gốc (báo cáo hiện có) | 50,78 | 76,09 | 0,881 |
| Random Forest tuned + `commute_peak` (thử nghiệm này) | 50,90 | 76,31 | 0,880 |

Mô hình cuối tốt hơn rõ rệt baseline trung bình trên test, nhưng **không tốt hơn Random Forest gốc trên test**: RMSE tăng 0,22 lượt/giờ và MAE tăng 0,12. Vì vậy, kết luận đúng là cải tiến cho điểm CV tốt hơn một chút và giảm khoảng cách khớp train, nhưng chưa chứng minh được cải thiện trên holdout so với mô hình gốc. Chênh lệch test nhỏ, không nên diễn giải như một suy giảm có ý nghĩa thống kê.

## 8. Trực quan hóa kết quả

![So sánh RMSE CV giữa các cấu hình, thanh sai số biểu diễn độ lệch chuẩn giữa 5 folds](./so_sanh_cv.png)

**Hình 1.** So sánh mô hình trên cùng các folds huấn luyện. Trục ngang là RMSE, đơn vị lượt thuê/giờ; thanh sai số là ±1 SD giữa folds. Cấu hình Random Forest tuned + `commute_peak` có RMSE trung bình thấp nhất, nhưng biến động theo fold vẫn đáng kể.

![RMSE của mô hình được chọn trên train-CV, validation-CV và test giữ lại](./tong_quat_hoa.png)

**Hình 2.** So sánh RMSE train-CV, validation-CV và test giữ lại của mô hình cuối. Trục tung là lượt thuê/giờ. Khoảng cách train-validation lớn cảnh báo nguy cơ quá khớp; test gần validation trung bình nhưng không thay thế đánh giá trên các giai đoạn tương lai khác.

## Kết luận

Đã thực hiện đủ các hạng mục yêu cầu: phân tích hạn chế có số liệu, gắn giải pháp với hạn chế, tạo và đo tác động một đặc trưng mới, thử thuật toán khác, tìm siêu tham số bằng CV theo thời gian, lập bảng ablation thống nhất, đánh giá test giữ lại và tạo biểu đồ có nhãn/nhận xét. Kết quả hiện tại chưa chứng minh cải thiện holdout so với Random Forest gốc. Hướng tiếp theo nên là đánh giá rolling-origin trên nhiều giai đoạn, bổ sung dữ liệu cho nhóm thời tiết hiếm và cân nhắc giới hạn độ phức tạp mô hình; không chọn lại mô hình bằng tập test này.
