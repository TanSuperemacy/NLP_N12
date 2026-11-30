# CHƯƠNG 4: THỰC NGHIỆM, ĐÁNH GIÁ KẾT QUẢ VÀ PHÂN TÍCH LỖI

*(Gợi ý: Chương này được viết theo dạng văn xuôi liền mạch, không dùng gạch đầu dòng để bạn copy thẳng vào Word. Các khung **`[CHÈN ẢNH ...]`** đánh dấu vị trí chèn biểu đồ từ Colab hoặc file `confusion_matrix.png`.)*

---

## 4.1. Kết quả tinh chỉnh siêu tham số điều chuẩn `C`

Quá trình dò tìm siêu tham số `svm__C` thông qua `GridSearchCV` với 5-Fold `StratifiedKFold` trên 5,548 mẫu tập Train (tổng cộng 30 lượt huấn luyện cho 6 ứng viên `C`) hoàn tất trong khoảng 13.6 giây trên CPU. Bảng 4.1 tổng hợp giá trị trung bình Macro F1, độ lệch chuẩn qua 5 fold và thứ hạng tương ứng trích xuất từ `c_comparison_results.csv`.

**Bảng 4.1: Kết quả đối sánh hiệu năng 5-Fold Cross-Validation theo các giá trị `C`**

| Giá trị `C` | Mean Macro F1 (5-Fold CV) | Độ lệch chuẩn (Std) | Thứ hạng |
| :---: | :---: | :---: | :---: |
| **0.30** | **0.5391 (53.91%)** | **0.0070** | **1** |
| 0.20 | 0.5379 (53.79%) | 0.0064 | 2 |
| 0.50 | 0.5344 (53.44%) | 0.0056 | 3 |
| 0.10 | 0.5301 (53.01%) | 0.0063 | 4 |
| 0.05 | 0.5274 (52.74%) | 0.0035 | 5 |
| 1.00 | 0.5236 (52.36%) | 0.0088 | 6 |

Quan sát Bảng 4.1 cho thấy hiệu năng tăng dần khi `C` dịch chuyển từ `0.05` lên `0.30` và đạt đỉnh tại **`C = 0.30`** với Mean Macro F1 bằng **53.91%**. Khi `C` nhỏ (`0.05`, `0.10`), hệ số phạt yếu khiến mô hình ưu tiên lề rộng quá mức và bỏ sót ranh giới của các nhãn ít mẫu (*underfitting*). Ngược lại, khi tăng `C` lên `0.50` và `1.00`, độ lệch chuẩn tăng lên `0.0088` trong khi Macro F1 giảm xuống còn `52.36%`, phản ánh dấu hiệu quá khớp (*overfitting*) vào các đặc trưng nhiễu của tập huấn luyện. Do đó, giá trị `C = 0.30` được chọn làm cấu hình tối ưu cho các bước đánh giá tiếp theo.

> **[CHÈN ẢNH 4.1]**
> - **Nội dung ảnh:** Ảnh chụp biểu đồ đường *Đồ thị hiệu năng Macro F1 (5-Fold CV) theo giá trị C* (kết quả chạy Cell 17 trong `UIT_VSMEC_Nhom12.ipynb`).
> - **Chú thích gợi ý dưới ảnh:** *Hình 4.1: Biểu đồ biến thiên điểm Mean Macro F1 (5-Fold CV) theo siêu tham số điều chuẩn C.*

---

## 4.2. Kết quả tổng hợp trên tập Validation và tập Test

Áp dụng mô hình tối ưu `C = 0.30` lên hai giao thức đánh giá độc lập cho thấy sự ổn định giữa tập kiểm định và tập kiểm thử. Với **Giao thức 1 (Train-Only: 5,548 mẫu)**, mô hình đạt **57.58%** Accuracy, **52.61%** Macro F1 và **57.78%** Weighted F1 trên tập Validation (686 mẫu). Khi dự đoán trên tập Test độc lập (693 mẫu), các chỉ số lần lượt đạt **60.89%** Accuracy, **57.75%** Macro F1 và **60.92%** Weighted F1.

Với **Giao thức 2 (Train + Val: 6,234 mẫu)**, sau khi đã khóa `C = 0.30`, quá trình huấn luyện lại toàn bộ pipeline chỉ mất 1.82 giây và đẩy kết quả trên tập Test (693 mẫu) lên **61.04%** Accuracy, **58.24%** Macro F1 và **61.16%** Weighted F1. Việc bổ sung 686 mẫu từ tập Validation giúp mô hình học thêm ngữ cảnh từ vựng cho các nhãn thiểu số, cải thiện đồng đều cả ba độ đo so với giao thức chỉ dùng tập Train gốc.

---

## 4.3. Đối sánh với Bài báo gốc UIT (Ho et al., 2020)

Để đánh giá khách quan vị thế của phương pháp đề xuất, Bảng 4.2 đối chiếu trực tiếp kết quả của Nhóm 12 với hai mốc chuẩn trong Bảng 8 của bài báo gốc UIT-VSMEC (Ho et al., 2020).

**Bảng 4.2: Đối sánh hiệu năng trên tập Test với các mô hình của Ho et al. (2020)**

| Mô hình / Nhóm nghiên cứu | Thuật toán & Đặc trưng | Dữ liệu huấn luyện | Accuracy (%) | Weighted F1 (%) | So sánh Weighted F1 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| UIT — SVM Baseline | SVM + BoW (Word + Char) | Train (5,548 mẫu) | 58.00% | 56.87% | Mốc SVM chuẩn |
| UIT — Best Model | CNN + word2Vec | Train (5,548 mẫu) | 59.74% | 59.74% | Mốc Deep Learning |
| **Nhóm 12 (Giao thức 1)** | **Pipeline LinearSVC (C=0.3)** | **Train (5,548 mẫu)** | **60.89%** | **60.92%** | **+4.05% SVM / +1.18% CNN** |
| **Nhóm 12 (Giao thức 2)** | **Pipeline LinearSVC (C=0.3)** | **Train + Val (6,234 mẫu)** | **61.04%** | **61.16%** | **+1.42% so với CNN UIT** |

Điểm đáng chú ý là ngay tại **Giao thức 1 (Train-Only)** với đúng lượng dữ liệu huấn luyện chuẩn 5,548 mẫu, mô hình tuyến tính của nhóm đã vượt mô hình `SVM + BoW` của tác giả UIT tới **+4.05% Weighted F1** (`60.92%` so với `56.87%`), đồng thời vượt luôn mô hình học sâu tốt nhất trong bài báo là `CNN + word2Vec` **+1.18% Weighted F1** (`60.92%` so với `59.74%`). Khi mở rộng sang Giao thức 2, khoảng cách dẫn trước so với `CNN + word2Vec` tiếp tục nới rộng lên **+1.42% Weighted F1** và **+1.30% Accuracy**.

> **[CHÈN ẢNH 4.2]**
> - **Nội dung ảnh:** Ảnh chụp biểu đồ cột đôi *ĐỐI SÁNH HIỆU NĂNG VỚI CÁC MÔ HÌNH BÀI BÁO GỐC UIT (HO ET AL., 2020)* (kết quả chạy Cell 22 trong `UIT_VSMEC_Nhom12.ipynb`).
> - **Chú thích gợi ý dưới ảnh:** *Hình 4.2: Biểu đồ đối sánh Accuracy và Weighted F1 giữa hai giao thức của Nhóm 12 với mô hình SVM Baseline và CNN của bài báo gốc UIT.*

---

## 4.4. Nghiên cứu bóc tách thành phần (Ablation Study)

Để kiểm chứng đóng góp định lượng của từng cải tiến kỹ thuật trên cùng bộ dữ liệu đã tiền xử lý và cùng tham số `C = 0.30`, nhóm chạy thực nghiệm bóc tách lần lượt từng thành phần ở Cell 24. Kết quả trên tập Test được ghi nhận trong Bảng 4.3.

**Bảng 4.3: Kết quả Ablation Study đo lường đóng góp từng thành phần cải tiến trên tập Test**

| Cấu hình thực nghiệm | Weighted F1 (%) | Mức thay đổi WF1 |
| :--- | :---: | :---: |
| 1. Baseline (Chỉ Word TF-IDF, `sublinear_tf=False`) | 59.37% | Mốc chuẩn (0.00%) |
| 2. Thêm `sublinear_tf=True` (Nén tần số logarit) | 59.99% | +0.61% |
| 3. Thêm `FeatureUnion` (`Word` + `char_wb` n-grams) [Train-Only] | 60.92% | +1.54% |
| 4. Mở rộng huấn luyện Train + Validation [Full Data] | 61.16% | +1.79% |

Số liệu cho thấy mỗi thành phần bổ sung đều mang lại mức tăng dương thực chất. Việc bật `sublinear_tf=True` giúp giảm tác động của các từ lặp lại quá nhiều trong một bình luận, đóng góp **+0.61% Weighted F1**. Bước nhảy lớn nhất đến từ việc ghép thêm nhánh ký tự `char_wb (2, 5)` qua `FeatureUnion`, giúp mô hình nắm bắt các biến thể teencode và chính tả chưa có trong từ điển, nâng tổng mức cải thiện lên **+1.54% Weighted F1** (`60.92%`). Cuối cùng, việc huấn luyện lại trên tập `Train + Val` đóng góp thêm phần cải thiện cuối để đạt **61.16%**.

---

## 4.5. Phân tích chi tiết từng nhãn và Ma trận nhầm lẫn

Bảng 4.4 trình bày báo cáo chi tiết Precision, Recall và F1-score của từng lớp cảm xúc trên tập Test (693 mẫu) đối với mô hình chuẩn Train-Only (`C = 0.30`).

**Bảng 4.4: Báo cáo phân loại chi tiết theo từng nhãn trên tập Test (Giao thức 1: Train-Only)**

| Nhãn cảm xúc | Precision | Recall | F1-Score | Support (số mẫu) |
| :--- | :---: | :---: | :---: | :---: |
| Anger | 0.3333 | 0.3750 | 0.3529 | 40 |
| Disgust | 0.5540 | 0.5833 | 0.5683 | 132 |
| Enjoyment | 0.6979 | 0.6943 | 0.6961 | 193 |
| Fear | 0.5926 | 0.6957 | 0.6400 | 46 |
| Other | 0.5804 | 0.5039 | 0.5394 | 129 |
| Sadness | 0.6842 | 0.6724 | 0.6783 | 116 |
| Surprise | 0.5676 | 0.5676 | 0.5676 | 37 |
| **Accuracy / Avg** | **0.6113 (weighted)** | **0.6089 (weighted)** | **0.5775 (macro) / 0.6092 (weighted)** | **693** |

Nhìn vào kết quả từng lớp, ba nhãn đạt F1 cao nhất là *Enjoyment* (**69.61%**), *Sadness* (**67.83%**) và *Fear* (**64.00%**). Đáng chú ý, dù *Surprise* là nhãn ít mẫu nhất tập dữ liệu (chỉ có 37 mẫu trên Test), mô hình vẫn đạt F1 **56.76%** nhờ cơ chế `class_weight='balanced'` và token dấu câu `token_hoi` / `token_than`. Ngược lại, nhãn yếu nhất là *Anger* với F1 chỉ đạt **35.29%** (`Precision = 33.33%`, `Recall = 37.50%`).

> **[CHÈN ẢNH 4.3]**
> - **Nội dung ảnh:** Ảnh biểu đồ Ma trận nhầm lẫn từ file `confusion_matrix.png` (hoặc chụp từ Cell 26 trên Colab).
> - **Chú thích gợi ý dưới ảnh:** *Hình 4.3: Ma trận nhầm lẫn (Confusion Matrix) của mô hình Linear SVM (C=0.3) trên 693 mẫu tập Test.*

Đối chiếu trực tiếp ma trận nhầm lẫn (`confusion_matrix.png`) và các mẫu dự đoán sai trong `predictions.csv`, ba nguyên nhân nhầm lẫn chính được nhận diện rõ:

Thứ nhất là sự giao thoa ngữ nghĩa rất mạnh giữa **Anger và Disgust**. Trong 40 mẫu thực tế thuộc nhãn *Anger*, mô hình chỉ đoán đúng 15 mẫu nhưng dự đoán nhầm sang *Disgust* tới **15 mẫu** (ví dụ mẫu `id=4`: *"bố không thích nộp đấy mày thích ý kiến không"* hay `id=40`: *"trời đụ thằng con trời đánh"*). Ở chiều ngược lại, 14 mẫu *Disgust* cũng bị đoán nhầm thành *Anger*, một phần vì bình luận chứa từ ngữ miệt thị đi kèm emoji tức giận `😡` (`emoji_tuc_gian`), chẳng hạn mẫu `id=2`: *"kinh vãi 😡"* hoặc `id=302`: *"vô học !😡😡😡. tý tuổi tưởng vậy là hay !"*. Do hai cảm xúc này thường dùng chung vốn từ chỉ trích gay gắt trên Facebook, bộ phân loại tuyến tính khó tách rạch ròi nếu không có ngữ cảnh hội thoại sâu hơn.

Thứ hai là vùng ranh giới mờ giữa **Other với Enjoyment và Disgust**. Trên tập Test, 19 mẫu *Other* bị dự đoán nhầm thành *Enjoyment* và 19 mẫu *Other* khác bị đẩy sang *Disgust*, đồng thời 17 mẫu *Enjoyment* bị gán nhầm thành *Other*. Nhãn *Other* vốn chứa các câu trần thuật trung tính hoặc cảm xúc nhẹ không rõ rệt, nên chỉ cần câu có một từ mang sắc thái tích cực hay tiêu cực nhẹ là siêu phẳng dễ kéo mẫu sang *Enjoyment* hoặc *Disgust*.

Thứ ba là hạn chế với **câu châm biếm, mỉa mai hoặc ẩn dụ**. Vì TF-IDF chỉ dựa vào sự xuất hiện của từ và cụm 2 từ bề mặt, mô hình dễ bị đánh lừa khi câu mang nghĩa buồn nhưng lại dùng từ ngữ tích cực, tiêu biểu như mẫu `id=0` (*"người ta có bạn bè nhìn vui thật"*, nhãn thật là *Sadness* nhưng mô hình đoán là *Enjoyment* vì xuất hiện cụm *"nhìn vui thật"*), hoặc mẫu `id=5` (*"bắt cóc bỏ đĩa . quanh đi quẩn lại chỉ khổ dân đen thôi !"*, nhãn thật *Other* nhưng bị đoán thành *Sadness* do chứa từ *"khổ"*). Đây cũng là giới hạn tự nhiên của các mô hình tuyến tính túi từ sẽ được tổng kết ở Chương 5.
