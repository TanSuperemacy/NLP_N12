# DÀN Ý BÁO CÁO BÀI TẬP LỚN (OUTLINE CHI TIẾT)

- **Môn học:** Nhập môn Xử lý Ngôn ngữ Tự nhiên (NLP)
- **Đề tài:** Nhận diện cảm xúc văn bản mạng xã hội tiếng Việt (UIT-VSMEC) bằng TF-IDF (`FeatureUnion`) + `LinearSVC` (`GridSearchCV`)
- **Nhóm thực hiện:** Nhóm 12 — Lớp `CQ.64.CN.CNTT` — UTC2
- **Giảng viên hướng dẫn:** ThS. Trần Thị Dung

---

## PHẦN MỞ ĐẦU (Trang bìa & Thủ tục)
- Trang bìa & Trang phụ bìa (theo mẫu `BaoCaoNLP.docx`)
- Lời cảm ơn & Trang nhận xét của giảng viên
- Mục lục, Danh mục bảng biểu, Danh mục hình ảnh, Danh mục chữ viết tắt
- Bảng phân chia công việc các thành viên Nhóm 12 (Lê Anh Pha, Lê Nguyễn Huy Phát, Nguyễn Ngọc Quý, Âu Dương Tấn, Trần Minh Tấn)
- **Mở đầu:** Lý do chọn đề tài, mục tiêu bài toán, phạm vi nghiên cứu (7 nhãn cảm xúc trên bộ dữ liệu UIT-VSMEC) và danh mục sản phẩm bàn giao (`UIT_VSMEC_Nhom12.ipynb`, `pipeline.pdf`, `predictions.csv`, `c_comparison_results.csv`).

---

## CHƯƠNG 1: TỔNG QUAN ĐỀ TÀI VÀ CƠ SỞ LÝ THUYẾT
### 1.1. Bài toán Nhận diện cảm xúc văn bản mạng xã hội tiếng Việt
- Đặc thù ngôn ngữ bình luận Facebook tiếng Việt: teencode, viết tắt, kéo dài ký tự, lỗi dấu thanh Unicode tổ hợp/dựng sẵn, emoticon và emoji.
- Thách thức khi phân loại 7 trạng thái cảm xúc rời rạc (*Enjoyment, Disgust, Other, Sadness, Anger, Fear, Surprise*) so với bài toán phân cực nhị phân (*Positive/Negative*).

### 1.2. Các nghiên cứu liên quan và Bài báo tham chiếu UIT-VSMEC
- Tổng hợp kết quả đối sánh từ **Bảng 8** của bài báo gốc *Emotion Recognition for Vietnamese Social Media Text* (Ho et al., 2020 — `1911.09339v2.pdf`):
  - `RandomForest + BoW`: Accuracy 50.64%, Weighted F1 40.11%
  - `SVM + BoW` (Word + Char n-grams): Accuracy 58.00%, Weighted F1 56.87%
  - `LSTM + fastText`: Accuracy 54.25%, Weighted F1 53.77%
  - `CNN + word2Vec` (tốt nhất trong bài báo): Accuracy 59.74%, Weighted F1 59.74%

### 1.3. Cơ sở lý thuyết các kỹ thuật áp dụng
- **Chuẩn hóa và Tách từ tiếng Việt:** Chuẩn hóa Unicode NFC (`unicodedata.normalize`) và tách từ ghép bằng `ViTokenizer` (`pyvi`).
- **Biểu diễn đặc trưng văn bản:** TF-IDF (`TfidfVectorizer`), kỹ thuật nén tần số logarit `sublinear_tf=True` ($1 + \log(\text{tf})$) và kiến trúc kết hợp đa tầng `FeatureUnion` (Word n-grams + Character n-grams trong ranh giới từ `char_wb`).
- **Mô hình phân loại Linear SVM:** Nguyên lý siêu phẳng tối ưu lề trong không gian số chiều lớn (`LinearSVC`), ý nghĩa tham số điều chuẩn $C$ (đánh đổi giữa độ rộng lề và lỗi phân loại) và cơ chế phạt cân bằng lớp `class_weight='balanced'`.
- **Chiến lược kiểm thử & Độ đo đánh giá:** `StratifiedKFold` (5-Fold CV), `GridSearchCV` tối ưu theo `f1_macro`, cùng các độ đo Accuracy, Macro F1-score, Weighted F1-score, Per-class F1 và Ma trận nhầm lẫn (Confusion Matrix).

---

## CHƯƠNG 2: PHÂN TÍCH VÀ KHÁM PHÁ DỮ LIỆU (UIT-VSMEC)
### 2.1. Nguồn dữ liệu và Cấu trúc tập tin
- Nguồn tải từ Hugging Face `clapAI/UIT-VSMEC` lưu tại `data/1_clapAI_UIT-VSMEC_csv/` gồm 3 tập `train.csv`, `val.csv`, `test.csv` với 2 trường dữ liệu `text` và `label`.

### 2.2. Kiểm tra chất lượng dữ liệu và Ghi chú khoa học
- Kiểm tra giá trị thiếu (`Null/NaN`): 0 mẫu thiếu trên cả 3 tập.
- Kiểm tra trùng lặp hoàn toàn (`Exact Duplicates`): Train có 3 dòng, Val có 0 dòng, Test có 1 dòng.
- Ghi chú sai khác nhỏ giữa bản phân phối công khai (`Enjoyment` ở Train: 1,558 mẫu) và Bảng 7 trong bài báo gốc (1,573 mẫu).

### 2.3. Phân chia dữ liệu phân tầng (Stratified Split 80-10-10)
- Bảng thống kê số lượng và tỷ lệ % từng nhãn trên cả 3 tập:
  - **Train:** 5,548 mẫu (80.1%)
  - **Validation:** 686 mẫu (9.9%)
  - **Test:** 693 mẫu (10.0%)
  - **Tổng cộng:** 6,927 mẫu.

### 2.4. Phân tích mất cân bằng nhãn (Class Imbalance)
- Biểu đồ phân bố 7 nhãn trên tập Train (`Enjoyment`: 1,558; `Disgust`: 1,071; `Other`: 1,021; `Sadness`: 947; `Anger`: 391; `Fear`: 318; `Surprise`: 242).
- Lý giải lý do chọn `f1_macro` làm mục tiêu tối ưu khi `GridSearchCV` và bật `class_weight='balanced'`.

---

## CHƯƠNG 3: THIẾT KẾ PIPELINE VÀ CÀI ĐẶT MÔ HÌNH
### 3.1. Kiến trúc tổng thể Pipeline 5 bước
- Trình bày sơ đồ Pipeline 5 bước (đồng bộ với `pipeline.pdf` và `pipeline.txt`): Khám phá dữ liệu $\rightarrow$ Tiền xử lý chuyên sâu $\rightarrow$ Trích xuất đặc trưng kép (`FeatureUnion`) $\rightarrow$ Huấn luyện & Tinh chỉnh (`Pipeline` + `GridSearchCV`) $\rightarrow$ Đánh giá & Xuất kết quả.

### 3.2. Pipeline Tiền xử lý văn bản chuyên sâu (`preprocess_text`)
- Trình bày chi tiết 11 bước xử lý trong `create_notebook.py` / `run_pipeline.py` và lý do thiết kế thứ tự:
  1. Chuẩn hóa Unicode NFC & Xóa URL (`http\S+|www\.\S+`).
  2. Ánh xạ Emoticon & Emoji cảm xúc thành token ngữ nghĩa (`icon_vui`, `emoji_buon`, `emoji_tuc_gian`, `emoji_so_hai`, `emoji_ngac_nhien`...).
  3. **Bắt tiếng cười/khóc trước khi rút gọn lặp:** Xử lý `kkk+`, `haha+`, `hihi+`, `huhu` thành `icon_vui` / `emoji_buon` để khắc phục triệt để lỗi `kkk` $\rightarrow$ `k` $\rightarrow$ `không` (đảo ngược nhãn *Enjoyment* thành phủ định).
  4. **Bảo tồn dấu câu biểu cảm:** Ánh xạ `!+` $\rightarrow$ `token_than`, `\?+` $\rightarrow$ `token_hoi` giữ tín hiệu cho 2 nhãn *Surprise* và *Anger*.
  5. **Tách dấu câu trước khi tra Teencode:** Thay thế ký tự đặc biệt bằng khoảng trắng (`[^\w\s_]`) giúp tách các từ dính dấu câu như `"ko,"`, `"dc."`.
  6. Rút gọn ký tự lặp kéo dài (`([a-zA-Zà-ỹÀ-Ỹ])\1{2,}`) và chuẩn hóa `TEENCODE_DICT` khách quan (chỉ đưa về chính tả chuẩn, không gán nhãn cảm xúc chủ quan và loại bỏ chữ cái đơn lẻ `m, t, b`).
  7. Tách từ tiếng Việt bằng `ViTokenizer.tokenize`.
- Bảng minh họa kết quả đầu vào – đầu ra trên 4 test case thực tế trong Notebook.

### 3.3. Kiến trúc Trích xuất Đặc trưng Kép (`FeatureUnion`)
- Kết hợp song song 2 nhánh `TfidfVectorizer`:
  - Nhánh `word`: `ngram_range=(1, 2)`, `sublinear_tf=True`, `min_df=2`, `max_df=0.9`.
  - Nhánh `char`: `analyzer='char_wb'`, `ngram_range=(2, 5)`, `sublinear_tf=True`, `min_df=2`.
- Giải thích cơ chế `char_wb` xử lý biến thể teencode và lỗi chính tả lọt lưới từ điển.

### 3.4. Đóng gói `Pipeline` chống Data Leakage & Tinh chỉnh siêu tham số $C$
- Đặt `FeatureUnion` và `LinearSVC(random_state=42, max_iter=5000, class_weight='balanced')` vào `sklearn.pipeline.Pipeline`.
- Thực hiện `GridSearchCV` với `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, dải tìm kiếm `svm__C` $\in [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]$, `scoring='f1_macro'`.

### 3.5. Hai giao thức huấn luyện và đánh giá minh bạch
- **Giao thức 1 (Train-Only — 5,548 mẫu):** Huấn luyện chỉ trên tập Train để đối sánh công bằng 100% với bài báo gốc UIT.
- **Giao thức 2 (Train + Val — 6,234 mẫu):** Sau khi đã chọn độc lập $C = 0.3$ qua 5-Fold CV, huấn luyện lại trên `train + val` nhằm bổ sung ngữ cảnh cho các nhãn hiếm khi đánh giá trên Test.

---

## CHƯƠNG 4: THỰC NGHIỆM, ĐÁNH GIÁ KẾT QUẢ VÀ PHÂN TÍCH LỖI
### 4.1. Kết quả tinh chỉnh siêu tham số $C$ (`c_comparison_results.csv`)
- Bảng và biểu đồ đường Mean Macro F1 (5-Fold CV) theo từng mức $C$:
  - **$C = 0.3$ (Rank 1):** Mean Macro F1 = `53.91%`, Std = `0.70%`
  - $C = 0.2$ (Rank 2): `53.79%` | $C = 0.5$ (Rank 3): `53.44%` | $C = 0.1$ (Rank 4): `53.01%` | $C = 0.05$ (Rank 5): `52.74%` | $C = 1.0$ (Rank 6): `52.36%`.

### 4.2. Kết quả tổng hợp trên tập Validation và Test
- **Giao thức 1 (Train-Only):**
  - Validation (686 mẫu): Accuracy = `57.58%` | Macro F1 = `52.61%` | Weighted F1 = `57.78%`
  - Test (693 mẫu): Accuracy = `60.89%` | Macro F1 = `57.75%` | Weighted F1 = `60.92%`
- **Giao thức 2 (Train + Val):**
  - Test (693 mẫu): Accuracy = `61.04%` | Macro F1 = `58.24%` | Weighted F1 = `61.16%`

### 4.3. Đối sánh với Bài báo gốc UIT (Ho et al., 2020)
- Bảng và biểu đồ cột đối chiếu:
  - Mô hình Train-Only của Nhóm 12 vượt `SVM + BoW` của UIT **+4.05% Weighted F1** (`60.92%` vs `56.87%`) và vượt mô hình Deep Learning `CNN + word2Vec` **+1.18% Weighted F1** (`60.92%` vs `59.74%`).
  - Mô hình Train + Val đạt `61.16%` Weighted F1 (**+1.42%** so với `CNN + word2Vec`).

### 4.4. Nghiên cứu bóc tách thành phần (Ablation Study)
- Bảng đo lường định lượng mức tăng Weighted F1 trên tập Test qua từng cải tiến:
  1. Baseline (Word TF-IDF, `sublinear_tf=False`): `59.37%` WF1
  2. Thêm `sublinear_tf=True`: `59.99%` WF1 (`+0.61%`)
  3. Thêm `FeatureUnion` (Word + `char_wb`) [Train-Only]: `60.92%` WF1 (`+1.54%`)
  4. Mở rộng Train + Val: `61.16%` WF1 (`+1.79%`)

### 4.5. Phân tích chi tiết theo từng nhãn và Ma trận nhầm lẫn
- Bảng Per-class F1 trên tập Test (Giao thức 1): `Enjoyment` (`69.61%`), `Sadness` (`67.83%`), `Fear` (`64.00%`), `Disgust` (`56.83%`), `Surprise` (`56.76%`), `Other` (`53.94%`), `Anger` (`35.29%`).
- Phân tích `confusion_matrix.png` và ví dụ lỗi dự đoán thực tế trong `predictions.csv` (nhầm lẫn giữa `Anger` và `Disgust`, các câu châm biếm/ẩn dụ hoặc câu có emoji trái ngược ngữ cảnh).

---

## CHƯƠNG 5: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
### 5.1. Kết luận
- Tổng kết các kết quả đạt được so với mục tiêu đề tài và yêu cầu môn học; tóm tắt bộ sản phẩm bàn giao.

### 5.2. Hạn chế kỹ thuật hiện tại
- Biểu diễn TF-IDF + mô hình tuyến tính `LinearSVC` chưa nắm bắt được phụ thuộc ngữ cảnh xa, câu mỉa mai/châm biếm hoặc từ đa nghĩa.
- Nhãn `Anger` vẫn có F1 thấp (`35.29%`) do số lượng mẫu ít (391 mẫu Train) và ranh giới ngữ nghĩa giao thoa mạnh với `Disgust`.

### 5.3. Hướng phát triển
- Thử nghiệm các mô hình ngôn ngữ tiền huấn luyện cho tiếng Việt mạng xã hội (như PhoBERT, ViSoBERT) để xử lý ngữ nghĩa sâu và câu mỉa mai.
- Nghiên cứu kỹ thuật tăng cường dữ liệu (Data Augmentation) hoặc tinh chỉnh ngưỡng quyết định cho các nhãn thiểu số như `Anger` và `Surprise`.

---

## TÀI LIỆU THAM KHẢO & PHỤ LỤC
- Ho et al. (2020), *Emotion Recognition for Vietnamese Social Media Text*, PACLING 2019 / Springer (`1911.09339v2.pdf`).
- Tài liệu thư viện `scikit-learn` (`TfidfVectorizer`, `FeatureUnion`, `Pipeline`, `LinearSVC`, `GridSearchCV`) và `pyvi` (`ViTokenizer`).
- Phụ lục mã nguồn (`UIT_VSMEC_Nhom12.ipynb`, `run_pipeline.py`).
